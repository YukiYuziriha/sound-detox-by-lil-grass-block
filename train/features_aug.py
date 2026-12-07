"""PyTorch CQT/Mel audio frontends and Stage 2/3 waveform + spectrogram augmentations."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, fftconvolve, sosfilt

from train.drums import DEFAULT_DRUM_BANK_PATH, load_or_build_drum_bank

SR = 22050
HOP = 256
CLIP_SEC = 1.0
CLIP_SAMPLES = int(SR * CLIP_SEC)  # 22,050
N_FRAMES = 88
N_BINS = 96
MIDI_LO = 21  # A0 .. G#7 (8 full octaves at 96 bins; .. E8 at 104 bins)
DB_RANGE = 70.0

DEFAULT_DRUM_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "data" / "train" / "drum_loops_manifest.json"
DEFAULT_DRUM_TRAIN_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "train" / "drum_loops_train_22k.npz"


def align_and_pad_clip(y: np.ndarray, target_samples: int = CLIP_SAMPLES) -> np.ndarray:
    """Skip leading silence (-40 dB below peak minus 5 ms) and return fixed-length float32 clip."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return np.zeros(target_samples, dtype=np.float32)
    norm = arr / peak
    above = np.flatnonzero(np.abs(norm) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * SR))
    seg = arr[start : start + target_samples]
    if seg.size < target_samples:
        seg = np.pad(seg, (0, target_samples - seg.size))
    seg_peak = float(np.max(np.abs(seg)))
    if seg_peak > 1e-6:
        seg = seg / seg_peak * 0.89125  # -1 dBFS consistent scale
    return seg.astype(np.float32)


def align_and_pad_stereo(
    mid: np.ndarray,
    side: np.ndarray | None = None,
    target_samples: int = CLIP_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Synchronously onset-align Mid/Side waveforms using Mid and return fixed-length float32 pair."""
    m_arr = np.nan_to_num(np.asarray(mid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if side is None:
        s_arr = np.zeros_like(m_arr, dtype=np.float32)
    else:
        s_arr = np.nan_to_num(np.asarray(side, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if s_arr.size < m_arr.size:
            s_arr = np.pad(s_arr, (0, m_arr.size - s_arr.size))
        elif s_arr.size > m_arr.size:
            s_arr = s_arr[: m_arr.size]

    peak_m = float(np.max(np.abs(m_arr))) if m_arr.size else 0.0
    peak_s = float(np.max(np.abs(s_arr))) if s_arr.size else 0.0
    peak_all = max(peak_m, peak_s)
    if peak_all < 1e-6:
        return np.zeros(target_samples, dtype=np.float32), np.zeros(target_samples, dtype=np.float32)

    ref = m_arr if peak_m >= 1e-5 else s_arr
    ref_peak = float(np.max(np.abs(ref)))
    above = np.flatnonzero(np.abs(ref / ref_peak) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * SR))

    m_seg = m_arr[start : start + target_samples]
    s_seg = s_arr[start : start + target_samples]
    if m_seg.size < target_samples:
        pad = target_samples - m_seg.size
        m_seg = np.pad(m_seg, (0, pad))
        s_seg = np.pad(s_seg, (0, pad))

    seg_peak = max(float(np.max(np.abs(m_seg))), float(np.max(np.abs(s_seg))))
    if seg_peak > 1e-6:
        scale = 0.89125 / seg_peak
        m_seg = m_seg * scale
        s_seg = s_seg * scale
    return m_seg.astype(np.float32), s_seg.astype(np.float32)


def random_onset_crop_stereo(
    mid: np.ndarray,
    side: np.ndarray | None,
    rng: np.random.Generator,
    target_samples: int = CLIP_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick a random 1.0 s onset window inside a longer phrase/loop clip on the fly (~0.1 ms)."""
    m_arr = np.nan_to_num(np.asarray(mid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if side is None:
        s_arr = np.zeros_like(m_arr, dtype=np.float32)
    else:
        s_arr = np.nan_to_num(np.asarray(side, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if s_arr.size < m_arr.size:
            s_arr = np.pad(s_arr, (0, m_arr.size - s_arr.size))
        elif s_arr.size > m_arr.size:
            s_arr = s_arr[: m_arr.size]

    if m_arr.size <= int(1.15 * target_samples):
        m_out = m_arr[:target_samples] if m_arr.size >= target_samples else np.pad(m_arr, (0, target_samples - m_arr.size))
        s_out = s_arr[:target_samples] if s_arr.size >= target_samples else np.pad(s_arr, (0, target_samples - s_arr.size))
        return m_out.astype(np.float32), s_out.astype(np.float32)

    peak_m = float(np.max(np.abs(m_arr)))
    if peak_m < 1e-6:
        return np.zeros(target_samples, dtype=np.float32), np.zeros(target_samples, dtype=np.float32)

    above = np.flatnonzero(np.abs(m_arr / peak_m) > 10.0 ** (-40.0 / 20.0))
    primary_start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * SR))

    # Fast frame-RMS onset novelty (~0.1 ms, no STFT required)
    hop = HOP
    n_frames = m_arr.size // hop
    if n_frames >= 8:
        frames = m_arr[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        log_e = np.log1p(rms * 50.0)
        flux = np.maximum(0.0, np.diff(log_e, prepend=log_e[0]))
        max_flux = float(np.max(flux)) if flux.size else 0.0
        overall_rms = float(np.sqrt(np.mean(m_arr * m_arr)))
        thresh = max(0.15 * max_flux, 0.25)

        extras: list[int] = []
        min_gap_frames = 12  # ~140 ms
        last_f = -999
        for fi in range(1, n_frames - 1):
            if flux[fi] >= thresh and flux[fi] >= flux[fi - 1] and flux[fi] >= flux[fi + 1]:
                if fi - last_f < min_gap_frames:
                    continue
                st = max(0, fi * hop - int(0.005 * SR))
                if abs(st - primary_start) < int(0.14 * SR):
                    last_f = fi
                    continue
                if st + int(0.18 * SR) >= m_arr.size:
                    continue
                win = m_arr[st : st + target_samples]
                win_rms = float(np.sqrt(np.mean(win * win))) if win.size else 0.0
                if win_rms >= 0.15 * overall_rms:
                    extras.append(st)
                    last_f = fi
    else:
        extras = []

    if not extras or rng.random() < 0.20:
        start = primary_start
    else:
        start = extras[int(rng.integers(0, len(extras)))]

    m_seg = m_arr[start : start + target_samples]
    s_seg = s_arr[start : start + target_samples]
    if m_seg.size < target_samples:
        pad = target_samples - m_seg.size
        m_seg = np.pad(m_seg, (0, pad))
        s_seg = np.pad(s_seg, (0, pad))
    return m_seg.astype(np.float32), s_seg.astype(np.float32)


def _build_semitone_filterbank(
    midi_start: int,
    n_bins: int,
    n_fft: int,
    sr: int = SR,
) -> np.ndarray:
    """Gaussian-in-log-frequency semitone filterbank [n_bins, n_fft // 2 + 1] with row sum 1."""
    freqs = np.linspace(0.0, sr * 0.5, n_fft // 2 + 1, dtype=np.float64)
    df = sr / float(n_fft)
    w = np.zeros((n_bins, freqs.size), dtype=np.float32)
    for b in range(n_bins):
        fc = 440.0 * (2.0 ** ((midi_start + b - 69) / 12.0))
        bw_hz = max(df * 0.65, fc * (2.0 ** (0.55 / 12.0) - 1.0))
        resp = np.exp(-0.5 * ((freqs - fc) / bw_hz) ** 2)
        resp[0] = 0.0
        s = float(resp.sum())
        if s > 1e-12:
            resp /= s
        w[b] = resp.astype(np.float32)
    return w


class AudioFrontend(nn.Module):
    """Differentiable/GPU-fast log-CQT or log-Mel spectrogram extractor (+ optional Mid/Side and harmonic channels)."""

    def __init__(
        self,
        feature_type: str = "cqt",
        n_bins: int = N_BINS,
        use_pitch_channel: bool = False,
        stereo_ms: bool = False,
        harmonic_cqt: bool = False,
        db_range: float = DB_RANGE,
    ) -> None:
        super().__init__()
        if feature_type not in ("cqt", "mel"):
            raise ValueError(f"Unsupported feature_type: {feature_type!r}")
        if n_bins < 48:
            raise ValueError(f"n_bins must be >= 48, got {n_bins}")
        self.feature_type = feature_type
        self.n_bins = int(n_bins)
        self.use_pitch_channel = bool(use_pitch_channel and feature_type == "cqt" and not harmonic_cqt)
        self.stereo_ms = bool(stereo_ms)
        self.harmonic_cqt = bool(harmonic_cqt and feature_type == "cqt")
        self.db_range = float(db_range)

        if feature_type == "cqt":
            self.register_buffer("win_lo", torch.hann_window(4096))
            self.register_buffer("win_hi", torch.hann_window(1024))
            n_hi = self.n_bins - 36
            w_lo = _build_semitone_filterbank(MIDI_LO, 36, n_fft=8192, sr=SR)
            w_hi = _build_semitone_filterbank(MIDI_LO + 36, n_hi, n_fft=1024, sr=SR)
            self.register_buffer("w_lo", torch.from_numpy(w_lo))
            self.register_buffer("w_hi", torch.from_numpy(w_hi))
        else:
            self.register_buffer("win_mel", torch.hann_window(2048))
            mel_fb = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=self.n_bins, fmin=27.5, fmax=10500.0)
            self.register_buffer("w_mel", torch.from_numpy(mel_fb.astype(np.float32)))

    @property
    def out_channels(self) -> int:
        if self.harmonic_cqt:
            base = 4
        elif self.use_pitch_channel:
            base = 2
        else:
            base = 1
        return base + (1 if self.stereo_ms else 0)

    def _fix_frames(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-1]
        if t < N_FRAMES:
            return F.pad(x, (0, N_FRAMES - t))
        if t > N_FRAMES:
            return x[..., :N_FRAMES]
        return x

    def _stft_power(self, wav_f: torch.Tensor) -> torch.Tensor:
        """Compute [B, n_bins, N_FRAMES] linear power in float32."""
        if self.feature_type == "cqt":
            stft_lo = torch.stft(
                wav_f, n_fft=8192, hop_length=HOP, win_length=4096, window=self.win_lo, center=True, return_complex=True
            )
            stft_hi = torch.stft(
                wav_f, n_fft=1024, hop_length=HOP, win_length=1024, window=self.win_hi, center=True, return_complex=True
            )
            p_lo = stft_lo.real.pow(2) + stft_lo.imag.pow(2)
            p_hi = stft_hi.real.pow(2) + stft_hi.imag.pow(2)
            b_lo = torch.matmul(self.w_lo, p_lo)
            b_hi = torch.matmul(self.w_hi, p_hi)
            t_min = min(b_lo.shape[-1], b_hi.shape[-1])
            power = torch.cat([b_lo[..., :t_min], b_hi[..., :t_min]], dim=1)
        else:
            stft_m = torch.stft(
                wav_f, n_fft=2048, hop_length=HOP, win_length=2048, window=self.win_mel, center=True, return_complex=True
            )
            p_m = stft_m.real.pow(2) + stft_m.imag.pow(2)
            power = torch.matmul(self.w_mel, p_m)
        return self._fix_frames(power)

    def _expand_mid_channels(self, spec: torch.Tensor) -> torch.Tensor:
        """Expand [B, F, T] normalized Mid spectrogram into [B, C_mid, F, T]."""
        if self.harmonic_cqt:
            chans = [spec]
            for shift in (12, 19, 24):
                shifted = torch.zeros_like(spec)
                shifted[:, :-shift, :] = spec[:, shift:, :]
                chans.append(shifted)
            return torch.stack(chans, dim=1)
        if self.use_pitch_channel:
            sal = spec.clone()
            for shift, weight in ((12, 0.50), (19, 0.33), (24, 0.25)):
                sal[:, :-shift, :] = sal[:, :-shift, :] + weight * spec[:, shift:, :]
            sal = sal / (sal.amax(dim=1, keepdim=True).clamp_min(1e-6))
            return torch.stack([spec, sal], dim=1)
        return spec.unsqueeze(1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Convert [B, T] or [B, 2, T] waveform tensor -> [B, C, n_bins, 88] scaled in [0, 1]."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        # STFT power with n_fft=8192 easily exceeds fp16 max (65504), so always run frontend in float32.
        with torch.amp.autocast("cuda", enabled=False):
            if wav.ndim == 3:
                mid_f = wav[:, 0].float()
                side_f = wav[:, 1].float() if wav.shape[1] >= 2 else torch.zeros_like(mid_f)
            else:
                mid_f = wav.float()
                side_f = None

            p_mid = self._stft_power(mid_f)
            db_mid = 10.0 * torch.log10(p_mid.clamp_min(1e-10))
            if not self.stereo_ms:
                ref = db_mid.amax(dim=(1, 2), keepdim=True)
                spec_mid = torch.clamp((db_mid - ref + self.db_range) / self.db_range, 0.0, 1.0)
                return self._expand_mid_channels(spec_mid)

            if side_f is None:
                ref = db_mid.amax(dim=(1, 2), keepdim=True)
                spec_mid = torch.clamp((db_mid - ref + self.db_range) / self.db_range, 0.0, 1.0)
                mid_out = self._expand_mid_channels(spec_mid)
                spec_side = torch.zeros_like(spec_mid)
            else:
                p_side = self._stft_power(side_f)
                db_side = 10.0 * torch.log10(p_side.clamp_min(1e-10))
                # Shared Mid/Side peak reference avoids blowing up silent-Mid (L=-R) clips while keeping mono Side=0
                ref = torch.maximum(
                    db_mid.amax(dim=(1, 2), keepdim=True),
                    db_side.amax(dim=(1, 2), keepdim=True),
                )
                spec_mid = torch.clamp((db_mid - ref + self.db_range) / self.db_range, 0.0, 1.0)
                mid_out = self._expand_mid_channels(spec_mid)
                spec_side = torch.clamp((db_side - ref + self.db_range) / self.db_range, 0.0, 1.0)
            return torch.cat([mid_out, spec_side.unsqueeze(1)], dim=1)


class SpecAugment(nn.Module):
    """Mild GPU-side time/frequency masking for contrastive training."""

    def __init__(self, max_time_mask: int = 8, max_freq_mask: int = 4, prob: float = 0.30) -> None:
        super().__init__()
        self.max_time_mask = max_time_mask
        self.max_freq_mask = max_freq_mask
        self.prob = prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.prob <= 0.0:
            return x
        out = x.clone()
        b, _, f_bins, t_frames = out.shape
        mask_gate = torch.rand(b, device=out.device) < self.prob
        for i in torch.nonzero(mask_gate, as_tuple=False).flatten().tolist():
            if self.max_time_mask > 0:
                w = int(torch.randint(1, self.max_time_mask + 1, (1,)).item())
                t0 = int(torch.randint(0, max(1, t_frames - w + 1), (1,)).item())
                out[i, :, :, t0 : t0 + w] = 0.0
            if self.max_freq_mask > 0:
                h = int(torch.randint(1, self.max_freq_mask + 1, (1,)).item())
                f0 = int(torch.randint(0, max(1, f_bins - h + 1), (1,)).item())
                out[i, :, f0 : f0 + h, :] = 0.0
        return out


def _build_reverb_irs(n_irs: int = 64, seed: int = 9001) -> list[np.ndarray]:
    """Build synthetic filtered-noise exponential-decay reverb impulse responses."""
    rng = np.random.default_rng(seed)
    irs: list[np.ndarray] = []
    nyq = 0.5 * SR
    for _ in range(n_irs):
        rt = float(rng.uniform(0.25, 1.50))
        n = int(rt * SR)
        t = np.arange(n, dtype=np.float32) / SR
        ir = rng.normal(0.0, 1.0, size=n).astype(np.float32) * np.exp(-6.9 * t / rt)
        pre = int(rng.uniform(0.004, 0.030) * SR)
        if pre < ir.size:
            ir[:pre] *= 0.1
        lp_hz = float(rng.uniform(2200.0, 8500.0))
        sos = butter(2, min(0.95, lp_hz / nyq), btype="lowpass", output="sos")
        ir = sosfilt(sos, ir).astype(np.float32)
        ir[0] = 0.0
        norm = float(np.sqrt(np.sum(ir ** 2)))
        if norm > 1e-6:
            ir /= norm
        irs.append(ir)
    return irs


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """Approximate 1/f pink noise via FFT spectral shaping."""
    w = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 25.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    std = float(np.std(pink))
    return (pink / std) if std > 1e-6 else w


def _load_real_train_drum_bank(
    manifest_path: Path = DEFAULT_DRUM_MANIFEST_PATH,
    cache_path: Path = DEFAULT_DRUM_TRAIN_CACHE_PATH,
) -> dict[str, Any] | None:
    """Load strictly 'train' real stereo drum loops (cached at 22,050 Hz Mid/Side float16)."""
    if not manifest_path.is_file():
        return None

    raw_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    manifest = json.loads(raw_bytes.decode("utf-8"))
    train_rows = manifest.get("train", [])
    eval_rows = manifest.get("eval", [])
    if not train_rows:
        return None

    eval_groups = {str(r.get("group_key", "")) for r in eval_rows}
    eval_shas = {str(r.get("sha256", "")) for r in eval_rows}
    for r in train_rows:
        assert str(r.get("split")) == "train", f"Non-train drum loop in train list: {r}"
        assert str(r.get("group_key", "")) not in eval_groups, f"Drum loop group leakage: {r}"
        assert str(r.get("sha256", "")) not in eval_shas, f"Drum loop SHA leakage: {r}"

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as c:
                if str(c["manifest_sha"].item()) == manifest_sha:
                    mid_flat = np.asarray(c["mid_flat"], dtype=np.float16)
                    side_flat = np.asarray(c["side_flat"], dtype=np.float16)
                    offs = np.asarray(c["offsets"], dtype=np.int64)
                    bpms = np.asarray(c["bpms"], dtype=np.float32)
                    stems = [str(s) for s in c["stems"].tolist()]
                    loops = [
                        (mid_flat[int(offs[i]) : int(offs[i + 1])], side_flat[int(offs[i]) : int(offs[i + 1])])
                        for i in range(len(offs) - 1)
                    ]
                    return _index_drum_loops(loops, bpms, stems)
        except Exception:
            pass

    mid_list: list[np.ndarray] = []
    side_list: list[np.ndarray] = []
    bpms_list: list[float] = []
    stems_list: list[str] = []
    for r in train_rows:
        data, file_sr = sf.read(str(r["path"]), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            l_ch = data[:, 0]
            r_ch = data[:, 0]
        else:
            l_ch = data[:, 0]
            r_ch = data[:, 1]
        if int(file_sr) != SR:
            l_ch = librosa.resample(l_ch, orig_sr=int(file_sr), target_sr=SR)
            r_ch = librosa.resample(r_ch, orig_sr=int(file_sr), target_sr=SR)
        n = min(len(l_ch), len(r_ch))
        l_f = np.asarray(l_ch[:n], dtype=np.float32)
        r_f = np.asarray(r_ch[:n], dtype=np.float32)
        mid_list.append((0.5 * (l_f + r_f)).astype(np.float16))
        side_list.append((0.5 * (l_f - r_f)).astype(np.float16))
        bpms_list.append(float(r.get("bpm", 120.0)))
        stems_list.append(str(r.get("stem", "Full")))

    offsets = np.zeros(len(mid_list) + 1, dtype=np.int64)
    pos = 0
    for i, m_arr in enumerate(mid_list):
        pos += m_arr.size
        offsets[i + 1] = pos
    mid_flat = np.concatenate(mid_list).astype(np.float16)
    side_flat = np.concatenate(side_list).astype(np.float16)
    bpms_arr = np.asarray(bpms_list, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(".npz.tmp")
    with open(tmp_p, "wb") as f:
        np.savez(
            f,
            manifest_sha=np.array(manifest_sha),
            mid_flat=mid_flat,
            side_flat=side_flat,
            offsets=offsets,
            bpms=bpms_arr,
            stems=np.array(stems_list),
        )
    tmp_p.replace(cache_path)
    loops = [(mid_list[i], side_list[i]) for i in range(len(mid_list))]
    return _index_drum_loops(loops, bpms_arr, stems_list)


def _index_drum_loops(
    loops: list[tuple[np.ndarray, np.ndarray]],
    bpms: np.ndarray,
    stems: list[str],
) -> dict[str, Any]:
    return {"loops": loops, "bpms": bpms, "stems": stems}


def _fast_resample_ratio(arr: np.ndarray, rate: float) -> np.ndarray:
    """Linear-interp resample to simulate <= +-8% tempo stretch / micro-detune without STFT overhead."""
    if abs(rate - 1.0) <= 1e-4 or arr.size < 8:
        return arr
    out_len = max(8, int(round(arr.size / float(rate))))
    x_old = np.arange(arr.size, dtype=np.float64)
    x_new = np.linspace(0.0, float(arr.size - 1), out_len, dtype=np.float64)
    return np.interp(x_new, x_old, arr).astype(np.float32)


class WaveformAugmentor:
    """On-the-fly realistic audio augmentation pipeline (CPU worker / DataLoader safe)."""

    def __init__(
        self,
        drum_bank_path: Path = DEFAULT_DRUM_BANK_PATH,
        drum_manifest_path: Path = DEFAULT_DRUM_MANIFEST_PATH,
        strength: str = "full",
        chord_prob: float | None = None,
        chord_max_extra: int = 2,
        drum_snr_range: tuple[float, float] = (-4.0, 12.0),
        stereo_ms: bool = False,
    ) -> None:
        self.strength = strength
        self.chord_prob = chord_prob
        self.chord_max_extra = max(1, int(chord_max_extra))
        self.drum_snr_range = (float(drum_snr_range[0]), float(drum_snr_range[1]))
        self.stereo_ms = bool(stereo_ms)
        self.reverb_irs = _build_reverb_irs()
        self.real_drums = _load_real_train_drum_bank(drum_manifest_path)
        self.drum_loops = None if self.real_drums is not None else load_or_build_drum_bank(drum_bank_path)

        nyq = 0.5 * SR
        self._ott_sos_lo = butter(2, 250.0 / nyq, btype="lowpass", output="sos")
        self._ott_sos_hi = butter(2, 2500.0 / nyq, btype="highpass", output="sos")
        self._eq_freqs = np.fft.rfftfreq(CLIP_SAMPLES, d=1.0 / SR)
        self._eq_logf = np.log2(np.maximum(self._eq_freqs, 30.0) / 1000.0).astype(np.float32)

    def _apply_eq_tilt_pair(
        self, mid: np.ndarray, side: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = mid.size
        tilt_db = float(rng.uniform(-4.0, 4.0))
        logf = self._eq_logf if n == CLIP_SAMPLES else np.log2(
            np.maximum(np.fft.rfftfreq(n, d=1.0 / SR), 30.0) / 1000.0
        ).astype(np.float32)
        gain_db = tilt_db * logf
        if rng.random() < 0.5:
            center = float(rng.uniform(-2.5, 2.5))
            bell_db = float(rng.uniform(-4.5, 4.5))
            width = float(rng.uniform(0.4, 1.2))
            gain_db = gain_db + bell_db * np.exp(-0.5 * ((logf - center) / width) ** 2)
        gain = np.power(10.0, np.clip(gain_db, -12.0, 12.0) / 20.0).astype(np.float32)
        m_out = np.fft.irfft(np.fft.rfft(mid) * gain, n=n).astype(np.float32)
        s_out = None if side is None else np.fft.irfft(np.fft.rfft(side) * gain, n=n).astype(np.float32)
        return m_out, s_out

    def _apply_ott_pair(
        self, mid: np.ndarray, side: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Lightweight 3-band OTT-style upward+downward compressor preserving Mid/Side balance."""
        lo_m = sosfilt(self._ott_sos_lo, mid).astype(np.float32)
        hi_m = sosfilt(self._ott_sos_hi, mid).astype(np.float32)
        mid_m = (mid - lo_m - hi_m).astype(np.float32)

        def _band_gain(band: np.ndarray) -> np.ndarray:
            # 15 ms block RMS interpolated linearly -> instant upward/downward gain curve
            hop = 320
            n = band.size
            n_blk = max(1, (n + hop - 1) // hop)
            pad_len = n_blk * hop - n
            b_pad = np.pad(band, (0, pad_len)) if pad_len > 0 else band
            env_blk = np.sqrt(np.mean(b_pad.reshape(n_blk, hop) ** 2, axis=1) + 1e-8)
            db = 20.0 * np.log10(np.maximum(env_blk, 1e-4))
            # Downward above -14 dB (4:1), upward below -24 dB (2.5:1, capped at +8 dB)
            over = np.maximum(0.0, db + 14.0)
            under = np.maximum(0.0, -24.0 - db)
            g_db = -0.75 * over + np.minimum(8.0, 0.50 * under)
            # Ignore pure-silence regions below -55 dB
            g_db = np.where(db < -55.0, 0.0, g_db)
            g_blk = np.power(10.0, np.clip(g_db, -14.0, 8.0) / 20.0).astype(np.float32)
            x_blk = np.arange(n_blk, dtype=np.float32) * hop + 0.5 * hop
            return np.interp(np.arange(n, dtype=np.float32), x_blk, g_blk).astype(np.float32)

        g_lo = _band_gain(lo_m)
        g_mi = _band_gain(mid_m)
        g_hi = _band_gain(hi_m)
        m_comp = g_lo * lo_m + g_mi * mid_m + g_hi * hi_m
        m_rms = max(float(np.sqrt(np.mean(mid * mid))), 1e-5)
        c_rms = max(float(np.sqrt(np.mean(m_comp * m_comp))), 1e-5)
        match = m_rms / c_rms
        wet = float(rng.uniform(0.30, 0.70))
        m_out = ((1.0 - wet) * mid + wet * match * m_comp).astype(np.float32)

        if side is None:
            return m_out, None
        lo_s = sosfilt(self._ott_sos_lo, side).astype(np.float32)
        hi_s = sosfilt(self._ott_sos_hi, side).astype(np.float32)
        mid_s = (side - lo_s - hi_s).astype(np.float32)
        s_comp = g_lo * lo_s + g_mi * mid_s + g_hi * hi_s
        s_out = ((1.0 - wet) * side + wet * match * s_comp).astype(np.float32)
        return m_out, s_out

    def _apply_saturation_pair(
        self, mid: np.ndarray, side: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray | None]:
        drive = float(rng.uniform(1.5, 4.0))
        asym = float(rng.uniform(-0.20, 0.20)) if rng.random() < 0.45 else 0.0
        if side is None:
            peak = max(float(np.max(np.abs(mid))), 1e-5)
            m_norm = mid / peak
            m_sat = np.tanh(drive * (m_norm + asym * m_norm * m_norm)).astype(np.float32)
            rms_in = max(float(np.sqrt(np.mean(mid * mid))), 1e-5)
            rms_out = max(float(np.sqrt(np.mean(m_sat * m_sat))), 1e-5)
            return (m_sat * (rms_in / rms_out)).astype(np.float32), None

        # Saturate Left/Right channels using shared Mid/Side peak & energy so quiet-Mid stereo doesn't blow up
        peak = max(float(np.max(np.abs(mid))), float(np.max(np.abs(side))), 1e-5)
        m_norm = mid / peak
        s_norm = side / peak
        left = m_norm + s_norm
        right = m_norm - s_norm
        l_sat = np.tanh(drive * (left + asym * left * left))
        r_sat = np.tanh(drive * (right + asym * right * right))
        m_sat = (0.5 * (l_sat + r_sat)).astype(np.float32)
        s_sat = (0.5 * (l_sat - r_sat)).astype(np.float32)
        rms_in = max(float(np.sqrt(np.mean(mid * mid + side * side))), 1e-5)
        rms_out = max(float(np.sqrt(np.mean(m_sat * m_sat + s_sat * s_sat))), 1e-5)
        scale = rms_in / rms_out
        return (m_sat * scale).astype(np.float32), (s_sat * scale).astype(np.float32)

    def _apply_filter_pair(
        self,
        mid: np.ndarray,
        side: np.ndarray | None,
        rng: np.random.Generator,
        hpf_range: tuple[float, float] = (80.0, 250.0),
    ) -> tuple[np.ndarray, np.ndarray | None]:
        nyq = 0.5 * SR
        order = 4 if rng.random() < 0.5 else 2
        mode = int(rng.integers(0, 3))  # 0=HPF, 1=LPF, 2=both
        m_out, s_out = mid, side
        if mode in (0, 2):
            hp_hz = float(rng.uniform(hpf_range[0], hpf_range[1]))
            sos = butter(order, min(0.95, hp_hz / nyq), btype="highpass", output="sos")
            m_out = sosfilt(sos, m_out).astype(np.float32)
            if s_out is not None:
                s_out = sosfilt(sos, s_out).astype(np.float32)
        if mode in (1, 2):
            lp_hz = float(rng.uniform(2500.0, 6000.0))
            sos = butter(order, min(0.95, lp_hz / nyq), btype="lowpass", output="sos")
            m_out = sosfilt(sos, m_out).astype(np.float32)
            if s_out is not None:
                s_out = sosfilt(sos, s_out).astype(np.float32)
        return m_out, s_out

    def _apply_sidechain_pair(
        self, mid: np.ndarray, side: np.ndarray | None, rng: np.random.Generator, bpm: float | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        eff_bpm = float(bpm) if (bpm is not None and bpm > 40.0) else float(rng.uniform(115.0, 145.0))
        period = max(int(0.20 * SR), int(round((60.0 / eff_bpm) * SR)))
        phase = int(rng.integers(0, period)) if rng.random() < 0.5 else 0
        depth = float(rng.uniform(0.45, 0.88))
        tau_s = float(rng.uniform(0.08, 0.22)) * SR
        idx = (np.arange(mid.size, dtype=np.float32) + phase) % float(period)
        gain = (1.0 - depth * np.exp(-idx / max(tau_s, 1.0))).astype(np.float32)
        return (mid * gain).astype(np.float32), (None if side is None else (side * gain).astype(np.float32))

    def _apply_detune_pair(
        self, mid: np.ndarray, side: np.ndarray | None, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray | None]:
        cents = float(rng.uniform(15.0, 35.0)) * (-1.0 if rng.random() < 0.5 else 1.0)
        ratio = 2.0 ** (cents / 1200.0)
        n = mid.size

        def _stretch_clip(x: np.ndarray) -> np.ndarray:
            r = _fast_resample_ratio(x, 1.0 / ratio)
            if r.size < n:
                return np.pad(r, (0, n - r.size)).astype(np.float32)
            return r[:n].astype(np.float32)

        return _stretch_clip(mid), (None if side is None else _stretch_clip(side))

    def _apply_mp3_roundtrip_pair(
        self, mid: np.ndarray, side: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        buf = io.BytesIO()
        try:
            if side is None:
                sf.write(buf, np.clip(mid, -1.0, 1.0), SR, format="MP3")
                buf.seek(0)
                dec, _ = sf.read(buf, dtype="float32", always_2d=False)
                dec = np.asarray(dec, dtype=np.float32)
                if dec.ndim > 1:
                    dec = dec.mean(axis=1)
                m_out = dec[: mid.size] if dec.size >= mid.size else np.pad(dec, (0, mid.size - dec.size))
                return m_out.astype(np.float32), None

            left = np.clip(mid + side, -1.0, 1.0)
            right = np.clip(mid - side, -1.0, 1.0)
            st = np.stack([left, right], axis=1)
            sf.write(buf, st, SR, format="MP3")
            buf.seek(0)
            dec, _ = sf.read(buf, dtype="float32", always_2d=True)
            d_l = dec[:, 0]
            d_r = dec[:, 1] if dec.shape[1] > 1 else dec[:, 0]
            m_dec = (0.5 * (d_l + d_r)).astype(np.float32)
            s_dec = (0.5 * (d_l - d_r)).astype(np.float32)
            n = mid.size
            m_out = m_dec[:n] if m_dec.size >= n else np.pad(m_dec, (0, n - m_dec.size))
            s_out = s_dec[:n] if s_dec.size >= n else np.pad(s_dec, (0, n - s_dec.size))
            return m_out.astype(np.float32), s_out.astype(np.float32)
        except Exception:
            return mid, side

    def _pick_drum_segment(
        self, n: int, rng: np.random.Generator, bpm: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.real_drums is None:
            assert self.drum_loops is not None
            loop = self.drum_loops[int(rng.integers(0, self.drum_loops.shape[0]))]
            max_off = max(1, loop.size - n)
            off = int(rng.integers(0, max_off))
            d_seg = np.asarray(loop[off : off + n], dtype=np.float32)
            return d_seg, np.zeros_like(d_seg, dtype=np.float32)

        loops = self.real_drums["loops"]
        bpms = self.real_drums["bpms"]
        chosen_idx = -1
        eff_rate = 1.0
        if bpm is not None and bpm > 0:
            exact: list[int] = []
            stretch: list[tuple[int, float]] = []
            for li, lbpm in enumerate(bpms.tolist()):
                if lbpm <= 0:
                    continue
                for cand in (lbpm, lbpm * 2.0, lbpm * 0.5):
                    ratio = float(bpm) / cand
                    if 0.97 <= ratio <= 1.03:
                        exact.append(li)
                        break
                    if 0.92 <= ratio <= 1.08:
                        stretch.append((li, ratio))
                        break
            if exact:
                chosen_idx = exact[int(rng.integers(0, len(exact)))]
                eff_rate = 1.0
            elif stretch:
                chosen_idx, eff_rate = stretch[int(rng.integers(0, len(stretch)))]

        if chosen_idx < 0:
            chosen_idx = int(rng.integers(0, len(loops)))
            eff_rate = 1.0

        d_mid_raw, d_side_raw = loops[chosen_idx]
        d_mid = np.asarray(d_mid_raw, dtype=np.float32)
        d_side = np.asarray(d_side_raw, dtype=np.float32)
        if abs(eff_rate - 1.0) > 0.005:
            d_mid = _fast_resample_ratio(d_mid, eff_rate)
            d_side = _fast_resample_ratio(d_side, eff_rate)

        if d_mid.size < n:
            reps = (n // max(1, d_mid.size)) + 1
            d_mid = np.tile(d_mid, reps)
            d_side = np.tile(d_side, reps)
        max_off = max(1, d_mid.size - n)
        off = int(rng.integers(0, max_off)) if max_off > 1 else 0
        return d_mid[off : off + n].copy(), d_side[off : off + n].copy()

    def augment_stereo(
        self,
        raw_mid: np.ndarray,
        raw_side: np.ndarray | None,
        rng: np.random.Generator,
        chord_siblings: Sequence[np.ndarray] | None = None,
        chord_siblings_side: Sequence[np.ndarray | None] | None = None,
        view_type: str = "single",
        bpm: float | None = None,
        bg_distractor: tuple[np.ndarray, np.ndarray | None] | None = None,
        stereo_ms: bool | None = None,
        strength_override: str | None = None,
    ) -> np.ndarray:
        """Transform a raw clip pair -> [CLIP_SAMPLES] float32 (mono) or [2, CLIP_SAMPLES] float32 (stereo M/S)."""
        use_stereo = self.stereo_ms if stereo_ms is None else bool(stereo_ms)
        eff_strength = strength_override if strength_override is not None else self.strength
        if eff_strength == "none":
            if use_stereo:
                m_out, s_out = align_and_pad_stereo(raw_mid, raw_side, CLIP_SAMPLES)
                return np.stack([m_out, s_out], axis=0).astype(np.float32)
            return align_and_pad_clip(raw_mid, CLIP_SAMPLES)

        if eff_strength == "anchor":
            if use_stereo:
                y_mid, y_side = align_and_pad_stereo(raw_mid, raw_side, CLIP_SAMPLES)
            else:
                y_mid = align_and_pad_clip(raw_mid, CLIP_SAMPLES)
                y_side = None
            if rng.random() < 0.30:
                shift = int(rng.uniform(-0.005, 0.005) * SR)
                if shift > 0:
                    y_mid = np.pad(y_mid[:-shift], (shift, 0))
                    if y_side is not None:
                        y_side = np.pad(y_side[:-shift], (shift, 0))
                elif shift < 0:
                    y_mid = np.pad(y_mid[-shift:], (0, -shift))
                    if y_side is not None:
                        y_side = np.pad(y_side[-shift:], (0, -shift))
            if rng.random() < 0.50:
                gain = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0))
                y_mid = y_mid * gain
                if y_side is not None:
                    y_side = y_side * gain
            if rng.random() < 0.10:
                sig_rms = max(float(np.sqrt(np.mean(y_mid ** 2))), 1e-5)
                noise = rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32)
                n_rms = max(float(np.std(noise)), 1e-5)
                snr_db = float(rng.uniform(35.0, 45.0))
                y_mid = y_mid + (sig_rms / n_rms) / (10.0 ** (snr_db / 20.0)) * noise
            y_mid = np.nan_to_num(y_mid, nan=0.0, posinf=0.0, neginf=0.0)
            if y_side is None:
                peak = float(np.max(np.abs(y_mid)))
                if peak > 1e-6:
                    y_mid = np.clip(y_mid / peak * 0.89125, -1.0, 1.0)
                return y_mid.astype(np.float32)
            y_side = np.nan_to_num(y_side, nan=0.0, posinf=0.0, neginf=0.0)
            peak_all = max(float(np.max(np.abs(y_mid))), float(np.max(np.abs(y_side))))
            if peak_all > 1e-6:
                scale = 0.89125 / peak_all
                y_mid = np.clip(y_mid * scale, -1.0, 1.0)
                y_side = np.clip(y_side * scale, -1.0, 1.0)
            return np.stack([y_mid, y_side], axis=0).astype(np.float32)

        y_mid = np.nan_to_num(np.asarray(raw_mid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if use_stereo:
            if raw_side is None:
                y_side: np.ndarray | None = np.zeros_like(y_mid, dtype=np.float32)
            else:
                y_side = np.nan_to_num(np.asarray(raw_side, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if y_side.size < y_mid.size:
                    y_side = np.pad(y_side, (0, y_mid.size - y_side.size))
                elif y_side.size > y_mid.size:
                    y_side = y_side[: y_mid.size]
        else:
            y_side = None

        light = eff_strength == "light"
        cal = eff_strength in ("calibrated_single", "calibrated_loop")
        if eff_strength == "calibrated_single":
            p_chord, p_drums = 0.18, 0.18
        elif eff_strength == "calibrated_loop":
            p_chord, p_drums = 0.05, 0.30
        else:
            p_chord = self.chord_prob if self.chord_prob is not None else (0.05 if light else 0.15)
            p_drums = 0.12 if light else 0.30
        if view_type in ("chord", "phrase") and not cal:
            p_chord *= 0.25  # Already polyphonic/phrase-rendered inside Serum
        elif eff_strength == "calibrated_single" and view_type in ("chord", "phrase"):
            p_chord *= 0.25

        # Optional chord layering using other views of the SAME preset
        if chord_siblings and rng.random() < p_chord:
            if self.chord_max_extra >= 3:
                n_extra = int(rng.choice([1, 2, 3], p=[0.20, 0.50, 0.30]))
            else:
                n_extra = 1 if rng.random() < 0.7 or len(chord_siblings) < 2 else 2
            n_pick = min(n_extra, self.chord_max_extra, len(chord_siblings))
            strum = self.chord_max_extra >= 3 and rng.random() < 0.40
            y_mid = y_mid.copy()
            if y_side is not None:
                y_side = y_side.copy()
            for idx in rng.choice(len(chord_siblings), size=n_pick, replace=False):
                ii = int(idx)
                sib_m = np.asarray(chord_siblings[ii], dtype=np.float32)
                sib_gain = float(10.0 ** (rng.uniform(-5.0, 0.0) / 20.0))
                delay = int(rng.uniform(0.0, 0.012) * SR) if strum else 0
                if delay < y_mid.size:
                    m = min(y_mid.size - delay, sib_m.size)
                    y_mid[delay : delay + m] += sib_gain * sib_m[:m]
                    if y_side is not None and chord_siblings_side is not None and ii < len(chord_siblings_side):
                        sib_s_raw = chord_siblings_side[ii]
                        if sib_s_raw is not None:
                            sib_s = np.asarray(sib_s_raw, dtype=np.float32)
                            ms = min(m, sib_s.size)
                            y_side[delay : delay + ms] += sib_gain * sib_s[:ms]

        # Random truncation (short notes or cut tails)
        p_trunc = 0.22 if cal else (0.12 if light else 0.25)
        if rng.random() < p_trunc:
            cut_len = int(rng.uniform(0.18, 0.85) * SR)
            if cut_len < y_mid.size:
                y_mid = y_mid[:cut_len].copy()
                fade = min(int(0.015 * SR), y_mid.size)
                if fade > 4:
                    fade_w = np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    y_mid[-fade:] *= fade_w
                    if y_side is not None:
                        y_side = y_side[:cut_len].copy()
                        y_side[-fade:] *= fade_w
                elif y_side is not None:
                    y_side = y_side[:cut_len].copy()

        # Pad/crop to fixed CLIP_SAMPLES buffer
        if y_mid.size < CLIP_SAMPLES:
            pad = CLIP_SAMPLES - y_mid.size
            y_mid = np.pad(y_mid, (0, pad))
            if y_side is not None:
                y_side = np.pad(y_side, (0, pad))
        else:
            y_mid = y_mid[:CLIP_SAMPLES].copy()
            if y_side is not None:
                y_side = y_side[:CLIP_SAMPLES].copy()

        # Onset jitter (-15..+25 ms)
        p_jitter = 0.50 if cal else (0.40 if light else 0.60)
        if rng.random() < p_jitter:
            shift = int(rng.uniform(-0.015, 0.025) * SR)
            if shift > 0:
                y_mid = np.pad(y_mid[:-shift], (shift, 0))
                if y_side is not None:
                    y_side = np.pad(y_side[:-shift], (shift, 0))
            elif shift < 0:
                y_mid = np.pad(y_mid[-shift:], (0, -shift))
                if y_side is not None:
                    y_side = np.pad(y_side[-shift:], (0, -shift))

        # Micro-detune +-15..35 cents
        p_detune = 0.10 if cal else (0.05 if light else 0.15)
        if rng.random() < p_detune:
            y_mid, y_side = self._apply_detune_pair(y_mid, y_side, rng)

        # Spectral EQ tilt / bell
        p_eq = 0.45 if cal else (0.30 if light else 0.50)
        if rng.random() < p_eq:
            y_mid, y_side = self._apply_eq_tilt_pair(y_mid, y_side, rng)

        # Steep HPF/LPF (12-24 dB/oct)
        p_filter = 0.14 if cal else (0.12 if light else 0.25)
        if rng.random() < p_filter:
            hpf_rng = (60.0, 180.0) if cal else (80.0, 250.0)
            y_mid, y_side = self._apply_filter_pair(y_mid, y_side, rng, hpf_range=hpf_rng)

        # Soft-clip / tanh / asymmetric saturation
        p_sat = 0.15 if cal else (0.10 if light else 0.25)
        if rng.random() < p_sat:
            y_mid, y_side = self._apply_saturation_pair(y_mid, y_side, rng)

        # Slap / tempo delay
        p_delay = 0.15 if cal else (0.10 if light else 0.20)
        if rng.random() < p_delay:
            dly = int(rng.uniform(0.06, 0.35) * SR)
            fb = float(rng.uniform(0.15, 0.40))
            wet = float(rng.uniform(0.08, 0.30))
            if dly < y_mid.size:
                d_m = np.zeros_like(y_mid)
                d_m[dly:] += y_mid[:-dly] * wet
                if 2 * dly < y_mid.size:
                    d_m[2 * dly :] += y_mid[: -2 * dly] * (wet * fb)
                y_mid = y_mid + d_m
                if y_side is not None:
                    d_s = np.zeros_like(y_side)
                    d_s[dly:] += y_side[:-dly] * wet
                    if 2 * dly < y_side.size:
                        d_s[2 * dly :] += y_side[: -2 * dly] * (wet * fb)
                    y_side = y_side + d_s

        # Synthetic reverb tail
        p_reverb = 0.30 if cal else (0.20 if light else 0.35)
        if rng.random() < p_reverb:
            ir = self.reverb_irs[int(rng.integers(0, len(self.reverb_irs)))]
            wet_hi = 0.25 if light else (0.35 if cal else 0.38)
            wet = float(rng.uniform(0.05, wet_hi))
            conv_m = fftconvolve(y_mid, ir, mode="full")[:CLIP_SAMPLES].astype(np.float32)
            y_mid = (1.0 - 0.3 * wet) * y_mid + wet * conv_m
            if y_side is not None:
                conv_s = fftconvolve(y_side, ir, mode="full")[:CLIP_SAMPLES].astype(np.float32)
                y_side = (1.0 - 0.3 * wet) * y_side + wet * conv_s

        # OTT-style 3-band upward+downward compression
        p_ott = 0.14 if cal else (0.08 if light else 0.20)
        if rng.random() < p_ott:
            y_mid, y_side = self._apply_ott_pair(y_mid, y_side, rng)

        # 1/4-note sidechain pumping
        p_sc = 0.14 if cal else (0.08 if light else 0.18)
        if rng.random() < p_sc:
            y_mid, y_side = self._apply_sidechain_pair(y_mid, y_side, rng, bpm)

        # Gain variation
        if rng.random() < 0.80:
            gain = float(10.0 ** (rng.uniform(-12.0, 12.0) / 20.0))
            y_mid = y_mid * gain
            if y_side is not None:
                y_side = y_side * gain

        sig_rms = max(float(np.sqrt(np.mean(y_mid ** 2))), 1e-5)

        # Real stereo drum-loop interference
        if rng.random() < p_drums:
            d_mid, d_side = self._pick_drum_segment(CLIP_SAMPLES, rng, bpm if view_type == "phrase" else None)
            d_rms = max(float(np.sqrt(np.mean(d_mid ** 2))), 1e-5)
            snr_lo = max(4.0, self.drum_snr_range[0]) if light else (max(-3.0, self.drum_snr_range[0]) if cal else self.drum_snr_range[0])
            snr_hi = self.drum_snr_range[1]
            snr_db = float(rng.uniform(snr_lo, max(snr_lo + 0.5, snr_hi)))
            scale = (sig_rms / d_rms) / (10.0 ** (snr_db / 20.0))
            y_mid = y_mid + scale * d_mid
            if y_side is not None:
                y_side = y_side + scale * d_side

        # Quiet background instrument distractor (+6..+15 dB SNR in favor of target)
        if bg_distractor is not None:
            bg_m_raw, bg_s_raw = bg_distractor
            bg_m = np.nan_to_num(np.asarray(bg_m_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            bg_m = bg_m[:CLIP_SAMPLES] if bg_m.size >= CLIP_SAMPLES else np.pad(bg_m, (0, CLIP_SAMPLES - bg_m.size))
            bg_rms = max(float(np.sqrt(np.mean(bg_m ** 2))), 1e-5)
            bg_snr = float(rng.uniform(6.0, 15.0))
            bg_scale = (sig_rms / bg_rms) / (10.0 ** (bg_snr / 20.0))
            y_mid = y_mid + bg_scale * bg_m
            if y_side is not None and bg_s_raw is not None:
                bg_s = np.nan_to_num(np.asarray(bg_s_raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                bg_s = bg_s[:CLIP_SAMPLES] if bg_s.size >= CLIP_SAMPLES else np.pad(bg_s, (0, CLIP_SAMPLES - bg_s.size))
                y_side = y_side + bg_scale * bg_s

        # Background white/pink noise
        p_noise = 0.25 if cal else (0.20 if light else 0.35)
        if rng.random() < p_noise:
            noise = rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32) if rng.random() < 0.5 else _pink_noise(rng, CLIP_SAMPLES)
            n_rms = max(float(np.std(noise)), 1e-5)
            snr_db = float(rng.uniform(18.0, 40.0))
            scale = (sig_rms / n_rms) / (10.0 ** (snr_db / 20.0))
            y_mid = y_mid + scale * noise

        # Stereo M/S augmentations: mono-drop (p=0.35), random width, L/R flip
        if y_side is not None:
            if rng.random() < 0.35:
                y_side = np.zeros_like(y_mid, dtype=np.float32)
            else:
                if rng.random() < 0.50:
                    y_side = (y_side * float(rng.uniform(0.0, 1.6))).astype(np.float32)
                if rng.random() < 0.50:
                    y_side = (-y_side).astype(np.float32)

        # Real MP3 encoding roundtrip
        p_mp3 = 0.12 if cal else (0.08 if light else 0.12)
        if rng.random() < p_mp3:
            y_mid, y_side = self._apply_mp3_roundtrip_pair(y_mid, y_side)

        y_mid = np.nan_to_num(y_mid, nan=0.0, posinf=0.0, neginf=0.0)
        if y_side is None:
            peak = float(np.max(np.abs(y_mid)))
            if peak > 1e-6:
                y_mid = np.clip(y_mid / peak * 0.89125, -1.0, 1.0)
            return y_mid.astype(np.float32)

        y_side = np.nan_to_num(y_side, nan=0.0, posinf=0.0, neginf=0.0)
        peak_all = max(float(np.max(np.abs(y_mid))), float(np.max(np.abs(y_side))))
        if peak_all > 1e-6:
            scale = 0.89125 / peak_all
            y_mid = np.clip(y_mid * scale, -1.0, 1.0)
            y_side = np.clip(y_side * scale, -1.0, 1.0)
        return np.stack([y_mid, y_side], axis=0).astype(np.float32)

    def augment(
        self,
        raw_clip: np.ndarray,
        rng: np.random.Generator,
        chord_siblings: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Backwards-compatible mono waveform augmentation API -> [CLIP_SAMPLES] float32."""
        return self.augment_stereo(
            raw_clip,
            None,
            rng,
            chord_siblings=chord_siblings,
            stereo_ms=False,
        )
