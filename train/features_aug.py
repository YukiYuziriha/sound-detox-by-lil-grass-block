"""PyTorch CQT/Mel audio frontends and Stage 2/3 waveform + spectrogram augmentations."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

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
MIDI_LO = 21  # A0 .. G#7 (8 full octaves)
DB_RANGE = 70.0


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
    """Differentiable/GPU-fast log-CQT or log-Mel spectrogram extractor (+ optional harmonic pitch channel)."""

    def __init__(
        self,
        feature_type: str = "cqt",
        use_pitch_channel: bool = False,
        db_range: float = DB_RANGE,
    ) -> None:
        super().__init__()
        if feature_type not in ("cqt", "mel"):
            raise ValueError(f"Unsupported feature_type: {feature_type!r}")
        self.feature_type = feature_type
        self.use_pitch_channel = bool(use_pitch_channel and feature_type == "cqt")
        self.db_range = float(db_range)

        if feature_type == "cqt":
            self.register_buffer("win_lo", torch.hann_window(4096))
            self.register_buffer("win_hi", torch.hann_window(1024))
            w_lo = _build_semitone_filterbank(MIDI_LO, 36, n_fft=8192, sr=SR)
            w_hi = _build_semitone_filterbank(MIDI_LO + 36, 60, n_fft=1024, sr=SR)
            self.register_buffer("w_lo", torch.from_numpy(w_lo))
            self.register_buffer("w_hi", torch.from_numpy(w_hi))
        else:
            self.register_buffer("win_mel", torch.hann_window(2048))
            mel_fb = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=N_BINS, fmin=27.5, fmax=10500.0)
            self.register_buffer("w_mel", torch.from_numpy(mel_fb.astype(np.float32)))

    @property
    def out_channels(self) -> int:
        return 2 if self.use_pitch_channel else 1

    def _fix_frames(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-1]
        if t < N_FRAMES:
            return F.pad(x, (0, N_FRAMES - t))
        if t > N_FRAMES:
            return x[..., :N_FRAMES]
        return x

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Convert [B, CLIP_SAMPLES] waveform tensor -> [B, C, 96, 88] scaled in [0, 1]."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        # STFT power with n_fft=8192 easily exceeds fp16 max (65504), so always run frontend in float32.
        with torch.amp.autocast("cuda", enabled=False):
            wav_f = wav.float()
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

            power = self._fix_frames(power)
            db = 10.0 * torch.log10(power.clamp_min(1e-10))
            ref = db.amax(dim=(1, 2), keepdim=True)
            spec = torch.clamp((db - ref + self.db_range) / self.db_range, 0.0, 1.0)

            if self.use_pitch_channel:
                # Harmonic summation salience across 0, +12, +19, +24 semitones
                sal = spec.clone()
                for shift, weight in ((12, 0.50), (19, 0.33), (24, 0.25)):
                    sal[:, :-shift, :] = sal[:, :-shift, :] + weight * spec[:, shift:, :]
                sal = sal / (sal.amax(dim=1, keepdim=True).clamp_min(1e-6))
                return torch.stack([spec, sal], dim=1)
            return spec.unsqueeze(1)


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
        # Pre-delay & damping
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


class WaveformAugmentor:
    """On-the-fly realistic audio augmentation pipeline (CPU worker / DataLoader safe)."""

    def __init__(
        self,
        drum_bank_path: Path = DEFAULT_DRUM_BANK_PATH,
        strength: str = "full",
        chord_prob: float | None = None,
        chord_max_extra: int = 2,
    ) -> None:
        self.strength = strength
        self.chord_prob = chord_prob
        self.chord_max_extra = max(1, int(chord_max_extra))
        self.reverb_irs = _build_reverb_irs()
        self.drum_loops = load_or_build_drum_bank(drum_bank_path)
        self._eq_freqs = np.fft.rfftfreq(CLIP_SAMPLES, d=1.0 / SR)
        self._eq_logf = np.log2(np.maximum(self._eq_freqs, 30.0) / 1000.0).astype(np.float32)

    def _apply_eq_tilt(self, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = y.size
        spec = np.fft.rfft(y)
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
        return np.fft.irfft(spec * gain, n=n).astype(np.float32)

    def _apply_mp3_roundtrip(self, y: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        try:
            sf.write(buf, np.clip(y, -1.0, 1.0), SR, format="MP3")
            buf.seek(0)
            dec, _ = sf.read(buf, dtype="float32", always_2d=False)
            dec = np.asarray(dec, dtype=np.float32)
            if dec.ndim > 1:
                dec = dec.mean(axis=1)
            return dec[: y.size] if dec.size >= y.size else np.pad(dec, (0, y.size - dec.size))
        except Exception:
            return y

    def augment(
        self,
        raw_clip: np.ndarray,
        rng: np.random.Generator,
        chord_siblings: Sequence[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Transform a raw float16/float32 clip into an augmented [CLIP_SAMPLES] float32 waveform."""
        y = np.asarray(raw_clip, dtype=np.float32)
        if self.strength == "none":
            return align_and_pad_clip(y, CLIP_SAMPLES)

        light = self.strength == "light"
        p_chord = self.chord_prob if self.chord_prob is not None else (0.05 if light else 0.15)

        # Optional chord layering using other views of the SAME preset (Stage 3 prep)
        if chord_siblings and rng.random() < p_chord:
            if self.chord_max_extra >= 3:
                n_extra = int(rng.choice([1, 2, 3], p=[0.20, 0.50, 0.30]))
            else:
                n_extra = 1 if rng.random() < 0.7 or len(chord_siblings) < 2 else 2
            n_pick = min(n_extra, self.chord_max_extra, len(chord_siblings))
            strum = self.chord_max_extra >= 3 and rng.random() < 0.40
            y = y.copy()
            for idx in rng.choice(len(chord_siblings), size=n_pick, replace=False):
                sib = np.asarray(chord_siblings[int(idx)], dtype=np.float32)
                sib_gain = float(10.0 ** (rng.uniform(-5.0, 0.0) / 20.0))
                delay = int(rng.uniform(0.0, 0.012) * SR) if strum else 0
                if delay < y.size:
                    m = min(y.size - delay, sib.size)
                    y[delay : delay + m] = y[delay : delay + m] + sib_gain * sib[:m]

        # Random truncation (simulates short notes or cut tails)
        if rng.random() < (0.12 if light else 0.25):
            cut_len = int(rng.uniform(0.18, 0.85) * SR)
            if cut_len < y.size:
                y = y[:cut_len].copy()
                fade = min(int(0.015 * SR), y.size)
                if fade > 4:
                    y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        # Pad/crop to fixed CLIP_SAMPLES working buffer
        if y.size < CLIP_SAMPLES:
            y = np.pad(y, (0, CLIP_SAMPLES - y.size))
        else:
            y = y[:CLIP_SAMPLES].copy()

        # Onset jitter (-15..+25 ms)
        if rng.random() < (0.40 if light else 0.60):
            shift = int(rng.uniform(-0.015, 0.025) * SR)
            if shift > 0:
                y = np.pad(y[:-shift], (shift, 0))
            elif shift < 0:
                y = np.pad(y[-shift:], (0, -shift))

        # Spectral EQ tilt / bell
        if rng.random() < (0.30 if light else 0.50):
            y = self._apply_eq_tilt(y, rng)

        # Slap / tempo delay
        if rng.random() < (0.10 if light else 0.20):
            dly = int(rng.uniform(0.06, 0.35) * SR)
            fb = float(rng.uniform(0.15, 0.40))
            wet = float(rng.uniform(0.08, 0.30))
            d_buf = np.zeros_like(y)
            if dly < y.size:
                d_buf[dly:] += y[:-dly] * wet
                if 2 * dly < y.size:
                    d_buf[2 * dly :] += y[: -2 * dly] * (wet * fb)
            y = y + d_buf

        # Synthetic reverb tail
        if rng.random() < (0.20 if light else 0.35):
            ir = self.reverb_irs[int(rng.integers(0, len(self.reverb_irs)))]
            wet = float(rng.uniform(0.05, 0.25 if light else 0.38))
            conv = fftconvolve(y, ir, mode="full")[: CLIP_SAMPLES].astype(np.float32)
            y = (1.0 - 0.3 * wet) * y + wet * conv

        # Gain variation (changes SNR against noise/drums and MP3 quantization)
        if rng.random() < 0.80:
            gain = float(10.0 ** (rng.uniform(-12.0, 12.0) / 20.0))
            y = y * gain

        sig_rms = max(float(np.sqrt(np.mean(y ** 2))), 1e-5)

        # Drum-loop interference (Stage 3 prep)
        if rng.random() < (0.12 if light else 0.30):
            loop = self.drum_loops[int(rng.integers(0, self.drum_loops.shape[0]))]
            max_off = max(1, loop.size - CLIP_SAMPLES)
            off = int(rng.integers(0, max_off))
            d_seg = loop[off : off + CLIP_SAMPLES]
            d_rms = max(float(np.sqrt(np.mean(d_seg ** 2))), 1e-5)
            snr_db = float(rng.uniform(4.0 if light else 0.0, 15.0))
            scale = (sig_rms / d_rms) / (10.0 ** (snr_db / 20.0))
            y = y + scale * d_seg

        # Background white/pink noise
        if rng.random() < (0.20 if light else 0.35):
            noise = rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32) if rng.random() < 0.5 else _pink_noise(rng, CLIP_SAMPLES)
            n_rms = max(float(np.std(noise)), 1e-5)
            snr_db = float(rng.uniform(18.0, 40.0))
            scale = (sig_rms / n_rms) / (10.0 ** (snr_db / 20.0))
            y = y + scale * noise

        # Real MP3 encoding roundtrip
        if rng.random() < (0.10 if light else 0.15):
            y = self._apply_mp3_roundtrip(y)

        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y = np.clip(y / peak * 0.89125, -1.0, 1.0)
        return y.astype(np.float32)
