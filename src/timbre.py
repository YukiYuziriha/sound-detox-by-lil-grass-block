"""ONNX Runtime inference wrapper for the trained Serum Finder timbre encoder."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

TIMBRE_SR = 22050
TIMBRE_HOP = 256
TIMBRE_CLIP_SEC = 1.0
TIMBRE_CLIP_SAMPLES = int(TIMBRE_SR * TIMBRE_CLIP_SEC)  # 22,050
TIMBRE_N_FRAMES = 88
TIMBRE_N_BINS = 104
TIMBRE_MIDI_LO = 21  # A0 .. E8 (104 bins)
TIMBRE_DB_RANGE = 70.0
TIMBRE_DIM = 256

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "timbre_encoder_v3.onnx"


def align_and_pad_clip(y: np.ndarray, target_samples: int = TIMBRE_CLIP_SAMPLES) -> np.ndarray:
    """Skip leading silence (-40 dB below peak minus 5 ms) and return fixed-length float32 clip."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return np.zeros(target_samples, dtype=np.float32)
    norm = arr / peak
    above = np.flatnonzero(np.abs(norm) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * TIMBRE_SR))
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
    sr: int = TIMBRE_SR,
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


class TimbreEmbedder:
    """Extracts 104-bin CQT spectrograms and runs `models/timbre_encoder_v3.onnx` on CPU."""

    def __init__(self, model_path: Path | None = None, threads: int | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_ONNX_PATH
        self.threads = int(threads) if threads is not None else min(8, os.cpu_count() or 4)
        self._lock = threading.Lock()
        self._session: Any = None
        self._win_lo: Any = None
        self._win_hi: Any = None
        self._w_lo: Any = None
        self._w_hi: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Eagerly initialize the spectrogram frontend and ONNX Runtime session."""
        self._ensure_frontend()
        self._get_session()

    def _ensure_frontend(self) -> None:
        if self._w_hi is not None:
            return
        with self._lock:
            if self._w_hi is not None:
                return
            import torch

            win_lo = torch.hann_window(4096, dtype=torch.float32)
            win_hi = torch.hann_window(1024, dtype=torch.float32)
            w_lo = torch.from_numpy(_build_semitone_filterbank(TIMBRE_MIDI_LO, 36, n_fft=8192, sr=TIMBRE_SR))
            w_hi = torch.from_numpy(
                _build_semitone_filterbank(TIMBRE_MIDI_LO + 36, TIMBRE_N_BINS - 36, n_fft=1024, sr=TIMBRE_SR)
            )
            self._win_lo = win_lo
            self._win_hi = win_hi
            self._w_lo = w_lo
            self._w_hi = w_hi

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Timbre encoder ONNX model not found: {self.model_path}")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            # Pass raw bytes so ORT never hits C-runtime narrow-path issues on non-ASCII Windows paths
            self._session = ort.InferenceSession(
                self.model_path.read_bytes(),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            return self._session

    def extract_spectrograms(self, clips_22k: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Convert mono 22,050 Hz waveforms -> [B, 1, 104, 88] float32 log-CQT spectrograms."""
        if len(clips_22k) == 0:
            return np.zeros((0, 1, TIMBRE_N_BINS, TIMBRE_N_FRAMES), dtype=np.float32)
        import torch
        import torch.nn.functional as F

        self._ensure_frontend()
        assert self._win_lo is not None and self._win_hi is not None
        assert self._w_lo is not None and self._w_hi is not None

        aligned = np.stack([align_and_pad_clip(c) for c in clips_22k], axis=0)
        with torch.no_grad():
            wav_f = torch.from_numpy(aligned).float()
            stft_lo = torch.stft(
                wav_f,
                n_fft=8192,
                hop_length=TIMBRE_HOP,
                win_length=4096,
                window=self._win_lo,
                center=True,
                return_complex=True,
            )
            stft_hi = torch.stft(
                wav_f,
                n_fft=1024,
                hop_length=TIMBRE_HOP,
                win_length=1024,
                window=self._win_hi,
                center=True,
                return_complex=True,
            )
            p_lo = stft_lo.real.pow(2) + stft_lo.imag.pow(2)
            p_hi = stft_hi.real.pow(2) + stft_hi.imag.pow(2)
            b_lo = torch.matmul(self._w_lo, p_lo)
            b_hi = torch.matmul(self._w_hi, p_hi)
            t_min = min(b_lo.shape[-1], b_hi.shape[-1])
            power = torch.cat([b_lo[..., :t_min], b_hi[..., :t_min]], dim=1)
            if t_min < TIMBRE_N_FRAMES:
                power = F.pad(power, (0, TIMBRE_N_FRAMES - t_min))
            elif t_min > TIMBRE_N_FRAMES:
                power = power[..., :TIMBRE_N_FRAMES]

            db = 10.0 * torch.log10(power.clamp_min(1e-10))
            ref = db.amax(dim=(1, 2), keepdim=True)
            spec = torch.clamp((db - ref + TIMBRE_DB_RANGE) / TIMBRE_DB_RANGE, 0.0, 1.0)
            return spec.unsqueeze(1).numpy().astype(np.float32)

    def embed_waveforms(self, clips_22k: Sequence[np.ndarray], batch_size: int = 64) -> np.ndarray:
        """Compute L2-normalized [N, 256] float32 timbre embeddings for mono 22,050 Hz clips."""
        n = len(clips_22k)
        if n == 0:
            return np.zeros((0, TIMBRE_DIM), dtype=np.float32)

        silent = np.asarray(
            [
                float(np.max(np.abs(np.nan_to_num(np.asarray(c, dtype=np.float32), nan=0.0)))) < 1e-6
                if np.asarray(c).size
                else True
                for c in clips_22k
            ],
            dtype=bool,
        )
        sess = self._get_session()
        outs: list[np.ndarray] = []
        step = max(1, int(batch_size))
        for start in range(0, n, step):
            specs = self.extract_spectrograms(clips_22k[start : start + step])
            emb = sess.run(["emb"], {"spec": specs})[0]
            outs.append(np.asarray(emb, dtype=np.float32))
        embs = np.vstack(outs).astype(np.float32)
        if np.any(silent):
            embs[silent] = 0.0
        return embs

    def embed_waveform(self, y_22k: np.ndarray) -> np.ndarray:
        """Compute [256] float32 timbre embedding for a single mono 22,050 Hz waveform."""
        return self.embed_waveforms([y_22k], batch_size=1)[0]


def extract_onset_gated_window_starts(
    y: np.ndarray,
    sr: int = TIMBRE_SR,
    max_windows: int = 6,
) -> list[int]:
    """Return start sample offsets for primary onset window plus genuine re-attack onsets."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = TIMBRE_CLIP_SAMPLES
    if arr.size <= int(1.20 * sr):
        return [0]

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return [0]

    above = np.flatnonzero(np.abs(arr / peak) > 10.0 ** (-40.0 / 20.0))
    primary_start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))
    primary_seg = arr[primary_start : primary_start + win_len]
    primary_rms = max(float(np.sqrt(np.mean(primary_seg * primary_seg))), 1e-6)

    hop = TIMBRE_HOP
    n_frames = arr.size // hop
    if n_frames < 12:
        return [primary_start]

    frames = arr[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    flux = np.maximum(0.0, np.diff(np.log1p(rms * 50.0), prepend=0.0))
    max_flux = float(np.max(flux))
    thresh = max(0.25 * max_flux, 0.25)

    cands: list[tuple[int, float]] = []
    pre_samp = int(0.07 * sr)
    atk_samp = int(0.07 * sr)
    for fi in range(1, n_frames - 1):
        if flux[fi] < thresh or flux[fi] < flux[fi - 1] or flux[fi] < flux[fi + 1]:
            continue
        onset_samp = fi * hop
        st = max(0, onset_samp - int(0.005 * sr))
        if st < primary_start + int(0.24 * sr) or st + int(0.25 * sr) >= arr.size:
            continue
        pre = arr[max(0, onset_samp - pre_samp) : onset_samp]
        atk = arr[onset_samp : min(arr.size, onset_samp + atk_samp)]
        rms_pre = float(np.sqrt(np.mean(pre * pre))) if pre.size else 0.0
        rms_atk = float(np.sqrt(np.mean(atk * atk))) if atk.size else 0.0
        if rms_atk < 0.15 * peak:
            continue
        if not (rms_pre < 0.65 * rms_atk or flux[fi] >= 0.45 * max_flux):
            continue
        seg = arr[st : st + win_len]
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms >= 0.20 * primary_rms:
            cands.append((st, float(flux[fi])))

    if not cands:
        return [primary_start]

    min_sep = int(0.25 * sr)
    chosen: list[int] = [primary_start]
    for st, _sc in cands:
        if len(chosen) >= max_windows:
            break
        if all(abs(st - c) >= min_sep for c in chosen):
            chosen.append(st)

    return chosen


def extract_onset_gated_windows(
    y: np.ndarray,
    sr: int = TIMBRE_SR,
    max_windows: int = 6,
) -> list[np.ndarray]:
    """Extract primary onset window plus extra 1.0s windows ONLY at genuine re-attack onsets.

    Avoids slicing decay/reverb tails on sustained single notes or pads.
    """
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    starts = extract_onset_gated_window_starts(arr, sr=sr, max_windows=max_windows)
    return [arr[st : st + TIMBRE_CLIP_SAMPLES] for st in starts]
