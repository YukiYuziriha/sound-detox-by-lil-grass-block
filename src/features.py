"""Pitch-aligned spectro-temporal timbre fingerprints for finding the preset behind a sound.

Why this exists: CLAP embeddings describe *what kind* of sound something is ("a bass"),
not *which* preset made it, and they drift when the same patch is played on another note.
To find the actual preset we compare the sound itself:

* Audio is analysed on a semitone-spaced constant-Q axis (MIDI 24..95), so transposing a
  note is a plain shift along the frequency axis.
* Every preset is rendered at ANCHOR_NOTES (C1..F#5, every 6 semitones). A query is compared against
  each anchor with a +-MAX_SHIFT semitone search, so any played note lands within a few
  semitones of a real render and filter/formant mismatch stays small. In the bass register
  an anchor *below* the played note matches far better than one above it (0.93 vs 0.76 at
  3 semitones around A0), so the grid starts at C1 to keep 808s and sub basses covered.
* Only the first WINDOW_SEC after the onset is used: that part is present in short and long
  notes alike (later on, a released note no longer resembles a held one).

Tuned on 200 random library presets rendered on non-anchor notes with random length,
velocity and MP3 encoding (see README "Matching accuracy").
"""

from __future__ import annotations

from pathlib import Path
import warnings

import librosa
import numpy as np

# 7 = same features as 6. Bumped once so every install made by 1.5.0 / 1.5.1, where the v5 -> v6
# upgrade only re-queued old rows and users ended up with only part of their library, is deleted
# and rebuilt from scratch on update (see PresetIndexer._ensure_feature_version).
FEATURE_VERSION = 7

FEATURE_SR = 22050
HOP = 256
MIDI_LO = 24  # C1 (fingerprint grid)
N_BINS = 72  # C1..B6, one bin per semitone
WINDOW_SEC = 0.6
N_SEGMENTS = 12
DB_RANGE = 60.0
MAX_SHIFT = 4
FEATURE_DIM = N_BINS * N_SEGMENTS
TIMBRE_DIM = 256

ANCHOR_NOTES = [24, 30, 36, 42, 48, 54, 60, 66, 72, 78]
ANCHOR_NOTE_SEC = 0.95  # gives full 1.0 s clip for learned encoder while keeping 0.6 s fp unchanged
ANCHOR_TAIL_SEC = 0.05


def load_mono(audio_path: Path, sr: int = FEATURE_SR) -> np.ndarray:
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def to_mono_feature_sr(audio: np.ndarray, sr: int) -> np.ndarray:
    """(channels, samples) or (samples,) at any rate -> mono float32 at FEATURE_SR."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] <= arr.shape[1] else arr.mean(axis=1)
    if sr != FEATURE_SR:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=FEATURE_SR)
    return arr.astype(np.float32)


def _onset_window(y: np.ndarray) -> np.ndarray:
    """Skip leading silence (-40 dB below peak) and return exactly WINDOW_SEC of audio."""
    n = int(WINDOW_SEC * FEATURE_SR)
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-6:
        return np.zeros(n, dtype=np.float32)
    y = y / peak
    above = np.flatnonzero(np.abs(y) > 10 ** (-40 / 20))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * FEATURE_SR))
    seg = y[start : start + n]
    if seg.size < n:
        seg = np.pad(seg, (0, n - seg.size))
    return seg.astype(np.float32)


def spectrogram(y: np.ndarray) -> np.ndarray:
    """Mono FEATURE_SR audio -> [N_BINS, N_SEGMENTS] dB spectrogram scaled to 0..1."""
    seg = _onset_window(y)
    if not np.any(seg):
        # Silence: an all-zero spectrogram -> zero fingerprint, which matches nothing.
        # (power_to_db on all-zero power would otherwise turn it into a flat +20 dB image.)
        return np.zeros((N_BINS, N_SEGMENTS), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"n_fft=\d+ is too large for input signal of length=\d+",
            category=UserWarning,
        )
        cqt = librosa.cqt(
            seg,
            sr=FEATURE_SR,
            hop_length=HOP,
            fmin=librosa.midi_to_hz(MIDI_LO),
            n_bins=N_BINS,
            bins_per_octave=12,
        )
    power = np.abs(cqt) ** 2
    db = librosa.power_to_db(power, ref=max(float(power.max()), 1e-12), top_db=None)
    spec = np.clip((db + DB_RANGE) / DB_RANGE, 0.0, 1.0)
    edges = np.linspace(0, spec.shape[1], N_SEGMENTS + 1).astype(int)
    pooled = [spec[:, a : max(b, a + 1)].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]
    return np.stack(pooled, axis=1).astype(np.float32)


def _shift(spec: np.ndarray, semitones: int) -> np.ndarray:
    out = np.zeros_like(spec)
    if semitones > 0:
        out[semitones:] = spec[:-semitones]
    elif semitones < 0:
        out[:semitones] = spec[-semitones:]
    else:
        out[:] = spec
    return out


def fingerprint(spec: np.ndarray, shift: int = 0) -> np.ndarray:
    """Mean-centred, unit-length vector: dot product of two fingerprints = correlation."""
    v = _shift(spec, shift).T.reshape(-1)
    v = v - v.mean()
    return (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)


def fingerprint_rendered(audio: np.ndarray, sr: int) -> np.ndarray:
    """Fingerprint of a rendered anchor note."""
    return fingerprint(spectrogram(to_mono_feature_sr(audio, sr)))


def query_fingerprints(y: np.ndarray) -> np.ndarray:
    """[2*MAX_SHIFT+1, FEATURE_DIM] fingerprints of the query transposed by -MAX..+MAX semitones."""
    spec = spectrogram(y)
    return np.stack([fingerprint(spec, s) for s in range(-MAX_SHIFT, MAX_SHIFT + 1)])
