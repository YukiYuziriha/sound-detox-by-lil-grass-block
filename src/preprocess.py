"""Stage 3 query preprocessing: note-segment selection and optional drum/percussion suppression."""

from __future__ import annotations

import time
from typing import Any

import librosa
import numpy as np


def estimate_percussive_ratio(y: np.ndarray) -> tuple[float, np.ndarray]:
    """Estimate percussive-to-total energy ratio via fast HPSS and return (ratio, y_harmonic)."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size < 1024:
        return 0.0, arr
    y_harm, y_perc = librosa.effects.hpss(arr, margin=(1.0, 2.0))
    e_h = float(np.sum(y_harm.astype(np.float64) ** 2))
    e_p = float(np.sum(y_perc.astype(np.float64) ** 2))
    ratio = e_p / max(e_h + e_p, 1e-12)
    return float(ratio), np.asarray(y_harm, dtype=np.float32)


def detect_note_segments(
    y: np.ndarray,
    sr: int = 22050,
    max_segments: int = 4,
    min_gap_sec: float = 0.22,
    seg_sec: float = 1.0,
) -> list[tuple[np.ndarray, float]]:
    """Split multi-note melodies into clean onset-aligned segments scored by RMS energy.

    Clean single-note samples return [(y, 1.0)] unchanged so single-note matching never regresses.
    """
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return [(arr, 0.0)]

    min_dur_for_split = int(0.85 * sr)
    if arr.size < min_dur_for_split:
        return [(arr, 1.0)]

    hop = 256
    wait_frames = max(1, int(min_gap_sec * sr / hop))
    onset_frames = librosa.onset.onset_detect(
        y=arr / peak,
        sr=sr,
        hop_length=hop,
        backtrack=True,
        delta=0.14,
        wait=wait_frames,
        units="frames",
    )
    onset_samples = [int(f * hop) for f in onset_frames if int(f * hop) + int(0.15 * sr) < arr.size]

    # Deduplicate onsets closer than min_gap_sec
    filtered: list[int] = []
    min_gap_samples = int(min_gap_sec * sr)
    for s in onset_samples:
        if not filtered or (s - filtered[-1]) >= min_gap_samples:
            filtered.append(s)

    if len(filtered) <= 1:
        return [(arr, 1.0)]

    seg_len = int(seg_sec * sr)
    scored: list[tuple[np.ndarray, float]] = []
    for idx, st in enumerate(filtered):
        st_pad = max(0, st - int(0.005 * sr))
        next_st = filtered[idx + 1] if idx + 1 < len(filtered) else arr.size
        end = min(arr.size, st_pad + seg_len, max(st_pad + int(0.25 * sr), next_st))
        seg = arr[st_pad:end]
        if seg.size < int(0.12 * sr):
            continue
        seg_peak = float(np.max(np.abs(seg)))
        if seg_peak < 0.08 * peak:
            continue
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        scored.append((seg.astype(np.float32), rms))

    if len(scored) <= 1:
        return [(arr, 1.0)]

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:max_segments]
    max_w = max(w for _, w in top) or 1.0
    return [(seg, float(w / max_w)) for seg, w in top]


def clean_query_for_matching(
    y: np.ndarray,
    sr: int = 22050,
    perc_threshold: float = 0.30,
    max_segments: int = 4,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Apply selective HPSS drum cleaning + multi-note segmentation on a query waveform."""
    t0 = time.perf_counter()
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    perc_ratio, y_harm = estimate_percussive_ratio(arr)
    cleaned = perc_ratio >= perc_threshold
    working = y_harm if cleaned else arr
    segments_with_w = detect_note_segments(working, sr=sr, max_segments=max_segments)
    segments = [seg for seg, _ in segments_with_w]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diag = {
        "perc_ratio": round(perc_ratio, 4),
        "cleaned": cleaned,
        "n_segments": len(segments),
        "weights": [round(w, 3) for _, w in segments_with_w],
        "elapsed_ms": round(elapsed_ms, 2),
    }
    return segments, diag
