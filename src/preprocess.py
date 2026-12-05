"""Stage 3 query preprocessing: conservative multi-note voting and selective drum attenuation."""

from __future__ import annotations

import time
from typing import Any, Sequence

import librosa
import numpy as np


def _sanitize_audio(y: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _primary_onset_sample(arr: np.ndarray, sr: int) -> int:
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return 0
    above = np.flatnonzero(np.abs(arr) > peak * 0.01)  # -40 dB
    return int(above[0]) if above.size else 0


def estimate_percussive_ratio(y: np.ndarray) -> tuple[float, np.ndarray]:
    """Estimate percussive-to-total energy ratio via fast HPSS and return (ratio, y_harmonic)."""
    arr = _sanitize_audio(y)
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
    max_segments: int = 3,
    min_gap_sec: float = 0.30,
    seg_sec: float = 1.0,
    min_dur_sec: float = 1.60,
    onset_delta: float = 0.28,
) -> list[tuple[np.ndarray, float]]:
    """Return primary clip (weight 1.0) plus strictly-gated secondary note segments.

    Clean single notes, cut tails, and smooth evolving pads return [(arr, 1.0)] unchanged so
    single-note matching never loses its onset-aligned primary representation.
    """
    arr = _sanitize_audio(y)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return [(arr, 0.0)]

    if arr.size < int(min_dur_sec * sr):
        return [(arr, 1.0)]

    hop = 256
    wait_frames = max(1, int(min_gap_sec * sr / hop))
    try:
        onset_frames = librosa.onset.onset_detect(
            y=arr / peak,
            sr=sr,
            hop_length=hop,
            backtrack=True,
            delta=onset_delta,
            wait=wait_frames,
            units="frames",
        )
    except Exception:
        return [(arr, 1.0)]

    onset_samples = [int(f * hop) for f in onset_frames if int(f * hop) + int(0.18 * sr) < arr.size]
    filtered: list[int] = []
    min_gap_samples = int(min_gap_sec * sr)
    for s in onset_samples:
        if not filtered or (s - filtered[-1]) >= min_gap_samples:
            filtered.append(s)

    if len(filtered) <= 1:
        return [(arr, 1.0)]

    primary_start = _primary_onset_sample(arr, sr)
    primary_end = min(arr.size, primary_start + int(seg_sec * sr))
    primary_rms = float(np.sqrt(np.mean(arr[primary_start:primary_end].astype(np.float64) ** 2))) or 1e-6

    seg_len = int(seg_sec * sr)
    extras: list[tuple[np.ndarray, float]] = []
    for idx, st in enumerate(filtered):
        if abs(st - primary_start) < int(0.16 * sr):
            continue
        st_pad = max(0, st - int(0.005 * sr))
        next_st = filtered[idx + 1] if idx + 1 < len(filtered) else arr.size
        end = min(arr.size, st_pad + seg_len, max(st_pad + int(0.28 * sr), next_st))
        seg = arr[st_pad:end]
        if seg.size < int(0.18 * sr):
            continue
        seg_peak = float(np.max(np.abs(seg)))
        if seg_peak < 0.22 * peak:
            continue

        # Require a genuine energy dip before the new note so pad/LFO swells are not over-split
        win_pre = arr[max(0, st - int(0.08 * sr)) : st]
        win_atk = arr[st : min(arr.size, st + int(0.08 * sr))]
        if win_pre.size > 0 and win_atk.size > 0:
            rms_pre = float(np.sqrt(np.mean(win_pre.astype(np.float64) ** 2)))
            rms_atk = float(np.sqrt(np.mean(win_atk.astype(np.float64) ** 2)))
            if rms_pre > 0.45 * rms_atk and seg_peak < 0.55 * peak:
                continue

        seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rel_w = float(np.clip(0.30 * (seg_rms / primary_rms), 0.15, 0.30))
        extras.append((seg.astype(np.float32), rel_w))

    if not extras:
        return [(arr, 1.0)]

    extras.sort(key=lambda x: x[1], reverse=True)
    max_extra = max(0, int(max_segments) - 1)
    return [(arr, 1.0)] + extras[:max_extra]


def weighted_segment_aggregate(scores_per_seg: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Compute confidence-weighted average similarity vector across preprocessed query views."""
    if not scores_per_seg:
        return np.zeros(0, dtype=np.float32)
    if len(scores_per_seg) == 1:
        return np.asarray(scores_per_seg[0], dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-8:
        return np.asarray(scores_per_seg[0], dtype=np.float32)
    acc = np.zeros_like(scores_per_seg[0], dtype=np.float32)
    for sc, wi in zip(scores_per_seg, w.tolist()):
        acc += float(wi) * np.asarray(sc, dtype=np.float32)
    return acc / w_sum


def clean_query_for_matching(
    y: np.ndarray,
    sr: int = 22050,
    tail_perc_threshold: float = 0.28,
    max_segments: int = 3,
    add_harmonic_view: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Return weighted query views [(primary=1.0), (extra distinct melody notes)] + diagnostics.

    Strictly gates segmentation (>= 1.6s, deep pre-onset dip) so clean single notes, pads,
    and truncated queries stay unsplit, and only activates `drum_weight` attenuation at high
    sustained tail percussion (>= 0.28) without distorting the learned model input via HPSS.
    """
    t0 = time.perf_counter()
    arr = _sanitize_audio(y)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6 or arr.size < 2048:
        return [arr], {
            "perc_ratio": 0.0,
            "tail_perc": 0.0,
            "drum_weight": 0.0,
            "cleaned": False,
            "n_segments": 1,
            "weights": [1.0],
            "has_harmonic": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    note_segs = detect_note_segments(arr, sr=sr, max_segments=max_segments)

    perc_ratio = 0.0
    tail_perc = 0.0
    cleaned = False
    drum_weight = 0.0
    views: list[tuple[np.ndarray, float]] = [(arr, 1.0)]

    # Run HPSS only when waveform is long enough to hold a drum loop alongside the synth
    if arr.size >= int(1.1 * sr):
        y_harm, y_perc = librosa.effects.hpss(arr, margin=(1.0, 2.0))
        y_harm = np.asarray(y_harm, dtype=np.float32)
        y_perc = np.asarray(y_perc, dtype=np.float32)
        e_h = float(np.sum(y_harm.astype(np.float64) ** 2))
        e_p = float(np.sum(y_perc.astype(np.float64) ** 2))
        perc_ratio = float(e_p / max(e_h + e_p, 1e-12))

        onset_s = _primary_onset_sample(arr, sr)
        tail_start = onset_s + int(0.18 * sr)
        if arr.size - tail_start >= 2048:
            eh_tail = float(np.sum(y_harm[tail_start:].astype(np.float64) ** 2))
            ep_tail = float(np.sum(y_perc[tail_start:].astype(np.float64) ** 2))
            tail_perc = float(ep_tail / max(eh_tail + ep_tail, 1e-12))

        has_harmonic = False
        cleaned = tail_perc >= tail_perc_threshold
        drum_weight = float(np.clip((tail_perc - tail_perc_threshold) / 0.18, 0.0, 1.0)) if cleaned else 0.0
        if cleaned and add_harmonic_view and float(np.max(np.abs(y_harm))) > 1e-5:
            views.append((y_harm, float(0.35 + 0.35 * drum_weight)))
            has_harmonic = True
    else:
        has_harmonic = False

    for seg, w in note_segs[1:]:
        views.append((seg, w))

    segments = [seg for seg, _ in views]
    weights = [round(float(w), 4) for _, w in views]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diag = {
        "perc_ratio": round(perc_ratio, 4),
        "tail_perc": round(tail_perc, 4),
        "drum_weight": round(drum_weight, 4),
        "cleaned": cleaned,
        "has_harmonic": has_harmonic,
        "n_segments": len(segments),
        "weights": weights,
        "elapsed_ms": round(elapsed_ms, 2),
    }
    return segments, diag
