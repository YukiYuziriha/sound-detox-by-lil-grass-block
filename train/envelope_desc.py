"""Stage 2.5 lightweight explicit envelope descriptor for fast anchor/query transient & gate matching."""

from __future__ import annotations

import numpy as np

from src.timbre import TIMBRE_SR

ENV_DIM = 32  # 24 RMS log-energy curve points (0..300ms) + 8 transient/sustain/gate summary scalars


def extract_envelope_descriptor(y_22k: np.ndarray, sr: int = TIMBRE_SR) -> tuple[np.ndarray, float]:
    """Compute a 32-dim L2-normalized envelope/transient/gate vector and reliability confidence in [0, 1].

    Measures purely from the detected onset (-40 dB below peak minus 5 ms), level-normalized,
    so mild gain offsets do not shift the curve. Down-weights very short clips.
    """
    arr = np.nan_to_num(np.asarray(y_22k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6 or arr.size < int(0.06 * sr):
        return np.zeros(ENV_DIM, dtype=np.float32), 0.0

    norm = arr / peak
    above = np.flatnonzero(np.abs(norm) > 10.0 ** (-40.0 / 20.0))
    onset = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))
    sig = norm[onset:]
    if sig.size < int(0.05 * sr):
        return np.zeros(ENV_DIM, dtype=np.float32), 0.0

    # 1. RMS envelope over first 300 ms at ~5 ms hop -> resampled to 24 log-energy points in [0, 1]
    hop = max(16, int(round(0.005 * sr)))  # 110 samples (~5 ms)
    w_300 = sig[: int(0.30 * sr)]
    n_blk = max(4, w_300.size // hop)
    blk = w_300[: n_blk * hop].reshape(n_blk, hop)
    rms_blk = np.sqrt(np.mean(blk * blk, axis=1) + 1e-10)
    db_blk = 20.0 * np.log10(np.maximum(rms_blk, 1e-4))
    db_max = float(np.max(db_blk))
    curve_01 = np.clip((db_blk - (db_max - 50.0)) / 50.0, 0.0, 1.0)
    x_old = np.linspace(0.0, 1.0, curve_01.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    curve_24 = np.interp(x_new, x_old, curve_01).astype(np.float32)

    # 2. Attack 10->90% peak & peak position inside 0..300 ms
    rms_peak = max(float(np.max(rms_blk)), 1e-6)
    rel_blk = rms_blk / rms_peak
    idx_10 = int(np.argmax(rel_blk >= 0.10))
    idx_90 = int(np.argmax(rel_blk >= 0.90))
    atk_10_90 = float(max(0, idx_90 - idx_10)) / max(1.0, float(n_blk))
    peak_pos = float(np.argmax(rel_blk)) / max(1.0, float(n_blk))

    # 3. Early decay slope after peak (0..250 ms post peak)
    pk_i = int(np.argmax(rms_blk))
    post = curve_01[pk_i:]
    if post.size >= 4:
        decay_slope = float(np.clip((post[0] - post[-1]) * 1.5, -1.0, 1.0))
    else:
        decay_slope = 0.0

    # 4. Spectral flux sharpness over first 150 ms
    w_150 = sig[: int(0.15 * sr)]
    n_fft = 512
    f_hop = 128
    n_stft = max(2, (w_150.size - n_fft) // f_hop + 1) if w_150.size >= n_fft else 0
    if n_stft >= 2:
        win = np.hanning(n_fft).astype(np.float32)
        mags = []
        for fi in range(min(n_stft, 24)):
            fr = w_150[fi * f_hop : fi * f_hop + n_fft] * win
            mag = np.abs(np.fft.rfft(fr))
            s = float(np.sum(mag))
            mags.append(mag / s if s > 1e-8 else mag)
        mags_arr = np.stack(mags, axis=0)
        flux = float(np.mean(np.maximum(0.0, np.diff(mags_arr, axis=0)).sum(axis=1)))
        flux_sharp = float(np.clip(flux * 2.5, 0.0, 1.0))
    else:
        flux_sharp = 0.5

    # 5. Sustain ratio (energy at 0.5-1.0 s vs peak RMS in first 300 ms)
    s_lo = int(0.50 * sr)
    s_hi = min(sig.size, int(1.00 * sr))
    if s_hi - s_lo >= hop:
        sust_rms = float(np.sqrt(np.mean(sig[s_lo:s_hi] ** 2) + 1e-10))
        sustain_ratio = float(np.clip(sust_rms / rms_peak, 0.0, 1.5))
    else:
        sustain_ratio = 0.0

    # 6. Gate / retrigger dip detection inside 0..1.0 s
    w_1s = sig[: int(1.00 * sr)]
    hop_g = max(32, int(round(0.015 * sr)))  # 15 ms frames
    ng = max(4, w_1s.size // hop_g)
    g_rms = np.sqrt(np.mean(w_1s[: ng * hop_g].reshape(ng, hop_g) ** 2, axis=1) + 1e-10)
    g_rel = g_rms / max(float(np.max(g_rms)), 1e-6)
    gate_dips = 0
    dip_depths: list[float] = []
    for gi in range(1, ng - 1):
        # Significant local trough followed by a >= 2x rebound (retrigger / LFO gate)
        left_hi = float(np.max(g_rel[max(0, gi - 4) : gi]))
        right_hi = float(np.max(g_rel[gi + 1 : min(ng, gi + 5)]))
        if g_rel[gi] < 0.35 * min(left_hi, right_hi) and min(left_hi, right_hi) > 0.15:
            gate_dips += 1
            dip_depths.append(1.0 - float(g_rel[gi] / min(left_hi, right_hi)))
    gate_count_norm = float(np.clip(gate_dips / 6.0, 0.0, 1.0))
    gate_depth = float(np.mean(dip_depths)) if dip_depths else 0.0

    # 7. Effective active duration
    active_frac = float(np.mean(np.abs(w_1s) > 0.05))

    scalars = np.array(
        [
            atk_10_90,
            peak_pos,
            decay_slope,
            flux_sharp,
            sustain_ratio,
            gate_count_norm,
            gate_depth,
            active_frac,
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([curve_24, scalars], axis=0).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    norm_v = float(np.linalg.norm(vec))
    if norm_v > 1e-8:
        vec /= norm_v

    dur_sec = sig.size / float(sr)
    conf = float(np.clip((dur_sec - 0.12) / 0.45, 0.0, 1.0))
    return vec, conf
