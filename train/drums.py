"""Procedural drum-loop bank generator for drum-tolerant timbre encoder training."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 22050
LOOP_SEC = 2.0
LOOP_SAMPLES = int(SR * LOOP_SEC)  # 44,100
DEFAULT_DRUM_BANK_PATH = Path(__file__).resolve().parent.parent / "data" / "train" / "drum_bank.npz"


def _bandpass(x: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    nyq = 0.5 * SR
    lo = max(20.0, lo_hz) / nyq
    hi = min(nyq * 0.96, hi_hz) / nyq
    if hi <= lo:
        return x
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _highpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    nyq = 0.5 * SR
    wn = min(nyq * 0.95, max(20.0, cutoff_hz)) / nyq
    sos = butter(2, wn, btype="highpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    nyq = 0.5 * SR
    wn = min(nyq * 0.95, max(20.0, cutoff_hz)) / nyq
    sos = butter(2, wn, btype="lowpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _synth_kick(rng: np.random.Generator, punch: float = 1.0) -> np.ndarray:
    dur = 0.28
    t = np.arange(int(dur * SR), dtype=np.float32) / SR
    f_start = float(rng.uniform(115.0, 195.0))
    f_end = float(rng.uniform(38.0, 58.0))
    tau_f = float(rng.uniform(0.018, 0.045))
    inst_freq = f_end + (f_start - f_end) * np.exp(-t / tau_f)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / SR
    amp = np.exp(-t / float(rng.uniform(0.08, 0.19)))
    body = np.sin(phase) * amp
    click = np.exp(-t / 0.004) * rng.normal(0.0, 0.35 * punch, size=t.size)
    hit = np.tanh(float(rng.uniform(1.1, 2.2)) * (body + click))
    hit *= np.minimum(1.0, t / 0.0015)
    return hit.astype(np.float32)


def _synth_snare(rng: np.random.Generator, is_clap: bool = False) -> np.ndarray:
    dur = 0.24
    t = np.arange(int(dur * SR), dtype=np.float32) / SR
    noise = rng.normal(0.0, 1.0, size=t.size).astype(np.float32)
    if is_clap:
        env = np.zeros_like(t)
        for ms in (0.0, 0.011, 0.022, 0.034):
            dt = np.maximum(0.0, t - ms)
            env += np.where(t >= ms, np.exp(-dt / (0.014 if ms < 0.03 else 0.065)), 0.0)
        sig = _bandpass(noise, 900.0, 6200.0) * env
    else:
        f0 = float(rng.uniform(155.0, 230.0))
        tone = np.sin(2.0 * np.pi * (f0 + 90.0 * np.exp(-t / 0.012)) * t) * np.exp(-t / 0.045)
        snap = _bandpass(noise, 1100.0, 8000.0) * np.exp(-t / float(rng.uniform(0.055, 0.11)))
        sig = 0.55 * tone + 0.85 * snap
    return np.tanh(sig * 1.4).astype(np.float32)


def _synth_hat(rng: np.random.Generator, open_hat: bool = False) -> np.ndarray:
    dur = 0.22 if open_hat else 0.065
    t = np.arange(int(dur * SR), dtype=np.float32) / SR
    noise = rng.normal(0.0, 1.0, size=t.size).astype(np.float32)
    # Metallic partial sheen + highpass noise
    metal = sum(
        np.sin(2.0 * np.pi * f * t + float(rng.uniform(0, 6.28)))
        for f in (2850.0, 4120.0, 5630.0, 7310.0)
    ) * 0.12
    hp = _highpass(noise + metal, float(rng.uniform(5500.0, 8200.0)))
    decay = float(rng.uniform(0.08, 0.16)) if open_hat else float(rng.uniform(0.012, 0.028))
    return (hp * np.exp(-t / decay)).astype(np.float32)


def _synth_rim_or_shaker(rng: np.random.Generator, shaker: bool = False) -> np.ndarray:
    dur = 0.09 if shaker else 0.06
    t = np.arange(int(dur * SR), dtype=np.float32) / SR
    if shaker:
        noise = rng.normal(0.0, 1.0, size=t.size).astype(np.float32)
        env = np.sin(np.pi * np.minimum(1.0, t / dur)) ** 1.5
        return (_bandpass(noise, 3500.0, 9500.0) * env).astype(np.float32)
    f0 = float(rng.uniform(620.0, 1100.0))
    return (np.sin(2.0 * np.pi * f0 * t) * np.exp(-t / 0.012) * 0.8).astype(np.float32)


def _mix_hit(buf: np.ndarray, hit: np.ndarray, pos: int, gain: float) -> None:
    if pos >= buf.size or pos < 0:
        return
    n = min(hit.size, buf.size - pos)
    if n > 0:
        buf[pos : pos + n] += hit[:n] * gain


def generate_drum_loop(rng: np.random.Generator) -> np.ndarray:
    """Synthesize a single 2.0-second 22.05 kHz peak-normalized drum loop."""
    style = rng.choice(["house", "trap", "breakbeat", "pop"])
    if style == "house":
        bpm = float(rng.uniform(118.0, 134.0))
    elif style == "trap":
        bpm = float(rng.uniform(125.0, 160.0))
    elif style == "breakbeat":
        bpm = float(rng.uniform(135.0, 175.0))
    else:
        bpm = float(rng.uniform(90.0, 124.0))

    step_sec = 60.0 / bpm / 4.0  # 16th-note grid
    swing = float(rng.uniform(0.0, 0.14)) * step_sec

    kick = _synth_kick(rng, punch=float(rng.uniform(0.7, 1.3)))
    snare = _synth_snare(rng, is_clap=(style == "house" and rng.random() < 0.6))
    hat_c = _synth_hat(rng, open_hat=False)
    hat_o = _synth_hat(rng, open_hat=True)
    shaker = _synth_rim_or_shaker(rng, shaker=True)
    rim = _synth_rim_or_shaker(rng, shaker=False)

    buf = np.zeros(LOOP_SAMPLES, dtype=np.float32)
    n_steps = int(LOOP_SEC / step_sec) + 1
    phase_offset = float(rng.uniform(0.0, step_sec * 2.0))

    for step in range(n_steps):
        s16 = step % 16
        t_pos = step * step_sec + phase_offset + (swing if step % 2 == 1 else 0.0)
        t_pos += float(rng.normal(0.0, 0.0025))
        pos = int(round(t_pos * SR))
        if pos >= LOOP_SAMPLES:
            break

        # Kick pattern
        if style == "house":
            if s16 % 4 == 0:
                _mix_hit(buf, kick, pos, float(rng.uniform(0.85, 1.05)))
        elif style == "trap":
            if s16 in (0, 6, 10) or (s16 in (3, 14) and rng.random() < 0.45):
                _mix_hit(buf, kick, pos, float(rng.uniform(0.75, 1.05)))
        elif style == "breakbeat":
            if s16 in (0, 10) or (s16 in (3, 6, 14) and rng.random() < 0.5):
                _mix_hit(buf, kick, pos, float(rng.uniform(0.8, 1.05)))
        else:
            if s16 in (0, 8) or (s16 in (6, 10) and rng.random() < 0.55):
                _mix_hit(buf, kick, pos, float(rng.uniform(0.8, 1.0)))

        # Snare / clap
        if style == "trap":
            if s16 == 8 or (s16 in (14, 15) and rng.random() < 0.2):
                _mix_hit(buf, snare, pos, float(rng.uniform(0.7, 0.95)))
        else:
            if s16 in (4, 12) or (style == "breakbeat" and s16 in (7, 9, 15) and rng.random() < 0.35):
                gain = 0.85 if s16 in (4, 12) else float(rng.uniform(0.25, 0.45))
                _mix_hit(buf, snare, pos, gain)

        # Hats / percussion
        if style == "house":
            if s16 % 4 == 2:
                _mix_hit(buf, hat_o, pos, float(rng.uniform(0.35, 0.6)))
            elif s16 % 2 == 1 or rng.random() < 0.4:
                _mix_hit(buf, hat_c, pos, float(rng.uniform(0.25, 0.5)))
        elif style == "trap":
            if rng.random() < 0.85:
                _mix_hit(buf, hat_c, pos, float(rng.uniform(0.25, 0.55)))
                if rng.random() < 0.2:  # 32nd/triplet roll
                    _mix_hit(buf, hat_c, pos + int(0.5 * step_sec * SR), 0.35)
        else:
            if s16 % 2 == 0 or rng.random() < 0.5:
                _mix_hit(buf, hat_c, pos, float(rng.uniform(0.25, 0.55)))

        if rng.random() < 0.25:
            _mix_hit(buf, shaker, pos, float(rng.uniform(0.15, 0.35)))
        if s16 in (3, 7, 11, 14) and rng.random() < 0.2:
            _mix_hit(buf, rim, pos, float(rng.uniform(0.2, 0.4)))

    # Mild bus glue & peak normalization
    if rng.random() < 0.4:
        buf = _lowpass(buf, float(rng.uniform(5500.0, 9800.0)))
    buf = np.tanh(buf * float(rng.uniform(0.9, 1.5))).astype(np.float32)
    peak = float(np.max(np.abs(buf)))
    if peak > 1e-6:
        buf = buf / peak * 0.9
    return buf.astype(np.float32)


def load_or_build_drum_bank(
    path: Path = DEFAULT_DRUM_BANK_PATH,
    n_loops: int = 128,
    seed: int = 1337,
) -> np.ndarray:
    """Load cached procedural drum-loop bank [N, 44100] float32, or build it deterministically."""
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as d:
                loops = np.asarray(d["loops"], dtype=np.float32)
                if loops.ndim == 2 and loops.shape[1] == LOOP_SAMPLES and loops.shape[0] >= n_loops:
                    return loops[:n_loops]
        except Exception:
            pass

    rng = np.random.default_rng(seed)
    loops = np.stack([generate_drum_loop(rng) for _ in range(n_loops)]).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".npz.tmp")
    with open(tmp_path, "wb") as f:
        np.savez(f, loops=loops)
    os.replace(tmp_path, path)
    return loops.astype(np.float32)
