"""Build the Stage 3 realistic evaluation suite (melodies, chords, drum mixes, cut tails + FX).

Run under the app venv (which has dawdreamer & serum2_preset_loader) AFTER dataset rendering finishes:
    .venv\\Scripts\\python.exe -m train.build_realistic_eval
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

from config import PROJECT_ROOT, load_config
from src.features import FEATURE_SR, to_mono_feature_sr
from src.renderer import BatchHostSession, SilentRenderError, postprocess_audio
from src.search import is_arp_preset
from train.drums import load_or_build_drum_bank
from train.split import DEFAULT_SPLITS_PATH

_WORKER_PREFIX = "__RE_JSON__:"


def _synth_ir(rng: np.random.Generator, sr: int) -> np.ndarray:
    rt = float(rng.uniform(0.35, 1.4))
    n = int(rt * sr)
    t = np.arange(n, dtype=np.float32) / sr
    ir = rng.normal(0.0, 1.0, size=n).astype(np.float32) * np.exp(-6.9 * t / rt)
    sos = butter(2, min(0.95, float(rng.uniform(2500.0, 8000.0)) / (0.5 * sr)), btype="lowpass", output="sos")
    ir = sosfilt(sos, ir).astype(np.float32)
    ir[0] = 0.0
    norm = float(np.sqrt(np.sum(ir ** 2)))
    return (ir / norm) if norm > 1e-6 else ir


def _render_events(sess: BatchHostSession, events: list[tuple[int, int, float, float]], total_dur: float) -> np.ndarray:
    """Render arbitrary list of (midi_note, velocity, start_sec, dur_sec) events."""
    if sess._mode in ("dawdreamer_vst2", "dawdreamer_serum2"):
        sess._synth.clear_midi()
        for note, vel, st, dur in events:
            sess._synth.add_midi_note(int(note), int(vel) & 0x7F, float(st), float(dur))
        sess._engine.render(float(total_dur))
        return np.asarray(sess._synth.get_audio(), dtype=np.float32).copy()

    midi_events: list[tuple[bytes, float]] = []
    for note, vel, st, dur in events:
        n7 = int(note) & 0x7F
        v7 = int(vel) & 0x7F
        midi_events.append((bytes([0x90, n7, v7]), float(st)))
        midi_events.append((bytes([0x80, n7, 0]), float(st + dur)))
    midi_events.sort(key=lambda x: x[1])
    return np.asarray(
        sess._pb_plugin(
            midi_events,
            duration=float(total_dur),
            sample_rate=sess.sample_rate,
            num_channels=2,
            reset=False,
        ),
        dtype=np.float32,
    )


def _apply_fx_and_context(
    audio: np.ndarray,
    sample_rate: int,
    context_type: str,
    snr_db: float | None,
    drum_loops: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply realistic mixing/FX transforms (reverb, delay, cut tail, EQ tilt, drum loop)."""
    proc = postprocess_audio(audio, sample_rate)
    y = to_mono_feature_sr(proc, sample_rate)

    if context_type == "cut_tail":
        cut_samples = int(rng.uniform(0.28, 0.55) * FEATURE_SR)
        if cut_samples < y.size:
            y = y[:cut_samples].copy()
            fade = min(int(0.015 * FEATURE_SR), y.size)
            if fade > 4:
                y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    # EQ tilt on cut_tail / drum_mix / 50% of melody & chord
    if context_type == "cut_tail" or rng.random() < 0.5:
        spec = np.fft.rfft(y)
        freqs = np.fft.rfftfreq(y.size, d=1.0 / FEATURE_SR)
        logf = np.log2(np.maximum(freqs, 30.0) / 1000.0).astype(np.float32)
        gain = np.power(10.0, np.clip(float(rng.uniform(-3.5, 3.5)) * logf, -10.0, 10.0) / 20.0).astype(np.float32)
        y = np.fft.irfft(spec * gain, n=y.size).astype(np.float32)

    # Delay on half of melodies & cut_tail
    if (context_type in ("melody", "cut_tail") and rng.random() < 0.55) or rng.random() < 0.25:
        dly = int(rng.uniform(0.12, 0.32) * FEATURE_SR)
        wet = float(rng.uniform(0.12, 0.30))
        if dly < y.size:
            d_buf = np.zeros_like(y)
            d_buf[dly:] += y[:-dly] * wet
            if 2 * dly < y.size:
                d_buf[2 * dly :] += y[: -2 * dly] * (wet * 0.35)
            y = y + d_buf

    # Synthetic reverb
    if context_type in ("chord", "cut_tail") or rng.random() < 0.65:
        ir = _synth_ir(rng, FEATURE_SR)
        wet = float(rng.uniform(0.15, 0.40) if context_type == "cut_tail" else rng.uniform(0.08, 0.28))
        conv = fftconvolve(y, ir, mode="full")[: y.size].astype(np.float32)
        y = (1.0 - 0.25 * wet) * y + wet * conv

    # Drum loop mix
    if context_type == "drum_mix" and snr_db is not None:
        loop = drum_loops[int(rng.integers(0, drum_loops.shape[0]))]
        if y.size > loop.size:
            reps = (y.size // loop.size) + 1
            loop = np.tile(loop, reps)
        off = int(rng.integers(0, max(1, loop.size - y.size)))
        d_seg = loop[off : off + y.size]
        s_rms = max(float(np.sqrt(np.mean(y ** 2))), 1e-5)
        d_rms = max(float(np.sqrt(np.mean(d_seg ** 2))), 1e-5)
        scale = (s_rms / d_rms) / (10.0 ** (float(snr_db) / 20.0))
        y = y + scale * d_seg

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = np.clip(y / peak * 0.89125, -1.0, 1.0)
    return y.astype(np.float32)


def _suppress_windows_crash_dialogs() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)


def _run_worker(synth: str, plugin_path: str, sample_rate: int, seed: int) -> int:
    _suppress_windows_crash_dialogs()
    try:
        sess = BatchHostSession(synth, Path(plugin_path), sample_rate=sample_rate)
        drum_loops = load_or_build_drum_bank()
        print(_WORKER_PREFIX + json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(_WORKER_PREFIX + json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        rng = np.random.default_rng(int(req["item_seed"]) ^ seed)
        try:
            sess.load_preset(Path(req["preset_path"]))
            events = [tuple(e) for e in req["events"]]
            raw = _render_events(sess, events, float(req["total_dur"]))
            y = _apply_fx_and_context(
                raw, sample_rate, str(req["context_type"]), req.get("snr_db"), drum_loops, rng
            )
            sf.write(str(req["out_path"]), y, FEATURE_SR, format="MP3")
            print(_WORKER_PREFIX + json.dumps({"ok": True}), flush=True)
        except SilentRenderError:
            print(_WORKER_PREFIX + json.dumps({"ok": False, "silent": True}), flush=True)
        except Exception as exc:
            print(_WORKER_PREFIX + json.dumps({"ok": False, "error": str(exc)}), flush=True)
    return 0


def _read_msg(proc: subprocess.Popen[str]) -> dict[str, Any] | None:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            return None
        s = line.strip()
        if s.startswith(_WORKER_PREFIX):
            return json.loads(s[len(_WORKER_PREFIX) :])


def _make_events(context_type: str, root_note: int, vel: int, rng: random.Random) -> tuple[list[tuple[int, int, float, float]], float]:
    if context_type == "melody":
        n_notes = rng.randint(2, 4)
        intervals = [0, 2, 3, 5, 7, 12]
        t = 0.0
        events = []
        for i in range(n_notes):
            dur = round(rng.uniform(0.28, 0.55), 2)
            note = max(21, min(88, root_note + (0 if i == 0 else rng.choice(intervals))))
            events.append((note, max(65, min(127, vel + rng.randint(-10, 10))), round(t, 3), dur))
            t += dur + round(rng.uniform(0.02, 0.08), 2)
        return events, round(t + 0.5, 2)

    if context_type == "chord":
        triads = ([0, 4, 7], [0, 3, 7], [0, 3, 7, 10], [0, 4, 7, 11])
        chord = rng.choice(triads)
        dur = round(rng.uniform(0.65, 1.55), 2)
        base = max(36, min(72, root_note))
        events = [(base + off, vel, 0.0, dur) for off in chord]
        return events, round(dur + 0.6, 2)

    if context_type == "drum_mix":
        if rng.random() < 0.5:
            dur = round(rng.uniform(0.7, 1.5), 2)
            return [(root_note, vel, 0.0, dur)], round(dur + 0.4, 2)
        n_notes = rng.randint(2, 3)
        t = 0.0
        events = []
        for i in range(n_notes):
            dur = round(rng.uniform(0.32, 0.55), 2)
            note = max(21, min(88, root_note + (0 if i == 0 else rng.choice([0, 2, 3, 5, 7]))))
            events.append((note, vel, round(t, 3), dur))
            t += dur + 0.04
        return events, round(t + 0.45, 2)

    # cut_tail
    dur = round(rng.uniform(0.6, 1.2), 2)
    return [(root_note, vel, 0.0, dur)], round(dur + 0.4, 2)


def main() -> int:
    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        return _run_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-type", type=int, default=30, help="Queries per context type (4 types total -> 120).")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config()
    out_dir = args.out or (PROJECT_ROOT / "data" / "eval" / f"queries-realistic-{args.seed}-{args.n_per_type * 4}")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cfg.index_dir / "metadata.json").read_text(encoding="utf-8"))
    splits_by_path = json.loads(DEFAULT_SPLITS_PATH.read_text(encoding="utf-8"))["presets"]
    presets = [p for p in meta["presets"] if not is_arp_preset(p)]
    rng = random.Random(args.seed)
    rng.shuffle(presets)

    plugins = {"serum1": cfg.serum1_plugin_path, "serum2": cfg.serum2_plugin_path}
    workers: dict[str, subprocess.Popen[str]] = {}

    def _get_worker(synth_kind: str) -> subprocess.Popen[str]:
        proc = workers.get(synth_kind)
        if proc is not None and proc.poll() is None:
            return proc
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "train.build_realistic_eval",
                "--worker",
                synth_kind,
                str(plugins[synth_kind]),
                str(cfg.sample_rate),
                str(args.seed),
            ],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        msg = _read_msg(proc)
        if not msg or msg.get("event") != "ready":
            proc.kill()
            raise RuntimeError(f"Worker init failed for {synth_kind}: {msg}")
        workers[synth_kind] = proc
        return proc

    context_types = ["melody", "chord", "drum_mix", "cut_tail"]
    targets_per_type = {ct: args.n_per_type for ct in context_types}
    counts = {ct: 0 for ct in context_types}
    items: list[dict[str, Any]] = []
    t0 = time.monotonic()
    idx_cursor = 0

    try:
        while any(counts[ct] < targets_per_type[ct] for ct in context_types) and idx_cursor < len(presets):
            remaining_cts = [ct for ct in context_types if counts[ct] < targets_per_type[ct]]
            ct = remaining_cts[len(items) % len(remaining_cts)]
            p = presets[idx_cursor]
            idx_cursor += 1
            synth = p.get("synth", "serum1")
            if not Path(p["preset_path"]).is_file() or plugins.get(synth) is None:
                continue

            root_note = rng.randint(28, 76)
            vel = rng.randint(70, 127)
            events, total_dur = _make_events(ct, root_note, vel, rng)
            snr_db = rng.choice([3.0, 6.0, 10.0]) if ct == "drum_mix" else None
            out_file = out_dir / f"r{len(items):04d}_{ct}.mp3"

            proc = _get_worker(synth)
            assert proc.stdin is not None
            proc.stdin.write(
                json.dumps(
                    {
                        "preset_path": p["preset_path"],
                        "events": events,
                        "total_dur": total_dur,
                        "context_type": ct,
                        "snr_db": snr_db,
                        "out_path": str(out_file),
                        "item_seed": len(items) + 1000,
                    }
                )
                + "\n"
            )
            proc.stdin.flush()
            resp = _read_msg(proc)
            if resp is None:
                proc.kill()
                workers.pop(synth, None)
                continue
            if not resp.get("ok"):
                continue

            sp = splits_by_path.get(str(Path(p["preset_path"]).resolve()), {}).get("split", "unknown")
            counts[ct] += 1
            items.append(
                {
                    "file": out_file.name,
                    "preset_path": p["preset_path"],
                    "preset_name": p["preset_name"],
                    "synth": synth,
                    "split": sp,
                    "context_type": ct,
                    "snr_db": snr_db,
                    "notes": [e[0] for e in events],
                    "velocity": vel,
                }
            )
            if len(items) % 20 == 0:
                print(f"  built {len(items)}/{args.n_per_type * 4} realistic queries ({time.monotonic() - t0:.1f}s)", flush=True)
    finally:
        for proc in workers.values():
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    manifest = {"seed": args.seed, "mode": "realistic", "counts": counts, "items": items}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(items)} realistic queries into {out_dir} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
