"""Resumable, crash-isolated dataset renderer for training the Serum Finder timbre encoder.

Run with the app venv (which owns dawdreamer and serum2_preset_loader):
    .venv\\Scripts\\python.exe -m train.render_dataset --out data/train/dataset
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT, load_config
from src.features import FEATURE_SR, to_mono_feature_sr
from src.renderer import BatchHostSession, SilentRenderError, postprocess_audio
from train.split import DEFAULT_SPLITS_PATH, assign_random_split

WORKER_PREFIX = "__DS_JSON__:"
MAX_CLIP_SEC = 2.0
MAX_CLIP_SAMPLES = int(MAX_CLIP_SEC * FEATURE_SR)  # 44,100 samples at 22,050 Hz
TAIL_SEC = 0.4
MIN_VIEWS_PER_PRESET = 4

# Serum 1 parameter indices that must not be randomly perturbed in mutated_s1 patches.
_S1_EXCLUDED_INDICES = frozenset(
    {
        0,    # MasterVol
        3,    # A Octave
        4,    # A Semi
        10,   # A CoarsePit
        16,   # B Octave
        17,   # B Semi
        23,   # B CoarsePit
        28,   # Noise Pitch
        44,   # Fil Type (discrete)
        80,   # Mast.Tun
        94,   # EQ TypL
        95,   # EQ TypH
        99,   # Dist_Mode
        104,  # Flg_BPM_Sync
        110,  # Phs_BPM_Sync
        117,  # Cho_BPM_Sync
        127,  # Dly_BPM_Sync
        128,  # Dly_Link
        131,  # Dly_Mode
        140,  # CmpMBnd
        142,  # FX Fil Type
        151,  # Hyp_Retrig
        154, 155, 156, 157, 158, 159, 160, 161, 162, 163,  # FX Enables
        164,  # OscAPitchTrack
        165,  # OscBPitchTrack
        166,  # Bend U
        167,  # Bend D
        168,  # WarpOscA
        169,  # WarpOscB
        170,  # SubOscShape
        171,  # SubOscOctave
        178,  # A Uni Stack
        179,  # B Uni Stack
        212, 213, 214, 215, 216,  # Osc A/B/N/S On, Filter On
        227,  # Pitch Bend
        315,  # Bypass
    }
)

_S2_SKIP_TOP_KEYS = (
    "Oscillator",
    "VoiceFilter",
    "Env",
    "LFO",
    "FXRack",
    "Macro",
    "ModSlot",
)
_S2_FORBIDDEN_KEY_FRAGMENTS = (
    "enable",
    "mute",
    "bypass",
    "solo",
    "octave",
    "semi",
    "coarse",
    "transpose",
    "type",
    "mode",
    "poly",
    "volume",
    "level",
    "gain",
    "order",
    "index",
    "count",
    "dest",
    "source",
    "sync",
    "lock",
    "mono",
    "legato",
    "tune",
    "pitch",
)


def onset_align_clip(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Postprocess stereo render, convert to 22.05 kHz mono, onset-align, and cap at 2.0 s."""
    proc = postprocess_audio(audio, sample_rate)
    mono = to_mono_feature_sr(proc, sample_rate)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak < 1e-6:
        raise SilentRenderError("Mono waveform is silent after resampling.")
    norm = mono / peak
    above = np.flatnonzero(np.abs(norm) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * FEATURE_SR))
    clip = mono[start : start + MAX_CLIP_SAMPLES]
    if clip.size < int(0.05 * FEATURE_SR):
        raise SilentRenderError("Onset-aligned clip is too short.")
    clip_peak = float(np.max(np.abs(clip)))
    if clip_peak < 1e-6:
        raise SilentRenderError("Onset-aligned clip is silent.")
    return clip.astype(np.float16)


def sample_views(n_views: int, is_bass: bool, rng: random.Random) -> list[dict[str, Any]]:
    """Sample view parameters with one exact repeat pair for LFO/phase instability invariance."""
    if n_views < 2:
        raise ValueError("views must be >= 2 to include an exact repeat pair.")

    specs: list[dict[str, Any]] = []
    for _ in range(n_views - 1):
        u = rng.random()
        if is_bass:
            if u < 0.40:
                note = rng.randint(21, 45)
            elif u < 0.95:
                note = rng.randint(24, 84)
            else:
                note = rng.randint(85, 88)
        else:
            if u < 0.85:
                note = rng.randint(24, 84)
            elif u < 0.95:
                note = rng.randint(21, 23)
            else:
                note = rng.randint(85, 88)
        velocity = rng.randint(60, 127)
        length = round(rng.uniform(0.25, 2.0), 2)
        specs.append({"note": note, "velocity": velocity, "length": length, "repeat_group": -1})

    # Duplicate the first view cleanly so unstable LFOs/phases are seen as positive pairs.
    specs[0]["repeat_group"] = 0
    repeat_spec = dict(specs[0])
    specs.insert(1, repeat_spec)
    return specs


def _build_s1_mutation_overrides(
    sess: BatchHostSession, safe_indices: list[int], np_rng: np.random.Generator
) -> dict[int, float]:
    """Read loaded Serum 1 parameters and perturb 15-30% of safe continuous knobs."""
    frac = float(np_rng.uniform(0.15, 0.30))
    n_pick = max(4, int(round(len(safe_indices) * frac)))
    chosen = np_rng.choice(safe_indices, size=min(n_pick, len(safe_indices)), replace=False)

    overrides: dict[int, float] = {}
    for raw_idx in chosen:
        idx = int(raw_idx)
        cur = float(sess._synth.get_parameter(idx))
        new_val = float(np.clip(cur + np_rng.normal(0.0, 0.18), 0.0, 1.0))
        if idx in (1, 14, 33) and cur >= 0.25:
            new_val = max(0.25, new_val)
        if idx == 35:  # Env1 Atk: prevent silent slow fades
            new_val = min(0.35, new_val)
        overrides[idx] = new_val

    # Ensure Env1 remains audible
    atk = overrides.get(35, float(sess._synth.get_parameter(35)))
    if atk > 0.35:
        overrides[35] = 0.25
    dec = overrides.get(37, float(sess._synth.get_parameter(37)))
    sus = overrides.get(38, float(sess._synth.get_parameter(38)))
    if dec < 0.15 and sus < 0.15:
        overrides[37] = 0.25
    return overrides


def _build_s1_random_params(np_rng: np.random.Generator) -> dict[int, float]:
    """Construct a full random Serum 1 parameter vector with audible envelope & oscillator."""
    p: dict[int, float] = {
        0: 0.70,   # MasterVol
        315: 0.0,  # Bypass
        # Osc A (always active)
        212: 1.0,
        1: float(np_rng.uniform(0.55, 0.90)),
        2: float(np_rng.uniform(0.35, 0.65)),
        5: float(0.5 + np_rng.uniform(-0.03, 0.03)),
        6: float(np_rng.choice([0.0, np_rng.uniform(0.1, 0.75)])),
        7: float(np_rng.uniform(0.05, 0.65)),
        8: float(np_rng.uniform(0.2, 0.95)),
        9: float(np_rng.uniform(0.0, 0.8)),
        11: float(np_rng.uniform(0.0, 1.0)),
        12: float(np_rng.choice([0.0, 1.0])),
        13: float(np_rng.uniform(0.0, 1.0)),
        168: float(np_rng.choice([0.0, np_rng.uniform(0.0, 0.5)])),
        # Env1 (amplitude)
        35: float(np_rng.uniform(0.0, 0.25)),
        36: float(np_rng.uniform(0.0, 0.20)),
        37: float(np_rng.uniform(0.20, 0.85)),
        38: float(np_rng.uniform(0.0, 1.0)),
        39: float(np_rng.uniform(0.10, 0.55)),
        # Env2 / Env3
        51: float(np_rng.uniform(0.0, 0.35)),
        53: float(np_rng.uniform(0.15, 0.80)),
        54: float(np_rng.uniform(0.0, 1.0)),
        55: float(np_rng.uniform(0.10, 0.50)),
        56: float(np_rng.uniform(0.0, 0.35)),
        58: float(np_rng.uniform(0.15, 0.80)),
        59: float(np_rng.uniform(0.0, 1.0)),
        60: float(np_rng.uniform(0.10, 0.50)),
        # LFO1..4 rates
        61: float(np_rng.uniform(0.1, 0.9)),
        62: float(np_rng.uniform(0.1, 0.9)),
        63: float(np_rng.uniform(0.1, 0.9)),
        64: float(np_rng.uniform(0.1, 0.9)),
    }

    # Optional Osc B
    if np_rng.random() < 0.60:
        p.update(
            {
                213: 1.0,
                14: float(np_rng.uniform(0.35, 0.85)),
                15: float(np_rng.uniform(0.30, 0.70)),
                16: float(np_rng.choice([0.375, 0.5, 0.625])),
                18: float(0.5 + np_rng.uniform(-0.04, 0.04)),
                19: float(np_rng.choice([0.0, np_rng.uniform(0.1, 0.7)])),
                20: float(np_rng.uniform(0.05, 0.65)),
                21: float(np_rng.uniform(0.2, 0.95)),
                22: float(np_rng.uniform(0.0, 0.8)),
                24: float(np_rng.uniform(0.0, 1.0)),
                25: float(np_rng.choice([0.0, 1.0])),
                169: float(np_rng.choice([0.0, np_rng.uniform(0.0, 0.5)])),
            }
        )
    else:
        p[213] = 0.0

    # Optional Sub Osc
    if np_rng.random() < 0.45:
        p.update(
            {
                215: 1.0,
                33: float(np_rng.uniform(0.35, 0.85)),
                170: float(np_rng.uniform(0.0, 1.0)),
                171: float(np_rng.choice([0.375, 0.5])),
            }
        )
    else:
        p[215] = 0.0

    # Optional Noise Osc
    if np_rng.random() < 0.30:
        p.update(
            {
                214: 1.0,
                27: float(np_rng.uniform(0.10, 0.45)),
                28: float(np_rng.uniform(0.25, 0.75)),
            }
        )
    else:
        p[214] = 0.0

    # Main Filter
    if np_rng.random() < 0.75:
        p.update(
            {
                216: 1.0,
                40: 1.0,
                41: 1.0,
                42: 1.0,
                43: 1.0,
                44: float(np_rng.uniform(0.0, 0.45)),
                45: float(np_rng.uniform(0.20, 0.92)),
                46: float(np_rng.uniform(0.0, 0.65)),
                47: float(np_rng.uniform(0.0, 0.50)),
                48: float(np_rng.uniform(0.0, 0.50)),
                49: float(np_rng.uniform(0.50, 1.0)),
            }
        )
    else:
        p[216] = 0.0

    # Optional FX chain
    if np_rng.random() < 0.45:
        p.update({154: 1.0, 96: float(np_rng.uniform(0.25, 1.0)), 97: float(np_rng.uniform(0.15, 0.75)), 99: float(np_rng.uniform(0.0, 0.8))})
    if np_rng.random() < 0.35:
        p.update({157: 1.0, 116: float(np_rng.uniform(0.20, 0.70)), 118: float(np_rng.uniform(0.1, 0.6))})
    if np_rng.random() < 0.30:
        p.update({163: 1.0, 147: float(np_rng.uniform(0.20, 0.65)), 153: float(np_rng.uniform(0.0, 0.45))})
    if np_rng.random() < 0.40:
        p.update({159: 1.0, 135: float(np_rng.uniform(0.35, 0.65)), 140: float(np_rng.choice([0.0, 1.0]))})
    if np_rng.random() < 0.35:
        p.update({161: 1.0, 92: float(np_rng.uniform(0.35, 0.65)), 93: float(np_rng.uniform(0.35, 0.65))})
    if np_rng.random() < 0.35:
        p.update({160: 1.0, 81: float(np_rng.uniform(0.10, 0.45)), 82: float(np_rng.uniform(0.20, 0.60)), 83: float(np_rng.uniform(0.15, 0.55))})
    if np_rng.random() < 0.25:
        p.update({158: 1.0, 124: float(np_rng.uniform(0.10, 0.35)), 132: float(np_rng.uniform(0.15, 0.45))})
    if np_rng.random() < 0.20:
        p.update({156: 1.0, 109: float(np_rng.uniform(0.25, 0.75)), 113: float(np_rng.uniform(0.2, 0.8))})
    if np_rng.random() < 0.15:
        p.update({155: 1.0, 103: float(np_rng.uniform(0.25, 0.75)), 105: float(np_rng.uniform(0.1, 0.6))})
    return p


def _collect_s2_plain_params(node: Any, out: list[tuple[dict[str, Any], str]]) -> None:
    """Recursively collect editable numeric (plainParams_dict, key) pairs in a Serum 2 tree."""
    if isinstance(node, dict):
        pp = node.get("plainParams")
        if isinstance(pp, dict):
            for k, v in pp.items():
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                    continue
                kl = k.lower()
                if any(frag in kl for frag in _S2_FORBIDDEN_KEY_FRAGMENTS):
                    continue
                out.append((pp, k))
        for k, val in node.items():
            if k != "plainParams":
                _collect_s2_plain_params(val, out)
    elif isinstance(node, list):
        for val in node:
            _collect_s2_plain_params(val, out)


def _mutate_s2_tree(tree: dict[str, Any], np_rng: np.random.Generator) -> dict[str, Any]:
    """Deep-copy a Serum 2 tree and perturb 15-30% of safe plainParams."""
    mutated = copy.deepcopy(tree)
    candidates: list[tuple[dict[str, Any], str]] = []
    for top_k, top_v in mutated.items():
        if top_k.startswith(_S2_SKIP_TOP_KEYS):
            _collect_s2_plain_params(top_v, candidates)

    if not candidates:
        raise ValueError("No mutable plainParams found in Serum 2 preset.")

    frac = float(np_rng.uniform(0.15, 0.30))
    n_pick = max(3, int(round(len(candidates) * frac)))
    chosen_idx = np_rng.choice(len(candidates), size=min(n_pick, len(candidates)), replace=False)

    for idx in chosen_idx:
        pp, key = candidates[int(idx)]
        val = float(pp[key])
        if 0.0 <= val <= 1.0:
            new_val = float(np.clip(val + np_rng.normal(0.0, 0.18), 0.0, 1.0))
        elif 0.0 <= val <= 100.0:
            new_val = float(np.clip(val + np_rng.normal(0.0, 12.0), 0.0, 100.0))
        else:
            new_val = float(val * math.exp(float(np_rng.normal(0.0, 0.25))))
        if "attack" in key.lower():
            new_val = min(new_val, 0.25)
        pp[key] = new_val
    return mutated


def _suppress_windows_crash_dialogs() -> None:
    """Prevent Windows GPF modal popups from blocking crash-isolated render workers."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        # SEM_FAILCRITICALERRORS (0x0001) | SEM_NOGPFAULTERRORBOX (0x0002)
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _worker_main(synth_kind: str, plugin_path: str, sample_rate: int, tmp_dir: str) -> int:
    """Crash-isolated worker process: keeps one Serum host alive and renders preset view batches."""
    _suppress_windows_crash_dialogs()
    tmp_root = Path(tmp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)
    init_state_path: Path | None = None

    # Dedicated single reader of sys.stdin: queues commands AND exits immediately on parent EOF.
    cmd_q: queue.Queue[str | None] = queue.Queue()

    def _stdin_reader() -> None:
        try:
            for line in sys.stdin:
                cmd_q.put(line)
        except Exception:
            pass
        if os.environ.get("SERUM_FINDER_PARENT_PIPE") == "1":
            os._exit(3)
        cmd_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()

    try:
        sess = BatchHostSession(synth_kind, Path(plugin_path), sample_rate=sample_rate)
        safe_s1_indices: list[int] = []
        if synth_kind == "serum1" and sess._mode == "dawdreamer_vst2":
            desc = sess._synth.get_plugin_parameters_description()
            safe_s1_indices = [
                int(d["index"])
                for d in desc
                if int(d["index"]) not in _S1_EXCLUDED_INDICES
                and not d.get("isBoolean", False)
                and not d.get("isDiscrete", False)
                and not d["name"].startswith("Mod")
                and not d["name"].startswith("LFO Bus")
            ]
            fd, init_name = tempfile.mkstemp(prefix="s1_init_", suffix=".bin", dir=str(tmp_root))
            os.close(fd)
            init_state_path = Path(init_name)
            sess._synth.save_state(str(init_state_path))
        print(WORKER_PREFIX + json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(WORKER_PREFIX + json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    try:
        while True:
            raw_line = cmd_q.get()
            if raw_line is None:
                break
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            preset_id = str(req["preset_id"])
            source = str(req["source"])
            views = req["views"]
            patch_seed = int(req["patch_seed"])
            np_rng = np.random.default_rng(patch_seed)

            clips: list[np.ndarray] = []
            kept_views: list[dict[str, Any]] = []
            err_msg = ""

            try:
                s1_overrides: dict[int, float] | None = None
                s2_blob: bytes | None = None

                if source == "mutated_s1":
                    base_path = Path(req["base_preset_path"])
                    sess.load_preset(base_path)
                    s1_overrides = _build_s1_mutation_overrides(sess, safe_s1_indices, np_rng)
                elif source == "random_s1":
                    s1_overrides = _build_s1_random_params(np_rng)
                elif source == "mutated_s2":
                    import serum2_preset_loader

                    base_path = Path(req["base_preset_path"])
                    _, tree = serum2_preset_loader.decode_preset_file(str(base_path))
                    mut_tree = _mutate_s2_tree(tree, np_rng)
                    s2_blob = serum2_preset_loader.convert_preset_tree(mut_tree)

                for v in views:
                    if source == "real":
                        sess.load_preset(Path(req["base_preset_path"]))
                    elif source == "mutated_s1":
                        assert s1_overrides is not None
                        sess.load_preset(Path(req["base_preset_path"]))
                        for k, val in s1_overrides.items():
                            sess._synth.set_parameter(k, val)
                    elif source == "random_s1":
                        assert init_state_path is not None and s1_overrides is not None
                        sess._synth.load_state(str(init_state_path))
                        for k, val in s1_overrides.items():
                            sess._synth.set_parameter(k, val)
                    elif source == "mutated_s2":
                        assert s2_blob is not None
                        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=str(tmp_root)) as tf:
                            tf.write(s2_blob)
                            tmp_state = tf.name
                        try:
                            sess._synth.load_state(tmp_state)
                        finally:
                            if os.path.exists(tmp_state):
                                os.unlink(tmp_state)
                    else:
                        raise ValueError(f"Unknown source: {source}")

                    raw = sess.render_note(int(v["note"]), float(v["length"]), TAIL_SEC, int(v["velocity"]))
                    try:
                        clip = onset_align_clip(raw, sample_rate)
                    except SilentRenderError:
                        continue

                    rms = float(np.sqrt(np.mean(clip.astype(np.float32) ** 2)))
                    meta_v = dict(v)
                    meta_v["rms"] = round(rms, 6)
                    clips.append(clip)
                    kept_views.append(meta_v)

                if len(clips) < MIN_VIEWS_PER_PRESET:
                    print(
                        WORKER_PREFIX
                        + json.dumps(
                            {
                                "event": "result",
                                "preset_id": preset_id,
                                "ok": False,
                                "error": f"Too few non-silent views ({len(clips)}/{len(views)})",
                            }
                        ),
                        flush=True,
                    )
                    continue

                # If view 0 failed silently, clear repeat_group on the remaining view 1
                kept_rgs = [int(kv["repeat_group"]) for kv in kept_views]
                if kept_rgs.count(0) < 2:
                    for kv in kept_views:
                        if kv["repeat_group"] == 0:
                            kv["repeat_group"] = -1

                offsets = np.zeros(len(clips) + 1, dtype=np.int64)
                pos = 0
                for i, c in enumerate(clips):
                    pos += c.size
                    offsets[i + 1] = pos
                audio_flat = np.concatenate(clips).astype(np.float16)

                fd, npz_name = tempfile.mkstemp(prefix="item_", suffix=".npz", dir=str(tmp_root))
                os.close(fd)
                with open(npz_name, "wb") as f:
                    np.savez(f, audio_flat=audio_flat, offsets=offsets)

                print(
                    WORKER_PREFIX
                    + json.dumps(
                        {
                            "event": "result",
                            "preset_id": preset_id,
                            "ok": True,
                            "npz_path": npz_name,
                            "views": kept_views,
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                print(
                    WORKER_PREFIX
                    + json.dumps(
                        {
                            "event": "result",
                            "preset_id": preset_id,
                            "ok": False,
                            "error": err_msg,
                        }
                    ),
                    flush=True,
                )
    finally:
        if init_state_path is not None:
            init_state_path.unlink(missing_ok=True)
    return 0


class WorkerProcess:
    """Managed persistent worker subprocess with non-blocking stdout queue and timeout support."""

    def __init__(self, synth_kind: str, plugin_path: Path, sample_rate: int, tmp_dir: Path) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = plugin_path
        self.sample_rate = sample_rate
        self.tmp_dir = tmp_dir
        self.proc: subprocess.Popen[str] | None = None
        self.line_q: queue.Queue[str | None] = queue.Queue()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._start()

    def _start(self) -> None:
        line_q: queue.Queue[str | None] = queue.Queue()
        stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "train.render_dataset",
                "--worker",
                self.synth_kind,
                str(self.plugin_path),
                str(self.sample_rate),
                str(self.tmp_dir),
            ],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "SERUM_FINDER_PARENT_PIPE": "1"},
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.proc = proc
        self.line_q = line_q
        self.stderr_tail = stderr_tail
        assert proc.stdout is not None and proc.stderr is not None

        def _read_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line_q.put(line)
            line_q.put(None)

        def _read_err() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip())

        threading.Thread(target=_read_out, daemon=True).start()
        threading.Thread(target=_read_err, daemon=True).start()

        msg = self._recv(timeout_sec=45.0)
        if not msg or msg.get("event") != "ready":
            self.close()
            raise RuntimeError(f"Worker init failed for {self.synth_kind}: {msg}; stderr={list(stderr_tail)[-3:]}")

    def _recv(self, timeout_sec: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_sec
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            try:
                raw = self.line_q.get(timeout=min(0.5, rem))
            except queue.Empty:
                continue
            if raw is None:
                return None
            s = raw.strip()
            if s.startswith(WORKER_PREFIX):
                return json.loads(s[len(WORKER_PREFIX) :])

    def render_job(self, job: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self._start()
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            msg = self._recv(timeout_sec=timeout_sec)
        except Exception as exc:
            msg = None
            err = f"Worker I/O error: {exc}"
        else:
            err = f"Worker crashed or timed out (>{timeout_sec:.0f}s)"

        if msg is None:
            detail = f": {self.stderr_tail[-1]}" if self.stderr_tail else ""
            self.close()
            return {"ok": False, "error": err + detail}
        return msg

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=3.0)
        except Exception:
            pass
        self.proc = None


def build_job_list(
    splits_path: Path,
    real_limit: int | None,
    mutated_s1: int,
    mutated_s2: int,
    random_s1: int,
    views: int,
    seed: int,
    include_arps: bool,
    domain_filter: str = "all",
) -> list[dict[str, Any]]:
    """Build deterministic list of rendering jobs with strict zero-leakage split rules."""
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    presets_dict: dict[str, dict[str, Any]] = splits_data["presets"]
    rng = random.Random(seed)

    real_records = list(presets_dict.values())
    if domain_filter != "all":
        real_records = [r for r in real_records if r.get("domain", "core") == domain_filter]
    if not include_arps:
        real_records = [r for r in real_records if not r.get("is_arp", False)]

    if real_limit is not None:
        if real_limit <= 0:
            real_records = []
        elif real_limit < len(real_records):
            # Stratified across synths so small dry runs cover both Serum 1 and Serum 2.
            s1_recs = [r for r in real_records if r["synth"] == "serum1"]
            s2_recs = [r for r in real_records if r["synth"] == "serum2"]
            rng.shuffle(s1_recs)
            rng.shuffle(s2_recs)
            n_s2 = min(len(s2_recs), max(1, int(round(real_limit * len(s2_recs) / len(real_records)))))
            n_s1 = min(len(s1_recs), real_limit - n_s2)
            real_records = s1_recs[:n_s1] + s2_recs[:n_s2]

    jobs: list[dict[str, Any]] = []
    for i, rec in enumerate(real_records):
        pid = f"real:{rec['preset_path']}"
        prng = random.Random(f"{seed}:real:{rec['preset_path']}")
        jobs.append(
            {
                "preset_id": pid,
                "source": "real",
                "split": rec["split"],
                "domain": str(rec.get("domain", "core")),
                "pack_id": rec["pack_id"],
                "synth": rec["synth"],
                "preset_name": rec["preset_name"],
                "base_preset_path": rec["preset_path"],
                "is_arp": bool(rec.get("is_arp", False)),
                "is_bass": bool(rec.get("is_bass", False)),
                "group_id": int(rec.get("group_id", i)),
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views(views, bool(rec.get("is_bass", False)), prng),
            }
        )

    # Strictly train-only bases for mutated_s1 and mutated_s2 (zero val/test leakage).
    train_s1 = [
        r
        for r in presets_dict.values()
        if r["split"] == "train"
        and r["synth"] == "serum1"
        and not r.get("is_arp", False)
        and (domain_filter == "all" or r.get("domain", "core") == domain_filter)
    ]
    train_s2 = [
        r
        for r in presets_dict.values()
        if r["split"] == "train"
        and r["synth"] == "serum2"
        and not r.get("is_arp", False)
        and (domain_filter == "all" or r.get("domain", "core") == domain_filter)
    ]
    if mutated_s1 > 0 and not train_s1:
        raise RuntimeError("No train-split Serum 1 presets found for mutated_s1.")
    if mutated_s2 > 0 and not train_s2:
        raise RuntimeError("No train-split Serum 2 presets found for mutated_s2.")

    for i in range(mutated_s1):
        base = train_s1[rng.randrange(len(train_s1))]
        assert base["split"] == "train"
        pid = f"mutated_s1:{seed}:{i:05d}"
        prng = random.Random(f"{seed}:{pid}")
        jobs.append(
            {
                "preset_id": pid,
                "source": "mutated_s1",
                "split": "train",
                "domain": str(base.get("domain", "core")),
                "pack_id": "synthetic/mutated_s1",
                "synth": "serum1",
                "preset_name": f"{base['preset_name']}__mut{i:05d}",
                "base_preset_path": base["preset_path"],
                "is_arp": False,
                "is_bass": bool(base.get("is_bass", False)),
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views(views, bool(base.get("is_bass", False)), prng),
            }
        )

    for i in range(mutated_s2):
        base = train_s2[rng.randrange(len(train_s2))]
        assert base["split"] == "train"
        pid = f"mutated_s2:{seed}:{i:05d}"
        prng = random.Random(f"{seed}:{pid}")
        jobs.append(
            {
                "preset_id": pid,
                "source": "mutated_s2",
                "split": "train",
                "domain": str(base.get("domain", "core")),
                "pack_id": "synthetic/mutated_s2",
                "synth": "serum2",
                "preset_name": f"{base['preset_name']}__mut2_{i:05d}",
                "base_preset_path": base["preset_path"],
                "is_arp": False,
                "is_bass": bool(base.get("is_bass", False)),
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views(views, bool(base.get("is_bass", False)), prng),
            }
        )

    for i in range(random_s1):
        pid = f"random_s1:{seed}:{i:05d}"
        split = assign_random_split(pid)
        prng = random.Random(f"{seed}:{pid}")
        is_bass_rand = prng.random() < 0.25
        jobs.append(
            {
                "preset_id": pid,
                "source": "random_s1",
                "split": split,
                "domain": "synthetic",
                "pack_id": "synthetic/random_s1",
                "synth": "serum1",
                "preset_name": f"random_s1_{i:05d}",
                "base_preset_path": "",
                "is_arp": False,
                "is_bass": is_bass_rand,
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views(views, is_bass_rand, prng),
            }
        )

    return jobs


def scan_existing_shards(out_dir: Path) -> tuple[set[str], int]:
    """Return (completed_preset_ids, next_shard_index) and clean orphaned .tmp files."""
    if not out_dir.is_dir():
        return set(), 0

    for tmp in out_dir.glob("*.tmp"):
        tmp.unlink(missing_ok=True)

    done_ids: set[str] = set()
    max_idx = -1
    for jp in sorted(out_dir.glob("shard_*.json")):
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        try:
            idx_num = int(jp.stem.split("_")[1])
            meta_rows = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        max_idx = max(max_idx, idx_num)
        for row in meta_rows:
            done_ids.add(str(row["preset_id"]))
    return done_ids, max_idx + 1


def write_shard(
    out_dir: Path,
    shard_idx: int,
    clips: list[np.ndarray],
    meta_rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Atomically write shard_XXXXX.npz + shard_XXXXX.json."""
    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    pos = 0
    for i, c in enumerate(clips):
        pos += c.size
        offsets[i + 1] = pos
    audio_flat = np.concatenate(clips).astype(np.float16) if clips else np.zeros(0, dtype=np.float16)

    stem = f"shard_{shard_idx:05d}"
    npz_tmp = out_dir / f"{stem}.npz.tmp"
    json_tmp = out_dir / f"{stem}.json.tmp"
    npz_final = out_dir / f"{stem}.npz"
    json_final = out_dir / f"{stem}.json"

    with open(npz_tmp, "wb") as f:
        np.savez(f, audio_flat=audio_flat, offsets=offsets)
    json_tmp.write_text(json.dumps(meta_rows), encoding="utf-8")

    os.replace(npz_tmp, npz_final)
    os.replace(json_tmp, json_final)
    return npz_final, json_final


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        return _worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--domain", choices=("all", "core", "complex_new"), default="all", help="Optional domain filter.")
    ap.add_argument("--real-limit", type=int, default=None, help="Limit number of real presets (default: all).")
    ap.add_argument("--mutated-s1", type=int, default=3000, help="Number of mutated Serum 1 presets (train-only).")
    ap.add_argument("--mutated-s2", type=int, default=3000, help="Number of mutated Serum 2 presets (train-only).")
    ap.add_argument("--random-s1", type=int, default=0, help="Number of random Serum 1 presets (80/10/10 split).")
    ap.add_argument("--views", type=int, default=10, help="Views per preset (includes 1 exact repeat pair).")
    ap.add_argument("--workers", type=int, default=8, help="Parallel render worker processes.")
    ap.add_argument("--shard-size", type=int, default=100, help="Completed presets per shard.")
    ap.add_argument("--timeout-sec", type=float, default=90.0, help="Timeout per preset (all views combined).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-arps", action="store_true", help="Exclude arp/seq presets from real source.")
    args = ap.parse_args()

    cfg = load_config()
    plugins = {"serum1": cfg.serum1_plugin_path, "serum2": cfg.serum2_plugin_path}
    for sname, ppath in plugins.items():
        if ppath is None or not ppath.exists():
            raise FileNotFoundError(f"Configured {sname} plugin not found: {ppath}")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    if tmp_dir.is_dir():
        for f in tmp_dir.glob("*"):
            f.unlink(missing_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    done_ids, next_shard_idx = scan_existing_shards(out_dir)
    all_jobs = build_job_list(
        splits_path=args.splits,
        real_limit=args.real_limit,
        mutated_s1=args.mutated_s1,
        mutated_s2=args.mutated_s2,
        random_s1=args.random_s1,
        views=args.views,
        seed=args.seed,
        include_arps=not args.no_arps,
        domain_filter=args.domain,
    )
    pending_jobs = [j for j in all_jobs if j["preset_id"] not in done_ids]

    print(
        f"Dataset plan: total={len(all_jobs)} presets, already_done={len(done_ids)}, pending={len(pending_jobs)}, "
        f"views={args.views}, workers={args.workers}, out={out_dir}",
        flush=True,
    )
    if not pending_jobs:
        print("Nothing pending; dataset is already complete.", flush=True)
        return 0

    by_synth: dict[str, queue.Queue[dict[str, Any] | None]] = {"serum1": queue.Queue(), "serum2": queue.Queue()}
    for j in pending_jobs:
        by_synth[j["synth"]].put(j)

    n_s2 = by_synth["serum2"].qsize()
    n_s1 = by_synth["serum1"].qsize()
    total_pending = n_s1 + n_s2
    if n_s2 == 0:
        w_s2, w_s1 = 0, min(args.workers, n_s1)
    elif n_s1 == 0:
        w_s1, w_s2 = 0, min(args.workers, n_s2)
    else:
        w_s2 = max(1, min(n_s2, int(round(args.workers * n_s2 / total_pending))))
        w_s1 = max(1, min(n_s1, args.workers - w_s2))

    for _ in range(w_s1):
        by_synth["serum1"].put(None)
    for _ in range(w_s2):
        by_synth["serum2"].put(None)

    shard_lock = threading.Lock()
    buf_clips: list[np.ndarray] = []
    buf_meta: list[dict[str, Any]] = []
    buf_presets = 0
    shard_counter = next_shard_idx
    stats: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"ok": 0, "fail": 0, "views": 0})
    t0 = time.monotonic()

    def _flush_locked(force: bool = False) -> None:
        nonlocal buf_clips, buf_meta, buf_presets, shard_counter
        if not buf_meta or (not force and buf_presets < args.shard_size):
            return
        npz_p, _ = write_shard(out_dir, shard_counter, buf_clips, buf_meta)
        elapsed = max(time.monotonic() - t0, 1e-6)
        total_ok = sum(s["ok"] for s in stats.values())
        total_fail = sum(s["fail"] for s in stats.values())
        total_views = sum(s["views"] for s in stats.values())
        rate = (total_ok + total_fail) / elapsed * 60.0
        print(
            f"[shard {shard_counter:05d}] saved {len(buf_meta)} views from {buf_presets} presets "
            f"({npz_p.stat().st_size / (1024 * 1024):.1f} MB) | "
            f"done={total_ok} fail={total_fail} views={total_views} ({rate:.1f} presets/min)",
            flush=True,
        )
        shard_counter += 1
        buf_clips = []
        buf_meta = []
        buf_presets = 0

    def _worker_thread(synth_kind: str, worker_idx: int) -> None:
        nonlocal buf_presets
        plugin_path = plugins[synth_kind]
        assert plugin_path is not None
        try:
            wp = WorkerProcess(synth_kind, plugin_path, cfg.sample_rate, tmp_dir)
        except Exception as exc:
            print(f"[worker {synth_kind}#{worker_idx}] failed to start: {exc}", file=sys.stderr, flush=True)
            return
        q = by_synth[synth_kind]
        try:
            while True:
                job = q.get()
                if job is None:
                    break
                try:
                    resp = wp.render_job(job, timeout_sec=args.timeout_sec)
                except Exception as exc:
                    print(
                        f"[worker {synth_kind}#{worker_idx}] fatal restart error: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    with shard_lock:
                        stats[job["source"]]["fail"] += 1
                    break
                src = job["source"]
                if not resp.get("ok"):
                    with shard_lock:
                        stats[src]["fail"] += 1
                    continue

                npz_path = Path(resp["npz_path"])
                try:
                    with np.load(npz_path, allow_pickle=False) as d:
                        flat = np.asarray(d["audio_flat"], dtype=np.float16)
                        offs = np.asarray(d["offsets"], dtype=np.int64)
                    item_clips = [flat[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
                finally:
                    npz_path.unlink(missing_ok=True)

                item_rows: list[dict[str, Any]] = []
                for kv in resp["views"]:
                    item_rows.append(
                        {
                            "preset_id": job["preset_id"],
                            "source": job["source"],
                            "split": job["split"],
                            "domain": job.get("domain", "core"),
                            "pack_id": job["pack_id"],
                            "synth": job["synth"],
                            "preset_name": job["preset_name"],
                            "base_preset_path": job["base_preset_path"],
                            "is_arp": job["is_arp"],
                            "is_bass": job["is_bass"],
                            "group_id": job["group_id"],
                            "note": int(kv["note"]),
                            "velocity": int(kv["velocity"]),
                            "length": float(kv["length"]),
                            "repeat_group": int(kv["repeat_group"]),
                            "rms": float(kv["rms"]),
                        }
                    )

                with shard_lock:
                    buf_clips.extend(item_clips)
                    buf_meta.extend(item_rows)
                    buf_presets += 1
                    stats[src]["ok"] += 1
                    stats[src]["views"] += len(item_rows)
                    _flush_locked(force=False)
        finally:
            wp.close()

    threads: list[threading.Thread] = []
    for wi in range(w_s1):
        t = threading.Thread(target=_worker_thread, args=("serum1", wi), daemon=True)
        t.start()
        threads.append(t)
    for wi in range(w_s2):
        t = threading.Thread(target=_worker_thread, args=("serum2", wi), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    with shard_lock:
        _flush_locked(force=True)

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    elapsed = time.monotonic() - t0
    print(f"\nCompleted in {elapsed:.1f}s:")
    for src, s in sorted(stats.items()):
        print(f"  {src:12s}: ok={s['ok']}  fail={s['fail']}  views={s['views']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
