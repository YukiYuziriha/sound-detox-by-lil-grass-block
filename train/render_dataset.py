"""Resumable, crash-isolated v3 dataset renderer (stereo Mid/Side, real chords/phrases, micro-tweak view).

Run with the app venv (which owns dawdreamer and serum2_preset_loader):
    .venv\\Scripts\\python.exe -u -m train.render_dataset --out data/train/dataset_v3
"""

from __future__ import annotations

import argparse
import collections
import copy
import ctypes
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

import librosa
import numpy as np

from config import PROJECT_ROOT, load_config
from src.features import FEATURE_SR, to_mono_feature_sr
from src.renderer import BatchHostSession, SilentRenderError, _ascii_temp_dir, postprocess_audio
from train.micro_tweak import build_s1_micro_tweak_overrides, build_s2_micro_tweak_tree
from train.midi_utils import (
    DEFAULT_MIDI_SPLIT_PATH,
    beats_to_seconds,
    cap_polyphony,
    extract_bottom_voice,
    extract_middle_block,
    extract_top_voice,
    generate_procedural_chord,
    generate_procedural_mono,
    parse_midi_beats,
    render_events,
    slice_beat_events,
    transpose_to_register,
)
from train.split import DEFAULT_SPLITS_PATH, assign_random_split

WORKER_PREFIX = "__DS_JSON__:"
MAX_CLIP_SEC = 2.0
MAX_PHRASE_SEC = 4.0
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


def _keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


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


def onset_align_stereo_clip(
    audio: np.ndarray, sample_rate: int, max_sec: float = MAX_CLIP_SEC
) -> tuple[np.ndarray, np.ndarray]:
    """Postprocess stereo render -> 22.05 kHz (mid_f16, side_f16), onset-aligned and capped at max_sec."""
    proc = postprocess_audio(audio, sample_rate)  # [2, N] float32
    if int(sample_rate) != FEATURE_SR:
        c0 = librosa.resample(proc[0], orig_sr=int(sample_rate), target_sr=FEATURE_SR)
        c1 = librosa.resample(proc[1], orig_sr=int(sample_rate), target_sr=FEATURE_SR)
        left = np.asarray(c0, dtype=np.float32)
        right = np.asarray(c1, dtype=np.float32)
    else:
        left = proc[0].astype(np.float32)
        right = proc[1].astype(np.float32)

    n = min(left.size, right.size)
    left = np.nan_to_num(left[:n], nan=0.0, posinf=0.0, neginf=0.0)
    right = np.nan_to_num(right[:n], nan=0.0, posinf=0.0, neginf=0.0)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    peak_mid = float(np.max(np.abs(mid))) if mid.size else 0.0
    peak_st = max(float(np.max(np.abs(left))) if left.size else 0.0, float(np.max(np.abs(right))) if right.size else 0.0)
    if peak_st < 1e-6:
        raise SilentRenderError("Stereo waveform is silent after resampling.")

    ref = mid if peak_mid >= 1e-5 else left
    ref_peak = float(np.max(np.abs(ref)))
    above = np.flatnonzero(np.abs(ref / ref_peak) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * FEATURE_SR))
    max_samples = max(1, int(round(max_sec * FEATURE_SR)))

    mid_clip = mid[start : start + max_samples]
    side_clip = side[start : start + max_samples]
    if mid_clip.size < int(0.05 * FEATURE_SR):
        raise SilentRenderError("Onset-aligned stereo clip is too short.")
    if max(float(np.max(np.abs(mid_clip))), float(np.max(np.abs(side_clip)))) < 1e-6:
        raise SilentRenderError("Onset-aligned stereo clip is silent.")
    return mid_clip.astype(np.float16), side_clip.astype(np.float16)


def _is_mono_record(rec: dict[str, Any]) -> bool:
    tags = {str(t).lower() for t in rec.get("s2_tags", [])}
    if "mono" in tags and "poly" not in tags:
        return True
    if "poly" in tags:
        return False
    name = str(rec.get("preset_name", "")).lower()
    if any(tok in name for tok in ("mono", "legato", "808", "sub", "reese")):
        return True
    return bool(rec.get("is_bass", False))


def _load_train_midi_bank(midi_split_path: Path) -> dict[str, list[tuple[str, list[tuple[int, int, float, float]], float | None]]]:
    """Load strictly 'train' MIDI files from midi_split.json and assert zero eval overlap."""
    if not midi_split_path.is_file():
        raise FileNotFoundError(f"Missing midi_split.json: {midi_split_path}")
    data = json.loads(midi_split_path.read_text(encoding="utf-8"))
    midi_root = Path(data["midi_root"])
    bank: dict[str, list[tuple[str, list[tuple[int, int, float, float]], float | None]]] = {}
    for subname, info in data["subfolders"].items():
        train_rels = {f["rel_path"] for f in info["train"]}
        eval_rels = {f["rel_path"] for f in info["eval"]}
        assert not (train_rels & eval_rels), f"MIDI train/eval overlap in {subname}"
        loaded = []
        for finfo in info["train"]:
            mp = midi_root / finfo["rel_path"]
            evs, fn_bpm, _ = parse_midi_beats(mp)
            if evs:
                loaded.append((finfo["rel_path"], evs, fn_bpm))
        bank[subname] = loaded
    return bank


def sample_views(n_views: int, is_bass: bool, rng: random.Random) -> list[dict[str, Any]]:
    """Legacy single-note view sampler (kept for backwards compatibility)."""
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
        specs.append(
            {
                "view_type": "single",
                "tweak": 0,
                "note": note,
                "notes": [note],
                "velocity": velocity,
                "length": length,
                "repeat_group": -1,
                "max_sec": MAX_CLIP_SEC,
                "pattern_source": "single_note",
                "bpm": None,
            }
        )

    specs[0]["repeat_group"] = 0
    repeat_spec = dict(specs[0])
    specs.insert(1, repeat_spec)
    return specs


def sample_views_v3(
    n_views: int,
    rec: dict[str, Any],
    train_midi: dict[str, list[tuple[str, list[tuple[int, int, float, float]], float | None]]],
    rng: random.Random,
    add_tweak_view: bool = True,
) -> list[dict[str, Any]]:
    """Sample v3 views: single notes (incl. repeat pair), real chords, 3-4s phrases, + train micro-tweak."""
    if n_views < 4:
        return sample_views(n_views, bool(rec.get("is_bass", False)), rng)

    is_bass = bool(rec.get("is_bass", False))
    is_mono = bool(rec.get("is_mono", _is_mono_record(rec)))
    cat = str(rec.get("category", "other"))
    allow_full_as_is = (not is_bass) and (not is_mono) and cat in ("pad", "keys", "pluck", "synth", "chords")

    n_chord = 2 if n_views >= 10 else (1 if n_views >= 6 else 0)
    n_phrase = 3 if n_views >= 12 else (2 if n_views >= 8 else 0)
    n_single = max(2, n_views - n_chord - n_phrase)

    # 1. Single-note views (with repeat pair at indices 0 & 1)
    specs = sample_views(n_single, is_bass=is_bass, rng=rng)

    # 2. Real chord views (2 views by default, max_sec=2.0)
    chord_reg = (36, 54) if is_bass else ((50, 74) if cat in ("lead", "pluck", "guitar") else (45, 72))
    for ci in range(n_chord):
        u = rng.random()
        if u < 0.45 and train_midi.get("chords"):
            rel_p, bevs, fn_bpm = rng.choice(train_midi["chords"])
            sl = transpose_to_register(slice_beat_events(bevs, 1.0, rng), chord_reg[0], chord_reg[1], rng)
            bpm = fn_bpm or float(rng.randint(95, 150))
            evs, _ = beats_to_seconds(sl, bpm)
            evs = [(n, v, st, min(d, 1.5)) for n, v, st, d in evs if st <= 0.45] or evs[:4]
            tot_dur = round(max(st + d for _, _, st, d in evs) + 0.35, 3)
            p_src = f"midi:chords/{Path(rel_p).name}"
        elif u < 0.72 and train_midi.get("full"):
            rel_p, bevs, fn_bpm = rng.choice(train_midi["full"])
            use_capped = allow_full_as_is and rng.random() < 0.14
            sub_evs = cap_polyphony(bevs, 6) if use_capped else extract_middle_block(bevs, 2, 4)
            sl = transpose_to_register(slice_beat_events(sub_evs, 1.0, rng), chord_reg[0], chord_reg[1], rng)
            bpm = fn_bpm or float(rng.randint(95, 155))
            evs, _ = beats_to_seconds(sl, bpm)
            evs = [(n, v, st, min(d, 1.5)) for n, v, st, d in evs if st <= 0.45] or evs[:4]
            tot_dur = round(max(st + d for _, _, st, d in evs) + 0.35, 3)
            p_src = "midi:full/capped" if use_capped else "midi:full/middle"
        else:
            evs, tot_dur, _ = generate_procedural_chord(rng, register_range=chord_reg)
            bpm = None
            p_src = "proc:chord"

        notes = sorted({e[0] for e in evs})
        specs.append(
            {
                "view_type": "chord",
                "tweak": 0,
                "note": notes[0],
                "notes": notes,
                "velocity": int(evs[0][1]),
                "length": round(min(2.0, tot_dur), 2),
                "repeat_group": -1,
                "events": evs,
                "total_dur": min(2.4, max(0.8, tot_dur)),
                "max_sec": MAX_CLIP_SEC,
                "pattern_source": p_src,
                "bpm": bpm,
            }
        )

    # 3. Real 3-4s phrase/loop views (3 views by default, max_sec=4.0)
    proc_styles = ("offbeat", "straight_8ths", "straight_16ths", "gated", "repeated_note", "legato_glide")
    for pi in range(n_phrase):
        bpm = float(rng.randint(90, 175))
        if cat == "bass" or is_bass:
            reg = (24, 43)
            u = rng.random()
            if u < 0.35 and train_midi.get("bass"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["bass"])
                bpm = fn_bpm or bpm
                sl = transpose_to_register(slice_beat_events(bevs, 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = f"midi:bass/{Path(rel_p).name}"
            elif u < 0.65 and train_midi.get("full"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["full"])
                bpm = fn_bpm or bpm
                sl = transpose_to_register(slice_beat_events(extract_bottom_voice(bevs), 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = "midi:full/bottom"
            else:
                style = rng.choice(proc_styles)
                evs, tot_dur, p_src = generate_procedural_mono(style, reg, bpm, rng, n_bars=2)
        elif cat in ("lead", "pluck", "guitar"):
            reg = (55, 84)
            u = rng.random()
            if u < 0.38 and train_midi.get("lead"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["lead"])
                bpm = fn_bpm or bpm
                sl = transpose_to_register(slice_beat_events(bevs, 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = f"midi:lead/{Path(rel_p).name}"
            elif u < 0.72 and train_midi.get("full"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["full"])
                bpm = fn_bpm or bpm
                sl = transpose_to_register(slice_beat_events(extract_top_voice(bevs), 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = "midi:full/top"
            else:
                style = rng.choice(proc_styles)
                evs, tot_dur, p_src = generate_procedural_mono(style, reg, bpm, rng, n_bars=2)
        else:
            reg = (45, 79)
            u = rng.random()
            if u < 0.40 and train_midi.get("chords"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["chords"])
                bpm = fn_bpm or bpm
                sl = transpose_to_register(slice_beat_events(bevs, 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = f"midi:chords/{Path(rel_p).name}"
            elif u < 0.78 and train_midi.get("full"):
                rel_p, bevs, fn_bpm = rng.choice(train_midi["full"])
                bpm = fn_bpm or bpm
                use_capped = allow_full_as_is and rng.random() < 0.14
                sub_evs = cap_polyphony(bevs, 6) if use_capped else extract_middle_block(bevs, 2, 4)
                sl = transpose_to_register(slice_beat_events(sub_evs, 2.0, rng), reg[0], reg[1], rng)
                evs, tot_dur = beats_to_seconds(sl, bpm)
                p_src = "midi:full/capped" if use_capped else "midi:full/middle"
            else:
                style = rng.choice(proc_styles)
                evs, tot_dur, p_src = generate_procedural_mono(style, reg, bpm, rng, n_bars=2)

        tot_dur = max(2.4, min(4.2, float(tot_dur)))
        evs = [(n, v, st, d) for n, v, st, d in evs if st < tot_dur - 0.25] or [(evs[0][0], evs[0][1], 0.0, 1.2)]
        notes = sorted({e[0] for e in evs})
        specs.append(
            {
                "view_type": "phrase",
                "tweak": 0,
                "note": notes[0],
                "notes": notes,
                "velocity": int(evs[0][1]),
                "length": round(tot_dur, 2),
                "repeat_group": -1,
                "events": evs,
                "total_dur": tot_dur,
                "max_sec": MAX_PHRASE_SEC,
                "pattern_source": p_src,
                "bpm": round(bpm, 1),
            }
        )

    # 4. Extra view 13: micro-tweak positive (ONLY for train real presets)
    if add_tweak_view and rec.get("split") == "train" and rec.get("source", "real") == "real":
        note = rng.randint(24, 43) if is_bass else rng.randint(36, 78)
        specs.append(
            {
                "view_type": "tweak",
                "tweak": 1,
                "note": note,
                "notes": [note],
                "velocity": rng.randint(75, 120),
                "length": round(rng.uniform(0.60, 1.80), 2),
                "repeat_group": -1,
                "max_sec": MAX_CLIP_SEC,
                "pattern_source": "micro_tweak",
                "bpm": None,
            }
        )

    return specs


def _build_s1_mutation_overrides(
    sess: BatchHostSession, safe_indices: list[int], np_rng: np.random.Generator, frac_range: tuple[float, float] = (0.15, 0.30)
) -> dict[int, float]:
    """Read loaded Serum 1 parameters and perturb safe continuous knobs."""
    frac = float(np_rng.uniform(frac_range[0], frac_range[1]))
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
        0: 0.70,
        315: 0.0,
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
        35: float(np_rng.uniform(0.0, 0.25)),
        36: float(np_rng.uniform(0.0, 0.20)),
        37: float(np_rng.uniform(0.20, 0.85)),
        38: float(np_rng.uniform(0.0, 1.0)),
        39: float(np_rng.uniform(0.10, 0.55)),
    }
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


def _mutate_s2_tree(tree: dict[str, Any], np_rng: np.random.Generator, frac_range: tuple[float, float] = (0.15, 0.30)) -> dict[str, Any]:
    """Deep-copy a Serum 2 tree and perturb safe plainParams."""
    mutated = copy.deepcopy(tree)
    candidates: list[tuple[dict[str, Any], str]] = []
    for top_k, top_v in mutated.items():
        if top_k.startswith(_S2_SKIP_TOP_KEYS):
            _collect_s2_plain_params(top_v, candidates)

    if not candidates:
        raise ValueError("No mutable plainParams found in Serum 2 preset.")

    frac = float(np_rng.uniform(frac_range[0], frac_range[1]))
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
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _disable_s2_clips_in_tree(tree: dict[str, Any]) -> dict[str, Any]:
    cp0 = tree.get("ClipPlayer0")
    if isinstance(cp0, dict) and isinstance(cp0.get("plainParams"), dict):
        if float(cp0["plainParams"].get("kParamEnabled", 0.0)) >= 0.5:
            t = copy.deepcopy(tree)
            t["ClipPlayer0"]["plainParams"]["kParamEnabled"] = 0.0
            return t
    return tree


def _load_s2_blob(sess: BatchHostSession, blob: bytes, tmp_root: Path) -> None:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
        tf.write(blob)
        tmp_state = tf.name
    try:
        sess._synth.load_state(tmp_state)
    finally:
        if os.path.exists(tmp_state):
            os.unlink(tmp_state)


def _worker_main(synth_kind: str, plugin_path: str, sample_rate: int, tmp_dir: str, disable_s2_clips: int = 1) -> int:
    _suppress_windows_crash_dialogs()
    tmp_root = Path(tmp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)
    init_state_path: Path | None = None
    disable_clips = bool(int(disable_s2_clips))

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

            mid_clips: list[np.ndarray] = []
            side_clips: list[np.ndarray] = []
            kept_views: list[dict[str, Any]] = []

            try:
                s1_overrides: dict[int, float] | None = None
                s2_tree: dict[str, Any] | None = None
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
                    if disable_clips:
                        tree = _disable_s2_clips_in_tree(tree)
                    mut_tree = _mutate_s2_tree(tree, np_rng)
                    s2_blob = serum2_preset_loader.convert_preset_tree(mut_tree)
                elif source == "real" and synth_kind == "serum2":
                    import serum2_preset_loader

                    base_path = Path(req["base_preset_path"])
                    _, s2_tree = serum2_preset_loader.decode_preset_file(str(base_path))
                    if disable_clips:
                        s2_tree = _disable_s2_clips_in_tree(s2_tree)
                    s2_blob = serum2_preset_loader.convert_preset_tree(s2_tree)

                for v in views:
                    is_tweak = int(v.get("tweak", 0)) == 1
                    if source == "real":
                        if synth_kind == "serum2":
                            assert s2_tree is not None and s2_blob is not None
                            if is_tweak:
                                import serum2_preset_loader

                                tw_tree, applied, _ = build_s2_micro_tweak_tree(s2_tree, np_rng, (0.05, 0.08))
                                if not applied:
                                    continue
                                tw_blob = serum2_preset_loader.convert_preset_tree(tw_tree)
                                _load_s2_blob(sess, tw_blob, tmp_root)
                            else:
                                _load_s2_blob(sess, s2_blob, tmp_root)
                        else:
                            sess.load_preset(Path(req["base_preset_path"]))
                            if is_tweak and sess._mode == "dawdreamer_vst2":
                                ov, applied, _ = build_s1_micro_tweak_overrides(sess._synth, np_rng, (0.05, 0.08))
                                if not applied:
                                    continue
                                for k, val in ov.items():
                                    sess._synth.set_parameter(k, val)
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
                        _load_s2_blob(sess, s2_blob, tmp_root)
                    else:
                        raise ValueError(f"Unknown source: {source}")

                    if "events" in v and v["events"]:
                        evs = [tuple(e) for e in v["events"]]
                        raw = render_events(sess, evs, float(v["total_dur"]))
                    else:
                        raw = sess.render_note(int(v["note"]), float(v["length"]), TAIL_SEC, int(v["velocity"]))

                    max_sec = float(v.get("max_sec", MAX_CLIP_SEC))
                    try:
                        mid_c, side_c = onset_align_stereo_clip(raw, sample_rate, max_sec=max_sec)
                    except SilentRenderError:
                        continue

                    rms = float(np.sqrt(np.mean(mid_c.astype(np.float32) ** 2)))
                    side_rms = float(np.sqrt(np.mean(side_c.astype(np.float32) ** 2)))
                    meta_v = {k: val for k, val in v.items() if k != "events"}
                    meta_v["rms"] = round(rms, 6)
                    meta_v["side_rms"] = round(side_rms, 6)
                    mid_clips.append(mid_c)
                    side_clips.append(side_c)
                    kept_views.append(meta_v)

                if len(mid_clips) < MIN_VIEWS_PER_PRESET:
                    print(
                        WORKER_PREFIX
                        + json.dumps(
                            {
                                "event": "result",
                                "preset_id": preset_id,
                                "ok": False,
                                "error": f"Too few non-silent views ({len(mid_clips)}/{len(views)})",
                            }
                        ),
                        flush=True,
                    )
                    continue

                kept_rgs = [int(kv["repeat_group"]) for kv in kept_views]
                if kept_rgs.count(0) < 2:
                    for kv in kept_views:
                        if kv["repeat_group"] == 0:
                            kv["repeat_group"] = -1

                offsets = np.zeros(len(mid_clips) + 1, dtype=np.int64)
                pos = 0
                for i, c in enumerate(mid_clips):
                    pos += c.size
                    offsets[i + 1] = pos

                audio_flat = np.concatenate(mid_clips).astype(np.float16)
                side_flat = np.concatenate(side_clips).astype(np.float16)

                fd, npz_name = tempfile.mkstemp(prefix="item_", suffix=".npz", dir=str(tmp_root))
                os.close(fd)
                with open(npz_name, "wb") as f:
                    np.savez(f, audio_flat=audio_flat, side_flat=side_flat, offsets=offsets)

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

    def __init__(self, synth_kind: str, plugin_path: Path, sample_rate: int, tmp_dir: Path, disable_s2_clips: bool = True) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = plugin_path
        self.sample_rate = sample_rate
        self.tmp_dir = tmp_dir
        self.disable_s2_clips = disable_s2_clips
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
                "1" if self.disable_s2_clips else "0",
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
    midi_split_path: Path,
    real_limit: int | None,
    mutated_s1: int,
    mutated_s2: int,
    random_s1: int,
    views: int,
    seed: int,
    include_arps: bool,
    domain_filter: str = "all",
    add_tweak_view: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic list of rendering jobs with strict zero-leakage split & MIDI rules."""
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    presets_dict: dict[str, dict[str, Any]] = splits_data["presets"]
    train_midi = _load_train_midi_bank(midi_split_path)
    rng = random.Random(seed)

    real_records = list(presets_dict.values())
    if domain_filter != "all":
        norm_dom = "complex_v2" if domain_filter == "complex_new" else domain_filter
        real_records = [r for r in real_records if r.get("domain", "core") in (domain_filter, norm_dom)]
    if not include_arps:
        real_records = [r for r in real_records if not r.get("is_arp", False)]

    if real_limit is not None:
        if real_limit <= 0:
            real_records = []
        elif real_limit < len(real_records):
            # Stratified across (domain, split, synth) so dry runs cover all domains & splits
            buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
            for r in real_records:
                buckets[(str(r.get("domain", "core")), r["split"], r["synth"])].append(r)
            for lst in buckets.values():
                rng.shuffle(lst)
            keys = sorted(buckets.keys())
            picked: list[dict[str, Any]] = []
            while len(picked) < real_limit and any(buckets[k] for k in keys):
                for k in keys:
                    if buckets[k] and len(picked) < real_limit:
                        picked.append(buckets[k].pop())
            real_records = picked

    jobs: list[dict[str, Any]] = []
    for i, rec in enumerate(real_records):
        pid = f"real:{rec['preset_path']}"
        prng = random.Random(f"{seed}:real:{rec['preset_path']}")
        is_mono = _is_mono_record(rec)
        rec_full = {**rec, "source": "real", "is_mono": is_mono}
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
                "category": str(rec.get("category", "other")),
                "is_arp": bool(rec.get("is_arp", False)),
                "is_bass": bool(rec.get("is_bass", False)),
                "is_mono": is_mono,
                "s2_tags": rec.get("s2_tags", []),
                "group_id": int(rec.get("group_id", i)),
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views_v3(views, rec_full, train_midi, prng, add_tweak_view=add_tweak_view),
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
                "domain": "synthetic",
                "pack_id": "synthetic/mutated_s1",
                "synth": "serum1",
                "preset_name": f"{base['preset_name']}__mut{i:05d}",
                "base_preset_path": base["preset_path"],
                "category": str(base.get("category", "other")),
                "is_arp": False,
                "is_bass": bool(base.get("is_bass", False)),
                "is_mono": _is_mono_record(base),
                "s2_tags": [],
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views_v3(views, {**base, "source": "mutated_s1"}, train_midi, prng, add_tweak_view=False),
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
                "domain": "synthetic",
                "pack_id": "synthetic/mutated_s2",
                "synth": "serum2",
                "preset_name": f"{base['preset_name']}__mut2_{i:05d}",
                "base_preset_path": base["preset_path"],
                "category": str(base.get("category", "other")),
                "is_arp": False,
                "is_bass": bool(base.get("is_bass", False)),
                "is_mono": _is_mono_record(base),
                "s2_tags": base.get("s2_tags", []),
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views_v3(views, {**base, "source": "mutated_s2"}, train_midi, prng, add_tweak_view=False),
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
                "category": "bass" if is_bass_rand else "other",
                "is_arp": False,
                "is_bass": is_bass_rand,
                "is_mono": is_bass_rand,
                "s2_tags": [],
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views(views, is_bass_rand, prng),
            }
        )

    return jobs


def scan_existing_shards(out_dir: Path, prefix: str = "shard_") -> tuple[set[str], int]:
    """Return (completed_preset_ids, next_shard_index) and clean orphaned .tmp files."""
    if not out_dir.is_dir():
        return set(), 0

    for tmp in out_dir.glob("*.tmp"):
        tmp.unlink(missing_ok=True)

    done_ids: set[str] = set()
    max_idx = -1
    for jp in sorted(out_dir.glob(f"{prefix}*.json")):
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        stem_tail = jp.stem[len(prefix) :]
        if not stem_tail.isdigit():
            continue
        try:
            idx_num = int(stem_tail)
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
    mid_clips: list[np.ndarray],
    side_clips: list[np.ndarray],
    meta_rows: list[dict[str, Any]],
    prefix: str = "shard_",
) -> tuple[Path, Path]:
    """Atomically write shard_XXXXX.npz (audio_flat=Mid, side_flat=Side, offsets) + shard_XXXXX.json."""
    offsets = np.zeros(len(mid_clips) + 1, dtype=np.int64)
    pos = 0
    for i, c in enumerate(mid_clips):
        pos += c.size
        offsets[i + 1] = pos
    audio_flat = np.concatenate(mid_clips).astype(np.float16) if mid_clips else np.zeros(0, dtype=np.float16)
    side_flat = np.concatenate(side_clips).astype(np.float16) if side_clips else np.zeros(0, dtype=np.float16)

    stem = f"{prefix}{shard_idx:05d}"
    npz_tmp = out_dir / f"{stem}.npz.tmp"
    json_tmp = out_dir / f"{stem}.json.tmp"
    npz_final = out_dir / f"{stem}.npz"
    json_final = out_dir / f"{stem}.json"

    with open(npz_tmp, "wb") as f:
        np.savez(f, audio_flat=audio_flat, side_flat=side_flat, offsets=offsets)
    json_tmp.write_text(json.dumps(meta_rows), encoding="utf-8")

    os.replace(npz_tmp, npz_final)
    os.replace(json_tmp, json_final)
    return npz_final, json_final


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        dis_clips = int(sys.argv[6]) if len(sys.argv) >= 7 else 1
        return _worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], disable_s2_clips=dis_clips)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset_v3")
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--midi-split", type=Path, default=DEFAULT_MIDI_SPLIT_PATH)
    ap.add_argument("--domain", choices=("all", "core", "complex_v2", "complex_new", "new_v3"), default="all")
    ap.add_argument("--real-limit", type=int, default=None, help="Limit number of real presets (default: all).")
    ap.add_argument("--mutated-s1", type=int, default=0, help="Disabled by default in v3 (use targeted mutants).")
    ap.add_argument("--mutated-s2", type=int, default=0, help="Disabled by default in v3 (use targeted mutants).")
    ap.add_argument("--random-s1", type=int, default=0, help="Permanently disabled by default in v3.")
    ap.add_argument("--views", type=int, default=12, help="Standard views per preset (7 single + 2 chord + 3 phrase).")
    ap.add_argument("--no-tweak-view", action="store_true", help="Disable extra view 13 micro-tweak positive on train presets.")
    ap.add_argument("--keep-s2-clips", action="store_true", help="Do not disable Serum 2 ClipPlayer0 during render.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel render worker processes.")
    ap.add_argument("--shard-size", type=int, default=100, help="Completed presets per shard.")
    ap.add_argument("--timeout-sec", type=float, default=120.0, help="Timeout per preset (all views combined).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-arps", action="store_true", help="Include arp/seq presets (default: exclude, matching v2).")
    args = ap.parse_args()

    print(
        f"Training data policy: real presets by default "
        f"(mutated_s1={args.mutated_s1}, mutated_s2={args.mutated_s2}, random_s1={args.random_s1}, "
        f"tweak_view={not args.no_tweak_view}, disable_s2_clips={not args.keep_s2_clips}, arps={args.include_arps}).",
        flush=True,
    )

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
        midi_split_path=args.midi_split,
        real_limit=args.real_limit,
        mutated_s1=args.mutated_s1,
        mutated_s2=args.mutated_s2,
        random_s1=args.random_s1,
        views=args.views,
        seed=args.seed,
        include_arps=args.include_arps,
        domain_filter=args.domain,
        add_tweak_view=not args.no_tweak_view,
    )
    pending_jobs = [j for j in all_jobs if j["preset_id"] not in done_ids]

    print(
        f"Dataset plan: total={len(all_jobs)} presets, already_done={len(done_ids)}, pending={len(pending_jobs)}, "
        f"views={args.views}{'+1 tweak(train)' if not args.no_tweak_view else ''}, workers={args.workers}, out={out_dir}",
        flush=True,
    )
    if not pending_jobs:
        print("Nothing pending; dataset is already complete.", flush=True)
        return 0

    _keep_awake(True)
    try:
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
        buf_mid: list[np.ndarray] = []
        buf_side: list[np.ndarray] = []
        buf_meta: list[dict[str, Any]] = []
        buf_presets = 0
        shard_counter = next_shard_idx
        stats: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"ok": 0, "fail": 0, "views": 0})
        t0 = time.monotonic()

        def _flush_locked(force: bool = False) -> None:
            nonlocal buf_mid, buf_side, buf_meta, buf_presets, shard_counter
            if not buf_meta or (not force and buf_presets < args.shard_size):
                return
            npz_p, _ = write_shard(out_dir, shard_counter, buf_mid, buf_side, buf_meta)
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
            buf_mid = []
            buf_side = []
            buf_meta = []
            buf_presets = 0

        def _worker_thread(synth_kind: str, worker_idx: int) -> None:
            nonlocal buf_presets
            plugin_path = plugins[synth_kind]
            assert plugin_path is not None
            try:
                wp = WorkerProcess(
                    synth_kind,
                    plugin_path,
                    cfg.sample_rate,
                    tmp_dir,
                    disable_s2_clips=not args.keep_s2_clips,
                )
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
                        print(f"[worker {synth_kind}#{worker_idx}] fatal error: {exc}", file=sys.stderr, flush=True)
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
                            side_f = np.asarray(d["side_flat"], dtype=np.float16)
                            offs = np.asarray(d["offsets"], dtype=np.int64)
                        item_mid = [flat[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
                        item_side = [side_f[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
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
                                "category": job.get("category", "other"),
                                "is_arp": job["is_arp"],
                                "is_bass": job["is_bass"],
                                "is_mono": job.get("is_mono", False),
                                "s2_tags": job.get("s2_tags", []),
                                "group_id": job["group_id"],
                                "view_type": kv.get("view_type", "single"),
                                "tweak": int(kv.get("tweak", 0)),
                                "note": int(kv["note"]),
                                "notes": kv.get("notes", [int(kv["note"])]),
                                "velocity": int(kv["velocity"]),
                                "length": float(kv["length"]),
                                "bpm": kv.get("bpm"),
                                "pattern_source": kv.get("pattern_source", "single_note"),
                                "repeat_group": int(kv["repeat_group"]),
                                "rms": float(kv["rms"]),
                                "side_rms": float(kv.get("side_rms", 0.0)),
                            }
                        )

                    with shard_lock:
                        buf_mid.extend(item_mid)
                        buf_side.extend(item_side)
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
    finally:
        _keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
