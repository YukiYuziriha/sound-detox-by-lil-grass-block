"""MIDI parsing, layer extraction, procedural pattern generation, and split management for v3."""

from __future__ import annotations

import json
import random
import re
import statistics
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MIDI_ROOT = PROJECT_ROOT / "data" / "train" / "midi patterns"
DEFAULT_MIDI_SPLIT_PATH = PROJECT_ROOT / "data" / "train" / "midi_split.json"

_BPM_RE = re.compile(r"(?:^|[\s_\-])(\d{2,3})\s*bpm(?:$|[\s_\-.])", re.IGNORECASE)

# Event tuple: (midi_note, velocity, start_time, duration) — in beats or seconds depending on helper.
MidiEvent = tuple[int, int, float, float]


def parse_filename_bpm(path: Path) -> float | None:
    m = _BPM_RE.search(path.stem)
    if not m:
        return None
    bpm = float(int(m.group(1)))
    return bpm if 50.0 <= bpm <= 220.0 else None


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_beats(path: Path) -> tuple[list[MidiEvent], float | None, float | None]:
    """Parse a Standard MIDI File into beat-normalized events [(note, vel, start_beat, dur_beats), ...].

    Returns (events, filename_bpm, meta_bpm).
    """
    raw = path.read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError(f"Invalid MIDI header in {path}")
    hdr_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        # SMPTE timecode fallback
        tpqn = 480.0
    else:
        tpqn = float(max(1, division))

    pos = 8 + hdr_len
    events: list[MidiEvent] = []
    meta_bpm: float | None = None

    for _ in range(n_tracks):
        if pos + 8 > len(raw):
            break
        if raw[pos : pos + 4] != b"MTrk":
            # Skip unexpected chunk
            clen = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
            pos += 8 + clen
            continue
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        trk_end = min(len(raw), pos + 8 + trk_len)
        p = pos + 8
        tick = 0
        running_status = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

        while p < trk_end:
            delta, p = _read_vlq(raw, p)
            tick += delta
            if p >= trk_end:
                break
            b = raw[p]
            if b == 0xFF:
                p += 1
                if p >= trk_end:
                    break
                meta_type = raw[p]
                p += 1
                mlen, p = _read_vlq(raw, p)
                mdata = raw[p : p + mlen]
                p += mlen
                if meta_type == 0x51 and len(mdata) == 3 and meta_bpm is None:
                    us_per_qn = int.from_bytes(mdata, "big")
                    if us_per_qn > 0:
                        meta_bpm = round(60_000_000.0 / us_per_qn, 2)
                elif meta_type == 0x2F:
                    break
                continue
            if b in (0xF0, 0xF7):
                p += 1
                slen, p = _read_vlq(raw, p)
                p += slen
                continue

            if b & 0x80:
                status = b
                running_status = status
                p += 1
            else:
                status = running_status

            msg_type = status & 0xF0
            ch = status & 0x0F
            if msg_type in (0xC0, 0xD0):
                p += 1
                continue
            if p + 1 >= trk_end:
                break
            d1 = raw[p]
            d2 = raw[p + 1]
            p += 2

            if msg_type == 0x90 and d2 > 0:
                active[(ch, d1)].append((tick, d2))
            elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                stack = active.get((ch, d1))
                if stack:
                    st_tick, vel = stack.pop(0)
                    dur_beats = max(1.0 / 32.0, (tick - st_tick) / tpqn)
                    events.append((int(d1), int(vel), st_tick / tpqn, dur_beats))

        # Close any dangling notes
        end_beat = max(1.0, tick / tpqn)
        for (_ch, note), stack in active.items():
            for st_tick, vel in stack:
                dur_beats = max(0.25, end_beat - st_tick / tpqn)
                events.append((int(note), int(vel), st_tick / tpqn, dur_beats))

        pos = trk_end

    events.sort(key=lambda e: (e[2], e[0]))
    return events, parse_filename_bpm(path), meta_bpm


def max_polyphony(events: Iterable[MidiEvent], tol: float = 0.02) -> int:
    """Compute maximum simultaneous sounding notes."""
    pts: list[tuple[float, int]] = []
    for _n, _v, st, dur in events:
        if dur <= tol:
            continue
        pts.append((st, 1))
        pts.append((max(st + tol, st + dur - tol * 0.5), -1))
    pts.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    best = 0
    for _, d in pts:
        cur += d
        if cur > best:
            best = cur
    return best


def _group_onsets(events: list[MidiEvent], window: float = 0.04) -> list[list[MidiEvent]]:
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (e[2], e[0]))
    groups: list[list[MidiEvent]] = [[ordered[0]]]
    for ev in ordered[1:]:
        if ev[2] - groups[-1][0][2] <= window:
            groups[-1].append(ev)
        else:
            groups.append([ev])
    return groups


def extract_bottom_voice(events: list[MidiEvent]) -> list[MidiEvent]:
    """Extract monophonic bass/bottom voice from a full arrangement."""
    groups = _group_onsets(events)
    out: list[MidiEvent] = []
    for gi, grp in enumerate(groups):
        ev = min(grp, key=lambda e: e[0])
        st = ev[2]
        dur = ev[3]
        if gi + 1 < len(groups):
            next_st = groups[gi + 1][0][2]
            dur = min(dur, max(0.06, next_st - st - 0.01))
        out.append((ev[0], ev[1], st, dur))
    return out


def extract_top_voice(events: list[MidiEvent]) -> list[MidiEvent]:
    """Extract monophonic skyline/melody voice from a full arrangement."""
    groups = _group_onsets(events)
    out: list[MidiEvent] = []
    for gi, grp in enumerate(groups):
        ev = max(grp, key=lambda e: e[0])
        st = ev[2]
        dur = ev[3]
        if gi + 1 < len(groups):
            next_st = groups[gi + 1][0][2]
            dur = min(dur, max(0.06, next_st - st - 0.01))
        out.append((ev[0], ev[1], st, dur))
    return out


def extract_middle_block(events: list[MidiEvent], min_voices: int = 2, max_voices: int = 4) -> list[MidiEvent]:
    """Extract 2-4 note chord block by stripping lowest bass voice (and excess inner voices)."""
    groups = _group_onsets(events)
    out: list[MidiEvent] = []
    for grp in groups:
        uniq_by_pitch: dict[int, MidiEvent] = {}
        for ev in grp:
            if ev[0] not in uniq_by_pitch:
                uniq_by_pitch[ev[0]] = ev
        ordered = sorted(uniq_by_pitch.values(), key=lambda e: e[0])
        if len(ordered) >= 3:
            # Drop bottom bass note
            ordered = ordered[1:]
        if len(ordered) > max_voices:
            # Keep bottom of chord + top + evenly spaced inner
            keep_idx = np.linspace(0, len(ordered) - 1, max_voices).round().astype(int).tolist()
            ordered = [ordered[i] for i in sorted(set(keep_idx))]
        if len(ordered) >= min_voices:
            out.extend(ordered)
    if not out and events:
        return cap_polyphony(events, max_voices=max_voices)
    return sorted(out, key=lambda e: (e[2], e[0]))


def cap_polyphony(events: list[MidiEvent], max_voices: int = 6) -> list[MidiEvent]:
    """Cap simultaneous polyphony at each onset cluster to max_voices by dropping inner voices."""
    groups = _group_onsets(events)
    out: list[MidiEvent] = []
    for grp in groups:
        uniq: dict[int, MidiEvent] = {}
        for ev in grp:
            if ev[0] not in uniq:
                uniq[ev[0]] = ev
        ordered = sorted(uniq.values(), key=lambda e: e[0])
        if len(ordered) > max_voices:
            picks = np.linspace(0, len(ordered) - 1, max_voices).round().astype(int).tolist()
            ordered = [ordered[i] for i in sorted(set(picks))]
        out.extend(ordered)
    return sorted(out, key=lambda e: (e[2], e[0]))


def slice_beat_events(
    events: list[MidiEvent],
    n_bars: float,
    rng: random.Random,
    beats_per_bar: float = 4.0,
) -> list[MidiEvent]:
    """Pick an onset-aligned 1-2 bar slice shifted to start at beat 0."""
    if not events:
        return []
    win_beats = max(2.0, n_bars * beats_per_bar)
    ordered = sorted(events, key=lambda e: (e[2], e[0]))
    onsets = sorted({round(e[2], 4) for e in ordered})
    max_t = max(e[2] + e[3] for e in ordered)
    valid_starts = [t for t in onsets if (max_t - t) >= min(2.0, win_beats * 0.5)]
    st0 = rng.choice(valid_starts or [onsets[0]])
    sliced: list[MidiEvent] = []
    for n, v, st, dur in ordered:
        if st < st0 - 1e-4 or st >= st0 + win_beats - 1e-4:
            continue
        rel_st = max(0.0, st - st0)
        rel_dur = min(dur, win_beats - rel_st)
        if rel_dur >= 0.05:
            sliced.append((n, v, rel_st, rel_dur))
    return sliced or [(ordered[0][0], ordered[0][1], 0.0, min(ordered[0][3], win_beats))]


def transpose_to_register(
    events: list[MidiEvent],
    low_min: int,
    low_max: int,
    rng: random.Random,
) -> list[MidiEvent]:
    """Shift events by octaves (plus small semitone offset) so lowest note lands in [low_min, low_max]."""
    if not events:
        return []
    min_note = min(e[0] for e in events)
    target_low = rng.randint(low_min, low_max)
    # Prefer octave shift first, then fine semitone adjustment
    shift = target_low - min_note
    out: list[MidiEvent] = []
    for n, v, st, dur in events:
        nn = max(21, min(92, n + shift))
        out.append((nn, v, st, dur))
    return out


def beats_to_seconds(events: list[MidiEvent], bpm: float) -> tuple[list[tuple[int, int, float, float]], float]:
    """Convert beat-timed events to seconds at `bpm`, returning (sec_events, total_dur_sec)."""
    spb = 60.0 / float(bpm)
    out: list[tuple[int, int, float, float]] = []
    end_sec = 0.0
    for n, v, st_b, dur_b in events:
        st_s = round(st_b * spb, 4)
        dur_s = round(max(0.04, dur_b * spb), 4)
        out.append((int(n), int(v), st_s, dur_s))
        end_sec = max(end_sec, st_s + dur_s)
    return out, round(end_sec + 0.35, 3)


def generate_procedural_mono(
    pattern_style: str,
    register_range: tuple[int, int],
    bpm: float,
    rng: random.Random,
    n_bars: int = 2,
) -> tuple[list[tuple[int, int, float, float]], float, str]:
    """Generate procedural monophonic rhythmic pattern (offbeat, 8ths, 16ths, gated, repeated, legato)."""
    root = rng.randint(register_range[0], register_range[1])
    base_vel = rng.randint(78, 122)
    intervals = [0, 0, 2, 3, 5, 7, 10, 12]
    beat_events: list[MidiEvent] = []
    total_beats = float(n_bars * 4)

    if pattern_style == "offbeat":
        step = 0.5
        t = 0.5
        while t < total_beats - 0.1:
            n = max(21, min(90, root + (0 if rng.random() < 0.65 else rng.choice([0, 3, 5, 7, 12]))))
            vel = max(60, min(127, base_vel + rng.randint(-12, 8)))
            beat_events.append((n, vel, t, rng.uniform(0.32, 0.46)))
            t += 1.0
    elif pattern_style == "straight_8ths":
        t = 0.0
        while t < total_beats - 0.1:
            if rng.random() < 0.88:
                n = max(21, min(90, root + (0 if rng.random() < 0.55 else rng.choice(intervals))))
                vel = max(60, min(127, base_vel + rng.randint(-15, 10)))
                beat_events.append((n, vel, t, rng.uniform(0.30, 0.45)))
            t += 0.5
    elif pattern_style == "straight_16ths":
        t = 0.0
        while t < total_beats - 0.05:
            if rng.random() < 0.72:
                n = max(21, min(90, root + (0 if rng.random() < 0.60 else rng.choice([0, 2, 3, 5, 7]))))
                vel = max(55, min(127, base_vel + rng.randint(-18, 10)))
                beat_events.append((n, vel, t, rng.uniform(0.14, 0.22)))
            t += 0.25
    elif pattern_style == "gated":
        t = 0.0
        while t < total_beats - 0.1:
            step = rng.choice([0.25, 0.5])
            if rng.random() < 0.75:
                n = max(21, min(90, root + (0 if rng.random() < 0.75 else rng.choice([0, 3, 7, 12]))))
                vel = max(65, min(127, base_vel + rng.randint(-10, 10)))
                beat_events.append((n, vel, t, step * rng.uniform(0.45, 0.70)))
            t += step
    elif pattern_style == "repeated_note":
        t = 0.0
        while t < total_beats - 0.1:
            step = rng.choice([0.5, 0.5, 0.75, 0.25])
            vel = max(65, min(127, base_vel + rng.randint(-12, 10)))
            beat_events.append((root, vel, t, min(step * 0.85, total_beats - t)))
            t += step
    else:  # legato_glide
        t = 0.0
        cur_n = root
        while t < total_beats - 0.2:
            step = rng.choice([0.75, 1.0, 1.5])
            overlap = rng.uniform(0.04, 0.12)
            vel = max(65, min(127, base_vel + rng.randint(-10, 8)))
            beat_events.append((cur_n, vel, t, min(step + overlap, total_beats - t)))
            t += step
            cur_n = max(21, min(90, root + rng.choice([-2, 0, 2, 3, 5, 7, 12])))

    if not beat_events:
        beat_events = [(root, base_vel, 0.0, 1.0)]
    sec_events, total_dur = beats_to_seconds(beat_events, bpm)
    return sec_events, total_dur, f"procedural:{pattern_style}"


def generate_procedural_chord(
    rng: random.Random,
    register_range: tuple[int, int] = (45, 72),
    polyphony: int | None = None,
    voicing: str | None = None,
    strum: bool | None = None,
) -> tuple[list[tuple[int, int, float, float]], float, dict[str, Any]]:
    """Generate a 2/3/4-note chord event list with close/wide and block/strummed voicings."""
    poly = polyphony or rng.choice([2, 3, 3, 4])
    voicing_mode = voicing or rng.choice(["close", "wide"])
    is_strum = strum if strum is not None else (rng.random() < 0.35)
    base = rng.randint(register_range[0], register_range[1])
    vel = rng.randint(72, 124)
    dur = round(rng.uniform(0.75, 1.80), 2)

    if poly == 2:
        intervals = rng.choice([[0, 7], [0, 12], [0, 3], [0, 4], [0, 5], [0, 10]])
    elif poly == 3:
        intervals = rng.choice([[0, 4, 7], [0, 3, 7], [0, 5, 7], [0, 2, 7], [0, 7, 12]])
    else:
        intervals = rng.choice([[0, 4, 7, 11], [0, 3, 7, 10], [0, 4, 7, 10], [0, 3, 7, 12], [0, 5, 7, 12]])

    notes = [base + off for off in intervals]
    if voicing_mode == "wide" and len(notes) >= 3:
        # Drop-2 / open spread
        notes[1] += 12
        if len(notes) == 4 and rng.random() < 0.5:
            notes[3] += 12
        notes.sort()
    notes = [max(24, min(90, n)) for n in notes]

    events: list[tuple[int, int, float, float]] = []
    strum_step = round(rng.uniform(0.012, 0.032), 4) if is_strum else 0.0
    for idx, n in enumerate(notes):
        st = round(idx * strum_step, 4)
        nv = max(55, min(127, vel + rng.randint(-8, 6)))
        events.append((n, nv, st, dur))

    total_dur = round(dur + len(notes) * strum_step + 0.45, 3)
    meta = {"polyphony": len(notes), "voicing": voicing_mode, "strummed": bool(is_strum), "notes": notes}
    return events, total_dur, meta


def render_events(sess: Any, events: list[tuple[int, int, float, float]], total_dur: float) -> np.ndarray:
    """Render arbitrary list of (midi_note, velocity, start_sec, dur_sec) events on BatchHostSession."""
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


def audit_and_split_midi(
    midi_root: Path = DEFAULT_MIDI_ROOT,
    out_path: Path = DEFAULT_MIDI_SPLIT_PATH,
    seed: int = 202603,
    eval_frac: float = 0.20,
    min_eval_per_folder: int = 4,
) -> dict[str, Any]:
    """Scan MIDI pattern subfolders, compute stats, and freeze deterministic train/eval split."""
    if not midi_root.is_dir():
        raise FileNotFoundError(f"MIDI patterns directory not found: {midi_root}")

    rng = random.Random(seed)
    subfolders: dict[str, Any] = {}

    for sub in sorted([d for d in midi_root.iterdir() if d.is_dir()], key=lambda d: d.name.lower()):
        files = sorted([p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in (".mid", ".midi")])
        file_infos: list[dict[str, Any]] = []
        lows: list[int] = []
        all_notes: list[int] = []
        polys: list[int] = []
        durs_beats: list[float] = []
        bpm_count = 0

        for f in files:
            evs, fn_bpm, meta_bpm = parse_midi_beats(f)
            if not evs:
                continue
            notes = [e[0] for e in evs]
            poly = max_polyphony(evs)
            med_dur = statistics.median([e[3] for e in evs])
            lows.append(min(notes))
            all_notes.extend(notes)
            polys.append(poly)
            durs_beats.append(med_dur)
            if fn_bpm is not None:
                bpm_count += 1
            file_infos.append(
                {
                    "rel_path": f.relative_to(midi_root).as_posix(),
                    "n_notes": len(evs),
                    "min_note": min(notes),
                    "max_note": max(notes),
                    "max_polyphony": poly,
                    "med_dur_beats": round(med_dur, 3),
                    "filename_bpm": fn_bpm,
                    "meta_bpm": meta_bpm,
                }
            )

        idxs = list(range(len(file_infos)))
        rng.shuffle(idxs)
        n_eval = min(len(idxs), max(min_eval_per_folder, int(round(len(idxs) * eval_frac))))
        eval_set = set(idxs[:n_eval])
        train_files = [file_infos[i] for i in range(len(file_infos)) if i not in eval_set]
        eval_files = [file_infos[i] for i in range(len(file_infos)) if i in eval_set]

        # Assert zero overlap
        train_rel = {r["rel_path"] for r in train_files}
        eval_rel = {r["rel_path"] for r in eval_files}
        assert not (train_rel & eval_rel), f"MIDI split leakage in {sub.name}"

        subfolders[sub.name] = {
            "total_files": len(file_infos),
            "train_count": len(train_files),
            "eval_count": len(eval_files),
            "register_min": min(all_notes) if all_notes else 0,
            "register_max": max(all_notes) if all_notes else 0,
            "median_lowest_note": int(statistics.median(lows)) if lows else 0,
            "max_polyphony": max(polys) if polys else 0,
            "median_polyphony": int(statistics.median(polys)) if polys else 0,
            "median_note_beats": round(float(statistics.median(durs_beats)), 3) if durs_beats else 0.0,
            "files_with_bpm_name": bpm_count,
            "train": train_files,
            "eval": eval_files,
        }

    payload = {
        "midi_root": str(midi_root),
        "seed": seed,
        "eval_frac": eval_frac,
        "min_eval_per_folder": min_eval_per_folder,
        "subfolders": subfolders,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = audit_and_split_midi()
    print(f"MIDI audit saved to {DEFAULT_MIDI_SPLIT_PATH}:")
    for name, st in res["subfolders"].items():
        print(
            f"  {name:10s}: total={st['total_files']:2d} (train={st['train_count']:2d}, eval={st['eval_count']:2d}) | "
            f"MIDI {st['register_min']}..{st['register_max']} (med_low={st['median_lowest_note']}) | "
            f"poly max={st['max_polyphony']} med={st['median_polyphony']} | "
            f"med_beats={st['median_note_beats']:.2f} | bpm_names={st['files_with_bpm_name']}"
        )
