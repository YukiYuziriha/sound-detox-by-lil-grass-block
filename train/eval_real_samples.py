"""Evaluate Serum Finder matching on the user's real-world samples in data/eval/real_samples/.

Supports:
- Dynamic manifest generation from `info about samples.txt` (`--parse-manifest`)
- Baseline / live index evaluation (`.venv\\Scripts\\python.exe -m train.eval_real_samples`)
- Trained TimbreEncoder checkpoint evaluation (`.venv-train\\Scripts\\python.exe -m train.eval_real_samples --ckpt ...`)
- Exported ONNX evaluation against a dataset directory (`--onnx ... --dataset-dir ...`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from src import features as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_SAMPLES_DIR = PROJECT_ROOT / "data" / "eval" / "real_samples"
SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"

_ARP_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(arp|arps|arpeggio|arpeggiator|seq|sequence|sequences)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
)

# Known typos / naming differences between free-form `info about samples.txt` and disk files
_NAME_ALIASES: dict[str, str] = {
    "jd - just dance": "LD - Just Dance",
    "pad & gliding vox": "PAD - Gliding Vox",
    "pluck - witches": "PLUCK - Witches",
    "tsp_s2ph_lead_hype]": "TSP_S2PH_Lead_hype",
    "[am] legendary synth upd 23.02.2025 1": "[AM] Legendary Synth UPD 03.02.2025 1",
    "ba - reese`s pieces": "BA - Reese's Pieces",
    "lite cruel breeze": "Cruel Breeze",
}

_CYRILLIC_TO_LATIN_NOTE = str.maketrans({"С": "C", "с": "c", "А": "A", "а": "a", "В": "B", "Е": "E", "е": "e"})

# Legacy hardcoded fallback when manifest.json / info about samples.txt are unavailable
SAMPLE_SPECS: list[tuple[str, str, str, str]] = [
    ("1.wav", "[AM] Legendary Brass UPD 03.02.2025 2", "reese", "note F"),
    ("2.wav", "PD - Detuned & Sad ", "pad", "note D#"),
    ("3.wav", "LD - Just Dance", "lead", "note E (txt: JD - Just Dance)"),
    ("4.wav", "PLUCK - Witches", "lead", "note A (2 octaves)"),
    ("5.wav", "SYNTH - Balloon Animals", "bass", "note F#"),
    ("6.wav", "MO_TB_BS_Dust_Rigs", "bass", "note D"),
    ("7.wav", "TSP_S2PH_Lead_hype", "lead", "note C#"),
    ("8 v1 note c.wav", "[AM] Legendary Synth UPD 03.02.2025 1", "lead", "note C (txt: UPD 23.02.2025 1)"),
    ("8 v2 note b.wav", "[AM] Legendary Synth UPD 03.02.2025 1", "lead", "note B (txt: UPD 23.02.2025 1)"),
    ("9.wav", "PAD - Gliding Vox", "pad", "note C (txt: PAD & Gliding Vox)"),
    ("10.wav", "BASS - Neurotech", "bass", "note C"),
    ("11.wav", "[AM] Legendary key 1", "synth/lead", "note D#"),
    ("12.wav", "[AM] Legendary Pluck 13", "pluck", "note F#"),
    ("13.wav", "[AM] Legendary OtherBass UPD 03.02.2025 6", "bass", "note F#"),
    ("14.wav", "[AM] Legendary OtherBass UPD 03.02.2025 8", "bass", "note F#"),
    ("15.wav", "GT - Bright and Shiny", "guitar", "note A#"),
    ("16.wav", "VO - Choir Stabs", "vox", "note F#"),
    ("17.wav", "BA - Reese's Pieces", "reese", "note C"),
    ("18 v1 note D.wav", "LD - Classy Fella", "lead", "note D"),
    ("18 v2 note C#.wav", "LD - Classy Fella", "lead", "note C#"),
    ("19.wav", "[AM] Legendary Key upd 20.01.2025 2", "lead", "note C"),
    ("20.wav", "CHRD - Got The Loot", "chords", "note G"),
]

SAMPLE_SPECS_V2_EXTRA: list[tuple[str, str, str, str]] = [
    ("21.wav", "Cruel Breeze", "bass", "note F (IBENJI PRIVATE PACK 6)"),
    ("22.wav", "NEURO JUNKY 2", "bass", "note F"),
    ("23.wav", "XLNT-BS SUSTAIN Muncher", "bass", "note D#"),
    ("24.wav", "tp_osdb_bass_sub_classic", "bass", "note D"),
    ("25.wav", "Bass_Titties", "bass", "note F"),
    ("26.wav", "TP_TKSDN_Bass_Voice_Bass_B", "bass", "note B"),
    ("27.wav", "Saucy Snake", "bass", "note E"),
    ("28.wav", "Rasp Sway", "bass", "note A"),
    ("29.wav", "FRENKIE", "bass", "note D#"),
    ("30.wav", "INSTRUMENT - Marimba", "marimba", "note A"),
    ("31.wav", "RKU_S2B1_bass_lead_foghorn_crown", "bass", "note D"),
    ("32.wav", "RKU_S2B3_bass_lead_crunch_", "bass", "note E"),
    ("33.wav", "XLNT-FX Getting Hot Take Your Pants Off", "bass", "note B"),
    ("34.wav", "BS - DONT B SQUARE 2", "bass", "note C#"),
    ("35.wav", "LD - ACID 303", "lead", "note G"),
    ("36.wav", "SUB - Harmonix", "bass", "note F#"),
    ("37.wav", "MOSQUITO", "bass", "note C"),
    ("38.wav", "RKU_S2B2_bass_lead_quatro", "bass", "note D"),
    ("39.wav", "RKU_S2B2_bass_lead_sub_cronchy", "bass", "note G"),
    ("40.wav", "Bass_Taiko", "bass", "note F"),
    ("41.wav", "Bass_Sussy_Yai", "bass", "note E"),
    ("42.wav", "808 - Blown Out", "bass", "note C"),
    ("43.wav", "KEYS - Acoustic Piano", "piano", "note C"),
]

SAMPLE_SPECS_45: list[tuple[str, str, str, str]] = SAMPLE_SPECS + SAMPLE_SPECS_V2_EXTRA

SAMPLE8_CANDIDATES = (
    "[AM] Legendary Synth UPD 03.02.2025 1",
    "[AM] Legendary Synth UPD 10.02.2025 1",
    "[AM] Legendary Synth UPD 27.01.2025 1",
)

_ENTRY_HDR_RE = re.compile(r"^(\d+(?:\s*v\d+)?)\s*:\s*(.+)$", re.IGNORECASE)
_NOTE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-G][#b]?\d?)(?![A-Za-z0-9#b])")


def _is_arp_preset(item: dict[str, Any]) -> bool:
    if item.get("is_arp"):
        return True
    name = str(item.get("preset_name", ""))
    path_str = str(item.get("preset_path", ""))
    if _ARP_PATTERN.search(name):
        return True
    return any(_ARP_PATTERN.search(part) for part in Path(path_str).parts)


def _resolve_index_dir() -> Path:
    env_dir = os.getenv("SERUM_INDEX_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cfg_path = PROJECT_ROOT / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if raw.get("index_dir"):
            return Path(raw["index_dir"]).expanduser().resolve()
    return PROJECT_ROOT / "data" / "index"


def _load_splits_by_path(samples_dir: Path) -> dict[str, dict[str, Any]]:
    """Load split assignments from splits.json, falling back to manifest.json when data/train is absent."""
    if SPLITS_PATH.is_file():
        return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["presets"]
    manifest_path = samples_dir / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            str(Path(it["preset_path"]).resolve()): {"split": it.get("split", "unknown"), "domain": it.get("domain", "core")}
            for it in data.get("items", [])
            if it.get("preset_path")
        }
    return {}


def _norm_note_text(raw: str) -> str:
    return raw.translate(_CYRILLIC_TO_LATIN_NOTE).strip()


def _parse_notes_list(raw: str) -> list[str]:
    clean = _norm_note_text(raw)
    # Remove parenthetical comments before token extraction if primary note precedes '('
    head = clean.split("(", 1)[0].strip()
    tokens = _NOTE_TOKEN_RE.findall(head)
    if not tokens:
        tokens = _NOTE_TOKEN_RE.findall(clean)
    return tokens


def _parse_yes_no(val: str) -> bool:
    return val.strip().lower() in ("yes", "true", "1", "y", "да")


def parse_info_about_samples(txt_path: Path) -> list[dict[str, Any]]:
    """Parse free-form `info about samples.txt` entries dynamically."""
    if not txt_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for raw_line in txt_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _ENTRY_HDR_RE.match(line)
        if m:
            if cur is not None:
                entries.append(cur)
            cur = {
                "entry_id": re.sub(r"\s+", " ", m.group(1).strip().lower()),
                "kind": m.group(2).strip().lower(),
                "pack_hint": "",
                "preset_name": "",
                "note_raw": "",
                "type": "single",
                "notes": [],
                "bpm": None,
                "drums": False,
                "fx": False,
            }
            continue
        if cur is None:
            continue

        if ":" in line:
            key, val = line.split(":", 1)
            kl = key.strip().lower()
            v = val.strip()
            if kl in ("presets pack", "preset pack", "pack"):
                cur["pack_hint"] = v
            elif kl in ("presets name", "preset name", "name"):
                cur["preset_name"] = v
            elif kl == "note":
                cur["note_raw"] = _norm_note_text(v)
                if not cur["notes"]:
                    cur["notes"] = _parse_notes_list(v)
            elif kl == "notes":
                cur["note_raw"] = _norm_note_text(v)
                cur["notes"] = _parse_notes_list(v)
            elif kl == "type":
                t = v.lower()
                cur["type"] = t if t in ("single", "chord", "loop") else "single"
            elif kl == "bpm":
                try:
                    cur["bpm"] = float(v)
                except ValueError:
                    pass
            elif kl == "drums":
                cur["drums"] = _parse_yes_no(v)
            elif kl == "fx":
                cur["fx"] = _parse_yes_no(v)

    if cur is not None:
        entries.append(cur)
    return entries


def _match_wavs_to_entries(samples_dir: Path, entries: list[dict[str, Any]]) -> list[tuple[Path, dict[str, Any]]]:
    """Associate every .wav file in samples_dir with its parsed entry (supporting v1/v2 variants)."""
    by_id: dict[str, dict[str, Any]] = {e["entry_id"]: e for e in entries}
    by_num: dict[str, dict[str, Any]] = {}
    for e in entries:
        num = e["entry_id"].split()[0]
        by_num.setdefault(num, e)

    wavs = sorted(samples_dir.glob("*.wav"), key=lambda p: (int(m.group(1)) if (m := re.match(r"^(\d+)", p.stem)) else 999999, p.name.lower()))
    matched: list[tuple[Path, dict[str, Any]]] = []
    for wp in wavs:
        stem = wp.stem.strip()
        m_var = re.match(r"^(\d+)\s*(v\d+)\b(.*)$", stem, re.IGNORECASE)
        m_num = re.match(r"^(\d+)\b(.*)$", stem)
        entry: dict[str, Any] | None = None
        note_override: list[str] = []
        if m_var:
            eid = f"{m_var.group(1)} {m_var.group(2).lower()}"
            entry = by_id.get(eid) or by_num.get(m_var.group(1))
            tail = m_var.group(3)
            m_fn_note = re.search(r"\bnote\s+([A-Ga-g][#b]?\d?)", tail, re.IGNORECASE)
            if m_fn_note:
                note_override = [_norm_note_text(m_fn_note.group(1)).upper()]
        elif m_num:
            entry = by_id.get(m_num.group(1)) or by_num.get(m_num.group(1))

        if entry is None:
            print(f"  [unresolved sample entry] No text entry matched WAV: {wp.name}", file=sys.stderr)
            continue

        row = dict(entry)
        if note_override:
            row["notes"] = note_override
            row["note_raw"] = f"note {note_override[0]}"
        matched.append((wp, row))
    return matched


def _report_bucket(item: dict[str, Any]) -> str:
    t = str(item.get("type", "single"))
    drums = bool(item.get("drums", False))
    fx = bool(item.get("fx", False))
    if t == "loop" and drums:
        return "loop+drums"
    if t == "loop":
        return "loop"
    if t == "chord":
        return "chord"
    if fx:
        return "fx"
    return "single"


def build_manifest_from_txt(
    samples_dir: Path = REAL_SAMPLES_DIR,
    splits_path: Path = SPLITS_PATH,
    metadata_path: Path | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Re-parse info about samples.txt, resolve every WAV against splits.json, and write manifest.json."""
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits file: {splits_path}")
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    presets_by_path: dict[str, dict[str, Any]] = splits_data["presets"]
    all_recs = list(presets_by_path.values())

    # Optional live metadata lookup for exact group_id continuity
    meta_gid_by_norm: dict[str, int] = {}
    if metadata_path is not None and metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        for idx, p in enumerate(meta.get("presets", [])):
            norm = os.path.normcase(str(Path(str(p["preset_path"])).resolve()))
            meta_gid_by_norm[norm] = int(p.get("group_id", idx))

    by_exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lower: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_recs:
        pn = str(rec.get("preset_name", ""))
        by_exact[pn].append(rec)
        by_lower[pn.strip().lower()].append(rec)
        clean = pn.replace("`", "'").strip().lower()
        by_clean[clean].append(rec)

    entries = parse_info_about_samples(samples_dir / "info about samples.txt")
    wav_pairs = _match_wavs_to_entries(samples_dir, entries)

    items: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []

    for wp, entry in wav_pairs:
        raw_name = str(entry["preset_name"]).strip()
        cand_name = _NAME_ALIASES.get(raw_name.lower(), raw_name)
        matches = (
            by_exact.get(cand_name)
            or by_lower.get(cand_name.lower())
            or by_clean.get(cand_name.replace("`", "'").lower())
        )
        if not matches:
            # Fuzzy fallback: remove punctuation/spaces
            slug = re.sub(r"[^a-z0-9]+", "", cand_name.lower())
            matches = [r for r in all_recs if re.sub(r"[^a-z0-9]+", "", str(r.get("preset_name", "")).lower()) == slug]

        if not matches:
            unresolved.append({"file": wp.name, "preset_name": raw_name, "pack_hint": entry["pack_hint"]})
            print(f"  [unresolved] {wp.name}: preset {raw_name!r} (pack={entry['pack_hint']!r})", file=sys.stderr)
            continue

        chosen = matches[0]
        hint = str(entry.get("pack_hint") or "").strip()
        if not hint and wp.name == "21.wav":
            hint = "IBENJI PRIVATE PACK 6"
        if hint and len(matches) > 1:
            hint_norm = re.sub(r"\s+", " ", hint.replace("\\", "/").lower()).strip()
            # Try full normalized hint, then leaf segment (handles S1/S2 folder moves)
            hinted = [
                m for m in matches
                if hint_norm in re.sub(r"\s+", " ", str(m["preset_path"]).replace("\\", "/").lower())
            ]
            if not hinted:
                leaf = hint_norm.split("/")[-1].strip()
                hinted = [
                    m for m in matches
                    if leaf in re.sub(r"\s+", " ", str(m["preset_path"]).replace("\\", "/").lower())
                ]
            if hinted:
                chosen = hinted[0]
                if len(hinted) > 1:
                    ambiguous.append({"file": wp.name, "preset_name": raw_name, "n_matches": len(hinted), "chosen": chosen["preset_path"]})
            else:
                ambiguous.append({"file": wp.name, "preset_name": raw_name, "n_matches": len(matches), "note": "pack_hint_miss", "chosen": chosen["preset_path"]})
        elif len(matches) > 1:
            ambiguous.append({"file": wp.name, "preset_name": raw_name, "n_matches": len(matches), "chosen": chosen["preset_path"]})

        norm_chosen = os.path.normcase(str(Path(chosen["preset_path"]).resolve()))
        gid = meta_gid_by_norm.get(norm_chosen, int(chosen.get("group_id", 0)))
        s2_tags = chosen.get("s2_tags", [])
        item = {
            "file": wp.name,
            "entry_id": entry["entry_id"],
            "preset_path": chosen["preset_path"],
            "preset_name": chosen["preset_name"],
            "synth": chosen["synth"],
            "split": chosen["split"],
            "domain": chosen.get("domain", "core"),
            "pack_id": chosen.get("pack_id", ""),
            "group_id": gid,
            "kind": entry["kind"],
            "type": entry["type"],
            "notes": entry["notes"],
            "note_raw": entry["note_raw"],
            "bpm": entry["bpm"],
            "drums": bool(entry["drums"]),
            "fx": bool(entry["fx"]),
            "report_bucket": _report_bucket(entry),
            "is_clip_tagged": "Clip" in s2_tags,
            "s2_tags": s2_tags,
        }
        items.append(item)

    payload = {
        "source_txt": str(samples_dir / "info about samples.txt"),
        "splits_file": str(splits_path),
        "total_wavs": len(list(samples_dir.glob("*.wav"))),
        "resolved_count": len(items),
        "unresolved": unresolved,
        "ambiguous": ambiguous,
        "items": items,
    }
    if save:
        manifest_path = samples_dir / "manifest.json"
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Saved manifest ({len(items)}/{payload['total_wavs']} resolved, "
            f"unresolved={len(unresolved)}, ambiguous={len(ambiguous)}) to {manifest_path}"
        )
    return payload


def resolve_manifest(
    samples_dir: Path,
    presets: list[dict[str, Any]],
    splits_by_path: dict[str, dict[str, Any]],
    specs: list[tuple[str, str, str, str]] | None = None,
    use_manifest_json: bool = True,
) -> list[dict[str, Any]]:
    """Resolve real_samples against indexed gallery metadata.json + manifest.json + splits.json."""
    by_norm_idx: dict[str, int] = {}
    by_name: dict[str, list[int]] = defaultdict(list)
    by_name_stripped: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(presets):
        pp = str(p.get("preset_path", ""))
        if pp:
            by_norm_idx[os.path.normcase(str(Path(pp).resolve()))] = idx
        raw_n = str(p.get("preset_name", ""))
        by_name[raw_n].append(idx)
        by_name_stripped[raw_n.strip().lower()].append(idx)

    manifest_path = samples_dir / "manifest.json"
    if use_manifest_json and specs is None and manifest_path.is_file():
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        items: list[dict[str, Any]] = []
        for it in mdata.get("items", []):
            fpath = samples_dir / it["file"]
            if not fpath.is_file():
                continue
            rp = str(Path(it["preset_path"]).resolve())
            norm = os.path.normcase(rp)
            pidx = by_norm_idx.get(norm)
            if pidx is None:
                cands = by_name.get(it["preset_name"]) or by_name_stripped.get(it["preset_name"].strip().lower())
                pidx = cands[0] if cands else None
            if pidx is None:
                continue
            p = presets[pidx]
            sp_entry = splits_by_path.get(rp)
            if sp_entry is None:
                rp_low = rp.lower()
                sp_entry = next((v for k, v in splits_by_path.items() if k.lower() == rp_low), {})
            sp = sp_entry.get("split", it.get("split", p.get("split", "unknown")))
            dom = sp_entry.get("domain", it.get("domain", p.get("domain", "core")))
            items.append(
                {
                    **it,
                    "preset_path": p["preset_path"],
                    "preset_name": p["preset_name"],
                    "synth": p.get("synth", it.get("synth", "serum1")),
                    "split": sp,
                    "domain": dom,
                    "group_id": int(p.get("group_id", pidx)),
                    "report_bucket": it.get("report_bucket", _report_bucket(it)),
                }
            )
        if items:
            return items

    active_specs = SAMPLE_SPECS if specs is None else specs
    items = []
    for fname, preset_name, kind, note_desc in active_specs:
        fpath = samples_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing real sample file: {fpath}")
        matches = (
            by_name.get(preset_name)
            or by_name.get(preset_name.strip())
            or by_name_stripped.get(preset_name.strip().lower())
        )
        if not matches:
            raise KeyError(f"Preset not found in gallery: {preset_name!r} (for {fname})")
        pidx = matches[0]
        if fname == "21.wav" and len(matches) > 1:
            hinted = [m for m in matches if "ibenji private pack 6" in str(presets[m].get("preset_path", "")).lower()]
            if hinted:
                pidx = hinted[0]
        p = presets[pidx]
        rp = str(Path(p["preset_path"]).resolve())
        sp_entry = splits_by_path.get(rp)
        if sp_entry is None:
            rp_low = rp.lower()
            sp_entry = next((v for k, v in splits_by_path.items() if k.lower() == rp_low), {})
        sp = sp_entry.get("split", p.get("split", "unknown"))
        dom = sp_entry.get("domain", p.get("domain", "core"))
        items.append(
            {
                "file": fname,
                "preset_path": p["preset_path"],
                "preset_name": p["preset_name"],
                "synth": p.get("synth", "serum1"),
                "split": sp,
                "domain": dom,
                "group_id": int(p.get("group_id", pidx)),
                "kind": kind,
                "type": "single",
                "notes": note_desc,
                "report_bucket": "single",
            }
        )
    return items


def _truncate_active_audio(y: np.ndarray, sr: int, max_sec: float) -> np.ndarray:
    """Slice `max_sec` seconds starting just before audio onset (-40 dB), with a 3 ms cosine fade-out."""
    arr = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return arr[: int(round(max_sec * sr))]
    above = np.flatnonzero(np.abs(arr / peak) > 10.0 ** (-40.0 / 20.0))
    start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))
    n_keep = max(1, int(round(max_sec * sr)))
    seg = arr[start : start + n_keep].copy()
    fade = min(int(0.003 * sr), seg.size // 4)
    if fade > 1:
        seg[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
    return seg


def _group_rank(
    scores_pool: np.ndarray,
    pool_gids: np.ndarray,
    target_gid: int,
) -> tuple[int, int, str]:
    """Return (group_rank, best_preset_idx_in_pool, best_group_score)."""
    unique_gids, inv_idx = np.unique(pool_gids, return_inverse=True)
    g_scores = np.full(unique_gids.size, -np.inf, dtype=np.float32)
    np.maximum.at(g_scores, inv_idx, scores_pool)
    matches = np.flatnonzero(unique_gids == target_gid)
    if matches.size == 0:
        return -1, int(np.argmax(scores_pool)), f"{float(np.max(scores_pool)):.4f}"
    own = g_scores[int(matches[0])]
    rank = 1 + int((g_scores > own).sum())
    return rank, int(np.argmax(scores_pool)), f"{own:.4f}"


def _summary(ranks: list[int]) -> str:
    if not ranks:
        return "n=0"
    r = np.asarray(ranks, dtype=np.int64)
    return (
        f"n={r.size:2d}  T1={np.mean(r == 1):5.1%}  T5={np.mean(r <= 5):5.1%}  "
        f"T7={np.mean(r <= 7):5.1%}  med={int(np.median(r))}"
    )


def _print_full_summary(rows_out: list[dict[str, Any]], rank_key: str, header: str) -> dict[str, Any]:
    all_r = [int(r[rank_key]) for r in rows_out]
    in_r = [int(r[rank_key]) for r in rows_out if r["split"] == "train"]
    ho_r = [int(r[rank_key]) for r in rows_out if r["split"] in ("val", "test")]
    print(f"\n{header}:")
    print(f"  Overall         : {_summary(all_r)}")
    print(f"  In-dist (train) : {_summary(in_r)}")
    print(f"  Held-out (v+t)  : {_summary(ho_r)}")
    for dom in ("core", "complex_v2", "new_v3"):
        dr = [int(r[rank_key]) for r in rows_out if r.get("domain") == dom]
        if dr:
            print(f"  Domain {dom:10s}: {_summary(dr)}")
    buckets: dict[str, list[int]] = defaultdict(list)
    for r in rows_out:
        buckets[str(r.get("report_bucket", "single"))].append(int(r[rank_key]))
    for b in ("single", "chord", "loop", "loop+drums", "fx"):
        if buckets[b]:
            print(f"  Type {b:12s}: {_summary(buckets[b])}")
    r_arr = np.asarray(all_r, dtype=np.int64) if all_r else np.zeros(0, dtype=np.int64)
    return {
        "n": len(all_r),
        "top1": float(np.mean(r_arr == 1)) if r_arr.size else 0.0,
        "top5": float(np.mean(r_arr <= 5)) if r_arr.size else 0.0,
        "top7": float(np.mean(r_arr <= 7)) if r_arr.size else 0.0,
        "median_rank": int(np.median(r_arr)) if r_arr.size else 0,
        "train_n": len(in_r),
        "held_out_n": len(ho_r),
    }


def _select_specs(args: argparse.Namespace) -> list[tuple[str, str, str, str]] | None:
    if args.suite == "all":
        return None
    if args.suite == "22":
        return SAMPLE_SPECS
    return SAMPLE_SPECS_45


def _run_baseline(args: argparse.Namespace) -> int:
    from config import load_config
    from src.search import PresetSearchEngine

    cfg = load_config()
    engine = PresetSearchEngine(cfg)
    engine.reload_if_needed()
    if engine._fingerprints is None:
        raise RuntimeError("Index not loaded; run indexer first.")

    presets = engine._presets
    splits_by_path = _load_splits_by_path(args.samples_dir)
    specs = _select_specs(args)
    items = resolve_manifest(args.samples_dir, presets, splits_by_path, specs=specs)

    valid = np.asarray([i for i, p in enumerate(presets) if not _is_arp_preset(p)], dtype=np.int64)
    pool_gids = (
        engine._group_ids[valid]
        if engine._group_ids.size == len(presets)
        else np.arange(valid.size, dtype=np.int64)
    )
    name_to_gid = {p["preset_name"]: int(p.get("group_id", i)) for i, p in enumerate(presets)}

    results_rows: list[dict[str, Any]] = []
    clap_vecs: list[np.ndarray] = []
    clap_files: list[str] = []

    trunc_tag = f", truncate={args.truncate_sec:.2f}s" if args.truncate_sec else ""
    print(f"\nEvaluating {len(items)} real samples (suite={args.suite}{trunc_tag}) against {valid.size} non-arp presets (live v{F.FEATURE_VERSION}):")
    print(f"{'File':20s} | {'Target':38s} | {'S':2s} | {'Split':5s} | {'Rank':>5s} | {'Score':>6s} | Top-1 Prediction")
    print("-" * 125)

    for it in items:
        qpath = args.samples_dir / it["file"]
        if args.truncate_sec:
            import tempfile
            import soundfile as sf

            y_full = F.load_mono(qpath, sr=F.FEATURE_SR)
            y_short = _truncate_active_audio(y_full, F.FEATURE_SR, float(args.truncate_sec))
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                sf.write(str(tmp_path), y_short, F.FEATURE_SR)
                scores = engine.score_all(tmp_path)
                scores_pool = scores[valid]
                if args.cache_clap:
                    cq = engine.embedder.embed_file(tmp_path, apply_dereverb=False).astype(np.float32)
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            scores = engine.score_all(qpath)
            scores_pool = scores[valid]
            if args.cache_clap:
                cq = engine.embedder.embed_file(qpath, apply_dereverb=False).astype(np.float32)
        rank, best_loc, own_sc = _group_rank(scores_pool, pool_gids, it["group_id"])
        best_item = presets[int(valid[best_loc])]
        row = {
            **it,
            "rank": rank,
            "target_score": float(own_sc),
            "top1_pred": best_item["preset_name"],
            "top1_score": float(scores_pool[best_loc]),
        }
        results_rows.append(row)
        print(
            f"{it['file']:20s} | {it['preset_name'][:38]:38s} | {'S2' if it['synth']=='serum2' else 'S1'} | "
            f"{it['split']:5s} | {rank:5d} | {float(own_sc):6.4f} | {best_item['preset_name']} ({float(scores_pool[best_loc]):.4f})"
        )

        if args.cache_clap:
            clap_vecs.append(cq)
            clap_files.append(it["file"])

        if it["file"].startswith("8 "):
            alt_ranks = []
            for cname in SAMPLE8_CANDIDATES:
                cgid = name_to_gid.get(cname)
                if cgid is not None:
                    cr, _, cs = _group_rank(scores_pool, pool_gids, cgid)
                    alt_ranks.append(f"{cname}: rank={cr} ({cs})")
            print(f"   -> Sample 8 candidate check: {' | '.join(alt_ranks)}")

    if args.cache_clap and clap_vecs:
        cache_path = args.samples_dir / "clap_cache.npz"
        np.savez(
            cache_path,
            clap_model=np.array(cfg.clap_model),
            files=np.array(clap_files),
            embeddings=np.stack(clap_vecs).astype(np.float32),
        )
        print(f"\nSaved CLAP cache ({len(clap_files)} embeddings) to {cache_path}")

    summary_stats = _print_full_summary(results_rows, "rank", f"Summary (live v{F.FEATURE_VERSION}, suite={args.suite}{trunc_tag})")

    if args.json:
        payload = {
            **summary_stats,
            "pool_size": int(valid.size),
            "in_dist": [r["rank"] for r in results_rows if r["split"] == "train"],
            "held_out": [r["rank"] for r in results_rows if r["split"] in ("val", "test")],
            "samples": results_rows,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _run_ckpt(args: argparse.Namespace) -> int:
    import statistics
    import torch

    from src.preprocess import clean_query_for_matching, weighted_segment_aggregate
    from train.dataset import EvalClipDataset, ShardAudioIndex
    from train.eval_model import _aggregate_anchor_scores, _select_anchor_views
    from train.features_aug import SR, AudioFrontend, align_and_pad_clip
    from train.model import TimbreEncoder

    index_dir = _resolve_index_dir()
    raw_meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    presets = raw_meta["presets"]
    fp_mat = np.load(str(index_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    clap_mat = np.load(str(index_dir / "clap.npy")).astype(np.float32)
    a2p_fp = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
    splits_by_path = _load_splits_by_path(args.samples_dir)

    items = resolve_manifest(args.samples_dir, presets, splits_by_path, specs=_select_specs(args))
    valid = np.asarray([i for i, p in enumerate(presets) if not _is_arp_preset(p)], dtype=np.int64)
    pool_gids = np.asarray([int(presets[i].get("group_id", i)) for i in valid.tolist()], dtype=np.int64)

    clap_by_file: dict[str, np.ndarray] = {}
    clap_cache_path = args.samples_dir / "clap_cache.npz"
    if clap_cache_path.is_file():
        with np.load(clap_cache_path, allow_pickle=False) as c:
            for fn, vec in zip(c["files"].tolist(), c["embeddings"]):
                clap_by_file[str(fn)] = np.asarray(vec, dtype=np.float32)

    fp_slots = np.zeros(a2p_fp.size, dtype=np.int64)
    seen = np.zeros(len(presets), dtype=np.int64)
    for idx, pidx in enumerate(a2p_fp.tolist()):
        fp_slots[idx] = seen[pidx]
        seen[pidx] += 1
    fp_max_anchors = int(seen.max()) if seen.size else 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(args.ckpt), map_location=device, weights_only=False)
    mcfg = ckpt["config"]
    frontend = AudioFrontend(
        feature_type=mcfg["feature_type"],
        use_pitch_channel=bool(mcfg.get("use_pitch_channel", False)),
    ).to(device).eval()
    encoder = TimbreEncoder(
        in_ch=int(mcfg["in_ch"]),
        base_ch=int(mcfg["base_ch"]),
        emb_dim=int(mcfg["emb_dim"]),
        pool=str(mcfg["pool"]),
        dropout=0.0,
    ).to(device).eval()
    encoder.load_state_dict(ckpt["model_state"])

    real_idx = ShardAudioIndex(args.dataset_dir, splits={"train", "val", "test"}, sources={"real"}, preload_ram=True)
    gallery_pairs: list[tuple[int, int]] = []
    g_a2p: list[int] = []
    g_slots: list[int] = []
    covered_valid = 0
    for orig_i in valid.tolist():
        ds_pidx = real_idx.path_to_preset_idx.get(presets[orig_i]["preset_path"])
        if ds_pidx is None:
            continue
        covered_valid += 1
        picked = _select_anchor_views(real_idx.presets[ds_pidx]["view_indices"], real_idx.views, args.anchors)
        for s_i, vi in enumerate(picked):
            gallery_pairs.append((ds_pidx, vi))
            g_a2p.append(orig_i)
            g_slots.append(s_i)

    ds_gal = EvalClipDataset(real_idx, gallery_pairs)
    gal_vecs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ds_gal), 256):
            wavs = torch.stack([ds_gal[j][0] for j in range(start, min(len(ds_gal), start + 256))], dim=0).to(device)
            gal_vecs_list.append(encoder(frontend(wavs)).cpu().numpy())
    gal_vecs = np.vstack(gal_vecs_list).astype(np.float32) if gal_vecs_list else np.zeros((0, mcfg["emb_dim"]), dtype=np.float32)
    g_a2p_arr = np.asarray(g_a2p, dtype=np.int64)
    g_slots_arr = np.asarray(g_slots, dtype=np.int64)

    print(
        f"\nEvaluating {len(items)} real samples with {args.ckpt.name} "
        f"(gallery={covered_valid}/{valid.size} presets, anchors={args.anchors}, preprocess={args.use_preprocess}):"
    )
    print(f"{'File':20s} | {'Target':34s} | {'Split':5s} | {'Base':>4s} | {'Mod':>4s} | {'Blend':>5s} | Blend Top-1")
    print("-" * 115)

    rows_out: list[dict[str, Any]] = []
    prep_ms: list[float] = []

    for it in items:
        qpath = args.samples_dir / it["file"]
        y, _ = librosa.load(str(qpath), sr=SR, mono=True)
        y_arr = np.asarray(y, dtype=np.float32)

        if args.use_preprocess:
            segs, diag = clean_query_for_matching(y_arr, sr=SR)
            weights = diag["weights"]
            drum_w = float(diag["drum_weight"])
            prep_ms.append(float(diag["elapsed_ms"]))
        else:
            segs = [y_arr]
            weights = [1.0]
            drum_w = 0.0

        seg_clips = [align_and_pad_clip(s) for s in segs]
        with torch.no_grad():
            wav_t = torch.from_numpy(np.stack(seg_clips)).to(device)
            seg_embs = encoder(frontend(wav_t)).cpu().numpy()

        m_per_seg = []
        for q_emb in seg_embs:
            m_anc = gal_vecs @ q_emb
            m_s, _ = _aggregate_anchor_scores(m_anc, g_a2p_arr, g_slots_arr, len(presets), args.anchors, tau=0.05)
            m_per_seg.append(m_s)
        m_preset = weighted_segment_aggregate(m_per_seg, weights)

        fp_per_seg = []
        best_slot = np.zeros(len(presets), dtype=np.int64)
        for idx_s, s in enumerate(segs):
            q_fp = F.query_fingerprints(s)
            fp_anc = (fp_mat @ q_fp.T).max(axis=1)
            fp_s, bs = _aggregate_anchor_scores(fp_anc, a2p_fp, fp_slots, len(presets), fp_max_anchors, tau=0.05)
            fp_per_seg.append(fp_s)
            if idx_s == 0:
                best_slot = bs
        fp_preset = weighted_segment_aggregate(fp_per_seg, weights)

        top_fp = np.argpartition(-fp_preset, min(5, fp_preset.size) - 1)[: min(5, fp_preset.size)]
        med_slot = float(np.median(best_slot[top_fp]))
        alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))
        cw_q = 0.08 + alpha * (0.30 - 0.08)

        c_q = clap_by_file.get(it["file"])
        c_preset = (clap_mat @ c_q) if c_q is not None else np.zeros(len(presets), dtype=np.float32)

        w_fp_eff = float(args.w_fp) * (1.0 - 0.65 * drum_w)
        base_sc = (fp_preset + cw_q * c_preset) / (1.0 + cw_q)
        blend_sc = m_preset + w_fp_eff * fp_preset + args.w_clap_scale * cw_q * c_preset

        rb, _, _ = _group_rank(base_sc[valid], pool_gids, it["group_id"])
        rm, _, _ = _group_rank(m_preset[valid], pool_gids, it["group_id"])
        rbl, best_loc, _ = _group_rank(blend_sc[valid], pool_gids, it["group_id"])
        pred_name = presets[int(valid[best_loc])]["preset_name"]

        rows_out.append({**it, "rank_base": rb, "rank_model": rm, "rank_blend": rbl, "blend_top1": pred_name})
        print(
            f"{it['file']:20s} | {it['preset_name'][:34]:34s} | {it['split']:5s} | "
            f"{rb:4d} | {rm:4d} | {rbl:5d} | {pred_name}"
        )

    med_prep = statistics.median(prep_ms) if prep_ms else 0.0
    _print_full_summary(rows_out, "rank_base", f"Baseline (prep median={med_prep:.1f}ms)" if args.use_preprocess else "Baseline")
    _print_full_summary(rows_out, "rank_model", "Model-only")
    _print_full_summary(rows_out, "rank_blend", "Blended")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"ckpt": str(args.ckpt), "samples": rows_out}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _run_onnx(args: argparse.Namespace) -> int:
    """Evaluate an ONNX timbre encoder (model-only) over all real presets in dataset_dir."""
    from src.preprocess import clean_query_for_matching, weighted_segment_aggregate
    from src.timbre import TIMBRE_SR, TimbreEmbedder
    from train.eval_complex import _aggregate_anchor_scores, _build_slots, _select_anchor_indices

    splits_by_path = _load_splits_by_path(args.samples_dir)
    if not splits_by_path:
        raise RuntimeError(f"Missing {SPLITS_PATH}; needed for --onnx dataset evaluation.")

    dataset_dir = Path(args.dataset_dir)
    by_preset_id: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    all_clips: list[np.ndarray] = []
    shard_jsons = sorted(dataset_dir.glob("shard_*.json"))
    print(f"Loading real views from {len(shard_jsons)} shards in {dataset_dir} ...", flush=True)
    for jp in shard_jsons:
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        rows = json.loads(jp.read_text(encoding="utf-8"))
        wanted = [(k, row) for k, row in enumerate(rows) if str(row.get("source", "")) == "real"]
        if not wanted:
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            for k, row in wanted:
                ci = len(all_clips)
                all_clips.append(flat[int(offs[k]) : int(offs[k + 1])].astype(np.float32))
                by_preset_id[str(row["preset_id"])].append((ci, row))

    presets: list[dict[str, Any]] = []
    gal_clips: list[np.ndarray] = []
    a2p_list: list[int] = []
    for _pid, entries in sorted(by_preset_id.items()):
        first = entries[0][1]
        p_idx = len(presets)
        pp = str(first.get("base_preset_path") or first.get("preset_path", ""))
        presets.append(
            {
                "preset_path": pp,
                "preset_name": first["preset_name"],
                "synth": first.get("synth", "serum1"),
                "split": first.get("split", "unknown"),
                "domain": first.get("domain", "core"),
                "is_arp": bool(first.get("is_arp", False)),
                "group_id": int(first.get("group_id", p_idx)),
            }
        )
        for ci in _select_anchor_indices(entries, args.anchors):
            gal_clips.append(all_clips[ci])
            a2p_list.append(p_idx)
    all_clips.clear()

    items = resolve_manifest(args.samples_dir, presets, splits_by_path, specs=_select_specs(args))
    valid = np.asarray([i for i, p in enumerate(presets) if not _is_arp_preset(p)], dtype=np.int64)
    pool_gids = np.asarray([int(presets[i].get("group_id", i)) for i in valid.tolist()], dtype=np.int64)

    embedder = TimbreEmbedder(model_path=args.onnx, threads=8)
    print(f"Embedding {len(gal_clips)} anchors across {len(presets)} presets with {args.onnx.name} ...", flush=True)
    emb_parts: list[np.ndarray] = []
    for s in range(0, len(gal_clips), 256):
        emb_parts.append(embedder.embed_waveforms(gal_clips[s : s + 256], batch_size=64).astype(np.float32))
    gal_vecs = np.vstack(emb_parts) if emb_parts else np.zeros((0, 0), dtype=np.float32)
    gal_clips.clear()
    a2p = np.asarray(a2p_list, dtype=np.int64)
    slots, max_anchors = _build_slots(a2p, len(presets))

    trunc_runs: list[float | None] = [args.truncate_sec]
    if args.also_short is not None and args.also_short != args.truncate_sec:
        trunc_runs.append(float(args.also_short))

    all_payloads: dict[str, Any] = {}
    for trunc_sec in trunc_runs:
        trunc_tag = f", truncate={trunc_sec:.2f}s" if trunc_sec else ""
        run_key = f"short_{int(round(trunc_sec * 1000))}ms" if trunc_sec else "full"
        print(
            f"\nEvaluating {len(items)} real samples (suite={args.suite}{trunc_tag}, model-only ONNX {args.onnx.name}) "
            f"against {valid.size} non-arp presets:"
        )
        print(f"{'File':20s} | {'Target':34s} | {'Dom':10s} | {'Split':5s} | {'Rank':>5s} | {'Score':>6s} | Top-1 Prediction")
        print("-" * 124)

        rows_out: list[dict[str, Any]] = []
        for it in items:
            qpath = args.samples_dir / it["file"]
            y, _ = librosa.load(str(qpath), sr=TIMBRE_SR, mono=True)
            y_arr = np.asarray(y, dtype=np.float32)
            if trunc_sec:
                y_arr = _truncate_active_audio(y_arr, TIMBRE_SR, float(trunc_sec))

            if args.use_preprocess:
                segs, diag = clean_query_for_matching(y_arr, sr=TIMBRE_SR)
                weights = diag["weights"]
            else:
                segs = [y_arr]
                weights = [1.0]

            seg_embs = embedder.embed_waveforms(segs, batch_size=max(1, len(segs)))
            m_per_seg = []
            for q_emb in seg_embs:
                m_anc = gal_vecs @ q_emb
                m_s, _ = _aggregate_anchor_scores(m_anc, a2p, slots, len(presets), max_anchors, tau=0.05)
                m_per_seg.append(m_s)
            m_preset = weighted_segment_aggregate(m_per_seg, weights)
            sc_pool = m_preset[valid]
            rk, best_loc, own_sc = _group_rank(sc_pool, pool_gids, it["group_id"])
            pred_name = presets[int(valid[best_loc])]["preset_name"]
            rows_out.append({**it, "rank": rk, "own_score": float(own_sc), "top1_pred": pred_name})
            print(
                f"{it['file']:20s} | {it['preset_name'][:34]:34s} | {str(it['domain'])[:10]:10s} | "
                f"{it['split']:5s} | {rk:5d} | {own_sc:>6s} | {pred_name}"
            )

        summary_stats = _print_full_summary(
            rows_out,
            "rank",
            f"Summary (ONNX {args.onnx.name}, suite={args.suite}{trunc_tag}, preprocess={args.use_preprocess})",
        )
        all_payloads[run_key] = {
            "onnx": str(args.onnx),
            "suite": str(args.suite),
            "truncate_sec": trunc_sec,
            "use_preprocess": bool(args.use_preprocess),
            "pool_size": int(valid.size),
            **summary_stats,
            "samples": rows_out,
        }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        out_obj = all_payloads[next(iter(all_payloads))] if len(all_payloads) == 1 else all_payloads
        args.json.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-dir", type=Path, default=REAL_SAMPLES_DIR)
    ap.add_argument("--splits", type=Path, default=SPLITS_PATH)
    ap.add_argument("--parse-manifest", action="store_true", help="Re-parse info about samples.txt and write manifest.json.")
    ap.add_argument("--save-manifest", action="store_true")
    ap.add_argument("--cache-clap", action="store_true", help="Save clap_cache.npz for fast .venv-train blending.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Evaluate a trained TimbreEncoder checkpoint.")
    ap.add_argument("--onnx", type=Path, default=None, help="Evaluate an exported ONNX encoder against dataset_dir.")
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--suite", choices=("all", "22", "45"), default="all")
    ap.add_argument("--truncate-sec", type=float, default=None, help="Trim query to first N seconds after onset.")
    ap.add_argument("--also-short", type=float, default=None, help="Also evaluate truncated to N seconds in the same ONNX gallery pass.")
    ap.add_argument("--anchors", type=int, default=10)
    ap.add_argument("--w-fp", type=float, default=0.5)
    ap.add_argument("--w-clap-scale", type=float, default=1.0)
    ap.add_argument("--use-preprocess", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if args.parse_manifest or args.save_manifest:
        idx_meta = _resolve_index_dir() / "metadata.json"
        build_manifest_from_txt(args.samples_dir, args.splits, metadata_path=idx_meta, save=True)
        if args.parse_manifest and args.ckpt is None and args.onnx is None and not args.cache_clap and args.json is None:
            return 0

    if args.onnx is not None:
        return _run_onnx(args)
    if args.ckpt is not None:
        return _run_ckpt(args)
    return _run_baseline(args)


if __name__ == "__main__":
    raise SystemExit(main())
