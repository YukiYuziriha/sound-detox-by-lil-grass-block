"""Evaluate Serum Finder matching on the user's real-world samples in data/eval/real_samples/."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT, load_config
from src.search import PresetSearchEngine, is_arp_preset

REAL_SAMPLES_DIR = PROJECT_ROOT / "data" / "eval" / "real_samples"
SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"

# Explicit mapping from real_samples/*.wav to (expected_preset_name, category_tag, notes)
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

SAMPLE8_CANDIDATES = (
    "[AM] Legendary Synth UPD 03.02.2025 1",
    "[AM] Legendary Synth UPD 10.02.2025 1",
    "[AM] Legendary Synth UPD 27.01.2025 1",
)


def resolve_manifest(
    samples_dir: Path,
    presets: list[dict[str, Any]],
    splits_by_path: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve SAMPLE_SPECS against indexed metadata.json and splits.json."""
    by_name: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(presets):
        by_name[str(p.get("preset_name", ""))].append(idx)

    items: list[dict[str, Any]] = []
    for fname, preset_name, kind, note_desc in SAMPLE_SPECS:
        fpath = samples_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing real sample file: {fpath}")
        matches = by_name.get(preset_name) or by_name.get(preset_name.strip())
        if not matches:
            raise KeyError(f"Preset not found in index metadata.json: {preset_name!r} (for {fname})")
        pidx = matches[0]
        p = presets[pidx]
        rp = str(Path(p["preset_path"]).resolve())
        sp = splits_by_path.get(rp, {}).get("split", "unknown")
        items.append(
            {
                "file": fname,
                "preset_path": p["preset_path"],
                "preset_name": p["preset_name"],
                "synth": p.get("synth", "serum1"),
                "split": sp,
                "group_id": int(p.get("group_id", pidx)),
                "kind": kind,
                "notes": note_desc,
            }
        )
    return items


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
        return -1, int(np.argmax(scores_pool)), float(np.max(scores_pool))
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


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-dir", type=Path, default=REAL_SAMPLES_DIR)
    ap.add_argument("--save-manifest", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config()
    engine = PresetSearchEngine(cfg)
    engine.reload_if_needed()
    if engine._fingerprints is None:
        raise RuntimeError("Index not loaded; run indexer first.")

    presets = engine._presets
    splits_by_path = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["presets"]
    items = resolve_manifest(args.samples_dir, presets, splits_by_path)

    if args.save_manifest:
        manifest_path = args.samples_dir / "manifest.json"
        manifest_path.write_text(json.dumps({"items": items}, indent=2), encoding="utf-8")
        print(f"Saved manifest ({len(items)} samples) to {manifest_path}")

    valid = np.asarray([i for i, p in enumerate(presets) if not is_arp_preset(p)], dtype=np.int64)
    pool_gids = (
        engine._group_ids[valid]
        if engine._group_ids.size == len(presets)
        else np.arange(valid.size, dtype=np.int64)
    )
    name_to_gid = {p["preset_name"]: int(p.get("group_id", i)) for i, p in enumerate(presets)}

    results_rows: list[dict[str, Any]] = []
    print(f"\nEvaluating {len(items)} real samples against {valid.size} non-arp presets:")
    print(f"{'File':20s} | {'Target':38s} | {'S':2s} | {'Split':5s} | {'Rank':>5s} | {'Score':>6s} | Top-1 Prediction")
    print("-" * 125)

    for it in items:
        qpath = args.samples_dir / it["file"]
        scores = engine.score_all(qpath)
        scores_pool = scores[valid]
        rank, best_loc, own_sc = _group_rank(scores_pool, pool_gids, it["group_id"])
        best_item = presets[int(valid[best_loc])]
        row = {**it, "rank": rank, "target_score": float(own_sc), "top1_pred": best_item["preset_name"], "top1_score": float(scores_pool[best_loc])}
        results_rows.append(row)
        print(
            f"{it['file']:20s} | {it['preset_name'][:38]:38s} | {'S2' if it['synth']=='serum2' else 'S1'} | "
            f"{it['split']:5s} | {rank:5d} | {float(own_sc):6.4f} | {best_item['preset_name']} ({float(scores_pool[best_loc]):.4f})"
        )

        if it["file"].startswith("8 "):
            alt_ranks = []
            for cname in SAMPLE8_CANDIDATES:
                cgid = name_to_gid.get(cname)
                if cgid is not None:
                    cr, _, cs = _group_rank(scores_pool, pool_gids, cgid)
                    alt_ranks.append(f"{cname}: rank={cr} ({cs})")
            print(f"   -> Sample 8 candidate check: {' | '.join(alt_ranks)}")

    all_ranks = [r["rank"] for r in results_rows]
    in_ranks = [r["rank"] for r in results_rows if r["split"] == "train"]
    ho_ranks = [r["rank"] for r in results_rows if r["split"] in ("val", "test")]
    print("\nSummary:")
    print(f"  Overall         : {_summary(all_ranks)}")
    print(f"  In-dist (train) : {_summary(in_ranks)}")
    print(f"  Held-out (v+t)  : {_summary(ho_ranks)}")

    if args.json:
        r_arr = np.asarray(all_ranks, dtype=np.int64)
        payload = {
            "n": len(results_rows),
            "top1": float(np.mean(r_arr == 1)),
            "top5": float(np.mean(r_arr <= 5)),
            "top7": float(np.mean(r_arr <= 7)),
            "median_rank": int(np.median(r_arr)),
            "in_dist": in_ranks,
            "held_out": ho_ranks,
            "samples": results_rows,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
