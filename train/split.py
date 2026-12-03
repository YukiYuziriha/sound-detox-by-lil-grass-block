"""Deterministic pack-level train/val/test split with zero pack, author, or duplicate leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.search import is_arp_preset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "index" / "metadata.json"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"

SERUM1_PRESETS_ROOT = Path(r"C:\Users\rando\Documents\Xfer\Serum Presets\Presets").resolve()
SERUM2_PRESETS_ROOT = Path(r"C:\Users\rando\Documents\Xfer\Serum 2 Presets\Presets").resolve()

# Held-out pack assignments (all other packs default to "train").
PACK_SPLIT_MAP: dict[str, str] = {
    # Train
    "S1/DefRock Sounds Suite Bundle": "train",
    "S2/! AMLegendary Serum Bank 10.02.2025": "train",
    "S1/default": "train",
    "S1/Neon Pop Serum Bank [Created by @beatsfez @iamsynthetic_]": "train",
    # Val (~15.8% total)
    "S2/Make Pop Music - Poptopia Presets": "val",
    "S1/@sunboy.ww @prodkrey - SOUL Serum Bank": "val",
    "S1/Splice": "val",
    "S2/Splice": "val",
    # Test (~18.7% total)
    "S2/Cymatics - Ultimate Serum Bank (VENOM)": "test",
    "S1/Cymatics - Titan Serum Expansion - Presets": "test",
}

# Serum 2 Factory is split by presetAuthor so no sound designer appears in two splits.
S2_FACTORY_VAL_AUTHORS = frozenset({"Splice", "SynthHacker", "Audiotent"})
S2_FACTORY_TEST_AUTHORS = frozenset({"CFA-Sound", "Level 8", "@mrbillstunes", "Caster"})

_BASS_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(bass|basses|sub|808|reese|reesebass|subbass|midbass)(?:$|[\s_\-/\\)\].0-9])",
    re.IGNORECASE,
)


def is_bass_preset(item: dict[str, Any]) -> bool:
    """Return True if a preset name or parent folder indicates a bass patch."""
    name = str(item.get("preset_name", ""))
    pp = Path(str(item.get("preset_path", "")))
    return bool(_BASS_PATTERN.search(name) or _BASS_PATTERN.search(pp.parent.name) or "Bass" in pp.parts)


def assign_random_split(patch_id: str) -> str:
    """Deterministically assign synthetic/random patches 80/10/10 across train/val/test."""
    bucket = int.from_bytes(hashlib.sha256(patch_id.encode("utf-8")).digest()[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _read_s2_author(preset_path: Path) -> str:
    """Decode presetAuthor from a .SerumPreset header."""
    import serum2_preset_loader

    hdr, _ = serum2_preset_loader.decode_preset_file(str(preset_path))
    author = str(hdr.get("presetAuthor") or "").strip() if isinstance(hdr, dict) else ""
    return author or "(unknown)"


def classify_preset(item: dict[str, Any]) -> tuple[str, str, str]:
    """Return (split, pack_id, author_key) for an indexed preset."""
    resolved = Path(str(item["preset_path"])).resolve()
    synth = str(item.get("synth", "serum1"))

    root_tag = ""
    rel: Path | None = None
    for tag, root in (("S1", SERUM1_PRESETS_ROOT), ("S2", SERUM2_PRESETS_ROOT)):
        try:
            rel = resolved.relative_to(root)
            root_tag = tag
            break
        except ValueError:
            continue

    if rel is None or not rel.parts:
        pack_id = f"{synth}/OTHER/{resolved.parent.name}"
        return "train", pack_id, f"pack:{pack_id}"

    top = rel.parts[0]
    base_pack = f"{root_tag}/{top}"

    if base_pack == "S2/Factory" and synth == "serum2":
        author = _read_s2_author(resolved)
        if author in S2_FACTORY_VAL_AUTHORS:
            split = "val"
        elif author in S2_FACTORY_TEST_AUTHORS:
            split = "test"
        else:
            split = "train"
        return split, f"S2/Factory/{author}", f"s2_author:{author.lower()}"

    if base_pack in PACK_SPLIT_MAP:
        split = PACK_SPLIT_MAP[base_pack]
    else:
        print(f"Warning: unknown preset pack {base_pack!r}, defaulting to 'train'", file=sys.stderr)
        split = "train"

    if top == "DefRock Sounds Suite Bundle" and len(rel.parts) > 2:
        pack_id = f"{root_tag}/DefRock/{rel.parts[1]}"
        # DefRock bundle packs share one vendor/bundle -> keep whole bundle in one split key.
        vendor_key = f"pack:{base_pack}"
    else:
        pack_id = base_pack
        vendor_key = f"pack:{base_pack}"

    return split, pack_id, vendor_key


def build_splits(
    metadata_path: Path = DEFAULT_METADATA_PATH,
    out_path: Path = DEFAULT_SPLITS_PATH,
) -> dict[str, Any]:
    """Generate pack-level splits, assert zero leakage, and write splits.json."""
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    presets: list[dict[str, Any]] = meta.get("presets", [])
    duplicate_groups: list[list[int]] = meta.get("duplicate_groups", [])

    by_path: dict[str, dict[str, Any]] = {}
    idx_records: list[dict[str, Any]] = []
    vendor_splits: dict[str, set[str]] = defaultdict(set)
    pack_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"split": "", "synth": Counter(), "total": 0, "non_arp": 0, "bass": 0}
    )

    for idx, item in enumerate(presets):
        resolved_str = str(Path(str(item["preset_path"])).resolve())
        split, pack_id, vendor_key = classify_preset(item)
        arp = is_arp_preset(item)
        bass = (not arp) and is_bass_preset(item)
        synth = str(item.get("synth", "serum1"))
        gid = int(item.get("group_id", idx))

        rec = {
            "index": idx,
            "preset_path": resolved_str,
            "preset_name": str(item.get("preset_name", Path(resolved_str).stem)),
            "synth": synth,
            "split": split,
            "pack_id": pack_id,
            "vendor_key": vendor_key,
            "is_arp": arp,
            "is_bass": bass,
            "group_id": gid,
        }
        by_path[resolved_str] = rec
        idx_records.append(rec)
        vendor_splits[vendor_key].add(split)

        ps = pack_stats[pack_id]
        ps["split"] = split
        ps["synth"][synth] += 1
        ps["total"] += 1
        if not arp:
            ps["non_arp"] += 1
        if bass:
            ps["bass"] += 1

    # Zero-leakage assertions:
    # 1. No pack/vendor or S2 author spans multiple splits.
    leaking_vendors = {k: sorted(v) for k, v in vendor_splits.items() if len(v) > 1}
    if leaking_vendors:
        raise AssertionError(f"Vendor/author split leakage detected: {leaking_vendors}")

    # 2. Every duplicate group stays within one split.
    leaking_groups = []
    for grp in duplicate_groups:
        grp_splits = {idx_records[i]["split"] for i in grp}
        if len(grp_splits) > 1:
            leaking_groups.append((grp, sorted(grp_splits)))
    if leaking_groups:
        raise AssertionError(f"Duplicate-group split leakage detected: {leaking_groups}")

    split_totals: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        sub = [r for r in idx_records if r["split"] == split_name]
        split_totals[split_name] = {
            "total": len(sub),
            "serum1": sum(1 for r in sub if r["synth"] == "serum1"),
            "serum2": sum(1 for r in sub if r["synth"] == "serum2"),
            "non_arp": sum(1 for r in sub if not r["is_arp"]),
            "bass": sum(1 for r in sub if r["is_bass"]),
        }

    payload = {
        "total_presets": len(idx_records),
        "duplicate_groups_checked": len(duplicate_groups),
        "split_totals": split_totals,
        "pack_summary": {
            k: {
                "split": v["split"],
                "synth": dict(v["synth"]),
                "total": v["total"],
                "non_arp": v["non_arp"],
                "bass": v["bass"],
            }
            for k, v in sorted(pack_stats.items(), key=lambda kv: (kv[1]["split"], -kv[1]["total"], kv[0]))
        },
        "presets": {
            p: {k: v for k, v in rec.items() if k != "index"}
            for p, rec in by_path.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _format_metrics(ranks: list[int]) -> str:
    if not ranks:
        return "n=0"
    n = len(ranks)
    t1 = sum(1 for r in ranks if r == 1) / n * 100.0
    t5 = sum(1 for r in ranks if r <= 5) / n * 100.0
    t7 = sum(1 for r in ranks if r <= 7) / n * 100.0
    sr = sorted(ranks)
    med = sr[n // 2]
    return f"n={n:3d}  T1={t1:5.1f}%  T5={t5:5.1f}%  T7={t7:5.1f}%  med={med}"


def eval_breakdown(splits_payload: dict[str, Any], eval_paths: list[Path]) -> None:
    """Print Top-1 / Top-5 / Top-7 breakdown by split (in-dist vs held-out) for eval JSON files."""
    by_path: dict[str, dict[str, Any]] = splits_payload["presets"]

    for ep in eval_paths:
        if not ep.is_file():
            print(f"[skip missing] {ep}")
            continue
        data = json.loads(ep.read_text(encoding="utf-8"))
        queries = data.get("queries", [])
        grouped: dict[str, list[int]] = defaultdict(list)
        for q in queries:
            rp = str(Path(q["preset_path"]).resolve())
            rec = by_path.get(rp)
            sp = rec["split"] if rec else "unknown"
            rank = int(q["rank"])
            grouped["all"].append(rank)
            grouped[sp].append(rank)
            if sp in ("val", "test"):
                grouped["held_out"].append(rank)

        print(
            f"\n=== {ep.name} (seed={data.get('seed')}, mode={data.get('mode')}, "
            f"pool={data.get('pool_size')}, subset={data.get('subset')}) ==="
        )
        for key, label in (
            ("all", "Overall"),
            ("train", "In-dist (train)"),
            ("held_out", "Held-out (val+test)"),
            ("val", "Held-out val"),
            ("test", "Held-out test"),
        ):
            print(f"  {label:22s}: {_format_metrics(grouped[key])}")


def print_pack_table(splits_payload: dict[str, Any]) -> None:
    """Print a Markdown summary of packs and split totals."""
    print("| Split | Pack / Author Group | Synth | Total | Non-Arp | Bass |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for pack_id, st in splits_payload["pack_summary"].items():
        synth_str = ", ".join(f"{k}:{v}" for k, v in sorted(st["synth"].items()))
        print(f"| {st['split']} | {pack_id} | {synth_str} | {st['total']} | {st['non_arp']} | {st['bass']} |")

    print("\n### Split Totals")
    n_all = splits_payload["total_presets"]
    for sp in ("train", "val", "test"):
        t = splits_payload["split_totals"][sp]
        pct = t["total"] / n_all * 100.0 if n_all else 0.0
        print(
            f"- **{sp}**: {t['total']} ({pct:.1f}%) — S1={t['serum1']}, S2={t['serum2']}, "
            f"non-arp={t['non_arp']}, bass={t['bass']}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--eval-breakdown", action="store_true", help="Break down Stage 2 baseline eval JSONs by split.")
    ap.add_argument("--eval-files", nargs="*", type=Path, default=None)
    args = ap.parse_args()

    payload = build_splits(args.metadata, args.out)
    print(f"Wrote {args.out} ({payload['total_presets']} presets, {payload['duplicate_groups_checked']} dup groups verified)")
    print_pack_table(payload)

    if args.eval_breakdown:
        eval_files = args.eval_files or [
            PROJECT_ROOT / "data" / "eval" / "stage2_subset200.json",
            PROJECT_ROOT / "data" / "eval" / "stage2_full.json",
            PROJECT_ROOT / "data" / "eval" / "stage2_bass_low.json",
            PROJECT_ROOT / "data" / "eval" / "stage2_seed5678_subset200.json",
            PROJECT_ROOT / "data" / "eval" / "stage2_seed5678_full.json",
            PROJECT_ROOT / "data" / "eval" / "stage2_seed5678_bass_low.json",
        ]
        eval_breakdown(payload, eval_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
