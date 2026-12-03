"""Evaluate Serum Finder matching on the user's real-world samples in data/eval/real_samples/.

Supports both:
- Baseline (FEATURE_VERSION=3) under `.venv\\Scripts\\python.exe -m train.eval_real_samples`
- Trained TimbreEncoder + blend under `.venv-train\\Scripts\\python.exe -m train.eval_real_samples --ckpt ...`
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
            str(Path(it["preset_path"]).resolve()): {"split": it.get("split", "unknown")}
            for it in data.get("items", [])
            if it.get("preset_path")
        }
    return {}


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
    items = resolve_manifest(args.samples_dir, presets, splits_by_path)

    if args.save_manifest:
        manifest_path = args.samples_dir / "manifest.json"
        manifest_path.write_text(json.dumps({"items": items}, indent=2), encoding="utf-8")
        print(f"Saved manifest ({len(items)} samples) to {manifest_path}")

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

    print(f"\nEvaluating {len(items)} real samples against {valid.size} non-arp presets (live v{F.FEATURE_VERSION}):")
    print(f"{'File':20s} | {'Target':38s} | {'S':2s} | {'Split':5s} | {'Rank':>5s} | {'Score':>6s} | Top-1 Prediction")
    print("-" * 125)

    for it in items:
        qpath = args.samples_dir / it["file"]
        scores = engine.score_all(qpath)
        scores_pool = scores[valid]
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
            cq = engine.embedder.embed_file(qpath, apply_dereverb=False).astype(np.float32)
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

    all_ranks = [r["rank"] for r in results_rows]
    in_ranks = [r["rank"] for r in results_rows if r["split"] == "train"]
    ho_ranks = [r["rank"] for r in results_rows if r["split"] in ("val", "test")]
    print(f"\nSummary (live v{F.FEATURE_VERSION}):")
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


def _run_ckpt(args: argparse.Namespace) -> int:
    import statistics
    import time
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

    items = resolve_manifest(args.samples_dir, presets, splits_by_path)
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

    r_base_list, r_mod_list, r_blend_list = [], [], []
    in_b, ho_b, in_m, ho_m, in_bl, ho_bl = [], [], [], [], [], []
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

        # Confidence-weighted average across preprocessed segments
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

        r_base_list.append(rb)
        r_mod_list.append(rm)
        r_blend_list.append(rbl)
        if it["split"] == "train":
            in_b.append(rb); in_m.append(rm); in_bl.append(rbl)
        else:
            ho_b.append(rb); ho_m.append(rm); ho_bl.append(rbl)

        rows_out.append({**it, "rank_base": rb, "rank_model": rm, "rank_blend": rbl, "blend_top1": pred_name})
        print(
            f"{it['file']:20s} | {it['preset_name'][:34]:34s} | {it['split']:5s} | "
            f"{rb:4d} | {rm:4d} | {rbl:5d} | {pred_name}"
        )

    med_prep = statistics.median(prep_ms) if prep_ms else 0.0
    print(f"\nSummary (prep median={med_prep:.1f}ms):" if args.use_preprocess else "\nSummary:")
    print(f"  Baseline  Overall : {_summary(r_base_list)}   | In-dist: {_summary(in_b)} | Held-out: {_summary(ho_b)}")
    print(f"  Model     Overall : {_summary(r_mod_list)}   | In-dist: {_summary(in_m)} | Held-out: {_summary(ho_m)}")
    print(f"  Blended   Overall : {_summary(r_blend_list)}   | In-dist: {_summary(in_bl)} | Held-out: {_summary(ho_bl)}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"ckpt": str(args.ckpt), "samples": rows_out}, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples-dir", type=Path, default=REAL_SAMPLES_DIR)
    ap.add_argument("--save-manifest", action="store_true")
    ap.add_argument("--cache-clap", action="store_true", help="Save clap_cache.npz for fast .venv-train blending.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Evaluate a trained TimbreEncoder checkpoint.")
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--anchors", type=int, default=10)
    ap.add_argument("--w-fp", type=float, default=0.5)
    ap.add_argument("--w-clap-scale", type=float, default=1.0)
    ap.add_argument("--use-preprocess", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if args.ckpt is not None:
        return _run_ckpt(args)
    return _run_baseline(args)


if __name__ == "__main__":
    raise SystemExit(main())
