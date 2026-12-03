"""Stage 4 benchmark evaluator: tests trained timbre encoder vs/with fingerprint + CLAP."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from src import features as F
from src.preprocess import clean_query_for_matching, weighted_segment_aggregate
from train.dataset import EvalClipDataset, ShardAudioIndex
from train.features_aug import SR, AudioFrontend, align_and_pad_clip
from train.model import TimbreEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"

_ARP_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(arp|arps|arpeggio|arpeggiator|seq|sequence|sequences)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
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


def _aggregate_anchor_scores(
    anchor_scores: np.ndarray,
    a2p: np.ndarray,
    slots: np.ndarray,
    n_presets: int,
    max_anchors: int,
    tau: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror PresetSearchEngine.aggregate_anchor_scores on arbitrary anchor-level similarities."""
    if n_presets == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    if max_anchors <= 1:
        scores = np.full(n_presets, -1.0, dtype=np.float32)
        np.maximum.at(scores, a2p, anchor_scores)
        return scores, np.zeros(n_presets, dtype=np.int64)

    mat = np.full((n_presets, max_anchors), -1e9, dtype=np.float32)
    mat[a2p, slots] = anchor_scores
    valid_mask = mat > -1e8
    if tau <= 0.0:
        scores = np.where(valid_mask.any(axis=1), mat.max(axis=1), -1.0).astype(np.float32)
        return scores, mat.argmax(axis=1)

    mx = mat.max(axis=1, keepdims=True)
    ex = np.where(valid_mask, np.exp((mat - mx) / tau), 0.0)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    has_any = valid_mask.any(axis=1)
    scores = np.where(has_any, (ex * np.where(valid_mask, mat, 0.0)).sum(axis=1) / denom[:, 0], -1.0).astype(np.float32)
    return scores, mat.argmax(axis=1)


def _select_anchor_views(view_indices: list[int], views_meta: list[dict[str, Any]], k_anchors: int) -> list[int]:
    """Select up to k_anchors pitch-spaced distinct views for a preset."""
    seen_keys: set[tuple[int, int, float]] = set()
    uniq: list[tuple[int, int]] = []
    for vi in view_indices:
        vm = views_meta[vi]
        key = (int(vm["note"]), int(vm["velocity"]), float(vm["length"]))
        if key not in seen_keys:
            seen_keys.add(key)
            uniq.append((int(vm["note"]), vi))
    uniq.sort(key=lambda x: x[0])
    if len(uniq) <= k_anchors:
        return [vi for _, vi in uniq]
    picks = np.linspace(0, len(uniq) - 1, k_anchors).round().astype(int)
    return [uniq[int(i)][1] for i in picks]


def _compute_ranks(scores: np.ndarray, targets: np.ndarray, inv_idx: np.ndarray, n_groups: int) -> np.ndarray:
    tg_group = inv_idx[targets]
    if n_groups < scores.shape[1]:
        g_scores = np.full((scores.shape[0], n_groups), -np.inf, dtype=np.float32)
        for qi in range(scores.shape[0]):
            np.maximum.at(g_scores[qi], inv_idx, scores[qi])
        own = g_scores[np.arange(tg_group.size), tg_group][:, None]
        return 1 + (g_scores > own).sum(axis=1)
    own = scores[np.arange(targets.size), targets][:, None]
    return 1 + (scores > own).sum(axis=1)


def _fmt(r: np.ndarray) -> str:
    if r.size == 0:
        return "n=  0"
    return (
        f"n={r.size:3d}  T1={np.mean(r == 1):6.1%}  T5={np.mean(r <= 5):6.1%}  "
        f"T7={np.mean(r <= 7):6.1%}  med={int(np.median(r))}"
    )


@torch.no_grad()
def evaluate_suite(
    ckpt_path: Path,
    dataset_dir: Path,
    query_dirs: list[Path],
    anchors_list: list[int],
    subset_k: int | None = None,
    device_str: str | None = None,
    use_preprocess: bool = False,
) -> dict[str, Any]:
    index_dir = _resolve_index_dir()
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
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
        dropout=float(mcfg.get("dropout", 0.0)),
    ).to(device).eval()
    encoder.load_state_dict(ckpt["model_state"])

    # CPU copy for true CPU query latency measurement
    fe_cpu = AudioFrontend(
        feature_type=mcfg["feature_type"],
        use_pitch_channel=bool(mcfg.get("use_pitch_channel", False)),
    ).to("cpu").eval()
    enc_cpu = TimbreEncoder(
        in_ch=int(mcfg["in_ch"]),
        base_ch=int(mcfg["base_ch"]),
        emb_dim=int(mcfg["emb_dim"]),
        pool=str(mcfg["pool"]),
        dropout=0.0,
    ).to("cpu").eval()
    enc_cpu.load_state_dict(ckpt["model_state"])

    raw_meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    presets = raw_meta["presets"]
    fp_mat = np.load(str(index_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    clap_mat = np.load(str(index_dir / "clap.npy")).astype(np.float32)
    a2p_fp = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
    splits_by_path = json.loads(DEFAULT_SPLITS_PATH.read_text(encoding="utf-8"))["presets"]

    valid_idx = np.asarray([i for i, p in enumerate(presets) if not _is_arp_preset(p)], dtype=np.int64)
    path_to_idx = {p["preset_path"]: i for i, p in enumerate(presets)}
    group_ids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(presets)], dtype=np.int64)

    # Precompute FP slots
    fp_slots = np.zeros(a2p_fp.size, dtype=np.int64)
    seen = np.zeros(len(presets), dtype=np.int64)
    for idx, pidx in enumerate(a2p_fp.tolist()):
        fp_slots[idx] = seen[pidx]
        seen[pidx] += 1
    fp_max_anchors = int(seen.max()) if seen.size else 0

    print(f"Loading real views from {dataset_dir} ...", flush=True)
    real_idx = ShardAudioIndex(dataset_dir, splits={"train", "val", "test"}, sources={"real"}, preload_ram=True)

    results_out: dict[str, Any] = {"ckpt": str(ckpt_path), "config": mcfg, "suites": {}}

    for n_anchors in anchors_list:
        gallery_pairs: list[tuple[int, int]] = []
        g_a2p: list[int] = []
        g_slots: list[int] = []

        for orig_i in valid_idx.tolist():
            pp = presets[orig_i]["preset_path"]
            ds_pidx = real_idx.path_to_preset_idx.get(pp)
            if ds_pidx is None:
                continue
            picked_views = _select_anchor_views(real_idx.presets[ds_pidx]["view_indices"], real_idx.views, n_anchors)
            for s_i, vi in enumerate(picked_views):
                gallery_pairs.append((ds_pidx, vi))
                g_a2p.append(orig_i)
                g_slots.append(s_i)

        ds_gal = EvalClipDataset(real_idx, gallery_pairs)
        gal_vecs_list: list[np.ndarray] = []
        for start in range(0, len(ds_gal), 256):
            wavs = torch.stack([ds_gal[j][0] for j in range(start, min(len(ds_gal), start + 256))], dim=0).to(device)
            gal_vecs_list.append(encoder(frontend(wavs)).cpu().numpy())
        gal_vecs = np.vstack(gal_vecs_list).astype(np.float32) if gal_vecs_list else np.zeros((0, mcfg["emb_dim"]), dtype=np.float32)
        g_a2p_arr = np.asarray(g_a2p, dtype=np.int64)
        g_slots_arr = np.asarray(g_slots, dtype=np.int64)

        for qdir in query_dirs:
            manifest_path = qdir / "manifest.json"
            clap_cache_path = qdir / "clap_cache.npz"
            if not manifest_path.is_file():
                print(f"[skip missing] {manifest_path}")
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            items = manifest["items"]

            clap_by_file: dict[str, np.ndarray] = {}
            if clap_cache_path.is_file():
                with np.load(clap_cache_path, allow_pickle=False) as c:
                    for fn, vec in zip(c["files"].tolist(), c["embeddings"]):
                        clap_by_file[str(fn)] = np.asarray(vec, dtype=np.float32)

            scored = []
            for it in items:
                tgt = path_to_idx.get(it["preset_path"])
                if tgt is not None and presets[tgt]["preset_path"] in real_idx.path_to_preset_idx:
                    scored.append((it, tgt))

            if subset_k is not None:
                seed_num = int(manifest.get("seed", 1234))
                pool_list = []
                seen_p = set()
                for _, tgt in scored:
                    if tgt not in seen_p:
                        pool_list.append(tgt)
                        seen_p.add(tgt)
                rem = [int(i) for i in valid_idx if int(i) not in seen_p]
                random.Random(seed_num + 1).shuffle(rem)
                pool_list.extend(rem[: max(0, subset_k - len(pool_list))])
                pool = np.asarray(sorted(pool_list[:subset_k]), dtype=np.int64)
            else:
                pool = valid_idx

            pool_pos = {int(orig_i): pos for pos, orig_i in enumerate(pool)}
            _, inv_idx = np.unique(group_ids[pool], return_inverse=True)
            n_groups = int(inv_idx.max()) + 1

            mod_scores_all, fp_scores_all, clap_scores_all, cw_all, drum_w_all, targets, splits_q, contexts_q = [], [], [], [], [], [], [], []
            lat_ms: list[float] = []
            prep_ms: list[float] = []

            for it, tgt in scored:
                if tgt not in pool_pos:
                    continue
                qpath = qdir / it["file"]
                y, _ = librosa.load(str(qpath), sr=SR, mono=True)
                y_arr = np.asarray(y, dtype=np.float32)

                if use_preprocess:
                    segs, diag = clean_query_for_matching(y_arr, sr=SR)
                    weights = diag["weights"]
                    drum_w = float(diag["drum_weight"])
                    prep_ms.append(float(diag["elapsed_ms"]))
                else:
                    segs = [y_arr]
                    weights = [1.0]
                    drum_w = 0.0

                seg_clips = [align_and_pad_clip(s) for s in segs]
                t0 = time.perf_counter()
                q_t = torch.from_numpy(np.stack(seg_clips))
                q_embs = enc_cpu(fe_cpu(q_t)).numpy()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)

                m_per_seg = []
                for q_emb in q_embs:
                    m_anchor = gal_vecs @ q_emb
                    m_s, _ = _aggregate_anchor_scores(m_anchor, g_a2p_arr, g_slots_arr, len(presets), n_anchors, tau=0.05)
                    m_per_seg.append(m_s)
                m_preset = weighted_segment_aggregate(m_per_seg, weights)

                fp_per_seg = []
                best_slot = np.zeros(len(presets), dtype=np.int64)
                for idx_s, s in enumerate(segs):
                    q_fp = F.query_fingerprints(s)
                    fp_anchor = (fp_mat @ q_fp.T).max(axis=1)
                    fp_s, bs = _aggregate_anchor_scores(fp_anchor, a2p_fp, fp_slots, len(presets), fp_max_anchors, tau=0.05)
                    fp_per_seg.append(fp_s)
                    if idx_s == 0:
                        best_slot = bs
                fp_preset = weighted_segment_aggregate(fp_per_seg, weights)

                # Register-aware CLAP weight (matches PresetSearchEngine)
                top_fp = np.argpartition(-fp_preset, min(5, fp_preset.size) - 1)[: min(5, fp_preset.size)]
                med_slot = float(np.median(best_slot[top_fp]))
                alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))
                cw_q = 0.08 + alpha * (0.30 - 0.08)

                c_q = clap_by_file.get(it["file"])
                c_preset = (clap_mat @ c_q) if c_q is not None else np.zeros(len(presets), dtype=np.float32)

                mod_scores_all.append(m_preset[pool])
                fp_scores_all.append(fp_preset[pool])
                clap_scores_all.append(c_preset[pool])
                cw_all.append(cw_q)
                drum_w_all.append(drum_w)
                targets.append(pool_pos[tgt])
                sp_rec = splits_by_path.get(str(Path(it["preset_path"]).resolve()), {})
                splits_q.append(sp_rec.get("split", "unknown"))
                contexts_q.append(str(it.get("context_type", "")))

            m_mat = np.stack(mod_scores_all)
            f_mat = np.stack(fp_scores_all)
            c_mat = np.stack(clap_scores_all)
            cw_vec = np.asarray(cw_all, dtype=np.float32)[:, None]
            fp_atten = (1.0 - 0.65 * np.asarray(drum_w_all, dtype=np.float32))[:, None]
            tg = np.asarray(targets, dtype=np.int64)
            sp_arr = np.asarray(splits_q)
            ctx_arr = np.asarray(contexts_q)

            r_mod = _compute_ranks(m_mat, tg, inv_idx, n_groups)
            r_fp = _compute_ranks(f_mat, tg, inv_idx, n_groups)
            r_base = _compute_ranks((f_mat + cw_vec * c_mat) / (1.0 + cw_vec), tg, inv_idx, n_groups)
            r_fix_025_100 = _compute_ranks(1.0 * m_mat + 0.25 * fp_atten * f_mat + 1.00 * cw_vec * c_mat, tg, inv_idx, n_groups)
            r_fix_060_080 = _compute_ranks(1.0 * m_mat + 0.60 * fp_atten * f_mat + 0.80 * cw_vec * c_mat, tg, inv_idx, n_groups)
            r_fix_050_100 = _compute_ranks(1.0 * m_mat + 0.50 * fp_atten * f_mat + 1.00 * cw_vec * c_mat, tg, inv_idx, n_groups)

            # Sweep blend weights (w_model, w_fp, w_clap_scale)
            best_combo = None
            best_r = r_mod
            for wm in (1.0,):
                for wf in (0.0, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0):
                    for wc_scale in (0.0, 0.5, 1.0):
                        sc = wm * m_mat + wf * fp_atten * f_mat + wc_scale * cw_vec * c_mat
                        r_c = _compute_ranks(sc, tg, inv_idx, n_groups)
                        key = (float(np.mean(r_c == 1)), float(np.mean(r_c <= 5)), float(np.mean(r_c <= 7)))
                        if best_combo is None or key > best_combo[0]:
                            best_combo = (key, (wm, wf, wc_scale))
                            best_r = r_c

            tag = f"{qdir.name}__anchors{n_anchors}__pool{pool.size}"
            med_lat = statistics.median(lat_ms) if lat_ms else 0.0
            med_prep = statistics.median(prep_ms) if prep_ms else 0.0
            prep_str = f", prep={med_prep:.1f}ms" if use_preprocess else ""
            print(f"\n=== {tag} (CPU query emb median={med_lat:.1f}ms{prep_str}) ===")
            print(f"  Baseline (fp+CLAP) : {_fmt(r_base)}")
            print(f"  FP only            : {_fmt(r_fp)}")
            print(f"  Model only         : {_fmt(r_mod)}")
            print(f"  Fixed (1, .25, 1.0): {_fmt(r_fix_025_100)}  [misses #2-7={int(((r_fix_025_100>=2)&(r_fix_025_100<=7)).sum())}, #8+={int((r_fix_025_100>=8).sum())}]")
            print(f"  Fixed (1, 0.6, 0.8): {_fmt(r_fix_060_080)}")
            print(f"  Fixed (1, 0.5, 1.0): {_fmt(r_fix_050_100)}")
            print(f"  Best blend {best_combo[1]}: {_fmt(best_r)}")
            ho_mask = np.isin(sp_arr, ["val", "test"])
            in_mask = sp_arr == "train"
            print(f"    In-dist (model)  : {_fmt(r_mod[in_mask])}")
            print(f"    Held-out (model) : {_fmt(r_mod[ho_mask])}")
            print(f"    In-dist (blend)  : {_fmt(best_r[in_mask])}")
            print(f"    Held-out (blend) : {_fmt(best_r[ho_mask])}")

            by_context: dict[str, dict[str, float]] = {}
            non_empty_ctx = [c for c in dict.fromkeys(contexts_q) if c]
            if non_empty_ctx:
                print("  By context_type:")
                for c_name in non_empty_ctx:
                    c_mask = ctx_arr == c_name
                    print(
                        f"    [{c_name:10s}] n={int(c_mask.sum()):3d} | "
                        f"Base {_fmt(r_base[c_mask])} | "
                        f"Model {_fmt(r_mod[c_mask])} | "
                        f"Fix(.25,1) {_fmt(r_fix_025_100[c_mask])}"
                    )
                    by_context[c_name] = {
                        "n": int(c_mask.sum()),
                        "baseline_t1": float(np.mean(r_base[c_mask] == 1)),
                        "baseline_t5": float(np.mean(r_base[c_mask] <= 5)),
                        "baseline_t7": float(np.mean(r_base[c_mask] <= 7)),
                        "model_t1": float(np.mean(r_mod[c_mask] == 1)),
                        "model_t5": float(np.mean(r_mod[c_mask] <= 5)),
                        "model_t7": float(np.mean(r_mod[c_mask] <= 7)),
                        "fixed_025_100_t1": float(np.mean(r_fix_025_100[c_mask] == 1)),
                        "fixed_025_100_t5": float(np.mean(r_fix_025_100[c_mask] <= 5)),
                        "fixed_025_100_t7": float(np.mean(r_fix_025_100[c_mask] <= 7)),
                        "fixed_060_080_t1": float(np.mean(r_fix_060_080[c_mask] == 1)),
                        "fixed_060_080_t5": float(np.mean(r_fix_060_080[c_mask] <= 5)),
                        "fixed_060_080_t7": float(np.mean(r_fix_060_080[c_mask] <= 7)),
                    }

            suite_rec = {
                "cpu_query_ms": round(med_lat, 2),
                "prep_ms": round(med_prep, 2),
                "baseline_t1": float(np.mean(r_base == 1)),
                "baseline_t5": float(np.mean(r_base <= 5)),
                "baseline_t7": float(np.mean(r_base <= 7)),
                "model_t1": float(np.mean(r_mod == 1)),
                "model_t5": float(np.mean(r_mod <= 5)),
                "model_t7": float(np.mean(r_mod <= 7)),
                "fixed_blend_025_100": {
                    "t1": float(np.mean(r_fix_025_100 == 1)),
                    "t5": float(np.mean(r_fix_025_100 <= 5)),
                    "t7": float(np.mean(r_fix_025_100 <= 7)),
                    "miss_2_7": int(((r_fix_025_100 >= 2) & (r_fix_025_100 <= 7)).sum()),
                    "miss_8_plus": int((r_fix_025_100 >= 8).sum()),
                },
                "fixed_blend_060_080": {
                    "t1": float(np.mean(r_fix_060_080 == 1)),
                    "t5": float(np.mean(r_fix_060_080 <= 5)),
                    "t7": float(np.mean(r_fix_060_080 <= 7)),
                },
                "fixed_blend_050_100": {
                    "t1": float(np.mean(r_fix_050_100 == 1)),
                    "t5": float(np.mean(r_fix_050_100 <= 5)),
                    "t7": float(np.mean(r_fix_050_100 <= 7)),
                },
                "blend_weights": best_combo[1],
                "blend_t1": float(np.mean(best_r == 1)),
                "blend_t5": float(np.mean(best_r <= 5)),
                "blend_t7": float(np.mean(best_r <= 7)),
            }
            if by_context:
                suite_rec["by_context"] = by_context
            results_out["suites"][tag] = suite_rec

    return results_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--anchors", nargs="+", type=int, default=[10, 6, 4, 2])
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--queries", nargs="*", type=Path, default=None)
    ap.add_argument("--use-preprocess", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    qdirs = args.queries or [
        PROJECT_ROOT / "data" / "eval" / "queries-1234-200",
        PROJECT_ROOT / "data" / "eval" / "queries-bass-low-1234-200",
        PROJECT_ROOT / "data" / "eval" / "queries-5678-100",
        PROJECT_ROOT / "data" / "eval" / "queries-bass-low-5678-100",
    ]
    res = evaluate_suite(args.ckpt, args.dataset_dir, qdirs, args.anchors, subset_k=args.subset, use_preprocess=args.use_preprocess)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
