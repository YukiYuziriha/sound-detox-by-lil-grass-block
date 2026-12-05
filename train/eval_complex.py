"""Evaluate TimbreEncoder ONNX + FP + CLAP on the held-out complex suite and diagnose failure modes.

Run under the app venv:
    .venv\\Scripts\\python.exe -m train.eval_complex --onnx models/timbre_encoder_v1.onnx --json data/eval/v1_complex_heldout_200.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT
from src import features as F
from src.search import is_arp_preset
from src.timbre import TIMBRE_SR, TimbreEmbedder

DEFAULT_EVAL_DIR = PROJECT_ROOT / "data" / "eval" / "complex-heldout-200"
DEFAULT_ONNX = PROJECT_ROOT / "models" / "timbre_encoder_v1.onnx"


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
    if n_presets == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    if max_anchors <= 1:
        scores = np.full(n_presets, -1.0, dtype=np.float32)
        np.maximum.at(scores, a2p, anchor_scores)
        return scores, np.zeros(n_presets, dtype=np.int64)

    mat = np.full((n_presets, max_anchors), -1e9, dtype=np.float32)
    mat[a2p, slots] = anchor_scores
    valid_mask = mat > -1e8
    mx = mat.max(axis=1, keepdims=True)
    ex = np.where(valid_mask, np.exp((mat - mx) / tau), 0.0)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    has_any = valid_mask.any(axis=1)
    scores = np.where(has_any, (ex * np.where(valid_mask, mat, 0.0)).sum(axis=1) / denom[:, 0], -1.0).astype(np.float32)
    return scores, mat.argmax(axis=1)


def _build_slots(a2p: np.ndarray, n_presets: int) -> tuple[np.ndarray, int]:
    slots = np.zeros(a2p.size, dtype=np.int64)
    seen = np.zeros(n_presets, dtype=np.int64)
    for idx, pidx in enumerate(a2p.tolist()):
        slots[idx] = seen[pidx]
        seen[pidx] += 1
    return slots, (int(seen.max()) if seen.size else 0)


def _compute_ranks(scores: np.ndarray, targets: np.ndarray, inv_idx: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (ranks, top1_preset_idx) over group-collapsed preset scores."""
    top1_preset = np.argmax(scores, axis=1)
    if n_groups < scores.shape[1]:
        tg_group = inv_idx[targets]
        g_scores = np.full((scores.shape[0], n_groups), -np.inf, dtype=np.float32)
        for qi in range(scores.shape[0]):
            np.maximum.at(g_scores[qi], inv_idx, scores[qi])
        own = g_scores[np.arange(tg_group.size), tg_group][:, None]
        ranks = 1 + (g_scores > own).sum(axis=1)
        return ranks, top1_preset
    own = scores[np.arange(targets.size), targets][:, None]
    ranks = 1 + (scores > own).sum(axis=1)
    return ranks, top1_preset


def _fmt(r: np.ndarray) -> str:
    if r.size == 0:
        return "n=  0"
    return (
        f"n={r.size:3d}  T1={np.mean(r == 1):6.1%}  T5={np.mean(r <= 5):6.1%}  "
        f"T7={np.mean(r <= 7):6.1%}  med={int(np.median(r))}"
    )


def _metrics_dict(r: np.ndarray) -> dict[str, Any]:
    if r.size == 0:
        return {"n": 0, "t1": 0.0, "t5": 0.0, "t7": 0.0, "med": 0}
    return {
        "n": int(r.size),
        "t1": float(np.mean(r == 1)),
        "t5": float(np.mean(r <= 5)),
        "t7": float(np.mean(r <= 7)),
        "med": int(np.median(r)),
    }


def _select_anchor_indices(rows: list[tuple[int, dict[str, Any]]], k_anchors: int) -> list[int]:
    """Select up to k_anchors pitch-spaced distinct views from (clip_idx, row) pairs."""
    seen_keys: set[tuple[int, int, float]] = set()
    uniq: list[tuple[int, int]] = []
    for clip_idx, vm in rows:
        key = (int(vm["note"]), int(vm["velocity"]), float(vm["length"]))
        if key not in seen_keys:
            seen_keys.add(key)
            uniq.append((int(vm["note"]), clip_idx))
    uniq.sort(key=lambda x: x[0])
    if len(uniq) <= k_anchors:
        return [ci for _, ci in uniq]
    picks = np.linspace(0, len(uniq) - 1, k_anchors).round().astype(int).tolist()
    return [uniq[i][1] for i in picks]


def _reembed_core_from_dataset(
    dataset_dir: Path,
    core_presets: list[dict[str, Any]],
    embedder: TimbreEmbedder,
    k_anchors: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract real views from dataset shards for core_presets and embed with `embedder`."""
    target_by_path: dict[str, int] = {
        str(Path(p["preset_path"]).resolve()).lower(): idx for idx, p in enumerate(core_presets)
    }
    by_core_idx: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    selected_clips: list[np.ndarray] = []

    shard_jsons = sorted(Path(dataset_dir).glob("shard_*.json"))
    for jp in shard_jsons:
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        rows = json.loads(jp.read_text(encoding="utf-8"))
        wanted: list[tuple[int, int, dict[str, Any]]] = []
        for k, row in enumerate(rows):
            if str(row.get("source", "")) != "real":
                continue
            raw_p = row.get("base_preset_path") or row.get("preset_path", "")
            if not raw_p:
                continue
            rp = str(Path(raw_p).resolve()).lower()
            cidx = target_by_path.get(rp)
            if cidx is not None:
                wanted.append((cidx, k, row))
        if not wanted:
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            for cidx, k, row in wanted:
                clip = flat[int(offs[k]) : int(offs[k + 1])].astype(np.float32)
                ci = len(selected_clips)
                selected_clips.append(clip)
                by_core_idx[cidx].append((ci, row))

    clips_to_embed: list[np.ndarray] = []
    core_a2p_list: list[int] = []
    for cidx in range(len(core_presets)):
        entries = by_core_idx.get(cidx)
        if not entries:
            continue
        for ci in _select_anchor_indices(entries, k_anchors):
            clips_to_embed.append(selected_clips[ci])
            core_a2p_list.append(cidx)

    selected_clips.clear()
    print(
        f"Re-embedding {len(clips_to_embed)} core views ({len(by_core_idx)}/{len(core_presets)} presets) "
        f"from {dataset_dir.name} ...",
        flush=True,
    )
    emb_parts: list[np.ndarray] = []
    for s in range(0, len(clips_to_embed), 256):
        emb_parts.append(embedder.embed_waveforms(clips_to_embed[s : s + 256], batch_size=64).astype(np.float32))
    core_timbre = np.vstack(emb_parts) if emb_parts else np.zeros((0, 0), dtype=np.float32)
    return core_timbre, np.asarray(core_a2p_list, dtype=np.int64), len(by_core_idx)


def _compute_gallery_diagnostics(
    clips: list[np.ndarray],
    a2p: np.ndarray,
    gal_timbre: np.ndarray,
    n_presets: int,
) -> list[dict[str, float]]:
    """Measure >1.0s energy/spectral evolution and 10-anchor embedding consistency per preset."""
    by_p_clips: list[list[np.ndarray]] = [[] for _ in range(n_presets)]
    by_p_embs: list[list[np.ndarray]] = [[] for _ in range(n_presets)]
    for c, pidx, emb in zip(clips, a2p.tolist(), gal_timbre):
        by_p_clips[pidx].append(c.astype(np.float32))
        by_p_embs[pidx].append(emb)

    sr = TIMBRE_SR
    diags: list[dict[str, float]] = []
    for pidx in range(n_presets):
        late_ratios: list[float] = []
        spec_drifts: list[float] = []
        for c in by_p_clips[pidx]:
            if c.size >= int(1.30 * sr):
                s1 = c[:sr]
                s2 = c[sr : min(c.size, 2 * sr)]
                r1 = float(np.sqrt(np.mean(s1 ** 2))) + 1e-6
                r2 = float(np.sqrt(np.mean(s2 ** 2))) + 1e-6
                late_ratios.append(r2 / r1)
                # Compare normalized 32-band log-magnitude spectra between [0..0.8s] and [1.0..1.8s]
                n_fft = 1024
                m1 = np.abs(np.fft.rfft(s1[: int(0.8 * sr)] * np.hanning(int(0.8 * sr)), n=n_fft)) + 1e-6
                w2 = s2[: min(s2.size, int(0.8 * sr))]
                m2 = np.abs(np.fft.rfft(w2 * np.hanning(w2.size), n=n_fft)) + 1e-6
                l1 = np.log10(m1)
                l2 = np.log10(m2)
                l1 = l1 - l1.mean()
                l2 = l2 - l2.mean()
                cos = float(np.dot(l1, l2) / max(np.linalg.norm(l1) * np.linalg.norm(l2), 1e-8))
                spec_drifts.append(1.0 - cos)
        embs = np.stack(by_p_embs[pidx])
        if embs.shape[0] >= 2:
            sim = embs @ embs.T
            iu = np.triu_indices(embs.shape[0], k=1)
            self_sim = float(np.mean(sim[iu]))
        else:
            self_sim = 1.0
        diags.append(
            {
                "late_rms_ratio": float(np.mean(late_ratios)) if late_ratios else 0.0,
                "late_spec_drift": float(np.mean(spec_drifts)) if spec_drifts else 0.0,
                "anchor_self_sim": self_sim,
            }
        )
    return diags


def _score_pool(
    pool_name: str,
    q_timbre_list: list[np.ndarray],
    q_fp_list: list[np.ndarray],
    q_clap_list: list[np.ndarray],
    gal_timbre: np.ndarray,
    gal_fp: np.ndarray,
    gal_clap: np.ndarray,
    t_a2p: np.ndarray,
    t_slots: np.ndarray,
    t_max_anchors: int,
    fp_a2p: np.ndarray,
    fp_slots: np.ndarray,
    fp_max_anchors: int,
    valid_mask: np.ndarray,
    group_ids: np.ndarray,
    target_preset_indices: list[int],
    presets: list[dict[str, Any]],
    items: list[dict[str, Any]],
    preset_diags: list[dict[str, float]],
    show_misses: int,
    do_sweep: bool = False,
) -> dict[str, Any]:
    valid_idx = np.flatnonzero(valid_mask)
    pos_map = {int(orig_i): pos for pos, orig_i in enumerate(valid_idx.tolist())}
    _, inv_idx = np.unique(group_ids[valid_idx], return_inverse=True)
    n_groups = int(inv_idx.max()) + 1
    targets = np.asarray([pos_map[t] for t in target_preset_indices], dtype=np.int64)

    n_presets = len(presets)
    m_rows, f_rows, c_rows, alpha_rows = [], [], [], []
    own_anchor_max_cos: list[float] = []
    for qt, qfp, qc, tgt in zip(q_timbre_list, q_fp_list, q_clap_list, target_preset_indices):
        t_anc = gal_timbre @ qt
        t_sc, _ = _aggregate_anchor_scores(t_anc, t_a2p, t_slots, n_presets, t_max_anchors, tau=0.05)
        own_mask = t_a2p == tgt
        own_anchor_max_cos.append(float(np.max(t_anc[own_mask])) if np.any(own_mask) else 0.0)

        fp_anc = (gal_fp @ qfp.T).max(axis=1)
        fp_sc, best_slot = _aggregate_anchor_scores(fp_anc, fp_a2p, fp_slots, n_presets, fp_max_anchors, tau=0.05)

        top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
        med_slot = float(np.median(best_slot[top_fp]))
        alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))

        c_sc = gal_clap @ qc
        m_rows.append(t_sc[valid_idx])
        f_rows.append(fp_sc[valid_idx])
        c_rows.append(c_sc[valid_idx])
        alpha_rows.append(alpha)

    m_mat = np.stack(m_rows)
    f_mat = np.stack(f_rows)
    c_mat = np.stack(c_rows)
    alpha_vec = np.asarray(alpha_rows, dtype=np.float32)[:, None]
    cw_vec = 0.08 + alpha_vec * (0.30 - 0.08)

    blend_mat = (1.0 * m_mat + 0.25 * f_mat + cw_vec * c_mat) / (1.25 + cw_vec)
    fp_clap_mat = (f_mat + cw_vec * c_mat) / (1.0 + cw_vec)

    r_mod, pred_mod = _compute_ranks(m_mat, targets, inv_idx, n_groups)
    r_fp, _ = _compute_ranks(f_mat, targets, inv_idx, n_groups)
    r_clap, _ = _compute_ranks(c_mat, targets, inv_idx, n_groups)
    r_fp_clap, _ = _compute_ranks(fp_clap_mat, targets, inv_idx, n_groups)
    r_blend, pred_blend = _compute_ranks(blend_mat, targets, inv_idx, n_groups)

    print(f"\n=== Pool: {pool_name} (n_queries={len(items)}, pool={valid_idx.size}, groups={n_groups}) ===")
    print(f"  Model only             : {_fmt(r_mod)}")
    print(f"  FP only                : {_fmt(r_fp)}")
    print(f"  CLAP only              : {_fmt(r_clap)}")
    print(f"  FP + CLAP (v3 base)    : {_fmt(r_fp_clap)}")
    print(f"  v1 Blend (1, .25, cw)  : {_fmt(r_blend)}")

    sweep_best: dict[str, Any] | None = None
    if do_sweep:
        best_key = (-1.0, -1.0, -1.0)
        for w_fp in (0.0, 0.10, 0.15, 0.25, 0.35):
            for c_lo in (0.04, 0.08, 0.12):
                for c_hi in (0.15, 0.20, 0.30, 0.40):
                    if c_hi < c_lo:
                        continue
                    cw = c_lo + alpha_vec * (c_hi - c_lo)
                    sc = (m_mat + w_fp * f_mat + cw * c_mat) / (1.0 + w_fp + cw)
                    rs, _ = _compute_ranks(sc, targets, inv_idx, n_groups)
                    key = (float(np.mean(rs == 1)), float(np.mean(rs <= 5)), float(np.mean(rs <= 7)))
                    if key > best_key:
                        best_key = key
                        sweep_best = {"w_fp": w_fp, "c_lo": c_lo, "c_hi": c_hi, **_metrics_dict(rs)}
        if sweep_best is not None:
            print(
                f"  Sweep best (w_fp={sweep_best['w_fp']:.2f}, cw={sweep_best['c_lo']:.2f}..{sweep_best['c_hi']:.2f}): "
                f"T1={sweep_best['t1']:6.1%}  T5={sweep_best['t5']:6.1%}  T7={sweep_best['t7']:6.1%}  med={sweep_best['med']}"
            )

    def _slice_table(title: str, key_fn: Any) -> dict[str, dict[str, Any]]:
        print(f"  By {title}:")
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(items):
            buckets[str(key_fn(it))].append(i)
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(buckets.keys()):
            idx_arr = np.asarray(buckets[k], dtype=np.int64)
            print(
                f"    {k:28s} | Model {_fmt(r_mod[idx_arr])} | Blend {_fmt(r_blend[idx_arr])}"
            )
            out[k] = {
                "model": _metrics_dict(r_mod[idx_arr]),
                "blend": _metrics_dict(r_blend[idx_arr]),
            }
        return out

    by_split = _slice_table("split", lambda it: it["split"])
    by_synth = _slice_table("synth", lambda it: it["synth"])
    by_ctx = _slice_table("context_type", lambda it: it["context_type"])
    by_pack = _slice_table("pack_id", lambda it: it["pack_id"].replace("S2/iBenji/", ""))

    # Failure-mode diagnostics
    hit_mask = r_blend == 1
    miss_mask = r_blend > 1
    mod_hit_mask = r_mod == 1
    mod_miss_mask = r_mod > 1

    def _avg_diag(mask: np.ndarray, key: str) -> float:
        idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            return 0.0
        return float(np.mean([preset_diags[int(i)][key] for i in idxs]))

    tag_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "blend_miss": 0, "model_miss": 0})
    for i, it in enumerate(items):
        for t in it.get("s2_tags", []) or ["(none/S1)"]:
            tag_stats[t]["n"] += 1
            if r_blend[i] > 1:
                tag_stats[t]["blend_miss"] += 1
            if r_mod[i] > 1:
                tag_stats[t]["model_miss"] += 1

    fp_domain_counts = Counter()
    for i in np.flatnonzero(miss_mask).tolist():
        pred_p = presets[int(valid_idx[int(pred_blend[i])])]
        fp_domain_counts[pred_p.get("domain", "core")] += 1

    print("\n  Failure Diagnostics (Blend & Model-only):")
    print(
        f"    Late >1s RMS ratio   | Blend hits={_avg_diag(hit_mask, 'late_rms_ratio'):.3f} vs misses={_avg_diag(miss_mask, 'late_rms_ratio'):.3f} | "
        f"Model hits={_avg_diag(mod_hit_mask, 'late_rms_ratio'):.3f} vs misses={_avg_diag(mod_miss_mask, 'late_rms_ratio'):.3f}"
    )
    print(
        f"    Late >1s spec drift  | Blend hits={_avg_diag(hit_mask, 'late_spec_drift'):.3f} vs misses={_avg_diag(miss_mask, 'late_spec_drift'):.3f} | "
        f"Model hits={_avg_diag(mod_hit_mask, 'late_spec_drift'):.3f} vs misses={_avg_diag(mod_miss_mask, 'late_spec_drift'):.3f}"
    )
    print(
        f"    10-anchor self-sim   | Blend hits={_avg_diag(hit_mask, 'anchor_self_sim'):.3f} vs misses={_avg_diag(miss_mask, 'anchor_self_sim'):.3f} | "
        f"Model hits={_avg_diag(mod_hit_mask, 'anchor_self_sim'):.3f} vs misses={_avg_diag(mod_miss_mask, 'anchor_self_sim'):.3f}"
    )
    print(
        f"    Own max anchor cos   | Model hits={float(np.mean(np.asarray(own_anchor_max_cos)[mod_hit_mask])) if np.any(mod_hit_mask) else 0:.3f} "
        f"vs misses={float(np.mean(np.asarray(own_anchor_max_cos)[mod_miss_mask])) if np.any(mod_miss_mask) else 0:.3f}"
    )
    print(f"    False-positive domain (Blend misses): {dict(fp_domain_counts)}")
    print("    By Serum 2 tag (n >= 5):")
    for tag, st in sorted(tag_stats.items(), key=lambda kv: -kv[1]["n"]):
        if st["n"] >= 5:
            print(
                f"      {tag:14s}: n={st['n']:3d} | Blend miss={st['blend_miss']:2d} ({st['blend_miss']/st['n']:5.1%}) | "
                f"Model miss={st['model_miss']:2d} ({st['model_miss']/st['n']:5.1%})"
            )

    misses_detail: list[dict[str, Any]] = []
    worst_idx = [int(i) for i in np.argsort(-r_blend) if r_blend[i] > 1][:show_misses]
    if worst_idx:
        print(f"\n  Top-{len(worst_idx)} worst Blend misses (of {int(miss_mask.sum())}):")
        for i in worst_idx:
            it = items[i]
            pred_p = presets[int(valid_idx[int(pred_blend[i])])]
            d = preset_diags[i]
            row = {
                "file": it["file"],
                "preset_name": it["preset_name"],
                "pack_id": it["pack_id"],
                "split": it["split"],
                "context_type": it["context_type"],
                "note": it["note"],
                "length": it["length"],
                "rank_blend": int(r_blend[i]),
                "rank_model": int(r_mod[i]),
                "pred_name": pred_p["preset_name"],
                "pred_domain": pred_p.get("domain", "core"),
                "late_rms_ratio": round(d["late_rms_ratio"], 3),
                "late_spec_drift": round(d["late_spec_drift"], 3),
                "anchor_self_sim": round(d["anchor_self_sim"], 3),
                "s2_tags": it.get("s2_tags", []),
            }
            misses_detail.append(row)
            print(
                f"    rk={row['rank_blend']:4d} (mod={row['rank_model']:4d}) | {row['context_type']:14s} | "
                f"n={row['note']:2d} | {row['preset_name'][:26]:26s} -> {row['pred_name'][:26]:26s} [{row['pred_domain']}] | "
                f"late={row['late_rms_ratio']:.2f}/d={row['late_spec_drift']:.2f}/self={row['anchor_self_sim']:.2f}"
            )

    return {
        "pool_size": int(valid_idx.size),
        "n_groups": n_groups,
        "model": _metrics_dict(r_mod),
        "fp": _metrics_dict(r_fp),
        "clap": _metrics_dict(r_clap),
        "fp_clap": _metrics_dict(r_fp_clap),
        "blend": _metrics_dict(r_blend),
        "sweep_best": sweep_best,
        "by_split": by_split,
        "by_synth": by_synth,
        "by_context": by_ctx,
        "by_pack": by_pack,
        "diagnostics": {
            "blend_hit_late_rms": _avg_diag(hit_mask, "late_rms_ratio"),
            "blend_miss_late_rms": _avg_diag(miss_mask, "late_rms_ratio"),
            "blend_hit_late_drift": _avg_diag(hit_mask, "late_spec_drift"),
            "blend_miss_late_drift": _avg_diag(miss_mask, "late_spec_drift"),
            "blend_hit_self_sim": _avg_diag(hit_mask, "anchor_self_sim"),
            "blend_miss_self_sim": _avg_diag(miss_mask, "anchor_self_sim"),
            "fp_domain_counts": dict(fp_domain_counts),
            "tag_stats": {k: dict(v) for k, v in tag_stats.items()},
        },
        "worst_misses": misses_detail,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--complex-only", action="store_true", help="Skip loading core data/index pool.")
    ap.add_argument("--reembed-core-from", type=Path, default=None, help="Re-embed core presets from dataset_v2 shards instead of loading data/index/timbre.npy.")
    ap.add_argument("--anchors", type=int, default=10)
    ap.add_argument("--sweep", action="store_true", help="Sweep blend weights on each pool.")
    ap.add_argument("--show-misses", type=int, default=25)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    eval_dir = args.eval_dir.resolve()
    gmeta = json.loads((eval_dir / "gallery_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    c_presets = gmeta["presets"]
    c_a2p = np.asarray(gmeta["anchor_to_preset"], dtype=np.int64)
    c_fp = np.load(str(eval_dir / "gallery_fp.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    c_clap = np.load(str(eval_dir / "gallery_clap.npy")).astype(np.float32)

    with np.load(str(eval_dir / "gallery_clips.npz"), allow_pickle=False) as d:
        flat = np.asarray(d["audio_flat"], dtype=np.float16)
        offs = np.asarray(d["offsets"], dtype=np.int64)
    c_clips = [flat[int(offs[i]) : int(offs[i + 1])].astype(np.float32) for i in range(len(offs) - 1)]

    with np.load(str(eval_dir / "clap_cache.npz"), allow_pickle=False) as cc:
        clap_by_file = {str(fn): np.asarray(vec, dtype=np.float32) for fn, vec in zip(cc["files"].tolist(), cc["embeddings"])}

    embedder = TimbreEmbedder(model_path=args.onnx, threads=args.threads)
    print(f"Embedding {len(c_clips)} complex gallery clips with {args.onnx.name} ...", flush=True)
    c_timbre = embedder.embed_waveforms(c_clips, batch_size=64).astype(np.float32)

    q_timbre_list: list[np.ndarray] = []
    q_fp_list: list[np.ndarray] = []
    q_clap_list: list[np.ndarray] = []
    lat_ms: list[float] = []
    for it in items:
        y = F.load_mono(eval_dir / it["file"])
        t0 = time.perf_counter()
        qt = embedder.embed_waveform(y)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        q_timbre_list.append(qt)
        q_fp_list.append(F.query_fingerprints(y))
        q_clap_list.append(clap_by_file[it["file"]])

    print(f"CPU query embedding median latency ({args.threads}t): {statistics.median(lat_ms):.2f} ms", flush=True)

    c_slots, c_max_anc = _build_slots(c_a2p, len(c_presets))
    c_valid = np.ones(len(c_presets), dtype=bool)
    c_gids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(c_presets)], dtype=np.int64)
    c_path_to_idx = {p["preset_path"]: i for i, p in enumerate(c_presets)}
    c_targets = [c_path_to_idx[it["preset_path"]] for it in items]

    preset_diags = _compute_gallery_diagnostics(c_clips, c_a2p, c_timbre, len(c_presets))

    out_payload: dict[str, Any] = {
        "onnx": str(args.onnx),
        "eval_dir": str(eval_dir),
        "cpu_query_ms_median": round(statistics.median(lat_ms), 2),
        "pools": {},
    }

    out_payload["pools"]["complex_only"] = _score_pool(
        pool_name="complex_only",
        q_timbre_list=q_timbre_list,
        q_fp_list=q_fp_list,
        q_clap_list=q_clap_list,
        gal_timbre=c_timbre,
        gal_fp=c_fp,
        gal_clap=c_clap,
        t_a2p=c_a2p,
        t_slots=c_slots,
        t_max_anchors=c_max_anc,
        fp_a2p=c_a2p,
        fp_slots=c_slots,
        fp_max_anchors=c_max_anc,
        valid_mask=c_valid,
        group_ids=c_gids,
        target_preset_indices=c_targets,
        presets=c_presets,
        items=items,
        preset_diags=preset_diags,
        show_misses=args.show_misses,
        do_sweep=args.sweep,
    )

    if not args.complex_only:
        idx_dir = _resolve_index_dir()
        raw_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
        core_presets = raw_meta["presets"]
        core_fp = np.load(str(idx_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
        core_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
        core_a2p = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)

        if args.reembed_core_from is not None:
            core_timbre, core_t_a2p, core_covered = _reembed_core_from_dataset(
                args.reembed_core_from, core_presets, embedder, args.anchors
            )
            out_payload["core_reembed_covered"] = core_covered
        else:
            emb_dim = int(c_timbre.shape[1])
            raw_t = np.load(str(idx_dir / "timbre.npy")).astype(np.float32)
            if raw_t.size % emb_dim != 0:
                raise RuntimeError(
                    f"data/index/timbre.npy size {raw_t.size} does not divide by emb_dim={emb_dim}; "
                    f"pass --reembed-core-from data/train/dataset_v2"
                )
            core_timbre = raw_t.reshape(-1, emb_dim)
            core_t_a2p = core_a2p

        for p in core_presets:
            p.setdefault("domain", "core")

        n_core = len(core_presets)
        max_core_gid = max((int(p.get("group_id", i)) for i, p in enumerate(core_presets)), default=0)
        comb_presets = core_presets + c_presets
        comb_timbre = np.vstack([core_timbre, c_timbre])
        comb_fp = np.vstack([core_fp, c_fp])
        comb_clap = np.vstack([core_clap, c_clap])
        comb_t_a2p = np.concatenate([core_t_a2p, c_a2p + n_core])
        comb_t_slots, comb_t_max_anc = _build_slots(comb_t_a2p, len(comb_presets))
        comb_fp_a2p = np.concatenate([core_a2p, c_a2p + n_core])
        comb_fp_slots, comb_fp_max_anc = _build_slots(comb_fp_a2p, len(comb_presets))

        comb_valid = np.asarray([not is_arp_preset(p) for p in comb_presets], dtype=bool)
        comb_gids = np.asarray(
            [int(p.get("group_id", i)) for i, p in enumerate(core_presets)]
            + [max_core_gid + 100000 + int(p.get("group_id", i)) for i, p in enumerate(c_presets)],
            dtype=np.int64,
        )
        comb_targets = [n_core + t for t in c_targets]

        out_payload["pools"]["combined_full"] = _score_pool(
            pool_name="combined_full",
            q_timbre_list=q_timbre_list,
            q_fp_list=q_fp_list,
            q_clap_list=q_clap_list,
            gal_timbre=comb_timbre,
            gal_fp=comb_fp,
            gal_clap=comb_clap,
            t_a2p=comb_t_a2p,
            t_slots=comb_t_slots,
            t_max_anchors=comb_t_max_anc,
            fp_a2p=comb_fp_a2p,
            fp_slots=comb_fp_slots,
            fp_max_anchors=comb_fp_max_anc,
            valid_mask=comb_valid,
            group_ids=comb_gids,
            target_preset_indices=comb_targets,
            presets=comb_presets,
            items=items,
            preset_diags=preset_diags,
            show_misses=args.show_misses,
            do_sweep=args.sweep,
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
