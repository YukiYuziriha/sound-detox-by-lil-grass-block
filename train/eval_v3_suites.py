"""Evaluate TimbreEncoder ONNX + FP + CLAP on the 5 new v3 suites, hubness, confusion matrix & Clips check.

Run under the app venv:
    .venv\\Scripts\\python.exe -m train.eval_v3_suites --onnx models/timbre_encoder_v2.onnx --json data/train/logs/v2_eval_v3_suites.json --clips-check
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT, load_config
from src import features as F
from src.search import is_arp_preset
from src.timbre import TimbreEmbedder
from train.eval_complex import _aggregate_anchor_scores, _build_slots, _compute_ranks, _fmt, _metrics_dict, _resolve_index_dir

DEFAULT_EVAL_ROOT = PROJECT_ROOT / "data" / "eval"
DEFAULT_ONNX = PROJECT_ROOT / "models" / "timbre_encoder_v2.onnx"
NEW_SUITE_NAMES = (
    "polyphony-heldout",
    "loops-heldout",
    "pitch-offset-sweep",
    "envelope-variants",
    "tweak-heldout",
)


def _score_suite_on_pool(
    suite_name: str,
    suite_dir: Path,
    embedder: TimbreEmbedder,
    gal_timbre: np.ndarray,
    gal_fp: np.ndarray,
    gal_clap: np.ndarray,
    t_a2p: np.ndarray,
    t_slots: np.ndarray,
    t_max_anc: int,
    fp_a2p: np.ndarray,
    fp_slots: np.ndarray,
    fp_max_anc: int,
    valid_idx: np.ndarray,
    inv_idx: np.ndarray,
    n_groups: int,
    path_to_pos: dict[str, int],
    presets: list[dict[str, Any]],
    group_ids: np.ndarray,
    pool_label: str,
) -> dict[str, Any]:
    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    with np.load(str(suite_dir / "clap_cache.npz"), allow_pickle=False) as cc:
        clap_by_file = {str(fn): np.asarray(vec, dtype=np.float32) for fn, vec in zip(cc["files"].tolist(), cc["embeddings"])}

    # Filter items whose target preset exists in valid pool
    kept_items: list[dict[str, Any]] = []
    targets: list[int] = []
    for it in items:
        norm_p = os.path.normcase(str(Path(it["preset_path"]).resolve()))
        pos = path_to_pos.get(norm_p)
        if pos is not None:
            kept_items.append(it)
            targets.append(pos)

    if not kept_items:
        return {"suite": suite_name, "pool": pool_label, "n": 0}

    targets_arr = np.asarray(targets, dtype=np.int64)
    n_presets = len(presets)
    m_rows, f_rows, c_rows, alpha_rows = [], [], [], []
    lat_ms: list[float] = []

    for it in kept_items:
        y = F.load_mono(suite_dir / it["file"])
        t0 = time.perf_counter()
        qt = embedder.embed_waveform(y)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        t_anc = gal_timbre @ qt
        t_sc, _ = _aggregate_anchor_scores(t_anc, t_a2p, t_slots, n_presets, t_max_anc, tau=0.05)

        qfp = F.query_fingerprints(y)
        fp_anc = (gal_fp @ qfp.T).max(axis=1)
        fp_sc, best_slot = _aggregate_anchor_scores(fp_anc, fp_a2p, fp_slots, n_presets, fp_max_anc, tau=0.05)

        top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
        med_slot = float(np.median(best_slot[top_fp]))
        alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))

        qc = clap_by_file[it["file"]]
        c_sc = gal_clap @ qc

        m_rows.append(t_sc[valid_idx])
        f_rows.append(fp_sc[valid_idx])
        c_rows.append(c_sc[valid_idx])
        alpha_rows.append(alpha)

    m_mat = np.stack(m_rows)
    f_mat = np.stack(f_rows)
    c_mat = np.stack(c_rows)
    cw_vec = (0.08 + np.asarray(alpha_rows, dtype=np.float32)[:, None] * (0.30 - 0.08))
    blend_mat = (1.0 * m_mat + 0.25 * f_mat + cw_vec * c_mat) / (1.25 + cw_vec)

    r_mod, pred_mod = _compute_ranks(m_mat, targets_arr, inv_idx, n_groups)
    r_fp, _ = _compute_ranks(f_mat, targets_arr, inv_idx, n_groups)
    r_blend, pred_blend = _compute_ranks(blend_mat, targets_arr, inv_idx, n_groups)

    print(f"\n--- {suite_name} [{pool_label}] (n={len(kept_items)}, pool={valid_idx.size}, groups={n_groups}) ---")
    print(f"  Model only : {_fmt(r_mod)}")
    print(f"  FP only    : {_fmt(r_fp)}")
    print(f"  Blend      : {_fmt(r_blend)}")

    def _slice(title: str, fn: Any) -> dict[str, Any]:
        buckets: dict[str, list[int]] = collections.defaultdict(list)
        for i, it in enumerate(kept_items):
            buckets[str(fn(it))].append(i)
        out: dict[str, Any] = {}
        print(f"  By {title}:")
        for k in sorted(buckets.keys()):
            idx_a = np.asarray(buckets[k], dtype=np.int64)
            print(f"    {k:26s} | Mod {_fmt(r_mod[idx_a])} | Blend {_fmt(r_blend[idx_a])}")
            out[k] = {"model": _metrics_dict(r_mod[idx_a]), "blend": _metrics_dict(r_blend[idx_a])}
        return out

    slices: dict[str, Any] = {"by_domain": _slice("domain", lambda it: it.get("domain", "core"))}
    if suite_name == "polyphony-heldout":
        slices["by_is_mono"] = _slice("is_mono", lambda it: "mono" if it.get("is_mono") else "poly")
        slices["by_polyphony"] = _slice("polyphony", lambda it: it.get("polyphony"))
        slices["by_pattern_source"] = _slice("pattern_source", lambda it: str(it.get("pattern_source")).split("/")[0])
        slices["by_voicing"] = _slice("voicing", lambda it: it.get("voicing"))
    elif suite_name == "loops-heldout":
        slices["by_has_drums"] = _slice("has_drums", lambda it: f"drums={it.get('has_drums')}")
        slices["by_drum_stem_mode"] = _slice("drum_stem_mode", lambda it: it.get("drum_stem_mode"))
        slices["by_snr_db"] = _slice("snr_db", lambda it: it.get("snr_db"))
        slices["by_pattern_source"] = _slice("pattern_source", lambda it: str(it.get("pattern_source")).split("/")[0])
        slices["by_gated"] = _slice("gated", lambda it: f"gated={it.get('gated')}")
    elif suite_name == "pitch-offset-sweep":
        slices["by_offset"] = _slice("semitone_offset", lambda it: it.get("semitone_offset"))
        slices["by_register_band"] = _slice("register_band", lambda it: it.get("register_band"))
    elif suite_name == "envelope-variants":
        slices["by_variant_type"] = _slice("variant_type", lambda it: it.get("variant_type"))
        # Near-pair partner confusion check
        pair_idxs = [i for i, it in enumerate(kept_items) if it.get("is_near_pair")]
        if pair_idxs:
            partner_wins = 0
            for i in pair_idxs:
                pred_p = presets[int(valid_idx[int(pred_blend[i])])]
                if os.path.normcase(str(Path(pred_p["preset_path"]).resolve())) == os.path.normcase(
                    str(Path(kept_items[i]["pair_partner_path"]).resolve())
                ):
                    partner_wins += 1
            print(f"    Near-pair partner confusion (Blend): {partner_wins}/{len(pair_idxs)}")
            slices["near_pair_partner_confusions"] = {"count": partner_wins, "n": len(pair_idxs)}
    elif suite_name == "tweak-heldout":
        slices["by_tweak_level"] = _slice("tweak_level", lambda it: it.get("tweak_level"))
        slices["by_synth"] = _slice("synth", lambda it: it.get("synth"))

    # Collect top-1 miss details for confusion matrix & hubness
    miss_records: list[dict[str, Any]] = []
    for i in np.flatnonzero(r_blend > 1).tolist():
        it = kept_items[i]
        pred_idx = int(valid_idx[int(pred_blend[i])])
        pred_p = presets[pred_idx]
        miss_records.append(
            {
                "suite": suite_name,
                "true_cat": str(it.get("category", "other")),
                "pred_cat": str(pred_p.get("category", "other")),
                "true_preset": it["preset_name"],
                "pred_preset": pred_p["preset_name"],
                "pred_path": pred_p["preset_path"],
                "pred_domain": pred_p.get("domain", "core"),
                "rank_blend": int(r_blend[i]),
                "rank_model": int(r_mod[i]),
            }
        )

    return {
        "suite": suite_name,
        "pool": pool_label,
        "n": len(kept_items),
        "pool_size": int(valid_idx.size),
        "n_groups": n_groups,
        "cpu_query_ms_median": round(statistics.median(lat_ms), 2),
        "model": _metrics_dict(r_mod),
        "fp": _metrics_dict(r_fp),
        "blend": _metrics_dict(r_blend),
        "slices": slices,
        "miss_records": miss_records,
    }


def run_clips_check(embedder: TimbreEmbedder, splits_path: Path, samples_dir: Path) -> dict[str, Any]:
    """Compare v2 matching score & rank on Clip-tagged presets with Clips ON vs Clips OFF."""
    import serum2_preset_loader
    from src.renderer import BatchHostSession, SilentRenderError, _ascii_temp_dir, postprocess_audio
    from train.render_dataset import onset_align_clip

    cfg = load_config()
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    all_presets = splits_data["presets"]

    # Collect Clip-tagged presets in real_samples + up to 8 held-out Clip-tagged presets
    manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8")) if (samples_dir / "manifest.json").is_file() else {"items": []}
    rs_clip = [it for it in manifest.get("items", []) if it.get("is_clip_tagged")]
    ho_clip = [
        r for r in all_presets.values()
        if r["synth"] == "serum2" and "Clip" in r.get("s2_tags", []) and r["split"] in ("val", "test") and not r.get("is_arp", False)
    ][:8]

    print(f"\n=== Clips Check: real_samples Clip-tagged={len(rs_clip)}, held-out Clip-tagged sample={len(ho_clip)} ===")
    if not rs_clip and not ho_clip:
        return {"n_real_samples_clip": 0, "n_heldout_clip": 0, "items": []}

    sess = BatchHostSession("serum2", cfg.serum2_plugin_path, sample_rate=cfg.sample_rate)

    def _render_anchors(preset_path: Path, disable_clip: bool) -> tuple[np.ndarray, list[int]]:
        _, tree = serum2_preset_loader.decode_preset_file(str(preset_path))
        if disable_clip and isinstance(tree.get("ClipPlayer0"), dict) and isinstance(tree["ClipPlayer0"].get("plainParams"), dict):
            tree = copy.deepcopy(tree)
            tree["ClipPlayer0"]["plainParams"]["kParamEnabled"] = 0.0
        blob = serum2_preset_loader.convert_preset_tree(tree)
        clips: list[np.ndarray] = []
        notes: list[int] = []
        for n in F.ANCHOR_NOTES:
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
                tf.write(blob)
                tmp = tf.name
            try:
                sess._synth.load_state(tmp)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            time.sleep(0.03)
            raw = sess.render_note(n, F.ANCHOR_NOTE_SEC, F.ANCHOR_TAIL_SEC, 100)
            try:
                c = onset_align_clip(raw, cfg.sample_rate).astype(np.float32)
                clips.append(c)
                notes.append(n)
            except SilentRenderError:
                continue
        if not clips:
            return np.zeros((0, 0), dtype=np.float32), []
        embs = embedder.embed_waveforms(clips, batch_size=16).astype(np.float32)
        return embs, notes

    def _max_cos_softmax(embs: np.ndarray, q_emb: np.ndarray, tau: float = 0.05) -> float:
        if embs.shape[0] == 0:
            return -1.0
        sims = embs @ q_emb
        mx = float(np.max(sims))
        ex = np.exp((sims - mx) / tau)
        return float(np.sum(ex * sims) / max(float(np.sum(ex)), 1e-12))

    rows: list[dict[str, Any]] = []
    # Check real_samples Clip-tagged items against their WAVs
    for it in rs_clip:
        q_y = F.load_mono(samples_dir / it["file"])
        q_emb = embedder.embed_waveform(q_y)
        pp = Path(it["preset_path"])
        embs_on, _ = _render_anchors(pp, disable_clip=False)
        embs_off, _ = _render_anchors(pp, disable_clip=True)
        sc_on = _max_cos_softmax(embs_on, q_emb)
        sc_off = _max_cos_softmax(embs_off, q_emb)
        rows.append({"kind": "real_sample", "file": it["file"], "preset": it["preset_name"], "score_clip_on": round(sc_on, 4), "score_clip_off": round(sc_off, 4), "delta": round(sc_off - sc_on, 4)})
        print(f"  [real_sample] {it['file']} ({it['preset_name']}): ON={sc_on:.4f} vs OFF={sc_off:.4f} (delta={sc_off - sc_on:+.4f})")

    # Check held-out Clip presets using a clean single-note query rendered WITH Clip OFF (simulating user turning clips off)
    for r in ho_clip:
        pp = Path(r["preset_path"])
        _, tree = serum2_preset_loader.decode_preset_file(str(pp))
        t_off = copy.deepcopy(tree)
        if isinstance(t_off.get("ClipPlayer0"), dict) and isinstance(t_off["ClipPlayer0"].get("plainParams"), dict):
            t_off["ClipPlayer0"]["plainParams"]["kParamEnabled"] = 0.0
        blob_off = serum2_preset_loader.convert_preset_tree(t_off)
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
            tf.write(blob_off)
            tmp = tf.name
        try:
            sess._synth.load_state(tmp)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        time.sleep(0.03)
        try:
            q_raw = sess.render_note(57, 1.0, 0.2, 100)
            q_mono = F.to_mono_feature_sr(postprocess_audio(q_raw, cfg.sample_rate), cfg.sample_rate)
        except SilentRenderError:
            continue
        q_emb = embedder.embed_waveform(q_mono)
        embs_on, _ = _render_anchors(pp, disable_clip=False)
        embs_off, _ = _render_anchors(pp, disable_clip=True)
        sc_on = _max_cos_softmax(embs_on, q_emb)
        sc_off = _max_cos_softmax(embs_off, q_emb)
        rows.append({"kind": "heldout_clip_off_query", "preset": r["preset_name"], "score_clip_on": round(sc_on, 4), "score_clip_off": round(sc_off, 4), "delta": round(sc_off - sc_on, 4)})
        print(f"  [heldout_clip] {r['preset_name'][:34]:34s}: ON={sc_on:.4f} vs OFF={sc_off:.4f} (delta={sc_off - sc_on:+.4f})")

    mean_delta = float(np.mean([x["delta"] for x in rows])) if rows else 0.0
    print(f"  Mean score delta (Clips OFF - Clips ON): {mean_delta:+.4f} across {len(rows)} presets")
    return {"n_real_samples_clip": len(rs_clip), "n_heldout_clip": len(ho_clip), "mean_delta": round(mean_delta, 4), "items": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--splits", type=Path, default=PROJECT_ROOT / "data" / "train" / "splits.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gallery-only", action="store_true")
    ap.add_argument("--clips-check", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    eval_root = args.eval_root.resolve()
    gal_dir = eval_root / "v3_heldout_gallery"
    gmeta = json.loads((gal_dir / "gallery_meta.json").read_text(encoding="utf-8"))
    g_presets = gmeta["presets"]
    g_a2p = np.asarray(gmeta["anchor_to_preset"], dtype=np.int64)
    g_fp = np.load(str(gal_dir / "gallery_fp.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    g_clap = np.load(str(gal_dir / "gallery_clap.npy")).astype(np.float32)

    with np.load(str(gal_dir / "gallery_clips.npz"), allow_pickle=False) as d:
        flat = np.asarray(d["audio_flat"], dtype=np.float16)
        offs = np.asarray(d["offsets"], dtype=np.int64)
    g_clips = [flat[int(offs[i]) : int(offs[i + 1])].astype(np.float32) for i in range(len(offs) - 1)]

    embedder = TimbreEmbedder(model_path=args.onnx, threads=args.threads)
    print(f"Embedding {len(g_clips)} held-out gallery anchors with {args.onnx.name} ...", flush=True)
    g_timbre = embedder.embed_waveforms(g_clips, batch_size=64).astype(np.float32)
    g_slots, g_max_anc = _build_slots(g_a2p, len(g_presets))

    g_valid = np.ones(len(g_presets), dtype=np.int64)
    g_valid_idx = np.flatnonzero(g_valid)
    g_gids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(g_presets)], dtype=np.int64)
    _, g_inv = np.unique(g_gids[g_valid_idx], return_inverse=True)
    g_n_groups = int(g_inv.max()) + 1
    g_path_to_pos = {os.path.normcase(str(Path(p["preset_path"]).resolve())): i for i, p in enumerate(g_presets)}

    out_payload: dict[str, Any] = {"onnx": str(args.onnx), "gallery_only": {}, "combined_pool": {}}
    all_misses_comb: list[dict[str, Any]] = []

    for sname in NEW_SUITE_NAMES:
        sdir = eval_root / sname
        if not (sdir / "manifest.json").is_file():
            print(f"[skip missing suite] {sdir}")
            continue
        out_payload["gallery_only"][sname] = _score_suite_on_pool(
            sname,
            sdir,
            embedder,
            g_timbre,
            g_fp,
            g_clap,
            g_a2p,
            g_slots,
            g_max_anc,
            g_a2p,
            g_slots,
            g_max_anc,
            g_valid_idx,
            g_inv,
            g_n_groups,
            g_path_to_pos,
            g_presets,
            g_gids,
            pool_label="v3_heldout_gallery",
        )

    if not args.gallery_only:
        idx_dir = _resolve_index_dir()
        raw_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
        live_presets = raw_meta["presets"]
        live_fp = np.load(str(idx_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
        live_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
        live_a2p = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
        emb_dim = int(g_timbre.shape[1])
        live_timbre = np.load(str(idx_dir / "timbre.npy")).astype(np.float32).reshape(-1, emb_dim)

        # Enrich live_presets with splits.json category/domain when available
        splits_by_norm: dict[str, dict[str, Any]] = {}
        if args.splits.is_file():
            sp_data = json.loads(args.splits.read_text(encoding="utf-8"))["presets"]
            splits_by_norm = {os.path.normcase(str(Path(k).resolve())): v for k, v in sp_data.items()}

        live_norms: set[str] = set()
        for p in live_presets:
            norm = os.path.normcase(str(Path(p["preset_path"]).resolve()))
            live_norms.add(norm)
            sp_r = splits_by_norm.get(norm)
            if sp_r:
                p.setdefault("domain", sp_r.get("domain", "core"))
                p.setdefault("category", sp_r.get("category", "other"))
            else:
                p.setdefault("domain", "core")
                p.setdefault("category", "other")

        # Append only held-out gallery presets not already present in live index
        add_g_indices = [
            i for i, p in enumerate(g_presets)
            if os.path.normcase(str(Path(p["preset_path"]).resolve())) not in live_norms
        ]
        add_map = {old_i: len(live_presets) + new_off for new_off, old_i in enumerate(add_g_indices)}
        add_set = set(add_g_indices)

        add_anc_mask = np.asarray([int(a) in add_set for a in g_a2p.tolist()], dtype=bool)
        add_a2p = np.asarray([add_map[int(a)] for a in g_a2p[add_anc_mask].tolist()], dtype=np.int64)
        max_live_gid = max((int(p.get("group_id", i)) for i, p in enumerate(live_presets)), default=0)

        comb_presets = live_presets + [g_presets[i] for i in add_g_indices]
        comb_timbre = np.vstack([live_timbre, g_timbre[add_anc_mask]]) if add_g_indices else live_timbre
        comb_fp = np.vstack([live_fp, g_fp[add_anc_mask]]) if add_g_indices else live_fp
        comb_clap = np.vstack([live_clap, g_clap[add_g_indices]]) if add_g_indices else live_clap
        comb_a2p = np.concatenate([live_a2p, add_a2p]) if add_g_indices else live_a2p
        comb_slots, comb_max_anc = _build_slots(comb_a2p, len(comb_presets))

        comb_valid_idx = np.asarray([i for i, p in enumerate(comb_presets) if not is_arp_preset(p)], dtype=np.int64)
        comb_gids = np.asarray(
            [int(p.get("group_id", i)) for i, p in enumerate(live_presets)]
            + [max_live_gid + 100000 + int(g_presets[i].get("group_id", i)) for i in add_g_indices],
            dtype=np.int64,
        )
        _, comb_inv = np.unique(comb_gids[comb_valid_idx], return_inverse=True)
        comb_n_groups = int(comb_inv.max()) + 1
        comb_path_to_pos = {
            os.path.normcase(str(Path(comb_presets[int(orig_i)]["preset_path"]).resolve())): pos
            for pos, orig_i in enumerate(comb_valid_idx.tolist())
        }

        for sname in NEW_SUITE_NAMES:
            sdir = eval_root / sname
            if not (sdir / "manifest.json").is_file():
                continue
            res = _score_suite_on_pool(
                sname,
                sdir,
                embedder,
                comb_timbre,
                comb_fp,
                comb_clap,
                comb_a2p,
                comb_slots,
                comb_max_anc,
                comb_a2p,
                comb_slots,
                comb_max_anc,
                comb_valid_idx,
                comb_inv,
                comb_n_groups,
                comb_path_to_pos,
                comb_presets,
                comb_gids,
                pool_label=f"combined_live+v3 ({comb_valid_idx.size})",
            )
            out_payload["combined_pool"][sname] = res
            all_misses_comb.extend(res.get("miss_records", []))

        # Category confusion matrix & Hubness across all misses
        if all_misses_comb:
            conf: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
            hub_counts: collections.Counter[tuple[str, str, str]] = collections.Counter()
            for m in all_misses_comb:
                conf[m["true_cat"]][m["pred_cat"]] += 1
                hub_counts[(m["pred_preset"], m["pred_domain"], m["pred_path"])] += 1

            total_misses = len(all_misses_comb)
            top10_hits = sum(cnt for _, cnt in hub_counts.most_common(10))
            top50_hits = sum(cnt for _, cnt in hub_counts.most_common(50))
            print(f"\n=== Hubness Diagnostics across {total_misses} combined-pool Blend misses ===")
            print(f"  Unique wrong winners: {len(hub_counts)} | Top-10 hubs share: {top10_hits}/{total_misses} ({top10_hits/total_misses:.1%}) | Top-50 hubs share: {top50_hits}/{total_misses} ({top50_hits/total_misses:.1%})")
            for (pname, pdom, _pp), cnt in hub_counts.most_common(20):
                print(f"    {cnt:3d}x | {pname[:40]:40s} [{pdom}]")

            print("\n=== Category Confusion Matrix (Top-1 Misses: true -> top predicted) ===")
            conf_summary: dict[str, dict[str, int]] = {}
            for tcat, ctr in sorted(conf.items(), key=lambda kv: -sum(kv[1].values())):
                tot_c = sum(ctr.values())
                top_preds = ", ".join(f"{pc}:{c}" for pc, c in ctr.most_common(4))
                print(f"  {tcat:10s} (misses={tot_c:3d}): {top_preds}")
                conf_summary[tcat] = dict(ctr)

            out_payload["hubness"] = {
                "total_misses": total_misses,
                "unique_wrong_winners": len(hub_counts),
                "top10_share": round(top10_hits / total_misses, 4),
                "top50_share": round(top50_hits / total_misses, 4),
                "top20_hubs": [{"preset_name": pn, "domain": pd, "preset_path": pp, "count": cnt} for (pn, pd, pp), cnt in hub_counts.most_common(20)],
            }
            out_payload["category_confusion_misses"] = conf_summary

    if args.clips_check:
        out_payload["clips_check"] = run_clips_check(embedder, args.splits, eval_root / "real_samples")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"\nSaved v3 suites report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
