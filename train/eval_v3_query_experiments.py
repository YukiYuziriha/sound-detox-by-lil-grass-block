"""Quick tests on v2 ONNX: Stage 4.2 multi-window scoring, Stage 4.3 CSLS/AS-norm, Stage 2.5 envelope descriptor.

Run under the app venv (with --threads 4 while background render runs):
    .venv\\Scripts\\python.exe -m train.eval_v3_query_experiments --threads 4 --json data/train/logs/v2_stage4_quick_tests.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT
from src import features as F
from src.search import is_arp_preset
from src.timbre import TIMBRE_CLIP_SAMPLES, TIMBRE_SR, TimbreEmbedder
from train.envelope_desc import ENV_DIM, extract_envelope_descriptor
from train.eval_complex import _aggregate_anchor_scores, _build_slots, _compute_ranks, _fmt, _metrics_dict, _resolve_index_dir
from train.eval_real_samples import _load_splits_by_path, _truncate_active_audio, resolve_manifest
from train.eval_v3_suites import NEW_SUITE_NAMES
from train.query_notes import BasicPitchONNX, analyze_query_notes

DEFAULT_EVAL_ROOT = PROJECT_ROOT / "data" / "eval"
DEFAULT_ONNX = PROJECT_ROOT / "models" / "timbre_encoder_v2.onnx"


def extract_query_windows(y: np.ndarray, sr: int = TIMBRE_SR, max_windows: int = 6) -> list[np.ndarray]:
    """Extract primary clip plus onset/grid 1.0s windows for queries longer than 1.2s."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = TIMBRE_CLIP_SAMPLES
    if arr.size <= int(1.20 * sr):
        return [arr]

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return [arr]

    above = np.flatnonzero(np.abs(arr / peak) > 10.0 ** (-40.0 / 20.0))
    primary_start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))

    # Fast onset peaks via 256-sample frame RMS flux
    hop = 256
    n_frames = arr.size // hop
    cand_starts: list[tuple[int, float]] = [(primary_start, 1e9)]
    if n_frames >= 8:
        frames = arr[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        flux = np.maximum(0.0, np.diff(np.log1p(rms * 50.0), prepend=0.0))
        overall_rms = float(np.sqrt(np.mean(arr * arr)))
        thresh = max(0.15 * float(np.max(flux)), 0.20)
        for fi in range(1, n_frames - 1):
            if flux[fi] >= thresh and flux[fi] >= flux[fi - 1] and flux[fi] >= flux[fi + 1]:
                st = max(0, fi * hop - int(0.005 * sr))
                if st + int(0.25 * sr) >= arr.size:
                    continue
                seg = arr[st : st + win_len]
                seg_rms = float(np.sqrt(np.mean(seg * seg)))
                if seg_rms >= 0.15 * overall_rms:
                    cand_starts.append((st, float(flux[fi])))

    # Also add evenly spaced candidate windows across active region
    active_end = max(primary_start + int(0.5 * sr), arr.size - int(0.4 * sr))
    for st_f in np.linspace(primary_start, max(primary_start, active_end - int(0.5 * sr)), num=max_windows + 2):
        st = int(st_f)
        seg = arr[st : st + win_len]
        if seg.size >= int(0.25 * sr):
            seg_rms = float(np.sqrt(np.mean(seg * seg)))
            cand_starts.append((st, seg_rms))

    # Deduplicate keeping minimum ~0.22s separation
    min_sep = int(0.22 * sr)
    chosen: list[int] = [primary_start]
    # First prefer strongest onset peaks, then grid coverage
    for st, _score in cand_starts[1:]:
        if len(chosen) >= max_windows:
            break
        if all(abs(st - c) >= min_sep for c in chosen):
            chosen.append(st)

    return [arr[st : st + win_len] for st in chosen]


def extract_onset_gated_window_starts(y: np.ndarray, sr: int = TIMBRE_SR, max_windows: int = 6) -> list[int]:
    """Return start sample offsets for primary onset window plus genuine re-attack onsets."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = TIMBRE_CLIP_SAMPLES
    if arr.size <= int(1.20 * sr):
        return [0]

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6:
        return [0]

    above = np.flatnonzero(np.abs(arr / peak) > 10.0 ** (-40.0 / 20.0))
    primary_start = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))
    primary_seg = arr[primary_start : primary_start + win_len]
    primary_rms = max(float(np.sqrt(np.mean(primary_seg * primary_seg))), 1e-6)

    hop = 256
    n_frames = arr.size // hop
    if n_frames < 12:
        return [primary_start]

    frames = arr[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    flux = np.maximum(0.0, np.diff(np.log1p(rms * 50.0), prepend=0.0))
    max_flux = float(np.max(flux))
    thresh = max(0.25 * max_flux, 0.25)

    cands: list[tuple[int, float]] = []
    pre_samp = int(0.07 * sr)
    atk_samp = int(0.07 * sr)
    for fi in range(1, n_frames - 1):
        if flux[fi] < thresh or flux[fi] < flux[fi - 1] or flux[fi] < flux[fi + 1]:
            continue
        onset_samp = fi * hop
        st = max(0, onset_samp - int(0.005 * sr))
        if st < primary_start + int(0.24 * sr) or st + int(0.25 * sr) >= arr.size:
            continue
        pre = arr[max(0, onset_samp - pre_samp) : onset_samp]
        atk = arr[onset_samp : min(arr.size, onset_samp + atk_samp)]
        rms_pre = float(np.sqrt(np.mean(pre * pre))) if pre.size else 0.0
        rms_atk = float(np.sqrt(np.mean(atk * atk))) if atk.size else 0.0
        if rms_atk < 0.15 * peak:
            continue
        if not (rms_pre < 0.65 * rms_atk or flux[fi] >= 0.45 * max_flux):
            continue
        seg = arr[st : st + win_len]
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms >= 0.20 * primary_rms:
            cands.append((st, float(flux[fi])))

    if not cands:
        return [primary_start]

    min_sep = int(0.25 * sr)
    chosen: list[int] = [primary_start]
    for st, _sc in cands:
        if len(chosen) >= max_windows:
            break
        if all(abs(st - c) >= min_sep for c in chosen):
            chosen.append(st)

    return chosen


def extract_onset_gated_windows(y: np.ndarray, sr: int = TIMBRE_SR, max_windows: int = 6) -> list[np.ndarray]:
    """Extract primary onset window plus extra 1.0s windows ONLY at genuine re-attack onsets.

    Avoids slicing decay/reverb tails on sustained single notes or pads.
    """
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = TIMBRE_CLIP_SAMPLES
    starts = extract_onset_gated_window_starts(arr, sr=sr, max_windows=max_windows)
    return [arr[st : st + win_len] for st in starts]


def compute_anchor_hub_stats(
    gal_timbre: np.ndarray,
    a2p: np.ndarray,
    group_ids: np.ndarray,
    ks: tuple[int, ...] = (30, 50),
    chunk_size: int = 1024,
    cache_path: Path | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Compute per-anchor mean/std similarity to top-K nearest impostor (other-group) anchors."""
    n_anc = gal_timbre.shape[0]
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(str(cache_path), allow_pickle=False) as c:
                if int(c["n_anc"].item()) == n_anc:
                    stats = {}
                    for k in ks:
                        stats[k] = (
                            np.asarray(c[f"mean_{k}"], dtype=np.float32),
                            np.asarray(c[f"std_{k}"], dtype=np.float32),
                        )
                    print(f"Loaded cached CSLS hub stats for {n_anc} anchors from {cache_path.name}", flush=True)
                    return stats
        except Exception:
            pass

    t0 = time.monotonic()
    anc_gids = group_ids[a2p]
    max_k = max(ks)
    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {
        k: (np.zeros(n_anc, dtype=np.float32), np.ones(n_anc, dtype=np.float32)) for k in ks
    }

    for s in range(0, n_anc, chunk_size):
        e = min(n_anc, s + chunk_size)
        sim = gal_timbre[s:e] @ gal_timbre.T  # [C, N_anc]
        same_g = anc_gids[s:e, None] == anc_gids[None, :]
        sim[same_g] = -2.0
        # Exact top-max_k per row via argpartition
        k_eff = min(max_k, n_anc - 1)
        idx = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
        vals = np.take_along_axis(sim, idx, axis=1)
        vals = np.sort(vals, axis=1)[:, ::-1]  # descending
        for k in ks:
            top = vals[:, :k]
            stats[k][0][s:e] = np.mean(top, axis=1).astype(np.float32)
            stats[k][1][s:e] = np.maximum(np.std(top, axis=1), 1e-4).astype(np.float32)

    print(f"Computed CSLS/AS-norm hub stats for {n_anc} anchors in {time.monotonic() - t0:.2f}s", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_kw: dict[str, Any] = {"n_anc": np.array(n_anc, dtype=np.int64)}
        for k, (m_arr, s_arr) in stats.items():
            save_kw[f"mean_{k}"] = m_arr
            save_kw[f"std_{k}"] = s_arr
        np.savez(cache_path, **save_kw)
    return stats


def _agg_windows(mat_wn: np.ndarray, mode: str) -> np.ndarray:
    """Aggregate [W, N_presets] scores across query windows -> [N_presets]."""
    if mat_wn.shape[0] == 1 or mode == "single":
        return mat_wn[0]
    if mode == "mean":
        return np.mean(mat_wn, axis=0).astype(np.float32)
    if mode == "max":
        return np.max(mat_wn, axis=0).astype(np.float32)
    if mode.startswith("top"):
        k = min(int(mode[3:]), mat_wn.shape[0])
        part = np.sort(mat_wn, axis=0)[-k:]
        return np.mean(part, axis=0).astype(np.float32)
    if mode.startswith("softmax_"):
        tau = float(mode.split("_", 1)[1])
        mx = np.max(mat_wn, axis=0, keepdims=True)
        ex = np.exp((mat_wn - mx) / tau)
        return (np.sum(ex * mat_wn, axis=0) / np.maximum(np.sum(ex, axis=0), 1e-12)).astype(np.float32)
    raise ValueError(mode)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--splits", type=Path, default=PROJECT_ROOT / "data" / "train" / "splits.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gated-only", action="store_true", help="Fast re-eval comparing base_1w, CSLS, and onset-gated multi-window only.")
    ap.add_argument("--test-pitch-prior", action="store_true", help="Run Stage 4.1 soft pitch prior sweep on v2 + winning CSLS/gated config.")
    ap.add_argument("--json", type=Path, default=PROJECT_ROOT / "data" / "train" / "logs" / "v2_stage4_quick_tests.json")
    args = ap.parse_args()

    eval_root = args.eval_root.resolve()
    embedder = TimbreEmbedder(model_path=args.onnx, threads=args.threads)
    embedder.load()

    # Load v3_heldout_gallery + live index -> combined pool (7,440) and live pool (7,260)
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
    g_timbre = embedder.embed_waveforms(g_clips, batch_size=64).astype(np.float32)
    g_slots, g_max_anc = _build_slots(g_a2p, len(g_presets))

    # Envelope descriptors for v3_heldout_gallery anchors
    t_env0 = time.monotonic()
    g_env_vecs = np.stack([extract_envelope_descriptor(c)[0] for c in g_clips], axis=0).astype(np.float32)
    print(f"Extracted {len(g_clips)} gallery envelope descriptors in {time.monotonic() - t_env0:.2f}s", flush=True)

    idx_dir = _resolve_index_dir()
    raw_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
    live_presets = raw_meta["presets"]
    live_fp = np.load(str(idx_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    live_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
    live_a2p = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
    live_timbre = np.load(str(idx_dir / "timbre.npy")).astype(np.float32).reshape(-1, int(g_timbre.shape[1]))

    live_norms = {os.path.normcase(str(Path(p["preset_path"]).resolve())) for p in live_presets}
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

    hub_stats = compute_anchor_hub_stats(
        comb_timbre,
        comb_a2p,
        comb_gids,
        ks=(30, 50),
        cache_path=PROJECT_ROOT / "data" / "train" / "logs" / "v2_hub_stats_cache.npz",
    )

    # Build unified suite query list: 5 v3 suites + queries-realistic-1234-120 + real_samples (full + 0.35s)
    suites_data: dict[str, dict[str, Any]] = {}
    for sname in list(NEW_SUITE_NAMES) + ["queries-realistic-1234-120"]:
        sdir = eval_root / sname
        if not (sdir / "manifest.json").is_file():
            continue
        items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
        with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
            clap_map = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}
        q_entries = []
        for it in items:
            pos = comb_path_to_pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
            if pos is None:
                continue
            y = F.load_mono(sdir / it["file"])
            q_entries.append({"file": it["file"], "y": y, "clap": clap_map[it["file"]], "target": pos, "meta": it})
        suites_data[sname] = {"entries": q_entries}

    # Add real_samples
    rs_dir = eval_root / "real_samples"
    splits_by_path = _load_splits_by_path(rs_dir)
    rs_items = resolve_manifest(rs_dir, comb_presets, splits_by_path, specs=None)
    with np.load(str(rs_dir / "clap_cache.npz"), allow_pickle=False) as cc:
        rs_clap = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}
    rs_entries = []
    rs_035_entries = []
    for it in rs_items:
        pos = comb_path_to_pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
        if pos is None or it["file"] not in rs_clap:
            continue
        y = F.load_mono(rs_dir / it["file"])
        rs_entries.append({"file": it["file"], "y": y, "clap": rs_clap[it["file"]], "target": pos, "meta": it})
        rs_035_entries.append(
            {"file": it["file"], "y": _truncate_active_audio(y, TIMBRE_SR, 0.35), "clap": rs_clap[it["file"]], "target": pos, "meta": it}
        )
    suites_data["real_samples"] = {"entries": rs_entries}
    suites_data["real_samples_035s"] = {"entries": rs_035_entries}

    # Precompute window embeddings + FP + CSLS per-anchor scores once per suite for instant sweeping
    print("\n=== Precomputing single & multi-window embeddings across suites ===", flush=True)
    results_report: dict[str, Any] = {"onnx": str(args.onnx), "pool_size": int(comb_valid_idx.size), "suites": {}, "envelope_gallery_only": {}}

    lat_1w: list[float] = []
    lat_mw: list[float] = []
    lat_gated: list[float] = []
    miss_csls: list[str] = []
    miss_base: list[str] = []

    if args.gated_only:
        cfg_names = [
            "base_1w",
            "csls_k50_b0.3_1w",
            "csls_k50_b0.5_1w",
            "mw_gated_mean",
            "mw_gated_softmax_0.05",
            "mw_gated_softmax+csls_b0.35",
            "mw_gated_softmax+csls_b0.5",
            "mw_gated_fp_sfm+csls_b0.5",
        ]
    else:
        cfg_names = [
            "base_1w",
            "mw6_mean",
            "mw6_top3",
            "mw6_softmax_0.05",
            "mw6_fp_top3",
            "mw_gated_mean",
            "mw_gated_softmax_0.05",
            "csls_k50_b0.3_1w",
            "csls_k50_b0.5_1w",
            "csls_k30_b0.5_1w",
            "asnorm_k50_1w",
            "mw6_top3+csls_k50_b0.5",
            "mw6_mean+csls_k50_b0.3",
            "mw_gated_softmax+csls_b0.35",
            "mw_gated_softmax+csls_b0.5",
            "mw_gated_fp_sfm+csls_b0.5",
        ]

    for sname, sinfo in suites_data.items():
        entries = sinfo["entries"]
        n_q = len(entries)
        targets = np.asarray([e["target"] for e in entries], dtype=np.int64)
        n_p = len(comb_presets)

        m_mats = {k: np.zeros((n_q, comb_valid_idx.size), dtype=np.float32) for k in cfg_names}
        f_base = np.zeros((n_q, comb_valid_idx.size), dtype=np.float32)
        f_mw = np.zeros((n_q, comb_valid_idx.size), dtype=np.float32)
        f_gated = np.zeros((n_q, comb_valid_idx.size), dtype=np.float32)
        c_mat = np.zeros((n_q, comb_valid_idx.size), dtype=np.float32)
        cw_vec = np.zeros((n_q, 1), dtype=np.float32)

        h50_mean, h50_std = hub_stats[50]
        h30_mean, _ = hub_stats[30]
        gated_multi_count = 0

        for qi, ent in enumerate(entries):
            y = ent["y"]
            tg0 = time.perf_counter()
            wins_gated = extract_onset_gated_windows(y, sr=TIMBRE_SR, max_windows=6)
            qg_embs = embedder.embed_waveforms(wins_gated, batch_size=len(wins_gated)).astype(np.float32)
            tg1 = time.perf_counter()
            if len(wins_gated) > 1:
                lat_gated.append((tg1 - tg0) * 1000.0)
                gated_multi_count += 1
            else:
                lat_1w.append((tg1 - tg0) * 1000.0)

            tg_anc_all = qg_embs @ comb_timbre.T
            wg_raw, wg_c35, wg_c50, wg_c30 = [], [], [], []
            for wi in range(qg_embs.shape[0]):
                a_raw = tg_anc_all[wi]
                ps_raw, _ = _aggregate_anchor_scores(a_raw, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                wg_raw.append(ps_raw[comb_valid_idx])
                if wi == 0 or "mw_gated_softmax+csls_b0.35" in m_mats:
                    ps_35, _ = _aggregate_anchor_scores(a_raw - 0.35 * h50_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    wg_c35.append(ps_35[comb_valid_idx])
                if wi == 0 or "mw_gated_softmax+csls_b0.5" in m_mats or "mw_gated_fp_sfm+csls_b0.5" in m_mats:
                    ps_50, _ = _aggregate_anchor_scores(a_raw - 0.50 * h50_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    wg_c50.append(ps_50[comb_valid_idx])
                if wi == 0 and "csls_k50_b0.3_1w" in m_mats:
                    ps_30, _ = _aggregate_anchor_scores(a_raw - 0.30 * h50_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    wg_c30.append(ps_30[comb_valid_idx])

            wpg_raw = np.stack(wg_raw, axis=0)
            m_mats["base_1w"][qi] = wpg_raw[0]
            if "csls_k50_b0.3_1w" in m_mats:
                m_mats["csls_k50_b0.3_1w"][qi] = wg_c30[0]
            if "csls_k50_b0.5_1w" in m_mats:
                m_mats["csls_k50_b0.5_1w"][qi] = wg_c50[0]
            if "mw_gated_mean" in m_mats:
                m_mats["mw_gated_mean"][qi] = _agg_windows(wpg_raw, "mean")
            if "mw_gated_softmax_0.05" in m_mats:
                m_mats["mw_gated_softmax_0.05"][qi] = _agg_windows(wpg_raw, "softmax_0.05")
            if "mw_gated_softmax+csls_b0.35" in m_mats:
                m_mats["mw_gated_softmax+csls_b0.35"][qi] = _agg_windows(np.stack(wg_c35, axis=0), "softmax_0.05")
            if "mw_gated_softmax+csls_b0.5" in m_mats:
                m_mats["mw_gated_softmax+csls_b0.5"][qi] = _agg_windows(np.stack(wg_c50, axis=0), "softmax_0.05")
            if "mw_gated_fp_sfm+csls_b0.5" in m_mats:
                m_mats["mw_gated_fp_sfm+csls_b0.5"][qi] = m_mats["mw_gated_softmax+csls_b0.5"][qi]

            if not args.gated_only:
                t0 = time.perf_counter()
                wins = extract_query_windows(y, sr=TIMBRE_SR, max_windows=6)
                q_embs = embedder.embed_waveforms(wins, batch_size=len(wins)).astype(np.float32)
                if len(wins) > 1:
                    lat_mw.append((time.perf_counter() - t0) * 1000.0)
                t_anc_all = q_embs @ comb_timbre.T
                w_preset_raw, w_preset_csls05, w_preset_csls03 = [], [], []
                for wi in range(q_embs.shape[0]):
                    a_raw = t_anc_all[wi]
                    ps_raw, _ = _aggregate_anchor_scores(a_raw, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    w_preset_raw.append(ps_raw[comb_valid_idx])
                    ps_c5, _ = _aggregate_anchor_scores(a_raw - 0.5 * h50_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    w_preset_csls05.append(ps_c5[comb_valid_idx])
                    ps_c3, _ = _aggregate_anchor_scores(a_raw - 0.3 * h50_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                    w_preset_csls03.append(ps_c3[comb_valid_idx])
                wp_raw = np.stack(w_preset_raw, axis=0)
                wp_c5 = np.stack(w_preset_csls05, axis=0)
                wp_c3 = np.stack(w_preset_csls03, axis=0)
                m_mats["mw6_mean"][qi] = _agg_windows(wp_raw, "mean")
                m_mats["mw6_top3"][qi] = _agg_windows(wp_raw, "top3")
                m_mats["mw6_softmax_0.05"][qi] = _agg_windows(wp_raw, "softmax_0.05")
                m_mats["mw6_fp_top3"][qi] = _agg_windows(wp_raw, "top3")
                sc_c30, _ = _aggregate_anchor_scores(t_anc_all[0] - 0.5 * h30_mean, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                m_mats["csls_k30_b0.5_1w"][qi] = sc_c30[comb_valid_idx]
                a0 = t_anc_all[0]
                top_q_vals = np.sort(a0)[-50:]
                qm, qs = float(np.mean(top_q_vals)), max(float(np.std(top_q_vals)), 1e-4)
                a_as = 0.15 * 0.5 * (((a0 - h50_mean) / h50_std) + ((a0 - qm) / qs))
                sc_as, _ = _aggregate_anchor_scores(a_as, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                m_mats["asnorm_k50_1w"][qi] = sc_as[comb_valid_idx]
                m_mats["mw6_top3+csls_k50_b0.5"][qi] = _agg_windows(wp_c5, "top3")
                m_mats["mw6_mean+csls_k50_b0.3"][qi] = _agg_windows(wp_c3, "mean")

            # Fingerprint single & gated/grid multi-window
            qfp0 = F.query_fingerprints(y)
            fp_anc0 = (comb_fp @ qfp0.T).max(axis=1)
            fp_sc0, best_slot = _aggregate_anchor_scores(fp_anc0, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
            f_base[qi] = fp_sc0[comb_valid_idx]

            if len(wins_gated) > 1:
                fp_g_list = [f_base[qi]]
                for w in wins_gated[1:]:
                    qfpw = F.query_fingerprints(w)
                    if qfpw.size:
                        faw = (comb_fp @ qfpw.T).max(axis=1)
                        fsw, _ = _aggregate_anchor_scores(faw, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                        fp_g_list.append(fsw[comb_valid_idx])
                f_gated[qi] = _agg_windows(np.stack(fp_g_list, axis=0), "softmax_0.05")
            else:
                f_gated[qi] = f_base[qi]

            if not args.gated_only and len(wins) > 1:
                fp_w_list = [f_base[qi]]
                for w in wins[1:]:
                    qfpw = F.query_fingerprints(w)
                    if qfpw.size:
                        faw = (comb_fp @ qfpw.T).max(axis=1)
                        fsw, _ = _aggregate_anchor_scores(faw, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                        fp_w_list.append(fsw[comb_valid_idx])
                f_mw[qi] = _agg_windows(np.stack(fp_w_list, axis=0), "top3")
            else:
                f_mw[qi] = f_base[qi]

            top_fp = np.argpartition(-fp_sc0, min(5, fp_sc0.size) - 1)[: min(5, fp_sc0.size)]
            med_slot = float(np.median(best_slot[top_fp]))
            alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))
            cw_vec[qi, 0] = 0.08 + alpha * (0.30 - 0.08)
            c_mat[qi] = (comb_clap @ ent["clap"])[comb_valid_idx]

        print(f"\n=== Suite: {sname} (n={n_q}, gated_multi={gated_multi_count}/{n_q}) ===", flush=True)
        suite_res: dict[str, Any] = {}
        for k in cfg_names:
            if k == "mw_gated_fp_sfm+csls_b0.5":
                f_use = f_gated
            elif k in ("mw6_fp_top3", "mw6_top3+csls_k50_b0.5", "mw6_mean+csls_k50_b0.3"):
                f_use = f_mw
            else:
                f_use = f_base
            blend = (m_mats[k] + 0.25 * f_use + cw_vec * c_mat) / (1.25 + cw_vec)
            rm, _ = _compute_ranks(m_mats[k], targets, comb_inv, comb_n_groups)
            rb, pred_b = _compute_ranks(blend, targets, comb_inv, comb_n_groups)
            print(f"  {k:28s} | Mod {_fmt(rm)} | Blend {_fmt(rb)}", flush=True)
            suite_res[k] = {"model": _metrics_dict(rm), "blend": _metrics_dict(rb)}
            if k == "base_1w":
                for mi in np.flatnonzero(rb > 1).tolist():
                    miss_base.append(comb_presets[int(comb_valid_idx[int(pred_b[mi])])]["preset_name"])
            elif k == "mw_gated_softmax+csls_b0.5":
                for mi in np.flatnonzero(rb > 1).tolist():
                    miss_csls.append(comb_presets[int(comb_valid_idx[int(pred_b[mi])])]["preset_name"])

        results_report["suites"][sname] = suite_res

    if miss_base and miss_csls:
        def _hub_share(lst: list[str]) -> tuple[float, float]:
            ctr = collections.Counter(lst)
            return sum(c for _, c in ctr.most_common(10)) / len(lst), sum(c for _, c in ctr.most_common(50)) / len(lst)

        b10, b50 = _hub_share(miss_base)
        c10, c50 = _hub_share(miss_csls)
        print(f"\n=== Hubness change across all misses ===", flush=True)
        print(f"  base_1w        (misses={len(miss_base)}): Top-10={b10:.1%}, Top-50={b50:.1%}", flush=True)
        print(f"  csls_k50_b0.5  (misses={len(miss_csls)}): Top-10={c10:.1%}, Top-50={c50:.1%}", flush=True)
        results_report["hubness_compare"] = {
            "base_1w": {"misses": len(miss_base), "top10": round(b10, 4), "top50": round(b50, 4)},
            "csls_k50_b0.5": {"misses": len(miss_csls), "top10": round(c10, 4), "top50": round(c50, 4)},
        }

    # Stage 2.5 Explicit envelope descriptor sweep on v3_heldout_gallery (360 presets with clips on disk)
    if not args.gated_only:
        print("\n=== Stage 2.5 Explicit Envelope Descriptor Sweep on v3_heldout_gallery (360 presets) ===", flush=True)
    gal_gids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(g_presets)], dtype=np.int64)
    _, gal_inv = np.unique(gal_gids, return_inverse=True)
    gal_ng = int(gal_inv.max()) + 1
    gal_p2pos = {os.path.normcase(str(Path(p["preset_path"]).resolve())): i for i, p in enumerate(g_presets)}

    if not args.gated_only:
        for sname in NEW_SUITE_NAMES:
            sdir = eval_root / sname
            if sname not in suites_data:
                continue
            items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
            with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
                cmap = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}

            q_list = []
            tgts = []
            for it in items:
                pos = gal_p2pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
                if pos is not None:
                    q_list.append(it)
                    tgts.append(pos)
            tgts_arr = np.asarray(tgts, dtype=np.int64)
            nq = len(q_list)
            base_blend = np.zeros((nq, len(g_presets)), dtype=np.float32)
            env_mat = np.zeros((nq, len(g_presets)), dtype=np.float32)
            conf_arr = np.zeros(nq, dtype=np.float32)

            for qi, it in enumerate(q_list):
                y = F.load_mono(sdir / it["file"])
                qt = embedder.embed_waveform(y)
                t_anc = g_timbre @ qt
                t_sc, _ = _aggregate_anchor_scores(t_anc, g_a2p, g_slots, len(g_presets), g_max_anc, tau=0.05)

                qfp = F.query_fingerprints(y)
                fp_anc = (g_fp @ qfp.T).max(axis=1)
                fp_sc, bs = _aggregate_anchor_scores(fp_anc, g_a2p, g_slots, len(g_presets), g_max_anc, tau=0.05)
                top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
                alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
                cw = 0.08 + alpha * (0.30 - 0.08)
                c_sc = g_clap @ cmap[it["file"]]
                base_blend[qi] = (t_sc + 0.25 * fp_sc + cw * c_sc) / (1.25 + cw)

                e_vec, e_conf = extract_envelope_descriptor(y)
                # Down-weight explicit envelope on polyphonic/drum queries
                if it.get("has_drums") or (it.get("polyphony", 1) and int(it.get("polyphony", 1)) >= 2):
                    e_conf *= 0.25
                conf_arr[qi] = e_conf
                e_anc = g_env_vecs @ e_vec
                e_sc, _ = _aggregate_anchor_scores(e_anc, g_a2p, g_slots, len(g_presets), g_max_anc, tau=0.05)
                env_mat[qi] = e_sc

            sweep_rows: dict[str, Any] = {}
            print(f"  [{sname}]", end="", flush=True)
            for w_env in (0.0, 0.02, 0.05, 0.10, 0.15):
                tot = base_blend + float(w_env) * conf_arr[:, None] * env_mat
                r, _ = _compute_ranks(tot, tgts_arr, gal_inv, gal_ng)
                m = _metrics_dict(r)
                sweep_rows[f"w={w_env:.2f}"] = m
                print(f" | w={w_env:.2f}: {m['t1']:.1%}/{m['t5']:.1%}", end="", flush=True)
            print("", flush=True)
            results_report["envelope_gallery_only"][sname] = sweep_rows

    results_report["latency_ms"] = {
        "single_window_embed_median": round(statistics.median(lat_1w), 2) if lat_1w else 0.0,
        "multi_window_embed_median": round(statistics.median(lat_mw), 2) if lat_mw else 0.0,
        "gated_multi_embed_median": round(statistics.median(lat_gated), 2) if lat_gated else 0.0,
    }
    print(
        f"\nLatency median: single-win={results_report['latency_ms']['single_window_embed_median']} ms, "
        f"gated-multi={results_report['latency_ms']['gated_multi_embed_median']} ms, "
        f"grid-multi={results_report['latency_ms']['multi_window_embed_median']} ms",
        flush=True,
    )

    if args.test_pitch_prior:
        print("\n=== Stage 4.1 Soft Pitch Prior Sweep (BasicPitch ONNX + pYIN) ===", flush=True)
        bp = BasicPitchONNX(threads=args.threads)
        anchor_notes_arr = np.asarray(F.ANCHOR_NOTES, dtype=np.float32)
        slot_midis = np.zeros(comb_a2p.size, dtype=np.float32)
        preset_anc_pos: dict[int, int] = collections.Counter()
        for ai, pidx in enumerate(comb_a2p.tolist()):
            k_pos = preset_anc_pos[pidx]
            preset_anc_pos[pidx] = k_pos + 1
            p_notes = comb_presets[pidx].get("anchor_notes")
            if isinstance(p_notes, list) and k_pos < len(p_notes):
                slot_midis[ai] = float(p_notes[k_pos])
            else:
                slot_midis[ai] = float(anchor_notes_arr[min(int(comb_slots[ai]), len(anchor_notes_arr) - 1)])
        h50_mean, _ = hub_stats[50]
        prior_weights = (0.0, 0.02, 0.04, 0.08)
        prior_res: dict[str, Any] = {}

        for sname, sinfo in suites_data.items():
            entries = sinfo["entries"]
            n_q = len(entries)
            targets = np.asarray([e["target"] for e in entries], dtype=np.int64)
            n_p = len(comb_presets)
            blend_by_w = {w: np.zeros((n_q, comb_valid_idx.size), dtype=np.float32) for w in prior_weights}

            for qi, ent in enumerate(entries):
                y = ent["y"]
                wins_g = extract_onset_gated_windows(y, sr=TIMBRE_SR, max_windows=6)
                qg_embs = embedder.embed_waveforms(wins_g, batch_size=len(wins_g)).astype(np.float32)
                tg_anc_all = qg_embs @ comb_timbre.T

                q_info = analyze_query_notes(y, sr=TIMBRE_SR, bp=bp, use_pyin_fallback=True)
                pm = q_info.get("primary_midi")
                conf = float(q_info.get("confidence", 0.0))
                if pm is not None and conf > 0.10:
                    # Soft Gaussian prior over anchor MIDI distance (adds +/-12 octave safety at low confidence)
                    d0 = np.exp(-0.5 * ((slot_midis - float(pm)) / 4.0) ** 2)
                    if conf < 0.70:
                        d_oct = np.maximum(
                            np.exp(-0.5 * ((slot_midis - float(pm - 12)) / 4.0) ** 2),
                            np.exp(-0.5 * ((slot_midis - float(pm + 12)) / 4.0) ** 2),
                        )
                        oct_w = 0.55 * (1.0 - conf)
                        prior_vec = conf * np.maximum(d0, oct_w * d_oct)
                    else:
                        prior_vec = conf * d0
                else:
                    prior_vec = np.zeros_like(slot_midis)

                qfp = F.query_fingerprints(y)
                fp_anc = (comb_fp @ qfp.T).max(axis=1)
                fp_sc, bs = _aggregate_anchor_scores(fp_anc, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
                alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
                cw = 0.08 + alpha * (0.30 - 0.08)
                c_sc = (comb_clap @ ent["clap"])[comb_valid_idx]
                f_valid = fp_sc[comb_valid_idx]

                for w in prior_weights:
                    w_scores = []
                    for wi in range(qg_embs.shape[0]):
                        a_sc = tg_anc_all[wi] - 0.35 * h50_mean + float(w) * prior_vec
                        ps, _ = _aggregate_anchor_scores(a_sc, comb_a2p, comb_slots, n_p, comb_max_anc, tau=0.05)
                        w_scores.append(ps[comb_valid_idx])
                    w_st = np.stack(w_scores, axis=0)
                    m_sc = _agg_windows(w_st, "softmax_0.05")
                    blend_by_w[w][qi] = (m_sc + 0.25 * f_valid + cw * c_sc) / (1.25 + cw)

            s_row: dict[str, Any] = {}
            print(f"  [{sname:24s}]", end="", flush=True)
            for w in prior_weights:
                rb, _ = _compute_ranks(blend_by_w[w], targets, comb_inv, comb_n_groups)
                md = _metrics_dict(rb)
                s_row[f"pw={w:.2f}"] = md
                print(f" | pw={w:.2f}: {md['t1']:.1%}/{md['t5']:.1%}", end="", flush=True)
            print("", flush=True)
            prior_res[sname] = s_row
        results_report["pitch_prior_sweep"] = prior_res

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results_report, indent=2), encoding="utf-8")
    print(f"Saved quick test report to {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
