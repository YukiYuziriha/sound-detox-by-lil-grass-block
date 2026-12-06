"""Full-pool (~14k real presets from dataset_v3) Stage 5 evaluation comparing v3 vs v2 apples-to-apples.

Supports any frontend configuration (n_bins=96/104, stereo_ms, harmonic_cqt), CSLS hubness reduction,
onset-gated multi-window scoring, soft pitch prior, anchor-count & blend-weight sweeps.

Run under `.venv` (or `.venv-train`):
    .venv\\Scripts\\python.exe -m train.eval_v3_full_pool --onnx models/timbre_encoder_v2.onnx --json data/train/logs/v2_full_pool_eval.json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from src import features as F
from src.search import is_arp_preset
from src.timbre import TIMBRE_SR
from train.eval_complex import _aggregate_anchor_scores, _build_slots, _compute_ranks, _fmt, _metrics_dict, _resolve_index_dir
from train.eval_real_samples import _load_splits_by_path, resolve_manifest
from train.eval_v3_query_experiments import (
    _agg_windows,
    compute_anchor_hub_stats,
    extract_onset_gated_window_starts,
    extract_onset_gated_windows,
)
from train.eval_v3_suites import NEW_SUITE_NAMES
from train.features_aug import CLIP_SAMPLES, AudioFrontend, SR, align_and_pad_clip, align_and_pad_stereo
from train.query_notes import BasicPitchONNX, analyze_query_notes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REAL_SHARD_RE = re.compile(r"^shard_(\d+)\.json$")


def _fp_chunk_worker(clips: list[np.ndarray]) -> np.ndarray:
    """Compute [N, FEATURE_DIM] fingerprints for a contiguous clip chunk."""
    return np.stack([F.fingerprint(F.spectrogram(c)) for c in clips], axis=0).astype(np.float32)


class UniversalOnnxEmbedder:
    """Runs any TimbreEncoder ONNX (v2 96-bin mono OR v3 104-bin/stereo_ms/harmonic_cqt) identically via AudioFrontend."""

    def __init__(
        self,
        onnx_path: Path,
        n_bins: int = 96,
        stereo_ms: bool = False,
        harmonic_cqt: bool = False,
        threads: int = 8,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.stereo_ms = bool(stereo_ms)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.frontend = AudioFrontend(
            feature_type="cqt",
            n_bins=int(n_bins),
            stereo_ms=self.stereo_ms,
            harmonic_cqt=bool(harmonic_cqt),
        ).to(self.device).eval()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.onnx_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
        self.emb_dim = int(self.sess.get_outputs()[0].shape[-1]) if self.sess.get_outputs()[0].shape[-1] else 256

    def embed_clips(
        self,
        mid_clips: list[np.ndarray],
        side_clips: list[np.ndarray | None] | None = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        n = len(mid_clips)
        if n == 0:
            return np.zeros((0, self.emb_dim), dtype=np.float32)

        outs: list[np.ndarray] = []
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            batch_list = []
            for i in range(s, e):
                if self.stereo_ms:
                    sc = side_clips[i] if side_clips is not None else None
                    ma, sa = align_and_pad_stereo(mid_clips[i], sc, CLIP_SAMPLES)
                    batch_list.append(np.stack([ma, sa], axis=0))
                else:
                    batch_list.append(align_and_pad_clip(mid_clips[i], CLIP_SAMPLES))
            wav_t = torch.from_numpy(np.stack(batch_list, axis=0).astype(np.float32)).to(self.device)
            with torch.no_grad():
                spec = self.frontend(wav_t).cpu().numpy().astype(np.float32)
            emb = self.sess.run(["emb"], {"spec": spec})[0]
            outs.append(np.asarray(emb, dtype=np.float32))
        return np.vstack(outs).astype(np.float32)


def _load_audio_stereo_22k(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data, fsr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        l_ch = r_ch = data[:, 0]
    else:
        l_ch, r_ch = data[:, 0], data[:, 1]
    if int(fsr) != SR:
        l_ch = librosa.resample(l_ch, orig_sr=int(fsr), target_sr=SR)
        r_ch = librosa.resample(r_ch, orig_sr=int(fsr), target_sr=SR)
    mid = (0.5 * (l_ch + r_ch)).astype(np.float32)
    side = (0.5 * (l_ch - r_ch)).astype(np.float32)
    return mid, side


def _select_pool_anchors_for_preset(rows: list[tuple[int, dict[str, Any]]], k_anchors: int) -> list[int]:
    """Select up to k_anchors distinct untweaked single-note views (plus extras if needed) ordered by note."""
    single_distinct: dict[int, int] = {}
    fallback: list[tuple[int, int]] = []
    for k_loc, r in rows:
        note = int(r.get("note", 60))
        vt = str(r.get("view_type", "single"))
        if int(r.get("tweak", 0)) == 1:
            continue
        if vt == "single" and note not in single_distinct:
            single_distinct[note] = k_loc
        elif vt in ("single", "chord"):
            fallback.append((note, k_loc))

    items = sorted(single_distinct.items(), key=lambda x: x[0])
    if len(items) < k_anchors:
        seen_k = {ki for _, ki in items}
        for n, ki in sorted(fallback, key=lambda x: x[0]):
            if ki not in seen_k:
                items.append((n, ki))
                seen_k.add(ki)
                if len(items) >= k_anchors:
                    break
    return [ki for _, ki in items[:k_anchors]]


def build_or_load_full_pool(
    dataset_dir: Path,
    embedder: UniversalOnnxEmbedder,
    k_anchors: int = 10,
    cache_dir: Path | None = None,
    fp_cache_path: Path | None = None,
    fp_workers: int = 8,
) -> dict[str, Any]:
    """Build or load the unified ~14k non-arp gallery (timbre embeddings, fingerprints, metadata)."""
    if cache_dir is not None and (cache_dir / "pool_timbre.npy").is_file() and (cache_dir / "pool_meta.json").is_file():
        meta = json.loads((cache_dir / "pool_meta.json").read_text(encoding="utf-8"))
        if int(meta.get("k_anchors", -1)) == k_anchors and meta.get("onnx_name") == embedder.onnx_path.name:
            timbre = np.load(str(cache_dir / "pool_timbre.npy")).astype(np.float32)
            fps = np.load(str(cache_dir / "pool_fp.npy")).astype(np.float32)
            a2p = np.asarray(meta["anchor_to_preset"], dtype=np.int64)
            notes = np.asarray(meta["anchor_notes"], dtype=np.float32)
            print(f"Loaded cached full pool ({len(meta['presets'])} presets, {timbre.shape[0]} anchors) from {cache_dir}", flush=True)
            return {"presets": meta["presets"], "timbre": timbre, "fp": fps, "a2p": a2p, "anchor_notes": notes}

    t0 = time.monotonic()
    shard_jsons = [jp for jp in sorted(dataset_dir.glob("shard_*.json")) if _REAL_SHARD_RE.match(jp.name)]
    presets: list[dict[str, Any]] = []
    a2p_list: list[int] = []
    anc_notes_list: list[int] = []
    timbre_chunks: list[np.ndarray] = []
    fp_chunks: list[np.ndarray] = []

    need_fp = fp_cache_path is None or not fp_cache_path.is_file()
    fp_cached: np.ndarray | None = None
    fp_cached_count = 0
    if not need_fp and fp_cache_path is not None:
        with np.load(str(fp_cache_path), allow_pickle=False) as fc:
            if int(fc["k_anchors"].item()) == k_anchors and len(shard_jsons) == int(fc["n_shards"].item()):
                fp_cached = np.asarray(fc["fps"], dtype=np.float32)
            else:
                need_fp = True

    fp_offset = 0
    pool_ctx = (
        concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(fp_workers)))
        if (need_fp and int(fp_workers) > 1)
        else None
    )
    try:
        for si, jp in enumerate(shard_jsons):
            npz_p = jp.with_suffix(".npz")
            if not npz_p.is_file():
                continue
            rows = json.loads(jp.read_text(encoding="utf-8"))
            by_pid: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
            for k, row in enumerate(rows):
                if str(row.get("source", "")) != "real" or bool(row.get("is_arp", False)):
                    continue
                by_pid[str(row["preset_id"])].append((k, row))
            if not by_pid:
                continue

            with np.load(npz_p, allow_pickle=False) as d:
                flat = np.asarray(d["audio_flat"], dtype=np.float16)
                offs = np.asarray(d["offsets"], dtype=np.int64)
                s_flat = np.asarray(d["side_flat"], dtype=np.float16) if (embedder.stereo_ms and "side_flat" in d.files) else None

                m_batch: list[np.ndarray] = []
                s_batch: list[np.ndarray | None] = []
                for pid, p_rows in by_pid.items():
                    chosen_k = _select_pool_anchors_for_preset(p_rows, k_anchors=k_anchors)
                    if not chosen_k:
                        continue
                    p_idx = len(presets)
                    first = p_rows[0][1]
                    presets.append(
                        {
                            "preset_id": pid,
                            "preset_path": str(first["base_preset_path"]),
                            "preset_name": str(first["preset_name"]),
                            "synth": str(first["synth"]),
                            "split": str(first["split"]),
                            "domain": str(first.get("domain", "core")),
                            "category": str(first.get("category", "other")),
                            "group_id": int(first.get("group_id", p_idx)),
                        }
                    )
                    for ki in chosen_k:
                        s0, s1 = int(offs[ki]), int(offs[ki + 1])
                        mc = flat[s0:s1].astype(np.float32)
                        sc = s_flat[s0:s1].astype(np.float32) if s_flat is not None else None
                        m_batch.append(mc)
                        s_batch.append(sc)
                        a2p_list.append(p_idx)
                        anc_notes_list.append(int(rows[ki].get("note", 60)))
                        if not need_fp:
                            fp_cached_count += 1

                if m_batch:
                    timbre_chunks.append(embedder.embed_clips(m_batch, s_batch, batch_size=64))
                    if need_fp:
                        if pool_ctx is not None and len(m_batch) >= 8:
                            n_chunks = min(len(m_batch), max(1, int(fp_workers)))
                            chunk_sz = (len(m_batch) + n_chunks - 1) // n_chunks
                            chunks = [m_batch[i : i + chunk_sz] for i in range(0, len(m_batch), chunk_sz)]
                            shard_fps = np.vstack(list(pool_ctx.map(_fp_chunk_worker, chunks))).astype(np.float32)
                            fp_chunks.append(shard_fps)
                        else:
                            fp_chunks.append(_fp_chunk_worker(m_batch))

            if si == 0 or (si + 1) % 10 == 0 or (si + 1) == len(shard_jsons):
                print(
                    f"[pool {si + 1}/{len(shard_jsons)}] presets={len(presets)} anchors={len(a2p_list)} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    timbre = np.vstack(timbre_chunks).astype(np.float32)
    fps = np.vstack(fp_chunks).astype(np.float32) if need_fp else fp_cached  # type: ignore[assignment]
    assert fps is not None and fps.shape[0] == timbre.shape[0]
    a2p = np.asarray(a2p_list, dtype=np.int64)
    anc_notes = np.asarray(anc_notes_list, dtype=np.float32)

    if need_fp and fp_cache_path is not None:
        fp_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fp_cache_path, k_anchors=np.array(k_anchors), n_shards=np.array(len(shard_jsons)), fps=fps)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_dir / "pool_timbre.npy"), timbre)
        np.save(str(cache_dir / "pool_fp.npy"), fps)
        (cache_dir / "pool_meta.json").write_text(
            json.dumps(
                {
                    "k_anchors": k_anchors,
                    "onnx_name": embedder.onnx_path.name,
                    "presets": presets,
                    "anchor_to_preset": a2p.tolist(),
                    "anchor_notes": anc_notes.tolist(),
                }
            ),
            encoding="utf-8",
        )

    print(f"Built full pool: {len(presets)} presets, {timbre.shape[0]} anchors in {time.monotonic() - t0:.1f}s", flush=True)
    return {"presets": presets, "timbre": timbre, "fp": fps, "a2p": a2p, "anchor_notes": anc_notes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset_v3")
    ap.add_argument("--eval-root", type=Path, default=PROJECT_ROOT / "data" / "eval")
    ap.add_argument("--n-bins", type=int, default=96)
    ap.add_argument("--stereo-ms", action="store_true")
    ap.add_argument("--harmonic-cqt", action="store_true")
    ap.add_argument("--k-anchors", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--use-csls", action="store_true")
    ap.add_argument("--csls-beta", type=float, default=0.35)
    ap.add_argument("--csls-k", type=int, default=50)
    ap.add_argument("--use-gated-mw", action="store_true")
    ap.add_argument("--use-pitch-prior", action="store_true")
    ap.add_argument("--pitch-prior-w", type=float, default=0.04)
    ap.add_argument("--cache-pool-dir", type=Path, default=None)
    ap.add_argument("--fp-cache", type=Path, default=PROJECT_ROOT / "data" / "train" / "logs" / "dataset_v3_pool_fp.npz")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    embedder = UniversalOnnxEmbedder(
        args.onnx,
        n_bins=args.n_bins,
        stereo_ms=args.stereo_ms,
        harmonic_cqt=args.harmonic_cqt,
        threads=args.threads,
    )
    pool = build_or_load_full_pool(
        args.dataset_dir,
        embedder,
        k_anchors=args.k_anchors,
        cache_dir=args.cache_pool_dir,
        fp_cache_path=args.fp_cache,
        fp_workers=args.threads,
    )
    presets = pool["presets"]
    gal_timbre = pool["timbre"]
    gal_fp = pool["fp"]
    a2p = pool["a2p"]
    anc_notes = pool["anchor_notes"]
    n_presets = len(presets)
    slots, max_anc = _build_slots(a2p, n_presets)

    gids = np.asarray([int(p["group_id"]) for p in presets], dtype=np.int64)
    _, inv_idx = np.unique(gids, return_inverse=True)
    n_groups = int(inv_idx.max()) + 1
    path_to_pos = {os.path.normcase(str(Path(p["preset_path"]).resolve())): i for i, p in enumerate(presets)}

    hub_mean: np.ndarray | None = None
    if args.use_csls:
        hc_path = args.cache_pool_dir / "hub_stats.npz" if args.cache_pool_dir else None
        h_stats = compute_anchor_hub_stats(gal_timbre, a2p, gids, ks=(args.csls_k,), cache_path=hc_path)
        hub_mean = h_stats[args.csls_k][0]

    # Map existing CLAP vectors by normalized preset_path (live index + v3_heldout_gallery)
    clap_by_norm: dict[str, np.ndarray] = {}
    idx_dir = _resolve_index_dir()
    if (idx_dir / "clap.npy").is_file():
        live_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
        live_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
        for p, vec in zip(live_meta["presets"], live_clap):
            clap_by_norm[os.path.normcase(str(Path(p["preset_path"]).resolve()))] = vec
    gal_dir = args.eval_root / "v3_heldout_gallery"
    if (gal_dir / "gallery_clap.npy").is_file():
        gm = json.loads((gal_dir / "gallery_meta.json").read_text(encoding="utf-8"))
        gc = np.load(str(gal_dir / "gallery_clap.npy")).astype(np.float32)
        for p, vec in zip(gm["presets"], gc):
            clap_by_norm.setdefault(os.path.normcase(str(Path(p["preset_path"]).resolve())), vec)

    gal_clap = np.zeros((n_presets, 512), dtype=np.float32)
    has_clap = np.zeros(n_presets, dtype=bool)
    for i, p in enumerate(presets):
        cv = clap_by_norm.get(os.path.normcase(str(Path(p["preset_path"]).resolve())))
        if cv is not None and cv.size == 512:
            gal_clap[i] = cv
            has_clap[i] = True
    clap_cov = int(has_clap.sum())
    print(f"Full pool summary: presets={n_presets}, groups={n_groups}, anchors={gal_timbre.shape[0]}, clap_covered={clap_cov}/{n_presets}")

    bp = BasicPitchONNX(threads=min(4, args.threads)) if args.use_pitch_prior else None

    suites_to_run = list(NEW_SUITE_NAMES) + ["complex-heldout-200", "queries-realistic-1234-120", "real_samples", "real_samples_035s"]
    report: dict[str, Any] = {
        "onnx": str(args.onnx),
        "n_presets": n_presets,
        "n_groups": n_groups,
        "n_anchors": int(gal_timbre.shape[0]),
        "clap_covered": clap_cov,
        "config": vars(args),
        "suites": {},
    }
    report["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in report["config"].items()}

    for sname in suites_to_run:
        eval_root = args.eval_root
        clap_map: dict[str, np.ndarray] = {}
        if sname in ("real_samples", "real_samples_035s"):
            sdir = eval_root / "real_samples"
            items = resolve_manifest(sdir, presets, _load_splits_by_path(sdir), specs=None)
            with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
                clap_map = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}
        else:
            sdir = eval_root / sname
            if not (sdir / "manifest.json").is_file():
                continue
            items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
            if (sdir / "clap_cache.npz").is_file():
                with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
                    clap_map = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}

        kept, targets = [], []
        for it in items:
            pos = path_to_pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
            if pos is not None:
                kept.append(it)
                targets.append(pos)
        if not kept:
            continue
        targets_arr = np.asarray(targets, dtype=np.int64)
        nq = len(kept)
        m_mat = np.zeros((nq, n_presets), dtype=np.float32)
        f_mat = np.zeros((nq, n_presets), dtype=np.float32)
        c_mat = np.zeros((nq, n_presets), dtype=np.float32)
        cw_vec = np.zeros((nq, 1), dtype=np.float32)
        lats: list[float] = []

        for qi, it in enumerate(kept):
            qpath = sdir / it["file"]
            mid_q, side_q = _load_audio_stereo_22k(qpath)
            if sname == "real_samples_035s":
                arr_m = np.nan_to_num(np.asarray(mid_q, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                pk = float(np.max(np.abs(arr_m))) if arr_m.size else 0.0
                if pk > 1e-6:
                    above = np.flatnonzero(np.abs(arr_m / pk) > 10.0 ** (-40.0 / 20.0))
                    st = max(0, (int(above[0]) if above.size else 0) - int(0.005 * TIMBRE_SR))
                    cut_len = int(0.35 * TIMBRE_SR)
                    mid_q = arr_m[st : st + cut_len].astype(np.float32)
                    side_q = np.asarray(side_q[st : st + cut_len], dtype=np.float32)

            t0 = time.perf_counter()
            if args.use_gated_mw and not args.stereo_ms:
                wins_m = extract_onset_gated_windows(mid_q, sr=TIMBRE_SR, max_windows=6)
                wins_s = None
            elif args.use_gated_mw and args.stereo_ms:
                starts = extract_onset_gated_window_starts(mid_q, sr=TIMBRE_SR, max_windows=6)
                wins_m = [mid_q[st : st + CLIP_SAMPLES] for st in starts]
                wins_s = [side_q[st : st + CLIP_SAMPLES] for st in starts]
            else:
                wins_m = [mid_q]
                wins_s = [side_q] if args.stereo_ms else None

            q_embs = embedder.embed_clips(wins_m, wins_s, batch_size=len(wins_m))
            t_anc_all = q_embs @ gal_timbre.T

            prior_vec = np.zeros(a2p.size, dtype=np.float32)
            if bp is not None:
                qi_notes = analyze_query_notes(mid_q, sr=TIMBRE_SR, bp=bp, use_pyin_fallback=True)
                pm = qi_notes.get("primary_midi")
                conf = float(qi_notes.get("confidence", 0.0))
                if pm is not None and conf > 0.10:
                    d0 = np.exp(-0.5 * ((anc_notes - float(pm)) / 4.0) ** 2)
                    if conf < 0.70:
                        d_oct = np.maximum(
                            np.exp(-0.5 * ((anc_notes - float(pm - 12)) / 4.0) ** 2),
                            np.exp(-0.5 * ((anc_notes - float(pm + 12)) / 4.0) ** 2),
                        )
                        prior_vec = (conf * np.maximum(d0, 0.55 * (1.0 - conf) * d_oct)).astype(np.float32)
                    else:
                        prior_vec = (conf * d0).astype(np.float32)

            w_scores = []
            for wi in range(q_embs.shape[0]):
                a_sc = t_anc_all[wi]
                if hub_mean is not None:
                    a_sc = a_sc - float(args.csls_beta) * hub_mean
                if args.use_pitch_prior:
                    a_sc = a_sc + float(args.pitch_prior_w) * prior_vec
                ps, _ = _aggregate_anchor_scores(a_sc, a2p, slots, n_presets, max_anc, tau=0.05)
                w_scores.append(ps)
            m_mat[qi] = _agg_windows(np.stack(w_scores, axis=0), "softmax_0.05")
            lats.append((time.perf_counter() - t0) * 1000.0)

            qfp = F.query_fingerprints(mid_q)
            fp_anc = (gal_fp @ qfp.T).max(axis=1)
            fp_sc, bs = _aggregate_anchor_scores(fp_anc, a2p, slots, n_presets, max_anc, tau=0.05)
            f_mat[qi] = fp_sc

            top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
            alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
            cw_vec[qi, 0] = 0.08 + alpha * (0.30 - 0.08)
            qc = clap_map.get(it["file"])
            if qc is not None:
                c_sc = np.where(has_clap, gal_clap @ qc, 0.0).astype(np.float32)
                c_mat[qi] = c_sc

        rm, _ = _compute_ranks(m_mat, targets_arr, inv_idx, n_groups)
        m_fp = (m_mat + 0.25 * f_mat) / 1.25
        rmf, _ = _compute_ranks(m_fp, targets_arr, inv_idx, n_groups)
        denom = np.where(has_clap[None, :], 1.25 + cw_vec, 1.25)
        blend = (m_mat + 0.25 * f_mat + cw_vec * c_mat) / denom
        rb, _ = _compute_ranks(blend, targets_arr, inv_idx, n_groups)
        med_ms = round(statistics.median(lats), 2) if lats else 0.0
        print(f"=== {sname:26s} (n={nq:3d}, pool={n_presets}, med={med_ms:.1f}ms) ===", flush=True)
        print(f"  Model only : {_fmt(rm)}", flush=True)
        print(f"  Model + FP : {_fmt(rmf)}", flush=True)
        print(f"  Full Blend : {_fmt(rb)}", flush=True)
        report["suites"][sname] = {
            "n": nq,
            "query_ms_median": med_ms,
            "model": _metrics_dict(rm),
            "model_fp": _metrics_dict(rmf),
            "blend": _metrics_dict(rb),
        }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full-pool report to {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
