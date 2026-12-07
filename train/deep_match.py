"""Stage 4.4 optional Deep Match shortlist re-ranker (transcribed MIDI re-render + multi-res scoring).

Benchmark under app venv:
    .venv\\Scripts\\python.exe -m train.deep_match --n-poly 15 --n-loops 15 --top-k 20
"""

from __future__ import annotations

import argparse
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
from src.renderer import BatchHostSession, SilentRenderError, _ascii_temp_dir, postprocess_audio
from src.search import is_arp_preset
from src.timbre import TIMBRE_SR, TimbreEmbedder, align_and_pad_clip
from train.envelope_desc import extract_envelope_descriptor
from train.eval_complex import _aggregate_anchor_scores, _build_slots, _compute_ranks, _metrics_dict, _resolve_index_dir
from train.eval_v3_full_pool import UniversalOnnxEmbedder, _build_prior_vec, load_pool_clap_vectors
from train.eval_v3_query_experiments import compute_anchor_hub_stats, extract_onset_gated_windows
from train.midi_utils import render_events
from train.query_notes import BasicPitchONNX, analyze_query_notes

DEFAULT_EVAL_ROOT = PROJECT_ROOT / "data" / "eval"
DEFAULT_ONNX = PROJECT_ROOT / "models" / "timbre_encoder_v2.onnx"


def _onset_offset_sample(y: np.ndarray, sr: int = TIMBRE_SR) -> int:
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk < 1e-6:
        return 0
    above = np.flatnonzero(np.abs(y / pk) > 0.01)
    return max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))


def _multi_res_spectral_sim(y_q: np.ndarray, y_c: np.ndarray, sr: int = TIMBRE_SR) -> float:
    """Compute multi-resolution (512 & 2048) onset-aligned log-STFT cosine similarity in [-1, 1]."""
    o_q = _onset_offset_sample(y_q, sr)
    o_c = _onset_offset_sample(y_c, sr)
    aq = y_q[o_q:]
    ac = y_c[o_c:]
    n = min(aq.size, ac.size, int(3.5 * sr))
    if n < 512:
        return 0.0
    aq = aq[:n]
    ac = ac[:n]

    sims: list[float] = []
    for n_fft, hop in ((512, 256), (2048, 512)):
        if n < n_fft:
            continue
        win = np.hanning(n_fft).astype(np.float32)
        n_fr = max(1, (n - n_fft) // hop + 1)
        idx = (np.arange(n_fr)[:, None] * hop) + np.arange(n_fft)[None, :]
        mq = np.abs(np.fft.rfft(aq[idx] * win[None, :], axis=1))
        mc = np.abs(np.fft.rfft(ac[idx] * win[None, :], axis=1))
        lq = np.log10(mq + 1e-4)
        lc = np.log10(mc + 1e-4)
        # Pool spectral summary (mean + std across time) AND aligned temporal correlation
        vq = np.concatenate([lq.mean(axis=0), lq.std(axis=0)], axis=0)
        vc = np.concatenate([lc.mean(axis=0), lc.std(axis=0)], axis=0)
        vq -= vq.mean()
        vc -= vc.mean()
        d1 = float(np.dot(vq, vc) / max(float(np.linalg.norm(vq) * np.linalg.norm(vc)), 1e-8))

        fq = lq.reshape(-1) - float(lq.mean())
        fc = lc.reshape(-1) - float(lc.mean())
        d2 = float(np.dot(fq, fc) / max(float(np.linalg.norm(fq) * np.linalg.norm(fc)), 1e-8))
        sims.append(0.5 * (d1 + d2))
    return float(np.mean(sims)) if sims else 0.0


def events_to_render_args(analysis: dict[str, Any], query_dur_sec: float) -> tuple[list[tuple[int, int, float, float]], float]:
    """Convert Basic Pitch note analysis into sanitized render_events() args."""
    raw_evs = list(analysis.get("events", []))
    max_cap_sec = min(3.8, max(0.8, query_dur_sec + 0.15))

    filtered: list[tuple[int, int, float, float]] = []
    if raw_evs:
        t_shift = min(float(ev["start_sec"]) for ev in raw_evs)
        # Align earliest transcribed note onset near t=0.02s for tight comparison
        t_shift = max(0.0, t_shift - 0.02)
        for ev in raw_evs:
            s = max(0.0, float(ev["start_sec"]) - t_shift)
            if s >= max_cap_sec - 0.15:
                continue
            d = min(float(ev["dur_sec"]), max_cap_sec - s)
            d = max(0.08, d)
            vel = int(np.clip(int(ev.get("velocity", 96)), 35, 120))
            filtered.append((int(ev["midi"]), vel, s, d))

    if not filtered:
        pm = int(analysis.get("primary_midi") or 60)
        filtered = [(pm, 100, 0.0, min(1.5, max(0.5, query_dur_sec)))]

    # Cap dense events cleanly to keep VST CPU fast
    if len(filtered) > 24:
        filtered.sort(key=lambda e: (-e[1], e[2]))
        filtered = filtered[:24]
        filtered.sort(key=lambda e: (e[2], e[0]))

    end_max = max(s + d for _, _, s, d in filtered)
    total_dur = min(4.2, end_max + 0.25)
    return filtered, float(total_dur)


class WarmRenderPool:
    """Keeps warm Serum 1 / Serum 2 BatchHostSessions alive for Deep Match re-rendering."""

    def __init__(self, disable_s2_clips: bool = True) -> None:
        self.cfg = load_config()
        self.disable_s2_clips = bool(disable_s2_clips)
        self._s1: BatchHostSession | None = None
        self._s2: BatchHostSession | None = None
        self._s2_blob_cache: dict[str, bytes] = {}

    def _get_session(self, synth: str) -> BatchHostSession:
        if synth == "serum2":
            if self._s2 is None:
                self._s2 = BatchHostSession("serum2", self.cfg.serum2_plugin_path, sample_rate=self.cfg.sample_rate)
            return self._s2
        if self._s1 is None:
            self._s1 = BatchHostSession("serum1", self.cfg.serum1_plugin_path, sample_rate=self.cfg.sample_rate)
        return self._s1

    def render_candidate(
        self,
        preset_rec: dict[str, Any],
        events: list[tuple[int, int, float, float]],
        total_dur: float,
    ) -> np.ndarray | None:
        synth = str(preset_rec.get("synth", "serum1"))
        ppath = Path(preset_rec["preset_path"])
        sess = self._get_session(synth)

        try:
            if synth == "serum2":
                import serum2_preset_loader

                key = str(ppath)
                blob = self._s2_blob_cache.get(key)
                if blob is None:
                    _, tree = serum2_preset_loader.decode_preset_file(key)
                    if (
                        self.disable_s2_clips
                        and isinstance(tree.get("ClipPlayer0"), dict)
                        and isinstance(tree["ClipPlayer0"].get("plainParams"), dict)
                    ):
                        tree = copy.deepcopy(tree)
                        tree["ClipPlayer0"]["plainParams"]["kParamEnabled"] = 0.0
                    blob = serum2_preset_loader.convert_preset_tree(tree)
                    if len(self._s2_blob_cache) < 512:
                        self._s2_blob_cache[key] = blob
                with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
                    tf.write(blob)
                    tmp = tf.name
                try:
                    sess._synth.load_state(tmp)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
            else:
                sess.load_preset(ppath)

            raw = render_events(sess, events, total_dur)
            proc = postprocess_audio(raw, self.cfg.sample_rate)
            return F.to_mono_feature_sr(proc, self.cfg.sample_rate)
        except SilentRenderError:
            return None
        except Exception:
            return None


def score_reranked_candidates(
    y_q: np.ndarray,
    cand_renders: list[np.ndarray | None],
    embedder: TimbreEmbedder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (emb_sim, spec_sim, env_sim) vectors across K candidate renders."""
    k = len(cand_renders)
    s_emb = np.full(k, -1.0, dtype=np.float32)
    s_spec = np.full(k, -1.0, dtype=np.float32)
    s_env = np.full(k, -1.0, dtype=np.float32)

    q_wins = extract_onset_gated_windows(y_q, sr=TIMBRE_SR, max_windows=4)
    q_embs = embedder.embed_waveforms(q_wins, batch_size=len(q_wins)).astype(np.float32)
    q_env, _ = extract_envelope_descriptor(y_q, sr=TIMBRE_SR)

    valid_idxs = [i for i, c in enumerate(cand_renders) if c is not None and c.size >= 512]
    if not valid_idxs:
        return s_emb, s_spec, s_env

    # Batch-embed aligned 1.0s clips (plus full aligned primary clip) across all candidates
    c_primary = [align_and_pad_clip(cand_renders[i]) for i in valid_idxs]  # type: ignore[arg-type]
    c_embs0 = embedder.embed_waveforms(c_primary, batch_size=min(32, len(c_primary))).astype(np.float32)

    # Also embed candidate window at same relative timestamps if query has multiple onset windows
    q_on = _onset_offset_sample(y_q)
    for local_j, ci in enumerate(valid_idxs):
        yc = cand_renders[ci]
        assert yc is not None
        # Window 0 + multi-window max-mean match
        emb_scores = [float(np.max(q_embs @ c_embs0[local_j]))]
        if len(q_wins) > 1:
            c_on = _onset_offset_sample(yc)
            c_wins_extra = [yc[c_on : c_on + TIMBRE_SR]]
            # Slice proportional offset from candidate for extra query windows
            if yc.size > int(1.2 * TIMBRE_SR):
                c_wins_extra.extend(extract_onset_gated_windows(yc, sr=TIMBRE_SR, max_windows=4)[1:])
            if len(c_wins_extra) > 1:
                ce_all = embedder.embed_waveforms(c_wins_extra, batch_size=len(c_wins_extra)).astype(np.float32)
                sim_ww = q_embs @ ce_all.T
                emb_scores.append(float(np.mean(np.max(sim_ww, axis=1))))
        s_emb[ci] = float(np.max(emb_scores))
        s_spec[ci] = _multi_res_spectral_sim(y_q, yc, sr=TIMBRE_SR)
        c_env, _ = extract_envelope_descriptor(yc, sr=TIMBRE_SR)
        s_env[ci] = float(np.dot(q_env, c_env))

    return s_emb, s_spec, s_env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--n-bins", type=int, default=96)
    ap.add_argument("--pool-dir", type=Path, default=None, help="Load cached v2 full pool (~13.9k) from eval_v3_full_pool --cache-pool-dir.")
    ap.add_argument("--csls-beta", type=float, default=0.35)
    ap.add_argument("--pitch-prior-w", type=float, default=0.0)
    ap.add_argument("--mono-aware-prior", action="store_true")
    ap.add_argument("--w-fp", type=float, default=0.25)
    ap.add_argument("--clap-scale", type=float, default=1.0)
    ap.add_argument("--bp-onnx", type=Path, default=None)
    ap.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--n-poly", type=int, default=15)
    ap.add_argument("--n-loops", type=int, default=15)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", type=Path, default=PROJECT_ROOT / "data" / "train" / "logs" / "v2_deep_match_proto.json")
    args = ap.parse_args()

    eval_root = args.eval_root.resolve()
    embedder = UniversalOnnxEmbedder(args.onnx, n_bins=args.n_bins, threads=args.threads)
    bp = BasicPitchONNX(args.bp_onnx, threads=args.threads)

    if args.pool_dir is not None:
        pool_dir = args.pool_dir.resolve()
        meta = json.loads((pool_dir / "pool_meta.json").read_text(encoding="utf-8"))
        comb_presets = meta["presets"]
        comb_timbre = np.load(str(pool_dir / "pool_timbre.npy")).astype(np.float32)
        comb_fp = np.load(str(pool_dir / "pool_fp.npy")).astype(np.float32)
        comb_a2p = np.asarray(meta["anchor_to_preset"], dtype=np.int64)
        comb_anc_notes = np.asarray(meta["anchor_notes"], dtype=np.float32)
        comb_slots, comb_max_anc = _build_slots(comb_a2p, len(comb_presets))
        comb_valid_idx = np.arange(len(comb_presets), dtype=np.int64)
        comb_gids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(comb_presets)], dtype=np.int64)
        comb_clap, has_clap = load_pool_clap_vectors(comb_presets, eval_root)
        comb_path_to_pos = {
            os.path.normcase(str(Path(p["preset_path"]).resolve())): i
            for i, p in enumerate(comb_presets)
        }
        hub_stats = compute_anchor_hub_stats(
            comb_timbre,
            comb_a2p,
            comb_gids,
            ks=(50,),
            cache_path=pool_dir / "hub_stats_v2.npz",
        )
        h50_mean, _ = hub_stats[50]
    else:
        # Assemble 7,440 combined pool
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

        idx_dir = _resolve_index_dir()
        raw_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
        live_presets = raw_meta["presets"]
        live_fp = np.load(str(idx_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
        live_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
        live_a2p = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
        live_timbre = np.load(str(idx_dir / "timbre.npy")).astype(np.float32).reshape(-1, int(g_timbre.shape[1]))

        live_norms = {os.path.normcase(str(Path(p["preset_path"]).resolve())) for p in live_presets}
        add_g_indices = [i for i, p in enumerate(g_presets) if os.path.normcase(str(Path(p["preset_path"]).resolve())) not in live_norms]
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
        comb_anc_notes = np.asarray([F.ANCHOR_NOTES[int(i % len(F.ANCHOR_NOTES))] for i in range(comb_a2p.size)], dtype=np.float32)
        comb_slots, comb_max_anc = _build_slots(comb_a2p, len(comb_presets))

        comb_valid_idx = np.asarray([i for i, p in enumerate(comb_presets) if not is_arp_preset(p)], dtype=np.int64)
        has_clap = np.ones(len(comb_presets), dtype=bool)
        comb_gids = np.asarray(
            [int(p.get("group_id", i)) for i, p in enumerate(live_presets)]
            + [max_live_gid + 100000 + int(g_presets[i].get("group_id", i)) for i in add_g_indices],
            dtype=np.int64,
        )
        comb_path_to_pos = {
            os.path.normcase(str(Path(comb_presets[int(orig_i)]["preset_path"]).resolve())): pos
            for pos, orig_i in enumerate(comb_valid_idx.tolist())
        }
        hub_stats = compute_anchor_hub_stats(
            comb_timbre,
            comb_a2p,
            comb_gids,
            ks=(50,),
            cache_path=PROJECT_ROOT / "data" / "train" / "logs" / "v2_hub_stats_cache.npz",
        )
        h50_mean, _ = hub_stats[50]

    # Sample stratified test queries from polyphony-heldout and loops-heldout
    rng = np.random.default_rng(args.seed)
    chosen_queries: list[tuple[str, Path, dict[str, Any], int]] = []
    for sname, n_pick in (("polyphony-heldout", args.n_poly), ("loops-heldout", args.n_loops)):
        sdir = eval_root / sname
        items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
        valid_items = []
        for it in items:
            pos = comb_path_to_pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
            if pos is not None:
                valid_items.append((it, pos))
        picks = rng.choice(len(valid_items), size=min(n_pick, len(valid_items)), replace=False)
        for pi in picks.tolist():
            it, pos = valid_items[pi]
            chosen_queries.append((sname, sdir, it, pos))

    clap_caches: dict[str, dict[str, np.ndarray]] = {}
    for sname in ("polyphony-heldout", "loops-heldout"):
        with np.load(str(eval_root / sname / "clap_cache.npz"), allow_pickle=False) as cc:
            clap_caches[sname] = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}

    render_pool = WarmRenderPool(disable_s2_clips=True)
    # Warm up Serum 2 & Serum 1 hosts before timing queries
    render_pool._get_session("serum2")
    render_pool._get_session("serum1")

    rows: list[dict[str, Any]] = []
    q_times_sec: list[float] = []
    for sname, sdir, it, target_pos in chosen_queries:
        y_q = F.load_mono(sdir / it["file"], sr=TIMBRE_SR)
        t_bp0 = time.monotonic()
        analysis = analyze_query_notes(y_q, sr=TIMBRE_SR, bp=bp, use_pyin_fallback=True)
        bp_sec = time.monotonic() - t_bp0
        prior_vec = _build_prior_vec(
            comb_anc_notes,
            analysis.get("primary_midi"),
            float(analysis.get("confidence", 0.0)),
            bool(analysis.get("is_polyphonic", False)),
            float(args.pitch_prior_w),
            mono_aware=args.mono_aware_prior,
        )

        # Fast search (winning onset-gated + CSLS + optional pitch prior)
        wins = extract_onset_gated_windows(y_q, sr=TIMBRE_SR, max_windows=6)
        q_embs = embedder.embed_waveforms(wins, batch_size=len(wins)).astype(np.float32)
        t_anc = q_embs @ comb_timbre.T
        w_scores = []
        for wi in range(q_embs.shape[0]):
            a_sc = t_anc[wi] - float(args.csls_beta) * h50_mean
            if prior_vec is not None:
                a_sc = a_sc + prior_vec
            ps, _ = _aggregate_anchor_scores(a_sc, comb_a2p, comb_slots, len(comb_presets), comb_max_anc, tau=0.05)
            w_scores.append(ps[comb_valid_idx])
        w_stack = np.stack(w_scores, axis=0)
        mx = np.max(w_stack, axis=0, keepdims=True)
        ex = np.exp((w_stack - mx) / 0.05)
        m_sc = np.sum(ex * w_stack, axis=0) / np.maximum(np.sum(ex, axis=0), 1e-12)

        qfp = F.query_fingerprints(y_q)
        fp_anc = (comb_fp @ qfp.T).max(axis=1)
        fp_sc, bs = _aggregate_anchor_scores(fp_anc, comb_a2p, comb_slots, len(comb_presets), comb_max_anc, tau=0.05)
        top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
        alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
        cw = 0.08 + alpha * (0.30 - 0.08)
        c_sc = (comb_clap @ clap_caches[sname][it["file"]])[comb_valid_idx]
        valid_clap = has_clap[comb_valid_idx]
        c_eff = np.where(valid_clap, c_sc, 0.0)
        denom = np.where(valid_clap, 1.0 + float(args.w_fp) + float(args.clap_scale) * cw, 1.0 + float(args.w_fp))
        fast_scores = ((m_sc + float(args.w_fp) * fp_sc[comb_valid_idx] + float(args.clap_scale) * cw * c_eff) / denom).astype(np.float32)

        target_gid = int(comb_gids[int(comb_valid_idx[target_pos])])
        fast_order = np.argsort(-fast_scores)
        # Fast rank by group
        seen_g = set()
        fast_rank = 1
        for idx_pos in fast_order.tolist():
            g = int(comb_gids[int(comb_valid_idx[idx_pos])])
            if g == target_gid:
                break
            if g not in seen_g:
                seen_g.add(g)
                fast_rank += 1

        topk_pos = fast_order[: args.top_k].tolist()
        in_topk = any(int(comb_gids[int(comb_valid_idx[p])]) == target_gid for p in topk_pos)

        t_q0 = time.monotonic()
        evs, tot_dur = events_to_render_args(analysis, y_q.size / float(TIMBRE_SR))
        cand_renders = [
            render_pool.render_candidate(comb_presets[int(comb_valid_idx[p])], evs, tot_dur)
            for p in topk_pos
        ]
        s_emb, s_spec, s_env = score_reranked_candidates(y_q, cand_renders, embedder)
        elapsed = bp_sec + (time.monotonic() - t_q0)
        q_times_sec.append(elapsed)

        # Compute re-ranked rank inside top-K
        fast_sub = fast_scores[topk_pos]
        fast_norm = (fast_sub - fast_sub.min()) / max(float(fast_sub.max() - fast_sub.min()), 1e-6)
        deep_raw = 0.50 * s_emb + 0.35 * s_spec + 0.15 * s_env
        combo_sub = 0.35 * fast_norm + 0.65 * deep_raw
        combo_order = np.argsort(-combo_sub).tolist()
        deep_rank = fast_rank
        if in_topk:
            seen_g2 = set()
            r_in = 1
            for cj in combo_order:
                p = topk_pos[cj]
                g = int(comb_gids[int(comb_valid_idx[p])])
                if g == target_gid:
                    break
                if g not in seen_g2:
                    seen_g2.add(g)
                    r_in += 1
            deep_rank = r_in

        rows.append(
            {
                "suite": sname,
                "file": it["file"],
                "preset": it["preset_name"],
                "in_topk": in_topk,
                "fast_rank": fast_rank,
                "deep_rank": deep_rank,
                "n_events": len(evs),
                "elapsed_sec": round(elapsed, 2),
                "fast_sub": [round(float(x), 4) for x in fast_sub.tolist()],
                "s_emb": [round(float(x), 4) for x in s_emb.tolist()],
                "s_spec": [round(float(x), 4) for x in s_spec.tolist()],
                "s_env": [round(float(x), 4) for x in s_env.tolist()],
            }
        )
        print(
            f"  [{sname[:4]}] {it['preset_name'][:26]:26s} | fast_r={fast_rank:3d} -> deep_r={deep_rank:3d} "
            f"(in_k={str(in_topk):5s}, evs={len(evs):2d}, {elapsed:.2f}s)",
            flush=True,
        )

    def _summarize(sub_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not sub_rows:
            return {"n": 0}
        fr = np.array([r["fast_rank"] for r in sub_rows])
        dr = np.array([r["deep_rank"] for r in sub_rows])
        print(
            f"  {label:20s} (n={len(sub_rows):2d}): Fast T1={np.mean(fr==1):.1%}/T5={np.mean(fr<=5):.1%} -> "
            f"Deep T1={np.mean(dr==1):.1%}/T5={np.mean(dr<=5):.1%}",
            flush=True,
        )
        return {
            "n": len(sub_rows),
            "fast_t1": float(np.mean(fr == 1)),
            "fast_t5": float(np.mean(fr <= 5)),
            "deep_t1": float(np.mean(dr == 1)),
            "deep_t5": float(np.mean(dr <= 5)),
        }

    print("\n=== Deep Match Prototype Summary (K={}) ===".format(args.top_k), flush=True)
    summary = {
        "overall": _summarize(rows, "Overall"),
        "polyphony": _summarize([r for r in rows if r["suite"] == "polyphony-heldout"], "polyphony-heldout"),
        "loops": _summarize([r for r in rows if r["suite"] == "loops-heldout"], "loops-heldout"),
        "in_topk_only": _summarize([r for r in rows if r["in_topk"]], f"in_top_{args.top_k}"),
        "median_sec": round(statistics.median(q_times_sec), 2) if q_times_sec else 0.0,
        "max_sec": round(max(q_times_sec), 2) if q_times_sec else 0.0,
        "rows": rows,
    }
    print(f"  Latency: median={summary['median_sec']:.2f}s, max={summary['max_sec']:.2f}s per query (sequential single-session)", flush=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
