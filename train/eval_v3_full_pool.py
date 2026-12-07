"""Full-pool (~13.9k real presets from dataset_v3) Stage 4 & Stage 5 evaluation comparing v3 vs v2 apples-to-apples.

Supports any frontend configuration (n_bins=96/104, stereo_ms, harmonic_cqt), CSLS hubness reduction,
onset-gated multi-window scoring, soft pitch prior, anchor-count & blend-weight sweeps, and pure-CPU
warm-search latency profiling. Standalone (no `config.py` / `python-dotenv` dependency) so it runs in both
`.venv-train` and `.venv`.

Run under `.venv-train`:
    .venv-train\\Scripts\\python.exe -u -m train.eval_v3_full_pool --onnx data/train/checkpoints/v3_full/timbre_encoder_v3.onnx --n-bins 104 --threads 8 --cache-pool-dir data/train/logs/pool_v3_full --fp-cache data/train/logs/dataset_v3_pool_fp_v2.npz --sweep-stage4 --json data/train/logs/stage5_v3_full_pool.json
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
from train.features_aug import CLIP_SAMPLES, AudioFrontend, SR, align_and_pad_clip, align_and_pad_stereo
from train.query_notes import BasicPitchONNX, analyze_query_notes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIMBRE_SR = SR
_REAL_SHARD_RE = re.compile(r"^shard_(\d+)\.json$")

NEW_SUITE_NAMES = (
    "polyphony-heldout",
    "loops-heldout",
    "pitch-offset-sweep",
    "envelope-variants",
    "tweak-heldout",
)

ALL_SUITES = (
    *NEW_SUITE_NAMES,
    "complex-heldout-200",
    "queries-realistic-1234-120",
    "queries-1234-200",
    "queries-5678-100",
    "queries-bass-low-1234-200",
    "queries-bass-low-5678-100",
    "real_samples",
    "real_samples_035s",
)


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


def _build_slots(a2p: np.ndarray, n_presets: int) -> tuple[np.ndarray, int]:
    slots = np.zeros(a2p.size, dtype=np.int64)
    seen = np.zeros(n_presets, dtype=np.int64)
    for idx, pidx in enumerate(a2p.tolist()):
        slots[idx] = seen[pidx]
        seen[pidx] += 1
    return slots, (int(seen.max()) if seen.size else 0)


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


def _fmt(r: np.ndarray) -> str:
    if r.size == 0:
        return "n=  0"
    return (
        f"n={r.size:3d}  T1={np.mean(r == 1):6.1%}  T5={np.mean(r <= 5):6.1%}  "
        f"T7={np.mean(r <= 7):6.1%}  med={int(np.median(r))}"
    )


def extract_onset_gated_window_starts(y: np.ndarray, sr: int = TIMBRE_SR, max_windows: int = 6) -> list[int]:
    """Return start sample offsets for primary onset window plus genuine re-attack onsets."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = CLIP_SAMPLES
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
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    win_len = CLIP_SAMPLES
    starts = extract_onset_gated_window_starts(arr, sr=sr, max_windows=max_windows)
    return [arr[st : st + win_len] for st in starts]


def _agg_windows(mat_wn: np.ndarray, mode: str = "softmax_0.05") -> np.ndarray:
    if mat_wn.shape[0] == 1 or mode == "single":
        return mat_wn[0]
    if mode == "mean":
        return np.mean(mat_wn, axis=0).astype(np.float32)
    if mode == "max":
        return np.max(mat_wn, axis=0).astype(np.float32)
    if mode.startswith("softmax_"):
        tau = float(mode.split("_", 1)[1])
        mx = np.max(mat_wn, axis=0, keepdims=True)
        ex = np.exp((mat_wn - mx) / tau)
        return (np.sum(ex * mat_wn, axis=0) / np.maximum(np.sum(ex, axis=0), 1e-12)).astype(np.float32)
    raise ValueError(mode)


def compute_anchor_hub_stats(
    gal_timbre: np.ndarray,
    a2p: np.ndarray,
    group_ids: np.ndarray,
    ks: tuple[int, ...] = (50,),
    chunk_size: int = 1024,
    cache_path: Path | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Compute per-anchor mean/std similarity to top-K nearest impostor (other-group) anchors."""
    n_anc = gal_timbre.shape[0]
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(str(cache_path), allow_pickle=False) as c:
                if int(c["n_anc"].item()) == n_anc and all(f"mean_{k}" in c.files for k in ks):
                    stats = {
                        k: (
                            np.asarray(c[f"mean_{k}"], dtype=np.float32),
                            np.asarray(c[f"std_{k}"], dtype=np.float32),
                        )
                        for k in ks
                    }
                    print(f"Loaded cached CSLS hub stats ({n_anc} anchors) from {cache_path.name}", flush=True)
                    return stats
        except Exception:
            pass

    t0 = time.monotonic()
    anc_gids = group_ids[a2p]
    max_k = max(ks)
    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {
        k: (np.zeros(n_anc, dtype=np.float32), np.ones(n_anc, dtype=np.float32)) for k in ks
    }

    use_cuda = torch.cuda.is_available() and n_anc * n_anc > 1_000_000
    g_gpu = torch.from_numpy(gal_timbre).cuda() if use_cuda else None
    gid_gpu = torch.from_numpy(anc_gids).cuda() if use_cuda else None

    for s in range(0, n_anc, chunk_size):
        e = min(n_anc, s + chunk_size)
        k_eff = min(max_k, n_anc - 1)
        if g_gpu is not None and gid_gpu is not None:
            sim_t = g_gpu[s:e] @ g_gpu.T
            sim_t.masked_fill_(gid_gpu[s:e, None] == gid_gpu[None, :], -2.0)
            vals_t, _ = torch.topk(sim_t, k=k_eff, dim=1, largest=True, sorted=True)
            vals = vals_t.cpu().numpy()
        else:
            sim = gal_timbre[s:e] @ gal_timbre.T
            sim[anc_gids[s:e, None] == anc_gids[None, :]] = -2.0
            idx = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
            vals = np.sort(np.take_along_axis(sim, idx, axis=1), axis=1)[:, ::-1]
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
        force_cpu: bool = False,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.stereo_ms = bool(stereo_ms)
        self.device = torch.device("cpu") if force_cpu else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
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

    def embed_waveforms(self, clips: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        return self.embed_clips(clips, side_clips=None, batch_size=batch_size)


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


def _norm_path(p: str | Path) -> str:
    return os.path.normcase(str(Path(p).resolve()))


def _select_pool_anchors_for_preset(rows: list[tuple[int, dict[str, Any]]], k_anchors: int) -> list[int]:
    """Select ONLY untweaked single-note views (never chord or phrase views) ordered by note."""
    single_distinct: dict[int, int] = {}
    extra_singles: list[tuple[int, int]] = []
    for k_loc, r in rows:
        if int(r.get("tweak", 0)) == 1 or str(r.get("view_type", "single")) != "single":
            continue
        note = int(r.get("note", 60))
        if note not in single_distinct:
            single_distinct[note] = k_loc
        else:
            extra_singles.append((note, k_loc))

    items = sorted(single_distinct.items(), key=lambda x: x[0])
    if len(items) < k_anchors:
        seen_k = {ki for _, ki in items}
        for n, ki in sorted(extra_singles, key=lambda x: x[0]):
            if ki not in seen_k:
                items.append((n, ki))
                seen_k.add(ki)
                if len(items) >= k_anchors:
                    break
    return [ki for _, ki in items[:k_anchors]]


def _load_heldout_gallery_map(eval_root: Path) -> dict[str, dict[str, Any]]:
    gal_dir = eval_root / "v3_heldout_gallery"
    gmeta = json.loads((gal_dir / "gallery_meta.json").read_text(encoding="utf-8"))
    g_presets = gmeta["presets"]
    g_a2p = np.asarray(gmeta["anchor_to_preset"], dtype=np.int64)
    g_fp = np.load(str(gal_dir / "gallery_fp.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    with np.load(str(gal_dir / "gallery_clips.npz"), allow_pickle=False) as d:
        flat = np.asarray(d["audio_flat"], dtype=np.float16)
        offs = np.asarray(d["offsets"], dtype=np.int64)

    anc_by_p: list[list[int]] = [[] for _ in range(len(g_presets))]
    for ai, pidx in enumerate(g_a2p.tolist()):
        anc_by_p[pidx].append(ai)

    out: dict[str, dict[str, Any]] = {}
    for pidx, p in enumerate(g_presets):
        ai_list = anc_by_p[pidx]
        clips = [flat[int(offs[ai]) : int(offs[ai + 1])].astype(np.float32) for ai in ai_list]
        notes = list(p.get("anchor_notes") or gmeta["anchor_notes"][: len(ai_list)])
        notes = [int(n) for n in notes[: len(ai_list)]]
        fp_rows = g_fp[np.asarray(ai_list, dtype=np.int64)]
        out[_norm_path(p["preset_path"])] = {
            "preset": p,
            "clips": clips,
            "anchor_notes": notes,
            "fp": fp_rows,
        }
    return out


def build_or_load_full_pool(
    dataset_dir: Path,
    eval_root: Path,
    embedder: UniversalOnnxEmbedder,
    k_anchors: int = 10,
    cache_dir: Path | None = None,
    fp_cache_path: Path | None = None,
    fp_workers: int = 8,
) -> dict[str, Any]:
    """Build or load unified ~13.9k real non-arp gallery (pool_version=2: single-note only + exact 10-anchor held-out gallery)."""
    if cache_dir is not None and (cache_dir / "pool_timbre.npy").is_file() and (cache_dir / "pool_meta.json").is_file():
        meta = json.loads((cache_dir / "pool_meta.json").read_text(encoding="utf-8"))
        if (
            int(meta.get("pool_version", 1)) == 2
            and int(meta.get("k_anchors", -1)) == k_anchors
            and meta.get("onnx_name") == embedder.onnx_path.name
        ):
            timbre = np.load(str(cache_dir / "pool_timbre.npy")).astype(np.float32)
            fps = np.load(str(cache_dir / "pool_fp.npy")).astype(np.float32)
            a2p = np.asarray(meta["anchor_to_preset"], dtype=np.int64)
            notes = np.asarray(meta["anchor_notes"], dtype=np.float32)
            print(f"Loaded cached v2 full pool ({len(meta['presets'])} presets, {timbre.shape[0]} anchors) from {cache_dir}", flush=True)
            return {"presets": meta["presets"], "timbre": timbre, "fp": fps, "a2p": a2p, "anchor_notes": notes}

    t0 = time.monotonic()
    gallery_by_norm = _load_heldout_gallery_map(eval_root)
    shard_jsons = [jp for jp in sorted(dataset_dir.glob("shard_*.json")) if _REAL_SHARD_RE.match(jp.name)]

    fp_cached: np.ndarray | None = None
    if fp_cache_path is not None and fp_cache_path.is_file():
        try:
            with np.load(str(fp_cache_path), allow_pickle=False) as fc:
                if (
                    "pool_version" in fc.files
                    and int(fc["pool_version"].item()) == 2
                    and int(fc["k_anchors"].item()) == k_anchors
                    and int(fc["n_shards"].item()) == len(shard_jsons)
                ):
                    fp_cached = np.asarray(fc["fps"], dtype=np.float32)
                    print(f"Loaded v2 FP cache ({fp_cached.shape[0]} anchors) from {fp_cache_path.name}", flush=True)
        except Exception:
            fp_cached = None

    need_fp = fp_cached is None
    presets: list[dict[str, Any]] = []
    a2p_list: list[int] = []
    anc_notes_list: list[int] = []
    timbre_chunks: list[np.ndarray] = []
    fp_chunks: list[np.ndarray] = []

    seen_gallery: set[str] = set()
    gallery_used = 0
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
                shard_fp_segments: list[tuple[str, int, np.ndarray]] = []
                shard_fp_todo: list[np.ndarray] = []
                for pid, p_rows in by_pid.items():
                    first = p_rows[0][1]
                    norm_p = _norm_path(str(first["base_preset_path"]))
                    g_ent = gallery_by_norm.get(norm_p)
                    if g_ent is not None:
                        seen_gallery.add(norm_p)
                        gallery_used += 1
                        p_idx = len(presets)
                        presets.append(
                            {
                                "preset_id": pid,
                                "preset_path": str(first["base_preset_path"]),
                                "preset_name": str(first["preset_name"]),
                                "synth": str(first["synth"]),
                                "split": str(first["split"]),
                                "domain": str(first.get("domain", g_ent["preset"].get("domain", "core"))),
                                "category": str(first.get("category", g_ent["preset"].get("category", "other"))),
                                "group_id": int(first.get("group_id", g_ent["preset"].get("group_id", p_idx))),
                                "is_gallery": True,
                            }
                        )
                        for mc, note_n in zip(g_ent["clips"], g_ent["anchor_notes"]):
                            m_batch.append(mc)
                            s_batch.append(None)
                            a2p_list.append(p_idx)
                            anc_notes_list.append(int(note_n))
                        if need_fp:
                            shard_fp_segments.append(("pre", len(g_ent["clips"]), g_ent["fp"]))
                    else:
                        chosen_k = _select_pool_anchors_for_preset(p_rows, k_anchors=k_anchors)
                        if not chosen_k:
                            continue
                        p_idx = len(presets)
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
                                "is_gallery": False,
                            }
                        )
                        for ki in chosen_k:
                            s0, s1 = int(offs[ki]), int(offs[ki + 1])
                            mc = flat[s0:s1].astype(np.float32)
                            sc = s_flat[s0:s1].astype(np.float32) if s_flat is not None else None
                            m_batch.append(mc)
                            s_batch.append(sc)
                            if need_fp:
                                shard_fp_todo.append(mc)
                            a2p_list.append(p_idx)
                            anc_notes_list.append(int(rows[ki].get("note", 60)))
                        if need_fp:
                            shard_fp_segments.append(("todo", len(chosen_k), np.empty((0, F.FEATURE_DIM), dtype=np.float32)))

                if m_batch:
                    timbre_chunks.append(embedder.embed_clips(m_batch, s_batch, batch_size=64))
                    if need_fp:
                        if shard_fp_todo:
                            n_chunks = min(len(shard_fp_todo), max(1, int(fp_workers)))
                            chunk_sz = (len(shard_fp_todo) + n_chunks - 1) // n_chunks
                            chunks = [shard_fp_todo[i : i + chunk_sz] for i in range(0, len(shard_fp_todo), chunk_sz)]
                            if pool_ctx is not None and len(chunks) > 1:
                                todo_fps = np.vstack(list(pool_ctx.map(_fp_chunk_worker, chunks))).astype(np.float32)
                            else:
                                todo_fps = _fp_chunk_worker(shard_fp_todo)
                        else:
                            todo_fps = np.zeros((0, F.FEATURE_DIM), dtype=np.float32)
                        todo_off = 0
                        for kind, cnt, pre_arr in shard_fp_segments:
                            if kind == "pre":
                                fp_chunks.append(pre_arr.astype(np.float32))
                            else:
                                fp_chunks.append(todo_fps[todo_off : todo_off + cnt])
                                todo_off += cnt
                        assert todo_off == todo_fps.shape[0]
                del m_batch, s_batch, shard_fp_segments, shard_fp_todo

            if si == 0 or (si + 1) % 20 == 0 or (si + 1) == len(shard_jsons):
                print(
                    f"[pool {si + 1}/{len(shard_jsons)}] presets={len(presets)} gallery_matched={gallery_used} "
                    f"anchors={len(a2p_list)} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    # Append any gallery presets not present in shards (ensures all 360 held-out gallery presets exist)
    extra_m: list[np.ndarray] = []
    extra_s: list[np.ndarray | None] = []
    for norm_p, g_ent in gallery_by_norm.items():
        if norm_p in seen_gallery:
            continue
        gp = g_ent["preset"]
        p_idx = len(presets)
        presets.append(
            {
                "preset_id": f"gallery_{p_idx}",
                "preset_path": str(gp["preset_path"]),
                "preset_name": str(gp["preset_name"]),
                "synth": str(gp["synth"]),
                "split": str(gp["split"]),
                "domain": str(gp.get("domain", "core")),
                "category": str(gp.get("category", "other")),
                "group_id": int(gp.get("group_id", p_idx)),
                "is_gallery": True,
            }
        )
        for mc, note_n in zip(g_ent["clips"], g_ent["anchor_notes"]):
            extra_m.append(mc)
            extra_s.append(None)
            a2p_list.append(p_idx)
            anc_notes_list.append(int(note_n))
        if need_fp:
            fp_chunks.append(g_ent["fp"].astype(np.float32))
    if extra_m:
        print(f"Appended {len(extra_m)} anchors for gallery presets missing from shards", flush=True)
        timbre_chunks.append(embedder.embed_clips(extra_m, extra_s, batch_size=64))

    timbre = np.vstack(timbre_chunks).astype(np.float32)
    a2p = np.asarray(a2p_list, dtype=np.int64)
    anc_notes = np.asarray(anc_notes_list, dtype=np.float32)
    fps = np.vstack(fp_chunks).astype(np.float32) if need_fp else fp_cached
    assert fps is not None and fps.shape[0] == timbre.shape[0], (
        f"FP/timbre anchor mismatch: {None if fps is None else fps.shape[0]} vs {timbre.shape[0]}"
    )

    if need_fp and fp_cache_path is not None:
        fp_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            fp_cache_path,
            pool_version=np.array(2, dtype=np.int64),
            k_anchors=np.array(k_anchors, dtype=np.int64),
            n_shards=np.array(len(shard_jsons), dtype=np.int64),
            n_presets=np.array(len(presets), dtype=np.int64),
            n_anchors=np.array(timbre.shape[0], dtype=np.int64),
            fps=fps,
        )

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_dir / "pool_timbre.npy"), timbre)
        np.save(str(cache_dir / "pool_fp.npy"), fps)
        (cache_dir / "pool_meta.json").write_text(
            json.dumps(
                {
                    "pool_version": 2,
                    "k_anchors": k_anchors,
                    "onnx_name": embedder.onnx_path.name,
                    "presets": presets,
                    "anchor_to_preset": a2p.tolist(),
                    "anchor_notes": anc_notes.tolist(),
                }
            ),
            encoding="utf-8",
        )

    print(
        f"Built v2 full pool: {len(presets)} presets ({len(seen_gallery)} held-out gallery matched), "
        f"{timbre.shape[0]} anchors in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {"presets": presets, "timbre": timbre, "fp": fps, "a2p": a2p, "anchor_notes": anc_notes}


def load_pool_clap_vectors(presets: list[dict[str, Any]], eval_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load CLAP vectors matched by preset_path from live index and v3_heldout_gallery."""
    clap_by_norm: dict[str, np.ndarray] = {}
    idx_dir = _resolve_index_dir()
    if (idx_dir / "clap.npy").is_file():
        live_meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
        live_clap = np.load(str(idx_dir / "clap.npy")).astype(np.float32)
        for p, vec in zip(live_meta["presets"], live_clap):
            clap_by_norm[_norm_path(p["preset_path"])] = vec
    gal_dir = eval_root / "v3_heldout_gallery"
    if (gal_dir / "gallery_clap.npy").is_file():
        gm = json.loads((gal_dir / "gallery_meta.json").read_text(encoding="utf-8"))
        gc = np.load(str(gal_dir / "gallery_clap.npy")).astype(np.float32)
        for p, vec in zip(gm["presets"], gc):
            clap_by_norm.setdefault(_norm_path(p["preset_path"]), vec)

    n_presets = len(presets)
    gal_clap = np.zeros((n_presets, 512), dtype=np.float32)
    has_clap = np.zeros(n_presets, dtype=bool)
    for i, p in enumerate(presets):
        cv = clap_by_norm.get(_norm_path(p["preset_path"]))
        if cv is not None and cv.size == 512:
            gal_clap[i] = cv
            has_clap[i] = True
    return gal_clap, has_clap


def _load_suite_items(
    sname: str,
    eval_root: Path,
    path_to_pos: dict[str, int],
) -> tuple[Path, list[dict[str, Any]], np.ndarray, dict[str, np.ndarray]] | None:
    clap_map: dict[str, np.ndarray] = {}
    if sname in ("real_samples", "real_samples_035s"):
        sdir = eval_root / "real_samples"
        if not (sdir / "manifest.json").is_file():
            return None
        items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
        if (sdir / "clap_cache.npz").is_file():
            with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
                clap_map = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}
    else:
        sdir = eval_root / sname
        if not (sdir / "manifest.json").is_file():
            return None
        items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
        if (sdir / "clap_cache.npz").is_file():
            with np.load(str(sdir / "clap_cache.npz"), allow_pickle=False) as cc:
                clap_map = {str(fn): np.asarray(v, dtype=np.float32) for fn, v in zip(cc["files"].tolist(), cc["embeddings"])}

    kept, targets = [], []
    for it in items:
        pos = path_to_pos.get(_norm_path(it["preset_path"]))
        if pos is not None:
            kept.append(it)
            targets.append(pos)
    if not kept:
        return None
    return sdir, kept, np.asarray(targets, dtype=np.int64), clap_map


def _read_suite_query_audio(sname: str, qpath: Path) -> tuple[np.ndarray, np.ndarray]:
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
    return mid_q, side_q


def _build_prior_vec(
    anc_notes: np.ndarray,
    pm: int | None,
    conf: float,
    is_poly: bool,
    pitch_prior_w: float,
    mono_aware: bool = False,
) -> np.ndarray | None:
    if pitch_prior_w <= 0.0 or pm is None or conf <= 0.10:
        return None
    w_eff = float(pitch_prior_w) * (0.5 if (mono_aware and is_poly) else 1.0)
    d0 = np.exp(-0.5 * ((anc_notes - float(pm)) / 4.0) ** 2)
    if conf < 0.70:
        d_oct = np.maximum(
            np.exp(-0.5 * ((anc_notes - float(pm - 12)) / 4.0) ** 2),
            np.exp(-0.5 * ((anc_notes - float(pm + 12)) / 4.0) ** 2),
        )
        raw = conf * np.maximum(d0, 0.55 * (1.0 - conf) * d_oct)
    else:
        raw = conf * d0
    return (w_eff * raw).astype(np.float32)


def _score_preset_matrix(
    q_embs_list: list[np.ndarray],
    gal_timbre: np.ndarray,
    gal_timbre_t_dev: torch.Tensor | None,
    a2p: np.ndarray,
    slots: np.ndarray,
    n_presets: int,
    max_anc: int,
    hub_mean: np.ndarray | None = None,
    csls_beta: float = 0.0,
    anc_notes: np.ndarray | None = None,
    pitch_infos: list[tuple[int | None, float, bool]] | None = None,
    pitch_prior_w: float = 0.0,
    mono_aware: bool = False,
) -> np.ndarray:
    """Compute [N_queries, N_presets] model scores from precomputed query embeddings."""
    nq = len(q_embs_list)
    m_mat = np.zeros((nq, n_presets), dtype=np.float32)
    total_w = sum(q.shape[0] for q in q_embs_list)
    if total_w == 0:
        return m_mat

    flat_q = np.vstack(q_embs_list).astype(np.float32)
    if gal_timbre_t_dev is not None:
        all_anc_scores = (torch.from_numpy(flat_q).to(gal_timbre_t_dev.device) @ gal_timbre_t_dev).cpu().numpy()
    else:
        all_anc_scores = flat_q @ gal_timbre.T

    hub_term = (float(csls_beta) * hub_mean).astype(np.float32) if (hub_mean is not None and csls_beta != 0.0) else None

    off = 0
    for qi, q_emb in enumerate(q_embs_list):
        w = q_emb.shape[0]
        p_vec: np.ndarray | None = None
        if pitch_infos is not None and anc_notes is not None and pitch_prior_w > 0.0:
            pm, conf, is_poly = pitch_infos[qi]
            p_vec = _build_prior_vec(anc_notes, pm, conf, is_poly, pitch_prior_w, mono_aware=mono_aware)

        w_scores = []
        for wi in range(w):
            a_sc = all_anc_scores[off + wi]
            if hub_term is not None:
                a_sc = a_sc - hub_term
            if p_vec is not None:
                a_sc = a_sc + p_vec
            ps, _ = _aggregate_anchor_scores(a_sc, a2p, slots, n_presets, max_anc, tau=0.05)
            w_scores.append(ps)
        m_mat[qi] = _agg_windows(np.stack(w_scores, axis=0), "softmax_0.05")
        off += w
    return m_mat


def _compute_blend(
    m_mat: np.ndarray,
    f_mat: np.ndarray,
    c_mat: np.ndarray,
    cw_vec: np.ndarray,
    has_clap: np.ndarray,
    w_fp: float = 0.25,
    clap_scale: float = 1.0,
) -> np.ndarray:
    denom = np.where(has_clap[None, :], 1.0 + float(w_fp) + float(clap_scale) * cw_vec, 1.0 + float(w_fp))
    return ((m_mat + float(w_fp) * f_mat + float(clap_scale) * cw_vec * c_mat) / denom).astype(np.float32)


def _compute_suite_breakdowns(
    sname: str,
    ranks: np.ndarray,
    scores: np.ndarray,
    kept: list[dict[str, Any]],
    targets_arr: np.ndarray,
    presets: list[dict[str, Any]],
    inv_idx: np.ndarray,
    n_groups: int,
) -> dict[str, Any]:
    bd: dict[str, Any] = {}
    if sname in NEW_SUITE_NAMES:
        doms = np.asarray([str(presets[int(t)].get("domain", "unknown")) for t in targets_arr])
        dom_dict: dict[str, Any] = {}
        for dname in ("core", "complex_v2", "new_v3"):
            mask = doms == dname
            if np.any(mask):
                dom_dict[dname] = _metrics_dict(ranks[mask])
        bd["by_domain"] = dom_dict

    if sname == "pitch-offset-sweep":
        offs = np.asarray([int(it.get("semitone_offset", -1)) for it in kept])
        off_dict: dict[str, Any] = {}
        for ov in sorted(set(offs.tolist())):
            if ov >= 0:
                off_dict[f"offset_{ov}"] = _metrics_dict(ranks[offs == ov])
        bd["by_offset"] = off_dict

    if sname in ("real_samples", "real_samples_035s"):
        splits = np.asarray([str(it.get("split", "val")) for it in kept])
        bd["train"] = _metrics_dict(ranks[splits == "train"])
        bd["heldout"] = _metrics_dict(ranks[splits != "train"])

    if sname in ("queries-1234-200", "queries-5678-100"):
        sub_presets = sorted(set(targets_arr.tolist()))
        sub_map = {p: si for si, p in enumerate(sub_presets)}
        sub_targets = np.asarray([sub_map[int(t)] for t in targets_arr.tolist()], dtype=np.int64)
        sub_gids = inv_idx[np.asarray(sub_presets, dtype=np.int64)]
        _, sub_inv = np.unique(sub_gids, return_inverse=True)
        sub_n_groups = int(sub_inv.max()) + 1
        sub_scores = scores[:, np.asarray(sub_presets, dtype=np.int64)]
        sub_ranks, _ = _compute_ranks(sub_scores, sub_targets, sub_inv, sub_n_groups)
        sub_key = "subset200_1234" if sname == "queries-1234-200" else "subset200_5678"
        bd[sub_key] = _metrics_dict(sub_ranks)
    return bd


def _benchmark_cpu_latency(
    args: argparse.Namespace,
    presets: list[dict[str, Any]],
    gal_timbre: np.ndarray,
    a2p: np.ndarray,
    slots: np.ndarray,
    max_anc: int,
    hub_mean: np.ndarray,
    csls_beta: float,
    anc_notes: np.ndarray,
    pitch_prior_w: float,
    mono_aware: bool,
    thread_counts: tuple[int, ...] = (4, 8),
) -> dict[str, Any]:
    """Measure pure-CPU warm query latency (frontend + ORT + BasicPitch + FP + scoring/CSLS)."""
    sample_specs: list[tuple[str, Path, dict[str, Any]]] = []
    for sname, take_n in (("loops-heldout", 25), ("real_samples", 25)):
        sdir = args.eval_root / sname
        if not (sdir / "manifest.json").is_file():
            continue
        items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
        stride = max(1, len(items) // take_n)
        picked = items[::stride][:take_n]
        for it in picked:
            sample_specs.append((sname, sdir / it["file"], it))

    loaded_audio = [_read_suite_query_audio(sn, qp) for sn, qp, _ in sample_specs]
    n_presets = len(presets)
    out: dict[str, Any] = {"n_queries": len(loaded_audio)}

    for th in thread_counts:
        cpu_emb = UniversalOnnxEmbedder(
            args.onnx,
            n_bins=args.n_bins,
            stereo_ms=args.stereo_ms,
            harmonic_cqt=args.harmonic_cqt,
            threads=th,
            force_cpu=True,
        )
        bp_cpu = BasicPitchONNX(threads=min(4, th))

        # Warm up 3 clips so ORT threadpool & FFT caches are initialized
        for mid_q, side_q in loaded_audio[:3]:
            _ = cpu_emb.embed_clips([mid_q], [side_q] if args.stereo_ms else None, batch_size=1)
            _ = analyze_query_notes(mid_q, sr=TIMBRE_SR, bp=bp_cpu, use_pyin_fallback=True)
            _ = F.query_fingerprints(mid_q)

        t_1w, t_gw, t_bp, t_fp, t_sc, t_tot = [], [], [], [], [], []
        for mid_q, side_q in loaded_audio:
            ts0 = time.perf_counter()
            _ = cpu_emb.embed_clips([mid_q], [side_q] if args.stereo_ms else None, batch_size=1)
            t_1w.append((time.perf_counter() - ts0) * 1000.0)

            ts1 = time.perf_counter()
            if not args.stereo_ms:
                wm = extract_onset_gated_windows(mid_q, sr=TIMBRE_SR, max_windows=6)
                ws = None
            else:
                starts = extract_onset_gated_window_starts(mid_q, sr=TIMBRE_SR, max_windows=6)
                wm = [mid_q[st : st + CLIP_SAMPLES] for st in starts]
                ws = [side_q[st : st + CLIP_SAMPLES] for st in starts]
            q_gw = cpu_emb.embed_clips(wm, ws, batch_size=len(wm))
            dt_gw = (time.perf_counter() - ts1) * 1000.0
            t_gw.append(dt_gw)

            ts2 = time.perf_counter()
            qi_notes = analyze_query_notes(mid_q, sr=TIMBRE_SR, bp=bp_cpu, use_pyin_fallback=True)
            dt_bp = (time.perf_counter() - ts2) * 1000.0
            t_bp.append(dt_bp)

            ts3 = time.perf_counter()
            _ = F.query_fingerprints(mid_q)
            dt_fp = (time.perf_counter() - ts3) * 1000.0
            t_fp.append(dt_fp)

            ts4 = time.perf_counter()
            t_anc = q_gw @ gal_timbre.T
            p_vec = _build_prior_vec(
                anc_notes,
                qi_notes.get("primary_midi"),
                float(qi_notes.get("confidence", 0.0)),
                bool(qi_notes.get("is_polyphonic", False)),
                pitch_prior_w,
                mono_aware=mono_aware,
            )
            w_scores = []
            for wi in range(q_gw.shape[0]):
                a_sc = t_anc[wi] - float(csls_beta) * hub_mean
                if p_vec is not None:
                    a_sc = a_sc + p_vec
                ps, _ = _aggregate_anchor_scores(a_sc, a2p, slots, n_presets, max_anc, tau=0.05)
                w_scores.append(ps)
            _ = _agg_windows(np.stack(w_scores, axis=0), "softmax_0.05")
            dt_sc = (time.perf_counter() - ts4) * 1000.0
            t_sc.append(dt_sc)
            t_tot.append(dt_gw + dt_bp + dt_fp + dt_sc)

        def _stats(xs: list[float]) -> dict[str, float]:
            arr = np.asarray(xs, dtype=np.float64)
            return {"median": round(float(np.median(arr)), 2), "p95": round(float(np.percentile(arr, 95)), 2)}

        key = f"cpu_threads_{th}"
        out[key] = {
            "frontend_onnx_1w_ms": _stats(t_1w),
            "frontend_onnx_gw_ms": _stats(t_gw),
            "basic_pitch_ms": _stats(t_bp),
            "fp_ms": _stats(t_fp),
            "scoring_matmul_csls_ms": _stats(t_sc),
            "total_warm_ms": _stats(t_tot),
        }
        print(
            f"[CPU Latency {th}t] total_med={out[key]['total_warm_ms']['median']:.1f}ms "
            f"p95={out[key]['total_warm_ms']['p95']:.1f}ms | "
            f"1w={out[key]['frontend_onnx_1w_ms']['median']:.1f}ms "
            f"gw={out[key]['frontend_onnx_gw_ms']['median']:.1f}ms "
            f"bp={out[key]['basic_pitch_ms']['median']:.1f}ms "
            f"fp={out[key]['fp_ms']['median']:.1f}ms "
            f"score={out[key]['scoring_matmul_csls_ms']['median']:.1f}ms",
            flush=True,
        )
    return out


def _run_stage4_5_sweep(
    args: argparse.Namespace,
    embedder: UniversalOnnxEmbedder,
    pool: dict[str, Any],
    gal_clap: np.ndarray,
    has_clap: np.ndarray,
    inv_idx: np.ndarray,
    n_groups: int,
    gids: np.ndarray,
    path_to_pos: dict[str, int],
) -> dict[str, Any]:
    presets = pool["presets"]
    gal_timbre = pool["timbre"]
    gal_fp = pool["fp"]
    a2p = pool["a2p"]
    anc_notes = pool["anchor_notes"]
    n_presets = len(presets)
    slots, max_anc = _build_slots(a2p, n_presets)

    gal_timbre_t_dev = (
        torch.from_numpy(gal_timbre.T).to(embedder.device) if embedder.device.type == "cuda" else None
    )
    hc_path = args.cache_pool_dir / "hub_stats_v2.npz" if args.cache_pool_dir else None
    hub_stats = compute_anchor_hub_stats(gal_timbre, a2p, gids, ks=(args.csls_k,), cache_path=hc_path)
    hub_mean = hub_stats[args.csls_k][0]
    bp = BasicPitchONNX(threads=min(4, args.threads))

    pass1_cfgs: list[tuple[str, bool, float]] = [
        ("base_1w", False, 0.0),
        ("gated_mw", True, 0.0),
        ("gated_mw_csls_0.25", True, 0.25),
        ("gated_mw_csls_0.35", True, 0.35),
        ("gated_mw_csls_0.50", True, 0.50),
    ]
    stage4_table: dict[str, dict[str, Any]] = {name: {} for name, _, _ in pass1_cfgs}
    cached_suites: dict[str, dict[str, Any]] = {}

    print("\n=== Stage 4 Pass 1: Embedding all 13 suites + CSLS beta sweep ===", flush=True)
    for sname in ALL_SUITES:
        loaded = _load_suite_items(sname, args.eval_root, path_to_pos)
        if loaded is None:
            continue
        sdir, kept, targets_arr, clap_map = loaded
        nq = len(kept)

        q_1w_list: list[np.ndarray] = []
        q_gw_list: list[np.ndarray] = []
        pitch_infos: list[tuple[int | None, float, bool]] = []
        f_mat = np.zeros((nq, n_presets), dtype=np.float32)
        c_mat = np.zeros((nq, n_presets), dtype=np.float32)
        cw_vec = np.zeros((nq, 1), dtype=np.float32)

        for qi, it in enumerate(kept):
            mid_q, side_q = _read_suite_query_audio(sname, sdir / it["file"])
            q1 = embedder.embed_clips([mid_q], [side_q] if args.stereo_ms else None, batch_size=1)
            q_1w_list.append(q1)

            if not args.stereo_ms:
                wm = extract_onset_gated_windows(mid_q, sr=TIMBRE_SR, max_windows=6)
                ws = None
            else:
                starts = extract_onset_gated_window_starts(mid_q, sr=TIMBRE_SR, max_windows=6)
                wm = [mid_q[st : st + CLIP_SAMPLES] for st in starts]
                ws = [side_q[st : st + CLIP_SAMPLES] for st in starts]
            q_gw = embedder.embed_clips(wm, ws, batch_size=len(wm))
            q_gw_list.append(q_gw)

            qi_notes = analyze_query_notes(mid_q, sr=TIMBRE_SR, bp=bp, use_pyin_fallback=True)
            pitch_infos.append(
                (
                    qi_notes.get("primary_midi"),
                    float(qi_notes.get("confidence", 0.0)),
                    bool(qi_notes.get("is_polyphonic", False)),
                )
            )

            qfp = F.query_fingerprints(mid_q)
            fp_anc = (gal_fp @ qfp.T).max(axis=1)
            fp_sc, bs = _aggregate_anchor_scores(fp_anc, a2p, slots, n_presets, max_anc, tau=0.05)
            f_mat[qi] = fp_sc
            top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
            alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
            cw_vec[qi, 0] = 0.08 + alpha * (0.30 - 0.08)

            qc = clap_map.get(it["file"])
            if qc is not None:
                c_mat[qi] = np.where(has_clap, gal_clap @ qc, 0.0).astype(np.float32)

        cached_suites[sname] = {
            "kept": kept,
            "targets": targets_arr,
            "q_1w": q_1w_list,
            "q_gw": q_gw_list,
            "pitch_infos": pitch_infos,
            "f_mat": f_mat,
            "c_mat": c_mat,
            "cw_vec": cw_vec,
        }

        summary_line = [f"  [{sname:26s}]"]
        for cfg_name, use_gw, beta in pass1_cfgs:
            m_mat = _score_preset_matrix(
                q_gw_list if use_gw else q_1w_list,
                gal_timbre,
                gal_timbre_t_dev,
                a2p,
                slots,
                n_presets,
                max_anc,
                hub_mean=hub_mean if beta > 0.0 else None,
                csls_beta=beta,
            )
            rm, _ = _compute_ranks(m_mat, targets_arr, inv_idx, n_groups)
            blend = _compute_blend(m_mat, f_mat, c_mat, cw_vec, has_clap, w_fp=0.25, clap_scale=1.0)
            rb, _ = _compute_ranks(blend, targets_arr, inv_idx, n_groups)
            stage4_table[cfg_name][sname] = {
                "n": nq,
                "model": _metrics_dict(rm),
                "blend": _metrics_dict(rb),
            }
            summary_line.append(f"{cfg_name}={stage4_table[cfg_name][sname]['blend']['t1']:.1%}")
        print(" | ".join(summary_line), flush=True)

    # Pick best CSLS beta from {0.25, 0.35, 0.50} by mean Blend T1 across all evaluated suites (tie-break: real_samples, clean)
    suite_keys = list(cached_suites.keys())

    def _cfg_rank_key(cfg_dict: dict[str, Any]) -> tuple[float, float, float]:
        macro = float(np.mean([cfg_dict[s]["blend"]["t1"] for s in suite_keys]))
        rs = float(cfg_dict.get("real_samples", {}).get("blend", {}).get("t1", 0.0))
        clean = float(
            np.mean(
                [
                    cfg_dict[s]["blend"]["t1"]
                    for s in ("queries-1234-200", "pitch-offset-sweep", "queries-5678-100")
                    if s in cfg_dict
                ]
            )
        )
        return (round(macro, 6), round(rs, 6), round(clean, 6))

    csls_betas = [("gated_mw_csls_0.25", 0.25), ("gated_mw_csls_0.35", 0.35), ("gated_mw_csls_0.50", 0.50)]
    best_csls_name, best_csls_beta = max(csls_betas, key=lambda x: _cfg_rank_key(stage4_table[x[0]]))
    print(f"\n-> Winning CSLS beta: {best_csls_beta:.2f} ({best_csls_name}, macro Blend T1={_cfg_rank_key(stage4_table[best_csls_name])[0]:.2%})", flush=True)

    # Pass 2: Soft pitch prior sweep on winning CSLS beta
    print(f"\n=== Stage 4 Pass 2: Soft Pitch Prior Sweep (beta={best_csls_beta:.2f}) ===", flush=True)
    prior_cfgs: list[tuple[str, float, bool]] = []
    for pw in (0.02, 0.04, 0.06, 0.08):
        prior_cfgs.append((f"prior_all_{pw:.2f}", pw, False))
        prior_cfgs.append((f"prior_mono_{pw:.2f}", pw, True))
    for name, _, _ in prior_cfgs:
        stage4_table[name] = {}

    for sname in suite_keys:
        sc = cached_suites[sname]
        targets_arr = sc["targets"]
        nq = targets_arr.size
        row_str = [f"  [{sname:26s}]"]
        for cfg_name, pw, mono_aw in prior_cfgs:
            m_mat = _score_preset_matrix(
                sc["q_gw"],
                gal_timbre,
                gal_timbre_t_dev,
                a2p,
                slots,
                n_presets,
                max_anc,
                hub_mean=hub_mean,
                csls_beta=best_csls_beta,
                anc_notes=anc_notes,
                pitch_infos=sc["pitch_infos"],
                pitch_prior_w=pw,
                mono_aware=mono_aw,
            )
            rm, _ = _compute_ranks(m_mat, targets_arr, inv_idx, n_groups)
            blend = _compute_blend(m_mat, sc["f_mat"], sc["c_mat"], sc["cw_vec"], has_clap, w_fp=0.25, clap_scale=1.0)
            rb, _ = _compute_ranks(blend, targets_arr, inv_idx, n_groups)
            stage4_table[cfg_name][sname] = {
                "n": nq,
                "model": _metrics_dict(rm),
                "blend": _metrics_dict(rb),
            }
            row_str.append(f"{cfg_name}={stage4_table[cfg_name][sname]['blend']['t1']:.1%}")
        print(" | ".join(row_str), flush=True)

    # Pick overall best Stage 4 query config (comparing gated_mw, best_csls, and all pitch prior configs)
    cand_stage4: list[tuple[str, bool, float, float, bool]] = [
        ("gated_mw", True, 0.0, 0.0, False),
        (best_csls_name, True, best_csls_beta, 0.0, False),
        *[(n, True, best_csls_beta, pw, ma) for n, pw, ma in prior_cfgs],
    ]
    best_s4_spec = max(cand_stage4, key=lambda sp: _cfg_rank_key(stage4_table[sp[0]]))
    best_s4_name, _, win_beta, win_pw, win_mono_aware = best_s4_spec
    print(
        f"\n-> Winning Stage 4 Config: {best_s4_name} "
        f"(csls_beta={win_beta:.2f}, pitch_prior_w={win_pw:.2f}, mono_aware={win_mono_aware}, "
        f"macro Blend T1={_cfg_rank_key(stage4_table[best_s4_name])[0]:.2%})",
        flush=True,
    )

    # Pass 3: Detailed breakdowns for winning Stage 4 config + Stage 5 blend weight sweep
    print("\n=== Stage 5: Detailed Metrics & Blend-Weight Sweep ===", flush=True)
    winning_m_mats: dict[str, np.ndarray] = {}
    default_suites_detail: dict[str, Any] = {}
    for sname in suite_keys:
        sc = cached_suites[sname]
        m_mat = _score_preset_matrix(
            sc["q_gw"],
            gal_timbre,
            gal_timbre_t_dev,
            a2p,
            slots,
            n_presets,
            max_anc,
            hub_mean=hub_mean if win_beta > 0.0 else None,
            csls_beta=win_beta,
            anc_notes=anc_notes,
            pitch_infos=sc["pitch_infos"],
            pitch_prior_w=win_pw,
            mono_aware=win_mono_aware,
        )
        winning_m_mats[sname] = m_mat
        rm, _ = _compute_ranks(m_mat, sc["targets"], inv_idx, n_groups)
        m_fp = ((m_mat + 0.25 * sc["f_mat"]) / 1.25).astype(np.float32)
        rmf, _ = _compute_ranks(m_fp, sc["targets"], inv_idx, n_groups)
        blend = _compute_blend(m_mat, sc["f_mat"], sc["c_mat"], sc["cw_vec"], has_clap, w_fp=0.25, clap_scale=1.0)
        rb, _ = _compute_ranks(blend, sc["targets"], inv_idx, n_groups)
        default_suites_detail[sname] = {
            "n": int(sc["targets"].size),
            "model": _metrics_dict(rm),
            "model_fp": _metrics_dict(rmf),
            "blend": _metrics_dict(rb),
            "breakdowns_blend": _compute_suite_breakdowns(
                sname, rb, blend, sc["kept"], sc["targets"], presets, inv_idx, n_groups
            ),
            "breakdowns_model": _compute_suite_breakdowns(
                sname, rm, m_mat, sc["kept"], sc["targets"], presets, inv_idx, n_groups
            ),
        }
        print(f"=== {sname:26s} (n={sc['targets'].size:3d}, pool={n_presets}) ===", flush=True)
        print(f"  Model only : {_fmt(rm)}", flush=True)
        print(f"  Full Blend : {_fmt(rb)}", flush=True)

    # Blend weight grid sweep
    blend_grid: dict[str, Any] = {}
    for w_fp in (0.0, 0.15, 0.25, 0.35):
        for clap_scale in (0.0, 0.5, 1.0, 1.5):
            bkey = f"wfp_{w_fp:.2f}_cs_{clap_scale:.1f}"
            per_s = {}
            for sname in suite_keys:
                sc = cached_suites[sname]
                b = _compute_blend(
                    winning_m_mats[sname], sc["f_mat"], sc["c_mat"], sc["cw_vec"], has_clap, w_fp=w_fp, clap_scale=clap_scale
                )
                rb, _ = _compute_ranks(b, sc["targets"], inv_idx, n_groups)
                per_s[sname] = _metrics_dict(rb)
            macro_t1 = float(np.mean([per_s[s]["t1"] for s in suite_keys]))
            macro_t5 = float(np.mean([per_s[s]["t5"] for s in suite_keys]))
            blend_grid[bkey] = {"w_fp": w_fp, "clap_scale": clap_scale, "macro_t1": macro_t1, "macro_t5": macro_t5, "suites": per_s}

    best_blend_key = max(
        blend_grid.keys(),
        key=lambda k: (
            round(blend_grid[k]["macro_t1"], 6),
            round(blend_grid[k]["suites"].get("real_samples", {}).get("t1", 0.0), 6),
        ),
    )
    best_w_fp = float(blend_grid[best_blend_key]["w_fp"])
    best_clap_scale = float(blend_grid[best_blend_key]["clap_scale"])
    print(
        f"\n-> Winning Blend Weights: w_fp={best_w_fp:.2f}, clap_scale={best_clap_scale:.1f} "
        f"(macro T1={blend_grid[best_blend_key]['macro_t1']:.2%}, macro T5={blend_grid[best_blend_key]['macro_t5']:.2%})",
        flush=True,
    )

    # Detailed breakdown at winning blend weights too
    best_blend_suites_detail: dict[str, Any] = {}
    for sname in suite_keys:
        sc = cached_suites[sname]
        b = _compute_blend(
            winning_m_mats[sname], sc["f_mat"], sc["c_mat"], sc["cw_vec"], has_clap, w_fp=best_w_fp, clap_scale=best_clap_scale
        )
        rb, _ = _compute_ranks(b, sc["targets"], inv_idx, n_groups)
        best_blend_suites_detail[sname] = {
            "n": int(sc["targets"].size),
            "blend": _metrics_dict(rb),
            "breakdowns_blend": _compute_suite_breakdowns(
                sname, rb, b, sc["kept"], sc["targets"], presets, inv_idx, n_groups
            ),
        }

    # Anchor-count check on 360 gallery presets across the 5 new suites
    print("\n=== Stage 5 Anchor-Count Check (k=6, 8, 10 on 360 gallery presets) ===", flush=True)
    anc_by_p: list[list[int]] = [[] for _ in range(n_presets)]
    for ai, pidx in enumerate(a2p.tolist()):
        anc_by_p[pidx].append(ai)
    sub_maps = {
        6: {0, 2, 4, 5, 7, 9},
        8: {0, 1, 2, 4, 5, 7, 8, 9},
        10: set(range(10)),
    }
    anchor_sweep: dict[str, Any] = {}
    for k_eval in (6, 8, 10):
        keep_set = sub_maps[k_eval]
        keep_mask = np.ones(a2p.size, dtype=bool)
        for pidx, p in enumerate(presets):
            if p.get("is_gallery"):
                ais = anc_by_p[pidx]
                for loc_pos, ai in enumerate(ais):
                    if loc_pos not in keep_set:
                        keep_mask[ai] = False
        a2p_sub = a2p[keep_mask]
        slots_sub, max_anc_sub = _build_slots(a2p_sub, n_presets)
        gal_t_sub = gal_timbre[keep_mask]
        gal_t_sub_dev = torch.from_numpy(gal_t_sub.T).to(embedder.device) if embedder.device.type == "cuda" else None
        hub_sub = hub_mean[keep_mask]
        notes_sub = anc_notes[keep_mask]

        k_res: dict[str, Any] = {}
        line = [f"  [k={k_eval:2d}, anc={int(keep_mask.sum())}]"]
        for sname in NEW_SUITE_NAMES:
            if sname not in cached_suites:
                continue
            sc = cached_suites[sname]
            m_sub = _score_preset_matrix(
                sc["q_gw"],
                gal_t_sub,
                gal_t_sub_dev,
                a2p_sub,
                slots_sub,
                n_presets,
                max_anc_sub,
                hub_mean=hub_sub if win_beta > 0.0 else None,
                csls_beta=win_beta,
                anc_notes=notes_sub,
                pitch_infos=sc["pitch_infos"],
                pitch_prior_w=win_pw,
                mono_aware=win_mono_aware,
            )
            b_sub = _compute_blend(
                m_sub, sc["f_mat"], sc["c_mat"], sc["cw_vec"], has_clap, w_fp=best_w_fp, clap_scale=best_clap_scale
            )
            rb, _ = _compute_ranks(b_sub, sc["targets"], inv_idx, n_groups)
            k_res[sname] = _metrics_dict(rb)
            line.append(f"{sname[:5]}={k_res[sname]['t1']:.1%}")
        k_res["macro5_t1"] = float(np.mean([k_res[s]["t1"] for s in NEW_SUITE_NAMES if s in k_res]))
        line.append(f"macro5={k_res['macro5_t1']:.2%}")
        print(" | ".join(line), flush=True)
        anchor_sweep[f"k_{k_eval}"] = k_res

    cpu_latency: dict[str, Any] = {}
    if args.bench_latency_cpu_threads > 0:
        print("\n=== Pure-CPU Warm Search Latency Breakdown (threads=4 and 8) ===", flush=True)
        th_list = (args.bench_latency_cpu_threads,) if args.bench_latency_cpu_threads not in (4, 8) else (4, 8)
        cpu_latency = _benchmark_cpu_latency(
            args,
            presets,
            gal_timbre,
            a2p,
            slots,
            max_anc,
            hub_mean,
            win_beta,
            anc_notes,
            win_pw,
            win_mono_aware,
            thread_counts=th_list,
        )

    return {
        "stage4_sweep": stage4_table,
        "best_csls": {"name": best_csls_name, "beta": best_csls_beta},
        "best_stage4_config": {
            "name": best_s4_name,
            "csls_beta": win_beta,
            "pitch_prior_w": win_pw,
            "mono_aware": win_mono_aware,
            "macro13_default_blend_t1": _cfg_rank_key(stage4_table[best_s4_name])[0],
        },
        "suites_default_blend": default_suites_detail,
        "blend_sweep": blend_grid,
        "best_blend": {"key": best_blend_key, "w_fp": best_w_fp, "clap_scale": best_clap_scale},
        "suites_best_blend": best_blend_suites_detail,
        "anchor_count_check": anchor_sweep,
        "cpu_latency": cpu_latency,
    }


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
    ap.add_argument("--mono-aware-prior", action="store_true")
    ap.add_argument("--w-fp", type=float, default=0.25)
    ap.add_argument("--clap-scale", type=float, default=1.0)
    ap.add_argument("--sweep-stage4", action="store_true", help="Run full Stage 4 & Stage 5 sweeps across all 13 suites.")
    ap.add_argument("--bench-latency-cpu-threads", type=int, default=4, help="Run pure-CPU latency benchmark (0 to disable).")
    ap.add_argument("--cache-pool-dir", type=Path, default=None)
    ap.add_argument("--fp-cache", type=Path, default=PROJECT_ROOT / "data" / "train" / "logs" / "dataset_v3_pool_fp_v2.npz")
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
        args.eval_root,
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
    path_to_pos = {_norm_path(p["preset_path"]): i for i, p in enumerate(presets)}

    gal_clap, has_clap = load_pool_clap_vectors(presets, args.eval_root)
    clap_cov = int(has_clap.sum())
    print(f"Full pool summary: presets={n_presets}, groups={n_groups}, anchors={gal_timbre.shape[0]}, clap_covered={clap_cov}/{n_presets}", flush=True)

    report: dict[str, Any] = {
        "pool_version": 2,
        "onnx": str(args.onnx),
        "n_presets": n_presets,
        "n_groups": n_groups,
        "n_anchors": int(gal_timbre.shape[0]),
        "clap_covered": clap_cov,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "suites": {},
    }

    if args.sweep_stage4:
        sweep_res = _run_stage4_5_sweep(args, embedder, pool, gal_clap, has_clap, inv_idx, n_groups, gids, path_to_pos)
        report.update(sweep_res)
        report["suites"] = sweep_res["suites_default_blend"]
    else:
        hc_path = args.cache_pool_dir / "hub_stats_v2.npz" if args.cache_pool_dir else None
        hub_mean = compute_anchor_hub_stats(gal_timbre, a2p, gids, ks=(args.csls_k,), cache_path=hc_path)[args.csls_k][0] if args.use_csls else None
        bp = BasicPitchONNX(threads=min(4, args.threads)) if args.use_pitch_prior else None
        gal_timbre_t_dev = torch.from_numpy(gal_timbre.T).to(embedder.device) if embedder.device.type == "cuda" else None

        for sname in ALL_SUITES:
            loaded = _load_suite_items(sname, args.eval_root, path_to_pos)
            if loaded is None:
                continue
            sdir, kept, targets_arr, clap_map = loaded
            nq = len(kept)
            q_embs_list: list[np.ndarray] = []
            pitch_infos: list[tuple[int | None, float, bool]] = []
            f_mat = np.zeros((nq, n_presets), dtype=np.float32)
            c_mat = np.zeros((nq, n_presets), dtype=np.float32)
            cw_vec = np.zeros((nq, 1), dtype=np.float32)
            lats: list[float] = []

            for qi, it in enumerate(kept):
                mid_q, side_q = _read_suite_query_audio(sname, sdir / it["file"])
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
                q_embs_list.append(embedder.embed_clips(wins_m, wins_s, batch_size=len(wins_m)))
                lats.append((time.perf_counter() - t0) * 1000.0)

                if bp is not None:
                    qn = analyze_query_notes(mid_q, sr=TIMBRE_SR, bp=bp, use_pyin_fallback=True)
                    pitch_infos.append((qn.get("primary_midi"), float(qn.get("confidence", 0.0)), bool(qn.get("is_polyphonic", False))))
                else:
                    pitch_infos.append((None, 0.0, False))

                qfp = F.query_fingerprints(mid_q)
                fp_anc = (gal_fp @ qfp.T).max(axis=1)
                fp_sc, bs = _aggregate_anchor_scores(fp_anc, a2p, slots, n_presets, max_anc, tau=0.05)
                f_mat[qi] = fp_sc
                top_fp = np.argpartition(-fp_sc, min(5, fp_sc.size) - 1)[: min(5, fp_sc.size)]
                alpha = float(np.clip((float(np.median(bs[top_fp])) - 1.5) / 2.0, 0.0, 1.0))
                cw_vec[qi, 0] = 0.08 + alpha * (0.30 - 0.08)
                qc = clap_map.get(it["file"])
                if qc is not None:
                    c_mat[qi] = np.where(has_clap, gal_clap @ qc, 0.0).astype(np.float32)

            m_mat = _score_preset_matrix(
                q_embs_list,
                gal_timbre,
                gal_timbre_t_dev,
                a2p,
                slots,
                n_presets,
                max_anc,
                hub_mean=hub_mean,
                csls_beta=float(args.csls_beta) if args.use_csls else 0.0,
                anc_notes=anc_notes,
                pitch_infos=pitch_infos,
                pitch_prior_w=float(args.pitch_prior_w) if args.use_pitch_prior else 0.0,
                mono_aware=args.mono_aware_prior,
            )
            rm, _ = _compute_ranks(m_mat, targets_arr, inv_idx, n_groups)
            m_fp = ((m_mat + float(args.w_fp) * f_mat) / (1.0 + float(args.w_fp))).astype(np.float32)
            rmf, _ = _compute_ranks(m_fp, targets_arr, inv_idx, n_groups)
            blend = _compute_blend(
                m_mat, f_mat, c_mat, cw_vec, has_clap, w_fp=float(args.w_fp), clap_scale=float(args.clap_scale)
            )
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
                "breakdowns_blend": _compute_suite_breakdowns(
                    sname, rb, blend, kept, targets_arr, presets, inv_idx, n_groups
                ),
            }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full-pool report to {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
