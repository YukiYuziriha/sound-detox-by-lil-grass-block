"""Mixed-precision supervised contrastive training for Serum Finder's timbre encoder (v3 pipeline)."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import queue
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from train.aux_attrs import load_aux_attr_table
from train.dataset import (
    ContrastivePresetDataset,
    EvalClipDataset,
    PresetBatchSampler,
    ShardAudioIndex,
    compute_fp_hard_negatives,
)
from train.features_aug import (
    CLIP_SAMPLES,
    N_BINS,
    SR,
    AudioFrontend,
    SpecAugment,
    WaveformAugmentor,
    align_and_pad_clip,
    align_and_pad_stereo,
)
from train.model import TimbreEncoder, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class XBMQueue:
    """GPU ring buffer storing recent normalized embeddings & group IDs for extra contrastive negatives."""

    def __init__(self, max_size: int, emb_dim: int, device: torch.device) -> None:
        self.max_size = int(max_size)
        self.emb_buf = torch.zeros((self.max_size, emb_dim), dtype=torch.float32, device=device)
        self.gid_buf = torch.full((self.max_size,), -10**9, dtype=torch.long, device=device)
        self.ptr = 0
        self.count = 0

    @torch.no_grad()
    def enqueue(self, emb: torch.Tensor, gids: torch.Tensor) -> None:
        n = int(emb.shape[0])
        if n <= 0 or self.max_size <= 0:
            return
        e_f = emb.detach().float()
        g_d = gids.detach()
        if n >= self.max_size:
            self.emb_buf.copy_(e_f[-self.max_size :])
            self.gid_buf.copy_(g_d[-self.max_size :])
            self.ptr = 0
            self.count = self.max_size
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.emb_buf[self.ptr : end].copy_(e_f)
            self.gid_buf[self.ptr : end].copy_(g_d)
        else:
            first = self.max_size - self.ptr
            self.emb_buf[self.ptr :].copy_(e_f[:first])
            self.gid_buf[self.ptr :].copy_(g_d[:first])
            rem = n - first
            self.emb_buf[:rem].copy_(e_f[first:])
            self.gid_buf[:rem].copy_(g_d[first:])
        self.ptr = (self.ptr + n) % self.max_size
        self.count = min(self.max_size, self.count + n)

    def get(self) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        if self.count <= 0:
            return None, None
        return self.emb_buf[: self.count], self.gid_buf[: self.count]


class ModelEMA:
    """Exponential moving average shadow weights for eval & checkpointing."""

    def __init__(self, model: TimbreEncoder, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: TimbreEncoder) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        for p_ema, p_src in zip(self.ema.parameters(), model.parameters()):
            p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)
        for b_ema, b_src in zip(self.ema.buffers(), model.buffers()):
            b_ema.data.copy_(b_src.data)


def supcon_loss(
    emb: torch.Tensor,
    group_ids: torch.Tensor,
    notes: torch.Tensor | None = None,
    tau: float = 0.07,
    reg_aware: bool = False,
    queue_emb: torch.Tensor | None = None,
    queue_gids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-positive supervised contrastive / NT-Xent loss (register-aware & XBM optional) in float32."""
    emb_f = emb.float()
    n = emb_f.shape[0]
    sim_bb = (emb_f @ emb_f.T) / float(tau)
    self_mask = torch.eye(n, dtype=torch.bool, device=emb_f.device)
    pos_mask = (group_ids.unsqueeze(0) == group_ids.unsqueeze(1)) & ~self_mask
    logits_bb = sim_bb.masked_fill(self_mask, -1e9)

    if queue_emb is not None and queue_gids is not None and queue_emb.shape[0] > 0:
        sim_bq = (emb_f @ queue_emb.float().T) / float(tau)
        same_q = group_ids.unsqueeze(1) == queue_gids.unsqueeze(0)
        logits_bq = sim_bq.masked_fill(same_q, -1e9)
        lse = torch.logsumexp(torch.cat([logits_bb, logits_bq], dim=1), dim=1, keepdim=True)
    else:
        lse = torch.logsumexp(logits_bb, dim=1, keepdim=True)

    log_prob = logits_bb - lse

    if reg_aware and notes is not None:
        dn = (notes.unsqueeze(0) - notes.unsqueeze(1)).abs()
        pos_w = torch.where(dn <= 6, 1.0, torch.where(dn <= 12, 0.5, 0.15)).float() * pos_mask.float()
        total_w = pos_w.sum()
        if total_w <= 0:
            return torch.zeros((), dtype=torch.float32, device=emb_f.device, requires_grad=True)
        return -(pos_w * log_prob).sum() / total_w

    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not torch.any(valid):
        return torch.zeros((), dtype=torch.float32, device=emb_f.device, requires_grad=True)
    loss_i = -(pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_cnt[valid].float()
    return loss_i.mean()


class ThreadedBatchLoader:
    """Thread-pooled batch loader sharing RAM-cached float16 clips safely on Windows."""

    def __init__(
        self,
        dataset: ContrastivePresetDataset,
        sampler: PresetBatchSampler,
        num_workers: int = 2,
    ) -> None:
        self.dataset = dataset
        self.sampler = sampler
        self.num_workers = max(0, int(num_workers))

    def __len__(self) -> int:
        return len(self.sampler)

    def _load_one(self, item: tuple[int, int]) -> tuple[torch.Tensor, int, int, int, torch.Tensor, torch.Tensor]:
        return self.dataset[item]

    def _collate(
        self, items: list[tuple[int, int]], pool: ThreadPoolExecutor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if pool is None:
            rows = [self.dataset[it] for it in items]
        else:
            rows = list(pool.map(self._load_one, items))
        wavs = torch.stack([r[0] for r in rows], dim=0)
        pidxs = torch.tensor([r[1] for r in rows], dtype=torch.long)
        gids = torch.tensor([r[2] for r in rows], dtype=torch.long)
        notes = torch.tensor([r[3] for r in rows], dtype=torch.long)
        aux_y = torch.stack([r[4] for r in rows], dim=0)
        aux_m = torch.stack([r[5] for r in rows], dim=0)
        return wavs, pidxs, gids, notes, aux_y, aux_m

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.num_workers == 0:
            for batch_items in self.sampler:
                yield self._collate(batch_items, None)
            return

        q: queue.Queue[Any] = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _producer() -> None:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                try:
                    for batch_items in self.sampler:
                        if stop_ev.is_set():
                            break
                        q.put(self._collate(batch_items, pool))
                finally:
                    q.put(None)

        t = threading.Thread(target=_producer, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop_ev.set()


@torch.no_grad()
def embed_views(
    index: ShardAudioIndex,
    view_pairs: list[tuple[int, int]],
    frontend: AudioFrontend,
    encoder: TimbreEncoder,
    device: torch.device,
    batch_size: int = 128,
    stereo_ms: bool = False,
) -> np.ndarray:
    """Embed clean views deterministically in eval mode -> [N, D] float32."""
    if not view_pairs:
        return np.zeros((0, encoder.emb_dim), dtype=np.float32)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ds = EvalClipDataset(index, view_pairs, stereo_ms=stereo_ms)
    out_vecs: list[np.ndarray] = []
    for start in range(0, len(ds), batch_size):
        batch = [ds[i][0] for i in range(start, min(len(ds), start + batch_size))]
        wavs = torch.stack(batch, dim=0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            spec = frontend(wavs)
            emb = encoder(spec)
        out_vecs.append(emb.float().cpu().numpy())
    return np.vstack(out_vecs).astype(np.float32)


def _eval_retrieval(
    q_vecs: np.ndarray,
    q_gids: np.ndarray,
    g_vecs: np.ndarray,
    g_pidxs: np.ndarray,
    g_gid_by_preset: dict[int, int],
) -> dict[str, Any]:
    """Compute Top-1/5/7 retrieval ranking presets by max similarity across gallery views."""
    if q_vecs.shape[0] == 0 or g_vecs.shape[0] == 0:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
    if not (np.isfinite(q_vecs).all() and np.isfinite(g_vecs).all()):
        raise RuntimeError("Non-finite embeddings encountered during validation!")

    unique_presets = sorted(set(g_pidxs.tolist()))
    p_to_col = {p: c for c, p in enumerate(unique_presets)}
    g_cols = np.asarray([p_to_col[int(p)] for p in g_pidxs], dtype=np.int64)
    p_order = np.argsort(g_cols, kind="stable")
    g_cols_sorted = g_cols[p_order]
    g_vecs_sorted = g_vecs[p_order]
    preset_starts = np.flatnonzero(np.diff(g_cols_sorted, prepend=-1))

    col_gids = np.asarray([g_gid_by_preset[p] for p in unique_presets], dtype=np.int64)
    unique_gids, gid_inv = np.unique(col_gids, return_inverse=True)
    gid_to_ugid = {int(g): int(ui) for ui, g in enumerate(unique_gids.tolist())}
    gid_order = np.argsort(gid_inv, kind="stable")
    gid_inv_sorted = gid_inv[gid_order]
    gid_starts = np.flatnonzero(np.diff(gid_inv_sorted, prepend=-1))
    need_gid_reduce = unique_gids.size < len(unique_presets)

    q_ugids = np.asarray([gid_to_ugid.get(int(qg), -1) for qg in q_gids.tolist()], dtype=np.int64)
    rank_chunks: list[np.ndarray] = []
    chunk_sz = 1024
    for qs in range(0, q_vecs.shape[0], chunk_sz):
        qe = min(q_vecs.shape[0], qs + chunk_sz)
        sim_c = q_vecs[qs:qe] @ g_vecs_sorted.T
        sim_p = np.maximum.reduceat(sim_c, preset_starts, axis=1)
        sim_g = (
            np.maximum.reduceat(sim_p[:, gid_order], gid_starts, axis=1)
            if need_gid_reduce
            else sim_p[:, gid_order]
        )
        ug_c = q_ugids[qs:qe]
        valid = ug_c >= 0
        if np.any(valid):
            sg_v = sim_g[valid]
            ug_v = ug_c[valid]
            own = sg_v[np.arange(ug_v.size), ug_v]
            rank_chunks.append(1 + (sg_v > own[:, None]).sum(axis=1))

    if not rank_chunks:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
    r = np.concatenate(rank_chunks).astype(np.int64)
    return {
        "n": int(r.size),
        "top1": float(np.mean(r == 1)),
        "top5": float(np.mean(r <= 5)),
        "top7": float(np.mean(r <= 7)),
        "med": int(np.median(r)),
    }


def evaluate_val_split(
    val_index: ShardAudioIndex,
    frontend: AudioFrontend,
    encoder: TimbreEncoder,
    device: torch.device,
    stereo_ms: bool = False,
    val_cache: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate retrieval on val_real (embedded once and sliced by domain/bass), plus val_random if present."""
    frontend.eval()
    encoder.eval()

    def _run_subset(preset_filter: Any, bass_low_only: bool = False) -> dict[str, Any]:
        gallery_pairs: list[tuple[int, int]] = []
        query_pairs: list[tuple[int, int]] = []
        q_gids: list[int] = []
        g_gid_by_preset: dict[int, int] = {}

        for p_idx, prec in enumerate(val_index.presets):
            if not preset_filter(prec):
                continue
            v_idxs = prec["view_indices"]
            if len(v_idxs) < 2:
                continue
            half = max(1, len(v_idxs) // 2)
            g_gid_by_preset[p_idx] = prec["group_id"]
            for vi in v_idxs[:half]:
                gallery_pairs.append((p_idx, vi))
            for vi in v_idxs[half:]:
                if bass_low_only and int(val_index.views[vi]["note"]) > 45:
                    continue
                query_pairs.append((p_idx, vi))
                q_gids.append(prec["group_id"])

        if not query_pairs or not gallery_pairs:
            return {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
        g_vecs = embed_views(val_index, gallery_pairs, frontend, encoder, device, stereo_ms=stereo_ms)
        q_vecs = embed_views(val_index, query_pairs, frontend, encoder, device, stereo_ms=stereo_ms)
        g_pidxs = np.asarray([p for p, _ in gallery_pairs], dtype=np.int64)
        return _eval_retrieval(q_vecs, np.asarray(q_gids, dtype=np.int64), g_vecs, g_pidxs, g_gid_by_preset)

    all_g_pairs: list[tuple[int, int]] = []
    all_q_pairs: list[tuple[int, int]] = []
    g_gid_by_preset: dict[int, int] = {}
    g_doms: list[str] = []
    g_bass: list[bool] = []
    q_gids: list[int] = []
    q_doms: list[str] = []
    q_bass: list[bool] = []
    q_notes: list[int] = []

    for p_idx, prec in enumerate(val_index.presets):
        if prec["source"] != "real" or prec["is_arp"]:
            continue
        v_idxs = prec["view_indices"]
        if len(v_idxs) < 2:
            continue
        half = max(1, len(v_idxs) // 2)
        dom = str(prec.get("domain", "core"))
        is_b = bool(prec["is_bass"])
        g_gid_by_preset[p_idx] = prec["group_id"]
        for vi in v_idxs[:half]:
            all_g_pairs.append((p_idx, vi))
            g_doms.append(dom)
            g_bass.append(is_b)
        for vi in v_idxs[half:]:
            all_q_pairs.append((p_idx, vi))
            q_gids.append(prec["group_id"])
            q_doms.append(dom)
            q_bass.append(is_b)
            q_notes.append(int(val_index.views[vi]["note"]))

    empty = {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
    if all_g_pairs and all_q_pairs:
        @torch.no_grad()
        def _embed_cached_val(key: str, pairs: list[tuple[int, int]]) -> np.ndarray:
            if val_cache is not None and key in val_cache:
                arr_f32 = val_cache[key]
            else:
                ds_v = EvalClipDataset(val_index, pairs, stereo_ms=stereo_ms)
                first_t = ds_v[0][0].numpy()
                arr_f32 = np.empty((len(ds_v), *first_t.shape), dtype=np.float32)
                arr_f32[0] = first_t
                for i in range(1, len(ds_v)):
                    arr_f32[i] = ds_v[i][0].numpy()
                if val_cache is not None:
                    val_cache[key] = arr_f32
            if device.type == "cuda":
                torch.cuda.empty_cache()
            outs: list[np.ndarray] = []
            for start in range(0, arr_f32.shape[0], 128):
                wavs = torch.from_numpy(arr_f32[start : start + 128]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    emb = encoder(frontend(wavs))
                outs.append(emb.float().cpu().numpy())
            return np.vstack(outs).astype(np.float32)

        g_vecs_all = _embed_cached_val("g_aligned", all_g_pairs)
        q_vecs_all = _embed_cached_val("q_aligned", all_q_pairs)
        if val_cache is not None and not val_cache.get("_raw_cleared"):
            val_index._clips.clear()
            val_index._sides.clear()
            val_index.close()
            val_cache["_raw_cleared"] = True
        g_pidxs_all = np.asarray([p for p, _ in all_g_pairs], dtype=np.int64)
        q_gids_all = np.asarray(q_gids, dtype=np.int64)
        g_dom_arr = np.asarray(g_doms)
        q_dom_arr = np.asarray(q_doms)
        g_bass_arr = np.asarray(g_bass, dtype=bool)
        q_bass_arr = np.asarray(q_bass, dtype=bool)
        q_note_arr = np.asarray(q_notes, dtype=np.int64)

        def _slice_eval(gm: np.ndarray | None, qm: np.ndarray | None) -> dict[str, Any]:
            gv = g_vecs_all if gm is None else g_vecs_all[gm]
            gp = g_pidxs_all if gm is None else g_pidxs_all[gm]
            qv = q_vecs_all if qm is None else q_vecs_all[qm]
            qg = q_gids_all if qm is None else q_gids_all[qm]
            if qv.shape[0] == 0 or gv.shape[0] == 0:
                return dict(empty)
            return _eval_retrieval(qv, qg, gv, gp, g_gid_by_preset)

        val_real = _slice_eval(None, None)
        val_core = _slice_eval(g_dom_arr == "core", q_dom_arr == "core")
        val_cpx = _slice_eval(
            np.isin(g_dom_arr, ("complex_v2", "complex_new")),
            np.isin(q_dom_arr, ("complex_v2", "complex_new")),
        )
        val_new = _slice_eval(g_dom_arr == "new_v3", q_dom_arr == "new_v3")
        val_bass_low = _slice_eval(g_bass_arr, q_bass_arr & (q_note_arr <= 45))
    else:
        val_real = dict(empty)
        val_core = dict(empty)
        val_cpx = dict(empty)
        val_new = dict(empty)
        val_bass_low = dict(empty)

    has_random = any(pr["source"] == "random_s1" for pr in val_index.presets)
    val_random = _run_subset(lambda pr: pr["source"] == "random_s1", bass_low_only=False) if has_random else dict(empty)

    metrics = {
        "val_real": val_real,
        "val_core": val_core,
        "val_complex_v2": val_cpx,
        "val_new_v3": val_new,
        "val_bass_low": val_bass_low,
        "val_random": val_random,
    }
    if metrics["val_real"]["n"] == 0:
        metrics["val_any"] = _run_subset(lambda _pr: True, bass_low_only=False)
    return metrics


class V3SuitesTracker:
    """Fast GPU evaluator for `polyphony-heldout` and `loops-heldout` against `v3_heldout_gallery`."""

    def __init__(self, eval_root: Path, stereo_ms: bool = False) -> None:
        self.eval_root = Path(eval_root)
        self.stereo_ms = bool(stereo_ms)
        gal_dir = self.eval_root / "v3_heldout_gallery"
        self.ready = (gal_dir / "gallery_meta.json").is_file() and (gal_dir / "gallery_clips.npz").is_file()
        if not self.ready:
            return

        gmeta = json.loads((gal_dir / "gallery_meta.json").read_text(encoding="utf-8"))
        self.g_presets = gmeta["presets"]
        self.g_a2p = np.asarray(gmeta["anchor_to_preset"], dtype=np.int64)
        self.g_gids = {i: int(p.get("group_id", i)) for i, p in enumerate(self.g_presets)}
        path_to_pidx = {os.path.normcase(str(Path(p["preset_path"]).resolve())): i for i, p in enumerate(self.g_presets)}

        with np.load(str(gal_dir / "gallery_clips.npz"), allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            gal_has_side = "side_flat" in d.files
            sflat = np.asarray(d["side_flat"], dtype=np.float16) if (self.stereo_ms and gal_has_side) else None
        if self.stereo_ms and not gal_has_side:
            print("  [V3SuitesTracker] gallery_clips.npz is mono-only; running stereo tracker in mono-drop mode.", flush=True)
        g_wavs = []
        for i in range(len(offs) - 1):
            c = flat[int(offs[i]) : int(offs[i + 1])]
            sc = sflat[int(offs[i]) : int(offs[i + 1])] if sflat is not None else None
            if self.stereo_ms:
                m_a, s_a = align_and_pad_stereo(c, sc, CLIP_SAMPLES)
                g_wavs.append(np.stack([m_a, s_a], axis=0))
            else:
                g_wavs.append(align_and_pad_clip(c, CLIP_SAMPLES))
        self.gal_tensor = torch.from_numpy(np.stack(g_wavs, axis=0).astype(np.float32))

        self.suites: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
        for sname in ("polyphony-heldout", "loops-heldout"):
            sdir = self.eval_root / sname
            if not (sdir / "manifest.json").is_file():
                continue
            items = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))["items"]
            q_wavs = []
            q_gids = []
            for it in items:
                pidx = path_to_pidx.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
                if pidx is None:
                    continue
                data, fsr = sf.read(str(sdir / it["file"]), dtype="float32", always_2d=True)
                if data.shape[1] == 1:
                    l_ch = r_ch = data[:, 0]
                else:
                    l_ch, r_ch = data[:, 0], data[:, 1]
                if int(fsr) != SR:
                    l_ch = librosa.resample(l_ch, orig_sr=int(fsr), target_sr=SR)
                    r_ch = librosa.resample(r_ch, orig_sr=int(fsr), target_sr=SR)
                mid = (0.5 * (l_ch + r_ch)).astype(np.float32)
                side = (0.5 * (l_ch - r_ch)).astype(np.float32)
                if self.stereo_ms:
                    m_a, s_a = align_and_pad_stereo(mid, side if gal_has_side else None, CLIP_SAMPLES)
                    q_wavs.append(np.stack([m_a, s_a], axis=0))
                else:
                    q_wavs.append(align_and_pad_clip(mid, CLIP_SAMPLES))
                q_gids.append(self.g_gids[pidx])
            if q_wavs:
                self.suites[sname] = (
                    torch.from_numpy(np.stack(q_wavs, axis=0).astype(np.float32)),
                    np.asarray(q_gids, dtype=np.int64),
                )

    @torch.no_grad()
    def evaluate(self, frontend: AudioFrontend, encoder: TimbreEncoder, device: torch.device) -> dict[str, dict[str, Any]]:
        if not self.ready or not self.suites:
            return {}
        frontend.eval()
        encoder.eval()

        def _embed_tensor(t: torch.Tensor) -> np.ndarray:
            outs = []
            for s in range(0, t.shape[0], 256):
                xb = t[s : s + 256].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    outs.append(encoder(frontend(xb)).float().cpu().numpy())
            return np.vstack(outs).astype(np.float32)

        g_vecs = _embed_tensor(self.gal_tensor)
        out: dict[str, dict[str, Any]] = {}
        for sname, (q_ten, q_gids) in self.suites.items():
            q_vecs = _embed_tensor(q_ten)
            out[sname] = _eval_retrieval(q_vecs, q_gids, g_vecs, self.g_a2p, self.g_gids)
        return out


@torch.no_grad()
def mine_online_hard_negatives(
    train_index: ShardAudioIndex,
    frontend: AudioFrontend,
    encoder: TimbreEncoder,
    device: torch.device,
    top_k: int = 15,
    stereo_ms: bool = False,
) -> dict[int, list[int]]:
    """Compute preset-level mean embeddings and return top-K closest non-identical neighbors."""
    if len(train_index) < 2:
        return {}
    frontend.eval()
    encoder.eval()
    pairs: list[tuple[int, int]] = []
    for p_idx, prec in enumerate(train_index.presets):
        chosen: list[int] = []
        seen_notes: set[int] = set()
        notes_map = prec.get("view_notes", {})
        for vi in prec.get("single_indices", prec["view_indices"]):
            n = int(notes_map.get(vi, 60))
            if n not in seen_notes:
                chosen.append(vi)
                seen_notes.add(n)
                if len(chosen) >= 3:
                    break
        if len(chosen) < 3:
            for vi in prec["view_indices"]:
                if vi not in chosen:
                    chosen.append(vi)
                    if len(chosen) >= 3:
                        break
        for vi in chosen:
            pairs.append((p_idx, vi))
    vecs = embed_views(train_index, pairs, frontend, encoder, device, batch_size=128, stereo_ms=stereo_ms)
    p_vecs = np.zeros((len(train_index), encoder.emb_dim), dtype=np.float32)
    p_arr = np.asarray([p for p, _ in pairs], dtype=np.int64)
    np.add.at(p_vecs, p_arr, vecs)
    p_vecs /= np.maximum(np.linalg.norm(p_vecs, axis=1, keepdims=True), 1e-8)

    gids = np.asarray([pr["group_id"] for pr in train_index.presets], dtype=np.int64)
    n = len(train_index)
    hn_map: dict[int, list[int]] = {}
    k_fetch = min(n - 1, top_k + 6)
    if k_fetch <= 0:
        return hn_map

    chunk = 512
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim = p_vecs[start:end] @ p_vecs.T
        for row_off in range(end - start):
            pi = start + row_off
            row = sim[row_off].copy()
            row[gids == gids[pi]] = -2.0
            top_loc = np.argpartition(-row, k_fetch)[:k_fetch]
            top_loc = top_loc[np.argsort(-row[top_loc])]
            hn_map[pi] = [int(j) for j in top_loc[:top_k] if row[int(j)] > -1.0]
    return hn_map


def _atomic_torch_save(obj: Any, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(target)


def _git_head_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


def audit_batch_composition(
    train_index: ShardAudioIndex,
    sampler: PresetBatchSampler,
    aug_strength: str,
    n_batches: int = 200,
) -> dict[str, Any]:
    """Sample batches before training starts and measure positive-pair & anchor hygiene shares (G3)."""
    saved_epoch = sampler._epoch
    sampler.set_epoch(1)
    n_sample = min(int(n_batches), len(sampler))
    batches = list(itertools.islice(iter(sampler), n_sample))
    sampler.set_epoch(saved_epoch)

    total_presets = 0
    presets_with_clean_anchor = 0
    total_clips = 0
    heavy_aug_clips = 0
    anchor_slots = 0
    anchor_non_single_fallbacks = 0

    total_pos_pairs = 0
    cross_pitch_single_pairs = 0
    same_pitch_single_pairs = 0
    single_poly_pairs = 0
    poly_poly_pairs = 0

    for batch in batches:
        by_p: dict[int, list[tuple[int, str | None]]] = {}
        for item in batch:
            if len(item) == 3:
                p_idx, v_idx, role = item
            else:
                p_idx, v_idx = item
                role = None
            by_p.setdefault(int(p_idx), []).append((int(v_idx), role))

        for p_idx, pv_list in by_p.items():
            total_presets += 1
            if any(role == "anchor" for _, role in pv_list):
                presets_with_clean_anchor += 1
            for v_idx, role in pv_list:
                total_clips += 1
                vtype = str(train_index.views[v_idx].get("view_type", "single"))
                if role == "anchor":
                    anchor_slots += 1
                    if vtype != "single":
                        anchor_non_single_fallbacks += 1
                if role is not None:
                    if role in ("calibrated_single", "calibrated_loop"):
                        heavy_aug_clips += 1
                elif aug_strength == "full":
                    heavy_aug_clips += 1

            for i in range(len(pv_list)):
                v_a, _ = pv_list[i]
                row_a = train_index.views[v_a]
                vt_a = str(row_a.get("view_type", "single"))
                is_s_a = vt_a in ("single", "tweak")
                note_a = int(row_a.get("note", 60))
                for j in range(i + 1, len(pv_list)):
                    v_b, _ = pv_list[j]
                    row_b = train_index.views[v_b]
                    vt_b = str(row_b.get("view_type", "single"))
                    is_s_b = vt_b in ("single", "tweak")
                    note_b = int(row_b.get("note", 60))
                    total_pos_pairs += 1
                    if is_s_a and is_s_b:
                        if note_a != note_b:
                            cross_pitch_single_pairs += 1
                        else:
                            same_pitch_single_pairs += 1
                    elif is_s_a or is_s_b:
                        single_poly_pairs += 1
                    else:
                        poly_poly_pairs += 1

    return {
        "n_batches_sampled": len(batches),
        "n_preset_occurrences": total_presets,
        "n_clips": total_clips,
        "n_pos_pairs": total_pos_pairs,
        "cross_pitch_single_pair_share": round(cross_pitch_single_pairs / max(1, total_pos_pairs), 4),
        "same_pitch_single_pair_share": round(same_pitch_single_pairs / max(1, total_pos_pairs), 4),
        "single_poly_pair_share": round(single_poly_pairs / max(1, total_pos_pairs), 4),
        "poly_poly_pair_share": round(poly_poly_pairs / max(1, total_pos_pairs), 4),
        "clean_anchor_preset_share": round(presets_with_clean_anchor / max(1, total_presets), 4),
        "heavy_aug_clip_share": round(heavy_aug_clips / max(1, total_clips), 4),
        "anchor_non_single_fallback_share": round(anchor_non_single_fallbacks / max(1, anchor_slots), 4) if anchor_slots > 0 else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "checkpoints" / "default")
    ap.add_argument("--feature-type", choices=("cqt", "mel"), default="cqt")
    ap.add_argument("--n-bins", type=int, default=N_BINS)
    ap.add_argument("--use-pitch-channel", action="store_true")
    ap.add_argument("--stereo-ms", action="store_true")
    ap.add_argument("--harmonic-cqt", action="store_true")
    ap.add_argument("--subspectral-norm", action="store_true")
    ap.add_argument("--base-ch", type=int, default=24)
    ap.add_argument("--emb-dim", type=int, default=192)
    ap.add_argument("--pool", choices=("attn_stat", "gem", "zone_attn_stat"), default="attn_stat")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-presets", type=int, default=24)
    ap.add_argument("--views-per-preset", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--sources", type=str, default="all", help="'all' or comma-separated e.g. 'real'")
    ap.add_argument("--max-views-per-preset", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--pilot-presets", type=int, default=None, help="Stratified subset size across (domain, synth).")
    ap.add_argument("--no-tweak-views", action="store_true")
    ap.add_argument("--tweak-drop-json", type=Path, default=None)
    ap.add_argument("--mut-groups", type=str, default="", help="Comma-separated shard_mut groups e.g. 'rare_cat,ibenji_bass'.")
    ap.add_argument("--ibenji-bass-oversample", type=float, default=1.0)
    ap.add_argument("--no-mix-view-types", action="store_true")
    ap.add_argument("--asymmetric-aug", action="store_true", dest="asymmetric_aug", help="Structured K=4 roles: anchor, light, calibrated_single, calibrated_loop (default: True).")
    ap.add_argument("--no-asymmetric-aug", action="store_false", dest="asymmetric_aug", help="Disable asymmetric anchor/query roles.")
    ap.set_defaults(asymmetric_aug=True)
    ap.add_argument("--allow-batch-mix", action="store_true", help="Allow starting even if G3 batch composition audit fails thresholds.")
    ap.add_argument("--tail-lr", type=float, default=None, help="Override LR for resumed epochs past original schedule_epochs.")
    ap.add_argument("--aug-strength", choices=("full", "light", "none"), default="full")
    ap.add_argument("--chord-aug-mode", choices=("v1", "harmonic"), default="v1")
    ap.add_argument("--bg-distractor-prob", type=float, default=0.0)
    ap.add_argument("--drum-snr-min", type=float, default=-4.0)
    ap.add_argument("--drum-snr-max", type=float, default=12.0)
    ap.add_argument("--hard-neg-prob", type=float, default=0.50)
    ap.add_argument("--online-hn-start", type=int, default=3)
    ap.add_argument("--online-hn-interval", type=int, default=5)
    ap.add_argument("--reg-aware-supcon", action="store_true")
    ap.add_argument("--register-window", type=int, default=None)
    ap.add_argument("--xbm-size", type=int, default=0)
    ap.add_argument("--xbm-warmup", type=int, default=4)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--aux-attrs-json", type=Path, default=None)
    ap.add_argument("--aux-weight", type=float, default=0.10)
    ap.add_argument("--no-preload-ram", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--track-v3-eval-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    sources_set = None if args.sources.strip().lower() == "all" else {s.strip() for s in args.sources.split(",") if s.strip()}
    mut_groups_set = {s.strip() for s in args.mut_groups.split(",") if s.strip()} if args.mut_groups.strip() else None
    if mut_groups_set and sources_set is not None:
        sources_set = sources_set | {"mutated_s1", "mutated_s2"}

    tweak_drop_json = args.tweak_drop_json
    if not args.no_tweak_views and tweak_drop_json is None:
        auto_drop = args.dataset_dir / "tweak_guard_drops.json"
        if auto_drop.is_file():
            tweak_drop_json = auto_drop
            print(f"Auto-applying tweak guard drops: {tweak_drop_json}", flush=True)

    aux_dim = 0
    aux_table: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if args.aux_attrs_json is not None and args.aux_attrs_json.is_file():
        aux_dim, aux_table = load_aux_attr_table(args.aux_attrs_json)
        print(f"Loaded aux attribute table: dim={aux_dim}, presets={len(aux_table)}", flush=True)

    t_load = time.monotonic()
    preload_ram = not args.no_preload_ram
    train_index = ShardAudioIndex(
        args.dataset_dir,
        splits={"train"},
        sources=sources_set,
        max_shards=args.max_shards,
        max_views_per_preset=args.max_views_per_preset,
        preload_ram=preload_ram,
        load_side=args.stereo_ms,
        include_tweak_views=not args.no_tweak_views,
        tweak_drop_ids_path=tweak_drop_json,
        mut_groups=mut_groups_set,
        pilot_max_presets=args.pilot_presets,
        pilot_seed=args.seed,
        max_cached_shards=32,
    )
    val_index = ShardAudioIndex(
        args.dataset_dir,
        splits={"val"},
        sources={"real"},
        max_shards=args.max_shards,
        preload_ram=preload_ram,
        load_side=args.stereo_ms,
        include_tweak_views=False,
        mut_groups=None,
        max_cached_shards=16,
    )
    src_counts: dict[str, int] = {}
    for p in train_index.presets:
        s = str(p.get("source", "real"))
        src_counts[s] = src_counts.get(s, 0) + 1
    n_tweak_views = sum(len(p.get("tweak_indices", [])) for p in train_index.presets)
    print(
        f"Loaded dataset in {time.monotonic() - t_load:.1f}s: "
        f"train={len(train_index)} presets ({len(train_index.views)} views, sources={src_counts}, tweak_views={n_tweak_views}), "
        f"val={len(val_index)} presets ({len(val_index.views)} views), device={device}, stereo_ms={args.stereo_ms}, preload_ram={preload_ram}",
        flush=True,
    )
    if len(train_index) < 4:
        raise RuntimeError(f"Not enough training presets found in {args.dataset_dir} ({len(train_index)})")

    frontend = AudioFrontend(
        feature_type=args.feature_type,
        n_bins=args.n_bins,
        use_pitch_channel=args.use_pitch_channel,
        stereo_ms=args.stereo_ms,
        harmonic_cqt=args.harmonic_cqt,
    ).to(device)
    spec_aug = SpecAugment(max_time_mask=8, max_freq_mask=4, prob=0.30 if args.aug_strength != "none" else 0.0).to(device)
    encoder = TimbreEncoder(
        in_ch=frontend.out_channels,
        base_ch=args.base_ch,
        emb_dim=args.emb_dim,
        pool=args.pool,
        dropout=args.dropout,
        use_subspectral_norm=args.subspectral_norm,
        aux_dim=aux_dim,
    ).to(device)
    n_params = count_parameters(encoder, include_aux=False)
    print(
        f"Model: TimbreEncoder(feat={args.feature_type}, n_bins={args.n_bins}, in_ch={frontend.out_channels}, "
        f"base_ch={args.base_ch}, emb_dim={args.emb_dim}, pool={args.pool}, ssn={args.subspectral_norm}, "
        f"aux_dim={aux_dim}) -> {n_params:,} inference params",
        flush=True,
    )

    if args.chord_aug_mode == "harmonic":
        augmentor = WaveformAugmentor(
            strength=args.aug_strength,
            chord_prob=0.25,
            chord_max_extra=3,
            drum_snr_range=(args.drum_snr_min, args.drum_snr_max),
            stereo_ms=args.stereo_ms,
        )
        dataset = ContrastivePresetDataset(
            train_index,
            augmentor,
            harmonic_chords=True,
            stereo_ms=args.stereo_ms,
            bg_distractor_prob=args.bg_distractor_prob,
            aux_table=aux_table,
            aux_dim=aux_dim,
        )
    else:
        augmentor = WaveformAugmentor(
            strength=args.aug_strength,
            drum_snr_range=(args.drum_snr_min, args.drum_snr_max),
            stereo_ms=args.stereo_ms,
        )
        dataset = ContrastivePresetDataset(
            train_index,
            augmentor,
            harmonic_chords=False,
            stereo_ms=args.stereo_ms,
            bg_distractor_prob=args.bg_distractor_prob,
            aux_table=aux_table,
            aux_dim=aux_dim,
        )

    sampler = PresetBatchSampler(
        train_index,
        batch_presets=args.batch_presets,
        views_per_preset=args.views_per_preset,
        hard_neg_prob=args.hard_neg_prob,
        ibenji_bass_oversample=args.ibenji_bass_oversample,
        mix_view_types=not args.no_mix_view_types,
        register_window=args.register_window,
        asymmetric_aug=args.asymmetric_aug,
        seed=args.seed,
    )
    fp_hn = compute_fp_hard_negatives(
        train_index,
        PROJECT_ROOT / "data" / "index" / "metadata.json",
        PROJECT_ROOT / "data" / "index" / "fingerprints.npy",
    )
    if fp_hn:
        sampler.set_hard_negatives(fp_hn)
        print(f"Initialized fingerprint hard negatives for {len(fp_hn)} train presets.", flush=True)

    loader = ThreadedBatchLoader(dataset, sampler, num_workers=args.num_workers)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.out_dir / "history.jsonl"
    best_ckpt_path = args.out_dir / "best.pt"
    last_ckpt_path = args.out_dir / "last.pt"

    batch_audit = audit_batch_composition(train_index, sampler, aug_strength=args.aug_strength, n_batches=200)
    print(
        f"[BatchAudit] n_batches={batch_audit['n_batches_sampled']} "
        f"cross_pitch_single={batch_audit['cross_pitch_single_pair_share']:.1%} "
        f"same_pitch_single={batch_audit['same_pitch_single_pair_share']:.1%} "
        f"single_poly={batch_audit['single_poly_pair_share']:.1%} "
        f"clean_anchor={batch_audit['clean_anchor_preset_share']:.1%} "
        f"heavy_aug={batch_audit['heavy_aug_clip_share']:.1%} "
        f"anchor_fallback={batch_audit['anchor_non_single_fallback_share']:.2%}",
        flush=True,
    )
    audit_failures: list[str] = []
    if batch_audit["cross_pitch_single_pair_share"] < 0.25:
        audit_failures.append(f"cross_pitch_single_pair_share={batch_audit['cross_pitch_single_pair_share']:.1%} < 25%")
    if batch_audit["clean_anchor_preset_share"] < 0.95:
        audit_failures.append(f"clean_anchor_preset_share={batch_audit['clean_anchor_preset_share']:.1%} < 95%")
    if batch_audit["heavy_aug_clip_share"] > 0.60:
        audit_failures.append(f"heavy_aug_clip_share={batch_audit['heavy_aug_clip_share']:.1%} > 60%")
    if batch_audit["anchor_non_single_fallback_share"] > 0.02:
        audit_failures.append(f"anchor_non_single_fallback_share={batch_audit['anchor_non_single_fallback_share']:.2%} > 2%")
    if audit_failures and not args.allow_batch_mix:
        raise RuntimeError("G3 batch composition audit failed: " + "; ".join(audit_failures) + " (pass --allow-batch-mix to override)")
    if audit_failures:
        print(f"WARNING (--allow-batch-mix): {'; '.join(audit_failures)}", flush=True)

    resumed_ck: dict[str, Any] | None = None
    if args.resume and last_ckpt_path.is_file():
        resumed_ck = torch.load(str(last_ckpt_path), map_location=device, weights_only=False)
        sched_epochs = int(
            resumed_ck.get("schedule_epochs")
            or resumed_ck.get("config", {}).get("schedule_epochs")
            or resumed_ck["epoch"]
        )
        sched_warmup = int(
            resumed_ck.get("schedule_warmup")
            or resumed_ck.get("config", {}).get("schedule_warmup")
            or min(2, max(1, sched_epochs // 10))
        )
    else:
        sched_epochs = int(args.epochs)
        sched_warmup = min(2, max(1, sched_epochs // 10))

    def _lr_lambda(ep: int) -> float:
        if args.tail_lr is not None and ep >= sched_epochs:
            return float(args.tail_lr) / max(float(args.lr), 1e-12)
        if ep < sched_warmup:
            return float(ep + 1) / float(sched_warmup)
        progress = min(1.0, float(ep - sched_warmup) / float(max(1, sched_epochs - sched_warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ema = ModelEMA(encoder, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    xbm = XBMQueue(args.xbm_size, args.emb_dim, device) if args.xbm_size > 0 else None
    v3_tracker = (
        V3SuitesTracker(PROJECT_ROOT / "data" / "eval", stereo_ms=args.stereo_ms)
        if args.track_v3_eval_every > 0
        else None
    )
    val_cache: dict[str, Any] = {}

    model_config = {
        "feature_type": args.feature_type,
        "n_bins": args.n_bins,
        "use_pitch_channel": args.use_pitch_channel,
        "stereo_ms": args.stereo_ms,
        "harmonic_cqt": args.harmonic_cqt,
        "subspectral_norm": args.subspectral_norm,
        "in_ch": frontend.out_channels,
        "base_ch": args.base_ch,
        "emb_dim": args.emb_dim,
        "pool": args.pool,
        "dropout": args.dropout,
        "aux_dim": aux_dim,
        "n_params": n_params,
        "views_per_preset": args.views_per_preset,
        "batch_presets": args.batch_presets,
        "aug_strength": args.aug_strength,
        "mix_view_types": not args.no_mix_view_types,
        "chord_aug_mode": args.chord_aug_mode,
        "asymmetric_aug": bool(args.asymmetric_aug),
        "repeat_pair_prob": float(sampler.repeat_pair_prob),
        "bg_distractor_prob": float(args.bg_distractor_prob),
        "reg_aware_supcon": args.reg_aware_supcon,
        "xbm_size": args.xbm_size,
        "ema_decay": args.ema_decay,
        "online_hn_start": args.online_hn_start,
        "online_hn_interval": args.online_hn_interval,
        "schedule_epochs": sched_epochs,
        "schedule_warmup": sched_warmup,
    }

    train_args_payload = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "dataset_dir": str(args.dataset_dir),
        "git_commit": _git_head_commit(),
        "schedule_epochs": sched_epochs,
        "schedule_warmup": sched_warmup,
        "model_config": model_config,
        "batch_audit": batch_audit,
    }
    (args.out_dir / "train_args.json").write_text(json.dumps(train_args_payload, indent=2), encoding="utf-8")

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    epochs_without_improve = 0
    start_epoch = 1

    if resumed_ck is not None:
        ck = resumed_ck
        encoder.load_state_dict(ck["model_state"])
        if ema is not None and ck.get("ema_state") is not None:
            ema.ema.load_state_dict(ck["ema_state"])
            ema.updates = int(ck.get("ema_updates", 0))
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        if args.tail_lr is not None and (int(ck["epoch"]) + 1) > sched_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = float(args.tail_lr)
        if ck.get("scaler_state") is not None:
            scaler.load_state_dict(ck["scaler_state"])
        best_score = tuple(ck["best_score"])
        best_epoch = int(ck["best_epoch"])
        best_metrics = ck.get("best_metrics", {})
        epochs_without_improve = int(ck.get("epochs_without_improve", 0))
        start_epoch = int(ck["epoch"]) + 1
        if "rng" in ck:
            random.setstate(ck["rng"]["python"])
            np.random.set_state(ck["rng"]["numpy"])
            torch.set_rng_state(ck["rng"]["torch_cpu"].cpu().to(torch.uint8))
            if torch.cuda.is_available() and ck["rng"].get("torch_cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ck["rng"]["torch_cuda"]])
        print(
            f"Resumed from {last_ckpt_path} at epoch {start_epoch} "
            f"(best_epoch={best_epoch}, best_t1={best_score[0]:.1%}, sched_epochs={sched_epochs})",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.monotonic()
        sampler.set_epoch(epoch)
        eval_model = ema.ema if ema is not None else encoder

        if (
            args.online_hn_interval > 0
            and epoch >= args.online_hn_start
            and (epoch - args.online_hn_start) % args.online_hn_interval == 0
        ):
            online_hn = mine_online_hard_negatives(
                train_index, frontend, eval_model, device, stereo_ms=args.stereo_ms
            )
            if online_hn:
                sampler.set_hard_negatives(online_hn)

        frontend.eval()
        encoder.train()
        spec_aug.train()
        running_loss = 0.0
        running_aux = 0.0
        n_steps = 0
        optim_steps = 0

        use_xbm_now = xbm is not None and epoch >= args.xbm_warmup

        for wavs, _pidxs, gids, notes, aux_y, aux_m in loader:
            wavs = wavs.to(device, non_blocking=True)
            gids = gids.to(device, non_blocking=True)
            notes = notes.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                spec = frontend(wavs)
                if args.asymmetric_aug and args.views_per_preset >= 2:
                    aug_spec = spec_aug(spec)
                    aug_spec[0::args.views_per_preset] = spec[0::args.views_per_preset]
                    spec = aug_spec
                else:
                    spec = spec_aug(spec)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if encoder.aux_head is not None:
                    emb, aux_logits = encoder.forward_with_aux(spec)
                else:
                    emb = encoder(spec)
                    aux_logits = None

            q_emb, q_gids = xbm.get() if (xbm is not None and use_xbm_now) else (None, None)
            loss_con = supcon_loss(
                emb,
                gids,
                notes=notes,
                tau=args.tau,
                reg_aware=args.reg_aware_supcon,
                queue_emb=q_emb,
                queue_gids=q_gids,
            )
            loss = loss_con
            if aux_logits is not None and args.aux_weight > 0.0:
                aux_y_d = aux_y.to(device, non_blocking=True)
                aux_m_d = aux_m.to(device, non_blocking=True)
                bce = F.binary_cross_entropy_with_logits(aux_logits.float(), aux_y_d, reduction="none") * aux_m_d
                loss_aux = bce.sum() / aux_m_d.sum().clamp_min(1.0)
                loss = loss + float(args.aux_weight) * loss_aux
                running_aux += float(loss_aux.detach().item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {n_steps}")

            prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step_ok = not scaler.is_enabled() or scaler.get_scale() >= prev_scale
            if step_ok:
                optim_steps += 1
                if ema is not None:
                    ema.update(encoder)

            if xbm is not None and epoch >= args.xbm_warmup:
                xbm.enqueue(emb, gids)

            running_loss += float(loss.detach().item())
            n_steps += 1

        if optim_steps > 0:
            scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        aux_loss_avg = running_aux / max(1, n_steps) if encoder.aux_head is not None else 0.0

        eval_model = ema.ema if ema is not None else encoder
        val_metrics = evaluate_val_split(val_index, frontend, eval_model, device, stereo_ms=args.stereo_ms, val_cache=val_cache)
        v3_eval: dict[str, Any] = {}
        if v3_tracker is not None and (epoch % args.track_v3_eval_every == 0 or epoch == args.epochs):
            v3_eval = v3_tracker.evaluate(frontend, eval_model, device)

        primary = val_metrics.get("val_real") if val_metrics["val_real"]["n"] > 0 else val_metrics.get("val_any", {"top1": 0.0, "top5": 0.0})
        score = (float(primary["top1"]), float(primary["top5"]))

        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_metrics = {**val_metrics, "v3_eval": v3_eval} if v3_eval else val_metrics
            epochs_without_improve = 0
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state": eval_model.state_dict(),
                    "config": model_config,
                    "val_metrics": val_metrics,
                    "v3_eval": v3_eval,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        # Atomic resumable last.pt every epoch
        _atomic_torch_save(
            {
                "epoch": epoch,
                "model_state": encoder.state_dict(),
                "ema_state": ema.ema.state_dict() if ema is not None else None,
                "ema_updates": ema.updates if ema is not None else 0,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "epochs_without_improve": epochs_without_improve,
                "schedule_epochs": sched_epochs,
                "schedule_warmup": sched_warmup,
                "config": model_config,
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            },
            last_ckpt_path,
        )

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 5),
            "aux_loss": round(aux_loss_avg, 5),
            "elapsed_sec": round(time.monotonic() - t_ep, 2),
            "improved": improved,
            **val_metrics,
            "v3_eval": v3_eval,
        }
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        vr = val_metrics["val_real"]
        vc = val_metrics["val_core"]
        vx = val_metrics["val_complex_v2"]
        vn = val_metrics["val_new_v3"]
        vb = val_metrics["val_bass_low"]
        v3_str = ""
        if v3_eval:
            ph = v3_eval.get("polyphony-heldout", {})
            lp = v3_eval.get("loops-heldout", {})
            v3_str = f" | poly={ph.get('top1', 0.0):.1%} loops={lp.get('top1', 0.0):.1%}"
        aux_str = f" aux={aux_loss_avg:.3f}" if encoder.aux_head is not None else ""
        print(
            f"Ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f}{aux_str} ({rec['elapsed_sec']:.1f}s) | "
            f"val_real(n={vr['n']})={vr['top1']:.1%}/{vr['top5']:.1%} | "
            f"core(n={vc['n']})={vc['top1']:.1%} | "
            f"cpx_v2(n={vx['n']})={vx['top1']:.1%} | "
            f"new_v3(n={vn['n']})={vn['top1']:.1%} | "
            f"bass_low(n={vb['n']})={vb['top1']:.1%}/{vb['top5']:.1%}"
            + v3_str
            + (" *BEST*" if improved else ""),
            flush=True,
        )

        if epochs_without_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break

    summary = {
        "best_epoch": best_epoch,
        "best_val_real_top1": best_score[0],
        "best_val_real_top5": best_score[1],
        "best_metrics": best_metrics,
        "n_params": n_params,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
