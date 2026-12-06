"""Mixed-precision supervised contrastive training for Serum Finder's timbre encoder."""

from __future__ import annotations

import argparse
import collections
import json
import math
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from train.dataset import (
    ContrastivePresetDataset,
    EvalClipDataset,
    PresetBatchSampler,
    ShardAudioIndex,
    compute_fp_hard_negatives,
)
from train.features_aug import AudioFrontend, SpecAugment, WaveformAugmentor
from train.model import TimbreEncoder, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def supcon_loss(emb: torch.Tensor, group_ids: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Multi-positive supervised contrastive / NT-Xent loss computed in float32."""
    emb_f = emb.float()
    n = emb_f.shape[0]
    sim = (emb_f @ emb_f.T) / float(tau)
    self_mask = torch.eye(n, dtype=torch.bool, device=emb_f.device)
    pos_mask = (group_ids.unsqueeze(0) == group_ids.unsqueeze(1)) & ~self_mask
    logits = sim.masked_fill(self_mask, -1e9)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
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

    def _load_one(self, item: tuple[int, int]) -> tuple[torch.Tensor, int, int]:
        return self.dataset[item]

    def _collate(self, items: list[tuple[int, int]], pool: ThreadPoolExecutor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pool is None:
            rows = [self.dataset[it] for it in items]
        else:
            rows = list(pool.map(self._load_one, items))
        wavs = torch.stack([r[0] for r in rows], dim=0)
        pidxs = torch.tensor([r[1] for r in rows], dtype=torch.long)
        gids = torch.tensor([r[2] for r in rows], dtype=torch.long)
        return wavs, pidxs, gids

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.num_workers == 0:
            for batch_items in self.sampler:
                yield self._collate(batch_items, None)
            return

        q: queue.Queue[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = queue.Queue(maxsize=4)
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
) -> np.ndarray:
    """Embed clean views deterministically in eval mode -> [N, D] float32."""
    if not view_pairs:
        return np.zeros((0, encoder.emb_dim), dtype=np.float32)
    ds = EvalClipDataset(index, view_pairs)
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
    col_gids = np.asarray([g_gid_by_preset[p] for p in unique_presets], dtype=np.int64)
    unique_gids, gid_inv = np.unique(col_gids, return_inverse=True)
    gid_to_ugid = {int(g): int(ui) for ui, g in enumerate(unique_gids.tolist())}

    sim_views = q_vecs @ g_vecs.T  # [Q, G_views]
    sim_presets = np.full((q_vecs.shape[0], len(unique_presets)), -np.inf, dtype=np.float32)
    for qi in range(q_vecs.shape[0]):
        np.maximum.at(sim_presets[qi], g_cols, sim_views[qi])

    sim_groups = np.full((q_vecs.shape[0], unique_gids.size), -np.inf, dtype=np.float32)
    for qi in range(q_vecs.shape[0]):
        np.maximum.at(sim_groups[qi], gid_inv, sim_presets[qi])

    ranks: list[int] = []
    for qi, qg in enumerate(q_gids.tolist()):
        ug = gid_to_ugid.get(int(qg))
        if ug is None:
            continue
        own = sim_groups[qi, ug]
        ranks.append(1 + int((sim_groups[qi] > own).sum()))

    if not ranks:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
    r = np.asarray(ranks, dtype=np.int64)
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
) -> dict[str, dict[str, Any]]:
    """Evaluate retrieval on val_real (held-out packs), val_bass_low, and val_random."""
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
            g_part = v_idxs[:half]
            q_part = v_idxs[half:]
            g_gid_by_preset[p_idx] = prec["group_id"]
            for vi in g_part:
                gallery_pairs.append((p_idx, vi))
            for vi in q_part:
                if bass_low_only and int(val_index.views[vi]["note"]) > 45:
                    continue
                query_pairs.append((p_idx, vi))
                q_gids.append(prec["group_id"])

        if not query_pairs or not gallery_pairs:
            return {"n": 0, "top1": 0.0, "top5": 0.0, "top7": 0.0, "med": 0}
        g_vecs = embed_views(val_index, gallery_pairs, frontend, encoder, device)
        q_vecs = embed_views(val_index, query_pairs, frontend, encoder, device)
        g_pidxs = np.asarray([p for p, _ in gallery_pairs], dtype=np.int64)
        return _eval_retrieval(q_vecs, np.asarray(q_gids, dtype=np.int64), g_vecs, g_pidxs, g_gid_by_preset)

    real_non_arp = lambda pr: pr["source"] == "real" and not pr["is_arp"]
    metrics = {
        "val_real": _run_subset(real_non_arp, bass_low_only=False),
        "val_core": _run_subset(lambda pr: real_non_arp(pr) and pr.get("domain", "core") == "core", bass_low_only=False),
        "val_complex_v2": _run_subset(
            lambda pr: real_non_arp(pr) and pr.get("domain") in ("complex_v2", "complex_new"),
            bass_low_only=False,
        ),
        "val_new_v3": _run_subset(lambda pr: real_non_arp(pr) and pr.get("domain") == "new_v3", bass_low_only=False),
        "val_bass_low": _run_subset(lambda pr: real_non_arp(pr) and pr["is_bass"], bass_low_only=True),
        "val_random": _run_subset(lambda pr: pr["source"] == "random_s1", bass_low_only=False),
    }
    if metrics["val_real"]["n"] == 0:
        metrics["val_any"] = _run_subset(lambda _pr: True, bass_low_only=False)
    return metrics


@torch.no_grad()
def mine_online_hard_negatives(
    train_index: ShardAudioIndex,
    frontend: AudioFrontend,
    encoder: TimbreEncoder,
    device: torch.device,
    top_k: int = 15,
) -> dict[int, list[int]]:
    """Compute preset-level mean embeddings and return top-K closest non-identical neighbors."""
    if len(train_index) < 2:
        return {}
    frontend.eval()
    encoder.eval()
    pairs: list[tuple[int, int]] = []
    for p_idx, prec in enumerate(train_index.presets):
        # Sample up to 3 views per preset for fast online neighbor indexing
        for vi in prec["view_indices"][:3]:
            pairs.append((p_idx, vi))
    vecs = embed_views(train_index, pairs, frontend, encoder, device, batch_size=256)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "checkpoints" / "default")
    ap.add_argument("--feature-type", choices=("cqt", "mel"), default="cqt")
    ap.add_argument("--use-pitch-channel", action="store_true")
    ap.add_argument("--base-ch", type=int, default=24)
    ap.add_argument("--emb-dim", type=int, default=192)
    ap.add_argument("--pool", choices=("attn_stat", "gem"), default="attn_stat")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-presets", type=int, default=64)
    ap.add_argument("--views-per-preset", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--sources", type=str, default="all", help="'all' or comma-separated e.g. 'real'")
    ap.add_argument("--max-views-per-preset", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--aug-strength", choices=("full", "light", "none"), default="full")
    ap.add_argument("--chord-aug-mode", choices=("v1", "harmonic"), default="v1")
    ap.add_argument("--hard-neg-prob", type=float, default=0.50)
    ap.add_argument("--online-hn-start", type=int, default=3)
    ap.add_argument("--online-hn-interval", type=int, default=5)
    ap.add_argument("--no-preload-ram", action="store_true", help="Stream shard clips via LRU cache instead of preloading all into RAM.")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sources_set = None if args.sources.strip().lower() == "all" else {s.strip() for s in args.sources.split(",") if s.strip()}

    t_load = time.monotonic()
    preload_ram = not args.no_preload_ram
    train_index = ShardAudioIndex(
        args.dataset_dir,
        splits={"train"},
        sources=sources_set,
        max_shards=args.max_shards,
        max_views_per_preset=args.max_views_per_preset,
        preload_ram=preload_ram,
    )
    val_index = ShardAudioIndex(
        args.dataset_dir,
        splits={"val"},
        sources=sources_set,
        max_shards=args.max_shards,
        preload_ram=preload_ram,
    )
    print(
        f"Loaded dataset in {time.monotonic() - t_load:.1f}s: "
        f"train={len(train_index)} presets ({len(train_index.views)} views), "
        f"val={len(val_index)} presets ({len(val_index.views)} views), device={device}",
        flush=True,
    )
    if len(train_index) < 4:
        raise RuntimeError(f"Not enough training presets found in {args.dataset_dir} ({len(train_index)})")

    frontend = AudioFrontend(feature_type=args.feature_type, use_pitch_channel=args.use_pitch_channel).to(device)
    spec_aug = SpecAugment(max_time_mask=8, max_freq_mask=4, prob=0.30 if args.aug_strength != "none" else 0.0).to(device)
    encoder = TimbreEncoder(
        in_ch=frontend.out_channels,
        base_ch=args.base_ch,
        emb_dim=args.emb_dim,
        pool=args.pool,
        dropout=args.dropout,
    ).to(device)
    n_params = count_parameters(encoder)
    print(
        f"Model: TimbreEncoder(feat={args.feature_type}, in_ch={frontend.out_channels}, base_ch={args.base_ch}, "
        f"emb_dim={args.emb_dim}, pool={args.pool}) -> {n_params:,} params",
        flush=True,
    )

    if args.chord_aug_mode == "harmonic":
        augmentor = WaveformAugmentor(strength=args.aug_strength, chord_prob=0.25, chord_max_extra=3)
        dataset = ContrastivePresetDataset(train_index, augmentor, harmonic_chords=True)
    else:
        augmentor = WaveformAugmentor(strength=args.aug_strength)
        dataset = ContrastivePresetDataset(train_index, augmentor, harmonic_chords=False)
    sampler = PresetBatchSampler(
        train_index,
        batch_presets=args.batch_presets,
        views_per_preset=args.views_per_preset,
        hard_neg_prob=args.hard_neg_prob,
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

    def _lr_lambda(ep: int) -> float:
        warmup = min(2, max(1, args.epochs // 10))
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = float(ep - warmup) / float(max(1, args.epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.out_dir / "history.jsonl"
    best_ckpt_path = args.out_dir / "best.pt"
    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    epochs_without_improve = 0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        sampler.set_epoch(epoch)
        if (
            args.online_hn_interval > 0
            and epoch >= args.online_hn_start
            and (epoch - args.online_hn_start) % args.online_hn_interval == 0
        ):
            online_hn = mine_online_hard_negatives(train_index, frontend, encoder, device)
            if online_hn:
                sampler.set_hard_negatives(online_hn)

        frontend.eval()
        encoder.train()
        spec_aug.train()
        running_loss = 0.0
        n_steps = 0

        for wavs, _pidxs, gids in loader:
            wavs = wavs.to(device, non_blocking=True)
            gids = gids.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                spec = frontend(wavs)
                spec = spec_aug(spec)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                emb = encoder(spec)
            loss = supcon_loss(emb, gids, tau=args.tau)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {n_steps}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.detach().item())
            n_steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)

        val_metrics = evaluate_val_split(val_index, frontend, encoder, device)
        primary = val_metrics.get("val_real") if val_metrics["val_real"]["n"] > 0 else val_metrics.get("val_any", {"top1": 0.0, "top5": 0.0})
        score = (float(primary["top1"]), float(primary["top5"]))

        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": encoder.state_dict(),
                    "config": {
                        "feature_type": args.feature_type,
                        "use_pitch_channel": args.use_pitch_channel,
                        "in_ch": frontend.out_channels,
                        "base_ch": args.base_ch,
                        "emb_dim": args.emb_dim,
                        "pool": args.pool,
                        "dropout": args.dropout,
                        "n_params": n_params,
                        "chord_aug_mode": args.chord_aug_mode,
                        "online_hn_start": args.online_hn_start,
                        "online_hn_interval": args.online_hn_interval,
                    },
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 5),
            "elapsed_sec": round(time.monotonic() - t_ep, 2),
            "improved": improved,
            **val_metrics,
        }
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        vr = val_metrics["val_real"]
        vc = val_metrics["val_core"]
        vx = val_metrics["val_complex_v2"]
        vn = val_metrics["val_new_v3"]
        vb = val_metrics["val_bass_low"]
        vrand = val_metrics["val_random"]
        rand_str = f" | rand(n={vrand['n']})={vrand['top1']:.1%}" if vrand["n"] > 0 else ""
        print(
            f"Ep {epoch:02d}/{args.epochs} | loss={train_loss:.4f} ({rec['elapsed_sec']:.1f}s) | "
            f"val_real(n={vr['n']})={vr['top1']:.1%}/{vr['top5']:.1%} | "
            f"core(n={vc['n']})={vc['top1']:.1%} | "
            f"cpx_v2(n={vx['n']})={vx['top1']:.1%} | "
            f"new_v3(n={vn['n']})={vn['top1']:.1%} | "
            f"bass_low(n={vb['n']})={vb['top1']:.1%}/{vb['top5']:.1%}"
            + rand_str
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
