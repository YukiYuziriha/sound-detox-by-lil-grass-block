"""Fast GPU pilot evaluator on all 4,307 held-out (val+test) real non-arp presets in dataset_v3.

Runs under `.venv-train` (zero `python-dotenv`/`config.py` dependency) in ~15-20s per checkpoint:
    .venv-train\\Scripts\\python.exe -m train.eval_pilot_gpu --ckpt data/train/checkpoints/p0a_base/best.pt
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

from train.features_aug import CLIP_SAMPLES, N_BINS, SR, AudioFrontend, align_and_pad_clip, align_and_pad_stereo
from train.model import TimbreEncoder, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REAL_SHARD_RE = re.compile(r"^shard_(\d+)\.json$")
V3_SUITES = (
    "polyphony-heldout",
    "loops-heldout",
    "pitch-offset-sweep",
    "envelope-variants",
    "tweak-heldout",
)


def _select_pool_anchors_for_preset(rows: list[tuple[int, dict[str, Any]]], k_anchors: int) -> list[int]:
    """Select up to k_anchors distinct untweaked single-note views (plus chord fallback if needed)."""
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
) -> np.ndarray:
    if n_presets == 0:
        return np.zeros(0, dtype=np.float32)
    if max_anchors <= 1:
        scores = np.full(n_presets, -1.0, dtype=np.float32)
        np.maximum.at(scores, a2p, anchor_scores)
        return scores
    mat = np.full((n_presets, max_anchors), -1e9, dtype=np.float32)
    mat[a2p, slots] = anchor_scores
    valid_mask = mat > -1e8
    mx = mat.max(axis=1, keepdims=True)
    ex = np.where(valid_mask, np.exp((mat - mx) / tau), 0.0)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    has_any = valid_mask.any(axis=1)
    return np.where(has_any, (ex * np.where(valid_mask, mat, 0.0)).sum(axis=1) / denom[:, 0], -1.0).astype(np.float32)


def _compute_ranks(scores: np.ndarray, targets: np.ndarray, inv_idx: np.ndarray, n_groups: int) -> np.ndarray:
    if n_groups < scores.shape[1]:
        tg_group = inv_idx[targets]
        g_scores = np.full((scores.shape[0], n_groups), -np.inf, dtype=np.float32)
        for qi in range(scores.shape[0]):
            np.maximum.at(g_scores[qi], inv_idx, scores[qi])
        own = g_scores[np.arange(tg_group.size), tg_group][:, None]
        return 1 + (g_scores > own).sum(axis=1)
    own = scores[np.arange(targets.size), targets][:, None]
    return 1 + (scores > own).sum(axis=1)


def _metrics_dict(r: np.ndarray) -> dict[str, Any]:
    if r.size == 0:
        return {"n": 0, "t1": 0.0, "t5": 0.0, "t7": 0.0, "med": 0}
    return {
        "n": int(r.size),
        "t1": round(float(np.mean(r == 1)), 4),
        "t5": round(float(np.mean(r <= 5)), 4),
        "t7": round(float(np.mean(r <= 7)), 4),
        "med": int(np.median(r)),
    }


def _load_or_build_heldout_pool(
    dataset_dir: Path,
    cache_npz_path: Path,
    k_anchors: int = 10,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load or build cached 1.0s aligned float16 Mid+Side anchors for all val+test real non-arp presets."""
    meta_path = cache_npz_path.with_suffix(".json")
    if cache_npz_path.is_file() and meta_path.is_file():
        t0 = time.monotonic()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("k_anchors", -1)) == k_anchors:
            with np.load(str(cache_npz_path), allow_pickle=False) as d:
                mid_anc = np.asarray(d["mid_anchors"], dtype=np.float16)
                side_anc = np.asarray(d["side_anchors"], dtype=np.float16)
            a2p = np.asarray(meta["anchor_to_preset"], dtype=np.int64)
            print(
                f"Loaded held-out pool cache ({len(meta['presets'])} presets, {mid_anc.shape[0]} anchors) "
                f"in {time.monotonic() - t0:.2f}s",
                flush=True,
            )
            return meta["presets"], a2p, mid_anc, side_anc, np.asarray(meta["anchor_notes"], dtype=np.int64)

    t0 = time.monotonic()
    shard_jsons = [jp for jp in sorted(dataset_dir.glob("shard_*.json")) if _REAL_SHARD_RE.match(jp.name)]
    presets: list[dict[str, Any]] = []
    a2p_list: list[int] = []
    anc_notes: list[int] = []
    mid_list: list[np.ndarray] = []
    side_list: list[np.ndarray] = []

    for jp in shard_jsons:
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        rows = json.loads(jp.read_text(encoding="utf-8"))
        by_pid: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
        for k, row in enumerate(rows):
            if str(row.get("split", "")) not in ("val", "test"):
                continue
            if str(row.get("source", "")) != "real" or bool(row.get("is_arp", False)):
                continue
            by_pid[str(row["preset_id"])].append((k, row))
        if not by_pid:
            continue

        with np.load(str(npz_p), allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            s_flat = np.asarray(d["side_flat"], dtype=np.float16) if "side_flat" in d.files else None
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
                    ma, sa = align_and_pad_stereo(mc, sc, CLIP_SAMPLES)
                    mid_list.append(ma.astype(np.float16))
                    side_list.append(sa.astype(np.float16))
                    a2p_list.append(p_idx)
                    anc_notes.append(int(rows[ki].get("note", 60)))

    mid_anc = np.stack(mid_list, axis=0).astype(np.float16)
    side_anc = np.stack(side_list, axis=0).astype(np.float16)
    a2p = np.asarray(a2p_list, dtype=np.int64)
    notes_arr = np.asarray(anc_notes, dtype=np.int64)

    cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_npz_path.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as f:
        np.savez(f, mid_anchors=mid_anc, side_anchors=side_anc)
    tmp_npz.replace(cache_npz_path)

    meta_out = {
        "k_anchors": k_anchors,
        "presets": presets,
        "anchor_to_preset": a2p.tolist(),
        "anchor_notes": notes_arr.tolist(),
    }
    meta_path.write_text(json.dumps(meta_out), encoding="utf-8")
    print(
        f"Built held-out pool cache ({len(presets)} presets, {mid_anc.shape[0]} anchors) "
        f"in {time.monotonic() - t0:.1f}s -> {cache_npz_path}",
        flush=True,
    )
    return presets, a2p, mid_anc, side_anc, notes_arr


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


def _truncate_stereo_035s(mid: np.ndarray, side: np.ndarray, sec: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    arr = np.nan_to_num(np.asarray(mid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    if pk < 1e-6:
        return arr, np.asarray(side, dtype=np.float32)
    above = np.flatnonzero(np.abs(arr / pk) > 10.0 ** (-40.0 / 20.0))
    st = max(0, (int(above[0]) if above.size else 0) - int(0.005 * SR))
    cut = int(sec * SR)
    return arr[st : st + cut].astype(np.float32), np.asarray(side[st : st + cut], dtype=np.float32)


@torch.no_grad()
def _embed_stereo_or_mono(
    mid_clips: np.ndarray | list[np.ndarray],
    side_clips: np.ndarray | list[np.ndarray | None] | None,
    frontend: AudioFrontend,
    encoder: TimbreEncoder,
    device: torch.device,
    stereo_ms: bool,
    already_aligned: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    n = len(mid_clips)
    if n == 0:
        return np.zeros((0, encoder.emb_dim), dtype=np.float32)
    outs: list[np.ndarray] = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        if already_aligned:
            m_batch = np.asarray(mid_clips[s:e], dtype=np.float32)
            if stereo_ms:
                if side_clips is None:
                    s_batch = np.zeros_like(m_batch, dtype=np.float32)
                else:
                    s_batch = np.asarray(side_clips[s:e], dtype=np.float32)
                xb_np = np.stack([m_batch, s_batch], axis=1)
            else:
                xb_np = m_batch
        else:
            rows = []
            for i in range(s, e):
                if stereo_ms:
                    sc = side_clips[i] if side_clips is not None else None
                    ma, sa = align_and_pad_stereo(mid_clips[i], sc, CLIP_SAMPLES)
                    rows.append(np.stack([ma, sa], axis=0))
                else:
                    rows.append(align_and_pad_clip(mid_clips[i], CLIP_SAMPLES))
            xb_np = np.stack(rows, axis=0).astype(np.float32)

        xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            emb = encoder(frontend(xb))
        outs.append(emb.float().cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def evaluate_pilot_checkpoint(
    ckpt_path: Path,
    dataset_dir: Path,
    eval_root: Path,
    pool_cache: Path,
    out_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])

    stereo_ms = bool(cfg.get("stereo_ms", False))
    frontend = AudioFrontend(
        feature_type=str(cfg.get("feature_type", "cqt")),
        n_bins=int(cfg.get("n_bins", N_BINS)),
        use_pitch_channel=bool(cfg.get("use_pitch_channel", False)),
        stereo_ms=stereo_ms,
        harmonic_cqt=bool(cfg.get("harmonic_cqt", False)),
    ).to(device).eval()

    encoder = TimbreEncoder(
        in_ch=int(cfg["in_ch"]),
        base_ch=int(cfg["base_ch"]),
        emb_dim=int(cfg["emb_dim"]),
        pool=str(cfg["pool"]),
        dropout=0.0,
        use_subspectral_norm=bool(cfg.get("subspectral_norm", False)),
        aux_dim=int(cfg.get("aux_dim", 0)),
    ).to(device).eval()
    encoder.load_state_dict(ckpt["model_state"], strict=True)

    presets, a2p, mid_anc, side_anc, _ = _load_or_build_heldout_pool(dataset_dir, pool_cache, k_anchors=10)
    n_presets = len(presets)
    slots, max_anc = _build_slots(a2p, n_presets)
    gids = np.asarray([int(p["group_id"]) for p in presets], dtype=np.int64)
    _, inv_idx = np.unique(gids, return_inverse=True)
    n_groups = int(inv_idx.max()) + 1
    path_to_pos = {os.path.normcase(str(Path(p["preset_path"]).resolve())): i for i, p in enumerate(presets)}

    gal_embs = _embed_stereo_or_mono(
        mid_anc,
        side_anc if stereo_ms else None,
        frontend,
        encoder,
        device,
        stereo_ms=stereo_ms,
        already_aligned=True,
    )

    suites_res: dict[str, Any] = {}
    suite_targets: dict[str, tuple[list[dict[str, Any]], np.ndarray, list[np.ndarray], list[np.ndarray]]] = {}

    for sname in list(V3_SUITES) + ["real_samples", "real_samples_035s"]:
        sdir = eval_root / ("real_samples" if sname.startswith("real_samples") else sname)
        mpath = sdir / "manifest.json"
        if not mpath.is_file():
            continue
        items = json.loads(mpath.read_text(encoding="utf-8"))["items"]
        kept, targets, q_mids, q_sides = [], [], [], []
        for it in items:
            pos = path_to_pos.get(os.path.normcase(str(Path(it["preset_path"]).resolve())))
            if pos is None:
                continue
            mq, sq = _load_audio_stereo_22k(sdir / it["file"])
            if sname == "real_samples_035s":
                mq, sq = _truncate_stereo_035s(mq, sq, 0.35)
            kept.append(it)
            targets.append(pos)
            q_mids.append(mq)
            q_sides.append(sq)
        if not kept:
            continue
        t_arr = np.asarray(targets, dtype=np.int64)
        suite_targets[sname] = (kept, t_arr, q_mids, q_sides)

        q_embs = _embed_stereo_or_mono(q_mids, q_sides if stereo_ms else None, frontend, encoder, device, stereo_ms=stereo_ms)
        anc_sims = q_embs @ gal_embs.T
        p_scores = np.stack([_aggregate_anchor_scores(anc_sims[qi], a2p, slots, n_presets, max_anc) for qi in range(len(kept))], axis=0)
        ranks = _compute_ranks(p_scores, t_arr, inv_idx, n_groups)
        entry = _metrics_dict(ranks)

        # Key diagnostic slices
        slices: dict[str, Any] = {}
        if sname == "pitch-offset-sweep":
            idx6 = np.asarray([i for i, it in enumerate(kept) if int(it.get("semitone_offset", -1)) == 6], dtype=np.int64)
            if idx6.size:
                slices["offset_6"] = _metrics_dict(ranks[idx6])
        elif sname == "tweak-heldout":
            for lvl in ("mild", "strong"):
                idxs = np.asarray([i for i, it in enumerate(kept) if it.get("tweak_level") == lvl], dtype=np.int64)
                if idxs.size:
                    slices[lvl] = _metrics_dict(ranks[idxs])
        elif sname == "loops-heldout":
            for hd in (False, True):
                idxs = np.asarray([i for i, it in enumerate(kept) if bool(it.get("has_drums")) is hd], dtype=np.int64)
                if idxs.size:
                    slices[f"drums_{hd}"] = _metrics_dict(ranks[idxs])
        if slices:
            entry["slices"] = slices
        suites_res[sname] = entry

    mono_drop_res: dict[str, Any] = {}
    if stereo_ms:
        for sname in ("polyphony-heldout", "loops-heldout", "real_samples"):
            if sname not in suite_targets:
                continue
            kept, t_arr, q_mids, _ = suite_targets[sname]
            q_embs = _embed_stereo_or_mono(q_mids, None, frontend, encoder, device, stereo_ms=True)
            anc_sims = q_embs @ gal_embs.T
            p_scores = np.stack([_aggregate_anchor_scores(anc_sims[qi], a2p, slots, n_presets, max_anc) for qi in range(len(kept))], axis=0)
            mono_drop_res[sname] = _metrics_dict(_compute_ranks(p_scores, t_arr, inv_idx, n_groups))

    macro_t1 = float(np.mean([suites_res[s]["t1"] for s in V3_SUITES if s in suites_res]))

    summary_path = ckpt_path.parent / "summary.json"
    train_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    best_m = train_summary.get("best_metrics", {})

    report = {
        "ckpt": str(ckpt_path),
        "epoch": int(ckpt.get("epoch", 0)),
        "n_params": count_parameters(encoder, include_aux=False),
        "config": cfg,
        "pool_presets": n_presets,
        "pool_groups": n_groups,
        "pool_anchors": int(a2p.size),
        "macro_t1_5suites": round(macro_t1, 4),
        "val_summary": {
            k: best_m[k]
            for k in ("val_real", "val_core", "val_complex_v2", "val_new_v3", "val_bass_low")
            if k in best_m
        },
        "suites": suites_res,
        "mono_drop_check": mono_drop_res,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    print(
        f"[PilotEval] {ckpt_path.parent.name} (ep={report['epoch']}, params={report['n_params']:,}, {report['elapsed_sec']:.1f}s) | "
        f"macro5={macro_t1:.1%} | "
        + " ".join(f"{s[:4]}={suites_res[s]['t1']:.1%}" for s in V3_SUITES if s in suites_res)
        + (f" | rs_ho={suites_res['real_samples']['t1']:.1%}" if "real_samples" in suites_res else "")
        + (f" | rs035={suites_res['real_samples_035s']['t1']:.1%}" if "real_samples_035s" in suites_res else ""),
        flush=True,
    )
    if mono_drop_res:
        print(
            "  mono_drop: " + " ".join(f"{k[:4]}={v['t1']:.1%}" for k, v in mono_drop_res.items()),
            flush=True,
        )

    out_target = out_path if out_path is not None else (ckpt_path.parent / "pilot_eval.json")
    out_target.parent.mkdir(parents=True, exist_ok=True)
    out_target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset_v3")
    ap.add_argument("--eval-root", type=Path, default=PROJECT_ROOT / "data" / "eval")
    ap.add_argument("--pool-cache", type=Path, default=PROJECT_ROOT / "data" / "train" / "logs" / "pilot_heldout_pool_cache.npz")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    evaluate_pilot_checkpoint(args.ckpt, args.dataset_dir, args.eval_root, args.pool_cache, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
