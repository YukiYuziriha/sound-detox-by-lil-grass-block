"""Stage 1 micro-tweak validity guard: drops tweak=1 views closer to another train preset than their own.

Run under the app venv (has onnxruntime):
    .venv\\Scripts\\python.exe -m train.filter_tweak_views --dataset-dir data/train/dataset_v3
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT
from src.timbre import TimbreEmbedder

_REAL_SHARD_RE = re.compile(r"^shard_(\d+)\.json$")


def filter_tweak_views(
    dataset_dir: Path,
    onnx_path: Path,
    out_path: Path | None = None,
    threads: int = 4,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compare each train preset's tweak=1 embedding against its own untweaked views vs all other train presets."""
    t0 = time.monotonic()
    shard_jsons = [jp for jp in sorted(dataset_dir.glob("shard_*.json")) if _REAL_SHARD_RE.match(jp.name)]
    embedder = TimbreEmbedder(model_path=onnx_path, threads=threads)

    own_clips: list[np.ndarray] = []
    own_pids: list[str] = []
    tweak_clips: list[np.ndarray] = []
    tweak_pids: list[str] = []
    pid_to_gid: dict[str, int] = {}
    pid_to_name: dict[str, str] = {}

    for jp in shard_jsons:
        npz_p = jp.with_suffix(".npz")
        if not npz_p.is_file():
            continue
        rows = json.loads(jp.read_text(encoding="utf-8"))
        # Pick up to 3 untweaked single-note views + 1 tweak=1 view per train preset
        single_cnt: dict[str, int] = collections.Counter()
        wanted_own: list[tuple[int, str]] = []
        wanted_twk: list[tuple[int, str]] = []

        for k, row in enumerate(rows):
            if str(row.get("split", "")) != "train" or str(row.get("source", "")) != "real":
                continue
            pid = str(row["preset_id"])
            pid_to_gid[pid] = int(row.get("group_id", -1))
            pid_to_name[pid] = str(row.get("preset_name", ""))
            if int(row.get("tweak", 0)) == 1:
                wanted_twk.append((k, pid))
            elif str(row.get("view_type", "single")) == "single" and single_cnt[pid] < 3:
                wanted_own.append((k, pid))
                single_cnt[pid] += 1

        if not wanted_own and not wanted_twk:
            continue
        with np.load(npz_p, allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            for k, pid in wanted_own:
                own_clips.append(flat[int(offs[k]) : int(offs[k + 1])].astype(np.float32))
                own_pids.append(pid)
            for k, pid in wanted_twk:
                tweak_clips.append(flat[int(offs[k]) : int(offs[k + 1])].astype(np.float32))
                tweak_pids.append(pid)

    if not tweak_clips or not own_clips:
        payload = {
            "dataset_dir": str(dataset_dir),
            "onnx": str(onnx_path),
            "total_tweak_views": len(tweak_clips),
            "dropped_count": 0,
            "drop_rate": 0.0,
            "dropped_preset_ids": [],
            "dropped_details": [],
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    print(f"Embedding {len(own_clips)} untweaked + {len(tweak_clips)} tweak=1 views via {onnx_path.name} ...", flush=True)
    own_embs = embedder.embed_waveforms(own_clips, batch_size=batch_size).astype(np.float32)
    twk_embs = embedder.embed_waveforms(tweak_clips, batch_size=batch_size).astype(np.float32)

    own_gids = np.asarray([pid_to_gid[p] for p in own_pids], dtype=np.int64)
    by_pid_own_idxs: dict[str, list[int]] = collections.defaultdict(list)
    for i, pid in enumerate(own_pids):
        by_pid_own_idxs[pid].append(i)

    dropped_pids: list[str] = []
    dropped_details: list[dict[str, Any]] = []
    chunk = 256
    for start in range(0, len(tweak_pids), chunk):
        end = min(len(tweak_pids), start + chunk)
        sim = twk_embs[start:end] @ own_embs.T  # [C, N_own]
        for off in range(end - start):
            ti = start + off
            pid = tweak_pids[ti]
            gid = pid_to_gid[pid]
            own_cols = by_pid_own_idxs.get(pid, [])
            if not own_cols:
                continue
            own_max = float(np.max(sim[off, own_cols]))
            row = sim[off].copy()
            row[own_gids == gid] = -2.0
            best_other_j = int(np.argmax(row))
            other_max = float(row[best_other_j])
            if other_max > own_max:
                dropped_pids.append(pid)
                dropped_details.append(
                    {
                        "preset_id": pid,
                        "preset_name": pid_to_name.get(pid, ""),
                        "own_max_cos": round(own_max, 4),
                        "other_max_cos": round(other_max, 4),
                        "nearest_other_name": pid_to_name.get(own_pids[best_other_j], ""),
                    }
                )

    total = len(tweak_pids)
    drop_rate = len(dropped_pids) / max(1, total)
    payload = {
        "dataset_dir": str(dataset_dir),
        "onnx": str(onnx_path),
        "total_tweak_views": total,
        "dropped_count": len(dropped_pids),
        "drop_rate": round(drop_rate, 4),
        "dropped_preset_ids": dropped_pids,
        "dropped_details": dropped_details[:50],
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset_v3")
    ap.add_argument("--onnx", type=Path, default=PROJECT_ROOT / "models" / "timbre_encoder_v2.onnx")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    out_p = args.out if args.out is not None else (args.dataset_dir / "tweak_guard_drops.json")
    res = filter_tweak_views(args.dataset_dir, args.onnx, out_path=out_p, threads=args.threads)
    print(
        f"Tweak guard complete: {res['dropped_count']}/{res['total_tweak_views']} dropped "
        f"({res['drop_rate']:.2%}) in {res['elapsed_sec']:.1f}s -> {out_p}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
