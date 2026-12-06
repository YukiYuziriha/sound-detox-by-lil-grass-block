"""Export a trained TimbreEncoder checkpoint (`best.pt`) to FP32 ONNX (opset 17) and verify parity/latency.

Run under `.venv-train`:
    .venv-train\\Scripts\\python.exe -m train.export_v3_onnx --ckpt data/train/checkpoints/.../best.pt --out data/train/checkpoints/.../model.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from train.features_aug import N_BINS, N_FRAMES
from train.model import TimbreEncoder, benchmark_onnx_cpu, count_parameters, export_onnx

MAX_ONNX_MB = 30.0
PARITY_TOL = 1e-5


def export_and_verify(
    ckpt_path: Path,
    out_path: Path,
    threads_list: tuple[int, ...] = (4, 8),
    n_runs: int = 50,
    json_path: Path | None = None,
) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])

    in_ch = int(cfg["in_ch"])
    n_bins = int(cfg.get("n_bins", N_BINS))
    base_ch = int(cfg["base_ch"])
    emb_dim = int(cfg["emb_dim"])
    pool = str(cfg["pool"])
    use_ssn = bool(cfg.get("subspectral_norm", False))
    aux_dim = int(cfg.get("aux_dim", 0))

    encoder = TimbreEncoder(
        in_ch=in_ch,
        base_ch=base_ch,
        emb_dim=emb_dim,
        pool=pool,
        dropout=0.0,
        use_subspectral_norm=use_ssn,
        aux_dim=aux_dim,
    ).eval()
    encoder.load_state_dict(ckpt["model_state"], strict=True)

    export_onnx(encoder, out_path, in_ch=in_ch, n_bins=n_bins)

    om = onnx.load(str(out_path))
    onnx.checker.check_model(om)
    out_names = [o.name for o in om.graph.output]
    if out_names != ["emb"]:
        raise RuntimeError(f"Expected single ONNX output ['emb'], got {out_names}")

    size_bytes = out_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    if size_mb >= MAX_ONNX_MB:
        raise RuntimeError(f"ONNX size {size_mb:.2f} MB exceeds {MAX_ONNX_MB:.1f} MB limit!")

    # PyTorch vs ORT parity check
    rng = np.random.default_rng(12345)
    x_np = rng.uniform(0.0, 1.0, size=(8, in_ch, n_bins, N_FRAMES)).astype(np.float32)
    with torch.no_grad():
        pt_emb = encoder(torch.from_numpy(x_np)).cpu().numpy()

    sess = ort.InferenceSession(out_path.read_bytes(), providers=["CPUExecutionProvider"])
    ort_emb = np.asarray(sess.run(["emb"], {"spec": x_np})[0], dtype=np.float32)
    if not np.isfinite(ort_emb).all():
        raise RuntimeError("ONNX inference produced non-finite embeddings!")
    max_abs_diff = float(np.max(np.abs(pt_emb - ort_emb)))
    if max_abs_diff >= PARITY_TOL:
        raise RuntimeError(f"ONNX parity failed: max_abs_diff={max_abs_diff:.3e} >= {PARITY_TOL}")

    latency_ms = {
        f"threads_{t}": round(benchmark_onnx_cpu(out_path, in_ch=in_ch, n_bins=n_bins, n_runs=n_runs, threads=t), 2)
        for t in threads_list
    }

    report = {
        "ckpt": str(ckpt_path),
        "onnx": str(out_path),
        "epoch": int(ckpt.get("epoch", 0)),
        "config": cfg,
        "inference_params": count_parameters(encoder, include_aux=False),
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "latency_ms": latency_ms,
    }
    print(
        f"Exported & verified ONNX: {out_path} ({size_mb:.2f} MB, params={report['inference_params']:,}, "
        f"parity_diff={max_abs_diff:.2e}, latency={latency_ms})"
    )
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads-list", type=str, default="4,8")
    ap.add_argument("--n-runs", type=int, default=50)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    t_list = tuple(int(x.strip()) for x in args.threads_list.split(",") if x.strip())
    export_and_verify(args.ckpt, args.out, threads_list=t_list, n_runs=args.n_runs, json_path=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
