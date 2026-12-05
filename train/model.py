"""Compact CPU-fast 2D ResNet timbre encoder with ONNX export and CPU latency benchmark."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.features_aug import N_BINS, N_FRAMES


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResBlock2D(nn.Module):
    """Residual 2D conv block with SE attention (100% ONNX opset 17 friendly)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x))


class TimbreEncoder(nn.Module):
    """Maps [B, C, 96, 88] log-CQT/Mel spectrograms to L2-normalized timbre embeddings."""

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 24,
        emb_dim: int = 192,
        pool: str = "attn_stat",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if pool not in ("attn_stat", "gem"):
            raise ValueError(f"Unsupported pooling: {pool!r}")
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.emb_dim = emb_dim
        self.pool_type = pool

        chs = [base_ch, base_ch * 2, base_ch * 3, base_ch * 4]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, chs[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(chs[0]),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(ResBlock2D(chs[0], chs[0], stride=1), ResBlock2D(chs[0], chs[0], stride=1))
        self.stage2 = nn.Sequential(ResBlock2D(chs[0], chs[1], stride=2), ResBlock2D(chs[1], chs[1], stride=1))
        self.stage3 = nn.Sequential(ResBlock2D(chs[1], chs[2], stride=2), ResBlock2D(chs[2], chs[2], stride=1))
        self.stage4 = nn.Sequential(ResBlock2D(chs[2], chs[3], stride=2), ResBlock2D(chs[3], chs[3], stride=1))

        c_out = chs[3]
        if pool == "attn_stat":
            self.attn = nn.Conv2d(c_out, 1, kernel_size=1)
            proj_in = c_out * 2
        else:
            self.gem_p = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
            proj_in = c_out

        self.head = nn.Sequential(
            nn.LayerNorm(proj_in),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(proj_in, emb_dim),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        h = self.stem(spec)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)

        b, c, _, _ = h.shape
        feat = h.reshape(b, c, -1).float()  # [B, C, HW] in fp32 for stable pooling
        if self.pool_type == "attn_stat":
            w = torch.softmax(self.attn(h).reshape(b, 1, -1).float(), dim=-1)  # [B, 1, HW]
            mean = (w * feat).sum(dim=-1)
            var = (w * (feat - mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
            std = torch.sqrt(var.clamp_min(1e-6))
            pooled = torch.cat([mean, std], dim=-1)
        else:
            p = self.gem_p.clamp(1.0, 6.0).float()
            pooled = (F.relu(feat) + 1e-6).pow(p).mean(dim=-1).pow(1.0 / p)

        with torch.amp.autocast("cuda", enabled=False):
            emb = self.head(pooled)
            return F.normalize(emb, p=2, dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_onnx(model: nn.Module, out_path: Path, in_ch: int = 1) -> Path:
    """Export trained TimbreEncoder to ONNX with dynamic batch size."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, in_ch, N_BINS, N_FRAMES, dtype=torch.float32)
    kwargs = {
        "input_names": ["spec"],
        "output_names": ["emb"],
        "dynamic_axes": {"spec": {0: "batch"}, "emb": {0: "batch"}},
        "opset_version": 17,
    }
    try:
        torch.onnx.export(model_cpu, dummy, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out_path), **kwargs)
    return out_path


def benchmark_onnx_cpu(onnx_path: Path, in_ch: int = 1, n_runs: int = 50, threads: int = 4) -> float:
    """Return median single-clip CPU inference latency in milliseconds."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, in_ch, N_BINS, N_FRAMES), dtype=np.float32)
    for _ in range(5):
        sess.run(["emb"], {"spec": x})
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["emb"], {"spec": x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms))
