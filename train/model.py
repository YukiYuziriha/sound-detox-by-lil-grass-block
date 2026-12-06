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


class SubSpectralNorm(nn.Module):
    """Sub-spectral BatchNorm2d (100% ONNX opset 17 compatible)."""

    def __init__(self, num_features: int, num_sub_bands: int = 4) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.num_sub_bands = int(num_sub_bands)
        self.bn = nn.BatchNorm2d(self.num_features * self.num_sub_bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape
        s = self.num_sub_bands
        if s <= 1 or f % s != 0:
            raise ValueError(f"SubSpectralNorm: freq bins {f} not divisible by sub_bands {s}")
        z = x.reshape(b, c * s, f // s, t)
        z = self.bn(z)
        return z.reshape(b, c, f, t)


def _make_norm(ch: int, sub_bands: int = 0) -> nn.Module:
    if sub_bands > 1:
        return SubSpectralNorm(ch, sub_bands)
    return nn.BatchNorm2d(ch)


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

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, sub_bands: int = 0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = _make_norm(out_ch, sub_bands)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = _make_norm(out_ch, sub_bands)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm(out_ch, sub_bands),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.shortcut(x))


class TimbreEncoder(nn.Module):
    """Maps [B, C, F, 88] log-CQT/Mel spectrograms to L2-normalized timbre embeddings."""

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 24,
        emb_dim: int = 192,
        pool: str = "attn_stat",
        dropout: float = 0.1,
        use_subspectral_norm: bool = False,
        aux_dim: int = 0,
    ) -> None:
        super().__init__()
        if pool not in ("attn_stat", "gem", "zone_attn_stat"):
            raise ValueError(f"Unsupported pooling: {pool!r}")
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.emb_dim = emb_dim
        self.pool_type = pool
        self.use_subspectral_norm = bool(use_subspectral_norm)
        self.aux_dim = int(aux_dim)

        sb1 = 4 if self.use_subspectral_norm else 0
        sb2 = 4 if self.use_subspectral_norm else 0
        sb3 = 2 if self.use_subspectral_norm else 0

        chs = [base_ch, base_ch * 2, base_ch * 3, base_ch * 4]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, chs[0], kernel_size=3, stride=1, padding=1, bias=False),
            _make_norm(chs[0], sb1),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(
            ResBlock2D(chs[0], chs[0], stride=1, sub_bands=sb1),
            ResBlock2D(chs[0], chs[0], stride=1, sub_bands=sb1),
        )
        self.stage2 = nn.Sequential(
            ResBlock2D(chs[0], chs[1], stride=2, sub_bands=sb2),
            ResBlock2D(chs[1], chs[1], stride=1, sub_bands=sb2),
        )
        self.stage3 = nn.Sequential(
            ResBlock2D(chs[1], chs[2], stride=2, sub_bands=sb3),
            ResBlock2D(chs[2], chs[2], stride=1, sub_bands=sb3),
        )
        self.stage4 = nn.Sequential(
            ResBlock2D(chs[2], chs[3], stride=2, sub_bands=0),
            ResBlock2D(chs[3], chs[3], stride=1, sub_bands=0),
        )

        c_out = chs[3]
        if pool == "attn_stat":
            self.attn = nn.Conv2d(c_out, 1, kernel_size=1)
            proj_in = c_out * 2
        elif pool == "zone_attn_stat":
            # Global (mean+std) + attack zone (t < 3 frames ~ 270ms) + body zone (t >= 3 frames)
            self.attn = nn.Conv2d(c_out, 1, kernel_size=1)
            self.attn_atk = nn.Conv2d(c_out, 1, kernel_size=1)
            self.attn_body = nn.Conv2d(c_out, 1, kernel_size=1)
            proj_in = c_out * 4
        else:
            self.gem_p = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
            proj_in = c_out

        self.head = nn.Sequential(
            nn.LayerNorm(proj_in),
            nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(proj_in, emb_dim),
        )
        self.aux_head = nn.Linear(proj_in, self.aux_dim) if self.aux_dim > 0 else None

    def _encode_pooled(self, spec: torch.Tensor) -> torch.Tensor:
        h = self.stem(spec)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)

        b, c, _, t_out = h.shape
        feat = h.reshape(b, c, -1).float()
        if self.pool_type == "attn_stat":
            w = torch.softmax(self.attn(h).reshape(b, 1, -1).float(), dim=-1)
            mean = (w * feat).sum(dim=-1)
            var = (w * (feat - mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
            std = torch.sqrt(var.clamp_min(1e-6))
            return torch.cat([mean, std], dim=-1)
        if self.pool_type == "zone_attn_stat":
            w = torch.softmax(self.attn(h).reshape(b, 1, -1).float(), dim=-1)
            mean = (w * feat).sum(dim=-1)
            var = (w * (feat - mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
            std = torch.sqrt(var.clamp_min(1e-6))

            t_split = min(3, max(1, t_out - 1))
            h_atk = h[:, :, :, :t_split]
            h_body = h[:, :, :, t_split:]
            f_atk = h_atk.reshape(b, c, -1).float()
            f_body = h_body.reshape(b, c, -1).float()
            w_atk = torch.softmax(self.attn_atk(h_atk).reshape(b, 1, -1).float(), dim=-1)
            w_body = torch.softmax(self.attn_body(h_body).reshape(b, 1, -1).float(), dim=-1)
            m_atk = (w_atk * f_atk).sum(dim=-1)
            m_body = (w_body * f_body).sum(dim=-1)
            return torch.cat([mean, std, m_atk, m_body], dim=-1)

        p = self.gem_p.clamp(1.0, 6.0).float()
        return (F.relu(feat) + 1e-6).pow(p).mean(dim=-1).pow(1.0 / p)

    def forward_with_aux(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        pooled = self._encode_pooled(spec)
        with torch.amp.autocast("cuda", enabled=False):
            emb = F.normalize(self.head(pooled), p=2, dim=-1)
            aux_logits = self.aux_head(pooled) if self.aux_head is not None else None
            return emb, aux_logits

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        pooled = self._encode_pooled(spec)
        with torch.amp.autocast("cuda", enabled=False):
            emb = self.head(pooled)
            return F.normalize(emb, p=2, dim=-1)


def count_parameters(model: nn.Module, include_aux: bool = False) -> int:
    if include_aux:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("aux_head."))


def export_onnx(model: nn.Module, out_path: Path, in_ch: int = 1, n_bins: int = N_BINS) -> Path:
    """Export trained TimbreEncoder to ONNX with dynamic batch size (aux_head automatically dropped)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, in_ch, n_bins, N_FRAMES, dtype=torch.float32)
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


def benchmark_onnx_cpu(
    onnx_path: Path, in_ch: int = 1, n_bins: int = N_BINS, n_runs: int = 50, threads: int = 4
) -> float:
    """Return median single-clip CPU inference latency in milliseconds."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, in_ch, n_bins, N_FRAMES), dtype=np.float32)
    for _ in range(5):
        sess.run(["emb"], {"spec": x})
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(["emb"], {"spec": x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times_ms))
