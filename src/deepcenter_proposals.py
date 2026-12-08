"""Inference utilities for the frozen DeepCenter node-proposal model."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


VOXEL_SCALE_UM = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float32)


class ConvBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class DeepCenterUNet3D(nn.Module):
    """Exact architecture used by the frozen DeepCenter checkpoint."""

    def __init__(self, in_channels: int = 1, base_channels: int = 24) -> None:
        super().__init__()
        c = int(base_channels)
        self.enc1 = ConvBlock3d(in_channels, c)
        self.down1 = nn.MaxPool3d(2, 2)
        self.enc2 = ConvBlock3d(c, c * 2)
        self.down2 = nn.MaxPool3d(2, 2)
        self.enc3 = ConvBlock3d(c * 2, c * 4)
        self.down3 = nn.MaxPool3d(2, 2)
        self.bottleneck = ConvBlock3d(c * 4, c * 8)
        self.up3 = nn.ConvTranspose3d(c * 8, c * 4, 2, 2)
        self.dec3 = ConvBlock3d(c * 8, c * 4)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, 2, 2)
        self.dec2 = ConvBlock3d(c * 4, c * 2)
        self.up1 = nn.ConvTranspose3d(c * 2, c, 2, 2)
        self.dec1 = ConvBlock3d(c * 2, c)
        self.head = nn.Conv3d(c, 1, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(value)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        bottleneck = self.bottleneck(self.down3(e3))
        d3 = self.dec3(torch.cat((self.up3(bottleneck), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.head(d1)


def load_checkpoint(path: str, device: torch.device) -> tuple[nn.Module, Any, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError("DeepCenter checkpoint has no model_state")
    cfg = SimpleNamespace(**checkpoint.get("config", {}))
    model = DeepCenterUNet3D(base_channels=int(getattr(cfg, "base_channels", 24)))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, cfg, checkpoint


def pool_frame_xy(volume: np.ndarray, factor: int) -> np.ndarray:
    volume = np.asarray(volume)
    if volume.ndim != 3 or factor < 1:
        raise ValueError("volume must be 3D and factor must be positive")
    if factor == 1:
        return volume.astype(np.float32, copy=False)
    z, y, x = volume.shape
    y2, x2 = (y // factor) * factor, (x // factor) * factor
    return volume[:, :y2, :x2].reshape(
        z, y2 // factor, factor, x2 // factor, factor,
    ).mean(axis=(2, 4), dtype=np.float32)


def normalize_dynamic_range(volume: np.ndarray, cfg: Any) -> np.ndarray:
    value = np.asarray(volume, dtype=np.float32)
    lo, hi = np.percentile(
        value,
        [float(getattr(cfg, "norm_lo_pct", 50.0)), float(getattr(cfg, "norm_hi_pct", 99.5))],
    )
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(value, dtype=np.float32)
    value = (value - lo) / (hi - lo)
    return np.clip(
        value,
        float(getattr(cfg, "norm_clip_lo", -0.5)),
        float(getattr(cfg, "norm_clip_hi", 6.0)),
    ).astype(np.float32, copy=False)


def _d4_transform(tensor: torch.Tensor, index: int) -> torch.Tensor:
    if index == 0:
        return tensor
    if index == 1:
        return tensor.flip((-1,))
    if index == 2:
        return tensor.flip((-2,))
    if index == 3:
        return tensor.flip((-2, -1))
    if index in (4, 5):
        return torch.rot90(tensor, 1 if index == 4 else 3, dims=(-2, -1))
    if index == 6:
        return tensor.transpose(-1, -2)
    if index == 7:
        return torch.rot90(tensor, 1, dims=(-2, -1)).transpose(-1, -2)
    raise ValueError(f"invalid D4 transform index: {index}")


def _d4_inverse(tensor: torch.Tensor, index: int) -> torch.Tensor:
    if index == 0:
        return tensor
    if index == 1:
        return tensor.flip((-1,))
    if index == 2:
        return tensor.flip((-2,))
    if index == 3:
        return tensor.flip((-2, -1))
    if index in (4, 5):
        return torch.rot90(tensor, -1 if index == 4 else -3, dims=(-2, -1))
    if index == 6:
        return tensor.transpose(-1, -2)
    if index == 7:
        return torch.rot90(tensor.transpose(-1, -2), -1, dims=(-2, -1))
    raise ValueError(f"invalid D4 transform index: {index}")


def d4_logits(
    model: nn.Module,
    tensor: torch.Tensor,
    enabled: bool = True,
    batch_size: int = 1,
) -> tuple[torch.Tensor, int]:
    """Apply the exact eight-view XY logit TTA from the scored 0.947 notebook."""
    if not enabled:
        return model(tensor), 1
    view_count = 8 if tensor.shape[-1] == tensor.shape[-2] else 4
    batch_size = max(1, min(int(batch_size), view_count))
    aligned: list[torch.Tensor] = []
    for start in range(0, view_count, batch_size):
        indices = list(range(start, min(start + batch_size, view_count)))
        batch = torch.cat([_d4_transform(tensor, index) for index in indices], dim=0)
        outputs = model(batch).split(tensor.shape[0], dim=0)
        aligned.extend(_d4_inverse(output, index) for output, index in zip(outputs, indices, strict=True))
    total = aligned[0].clone()
    for output in aligned[1:]:
        total.add_(output)
    return total.div_(view_count), view_count


def find_heatmap_peaks(
    heatmap: np.ndarray,
    threshold: float = 0.4,
    min_distance: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract peaks exactly as the checkpoint's gate evaluator does."""
    radius = max(0, int(min_distance))
    tensor = torch.from_numpy(np.asarray(heatmap, dtype=np.float32))[None, None]
    local = F.max_pool3d(
        tensor, kernel_size=2 * radius + 1, stride=1, padding=radius,
    ) if radius else tensor
    coords = torch.nonzero(
        (tensor[0, 0] == local[0, 0]) & (tensor[0, 0] >= float(threshold)),
        as_tuple=False,
    ).cpu().numpy()
    if not len(coords):
        return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
    scores = heatmap[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.float32)
    order = np.argsort(-scores, kind="stable")
    return coords[order].astype(np.float32), scores[order]


def pooled_to_original(coords: np.ndarray, pool_factor: int) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3).copy()
    offset = (pool_factor - 1) / 2.0 if pool_factor > 1 else 0.0
    coords[:, 1:] = coords[:, 1:] * pool_factor + offset
    return coords
