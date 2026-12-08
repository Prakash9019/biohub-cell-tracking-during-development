"""Inference for the public BioHub DivNet mitosis checkpoint.

The checkpoint consumes four image lags plus a Gaussian node marker.  Keeping
this implementation separate prevents the silent one-channel fallback present
in several public inference notebooks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn


CROP_SHAPE = (16, 32, 32)
IMAGE_LAGS = (-1, 0, 1, 2)
MARKER_SIGMA = (1.5, 2.0, 2.0)
NORM_LO_PCT = 50.0
NORM_HI_PCT = 99.5
NORM_CLIP = (-0.5, 6.0)


class _ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class DivNetUNet3DGAP(nn.Module):
    """Three-level 3D U-Net followed by global average pooling."""

    def __init__(self, in_channels: int = 5, base_channels: int = 16) -> None:
        super().__init__()
        base = int(base_channels)
        self.enc1 = _ConvNormAct(in_channels, base)
        self.enc2 = _ConvNormAct(base, base * 2)
        self.enc3 = _ConvNormAct(base * 2, base * 4)
        self.bottleneck = _ConvNormAct(base * 4, base * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _ConvNormAct(base * 8, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _ConvNormAct(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.dec1 = _ConvNormAct(base * 2, base)
        self.head = nn.Linear(base, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(value)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        bottleneck = self.bottleneck(self.pool(enc3))
        dec3 = self.dec3(torch.cat((self.up3(bottleneck), enc3), dim=1))
        dec2 = self.dec2(torch.cat((self.up2(dec3), enc2), dim=1))
        dec1 = self.dec1(torch.cat((self.up1(dec2), enc1), dim=1))
        return self.head(dec1.mean(dim=(2, 3, 4)))


def load_divnet(path: str | Path, device: str | torch.device = "cpu") -> DivNetUNet3DGAP:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model_state" not in checkpoint:
        raise ValueError("DivNet checkpoint must contain model_state")
    config = dict(checkpoint.get("config", {}))
    model_config = dict(config.get("model", {}))
    input_config = dict(config.get("input", {}))
    if int(model_config.get("in_channels", input_config.get("channels", 5))) != 5:
        raise ValueError("unsupported DivNet input channel count")
    model = DivNetUNet3DGAP(
        in_channels=5,
        base_channels=int(model_config.get("base_channels", 16)),
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def required_frames(frames: Sequence[int], frame_count: int) -> list[int]:
    return sorted({
        min(max(int(frame) + lag, 0), frame_count - 1)
        for frame in frames
        for lag in IMAGE_LAGS
    })


def frame_statistics(
    volume: object,
    frames: Sequence[int],
) -> dict[int, tuple[float, float]]:
    output: dict[int, tuple[float, float]] = {}
    for frame in required_frames(frames, int(volume.shape[0])):
        image = np.asarray(volume[frame], dtype=np.float32)
        output[frame] = (
            float(np.percentile(image, NORM_LO_PCT)),
            float(np.percentile(image, NORM_HI_PCT)),
        )
    return output


def _reflect_indices(origin: int, size: int, length: int) -> np.ndarray:
    if size == 1:
        return np.zeros(length, dtype=np.intp)
    indices = np.arange(origin, origin + length)
    while True:
        low = indices < 0
        high = indices >= size
        if not (low.any() or high.any()):
            return indices.astype(np.intp)
        indices = np.where(low, -indices, np.where(high, 2 * (size - 1) - indices, indices))


def _crop(frame: np.ndarray, origin: tuple[int, int, int]) -> np.ndarray:
    indices = [
        _reflect_indices(start, size, length)
        for start, size, length in zip(origin, frame.shape, CROP_SHAPE, strict=True)
    ]
    return np.asarray(
        frame[indices[0][:, None, None], indices[1][None, :, None], indices[2][None, None, :]],
        dtype=np.float32,
    )


def _marker(center: tuple[float, float, float]) -> np.ndarray:
    axes = [
        np.exp(-0.5 * ((np.arange(size, dtype=np.float32) - value) / sigma) ** 2)
        for size, value, sigma in zip(CROP_SHAPE, center, MARKER_SIGMA, strict=True)
    ]
    return (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).astype(np.float32)


def build_input_batch(
    volume: object,
    points: np.ndarray,
    frames: np.ndarray,
    statistics: Mapping[int, tuple[float, float]],
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.int64)
    if points.shape != (len(frames), 3):
        raise ValueError("points must have shape (N, 3)")
    output = np.empty((len(points), 5, *CROP_SHAPE), dtype=np.float32)
    frame_count = int(volume.shape[0])
    for index, (point, frame) in enumerate(zip(points, frames, strict=True)):
        rounded = np.rint(point).astype(int)
        origin = tuple((rounded - np.asarray(CROP_SHAPE) // 2).tolist())
        marker_center = tuple((point - np.asarray(origin)).tolist())
        for channel, lag in enumerate(IMAGE_LAGS):
            absolute_frame = min(max(int(frame) + lag, 0), frame_count - 1)
            crop = _crop(np.asarray(volume[absolute_frame]), origin)
            low, high = statistics[absolute_frame]
            normalized = (crop - low) / max(high - low, 1e-6)
            output[index, channel] = np.clip(normalized, *NORM_CLIP)
        output[index, 4] = _marker(marker_center)
    return output


@torch.inference_mode()
def score_nodes(
    model: nn.Module,
    volume: object,
    points: np.ndarray,
    frames: np.ndarray,
    *,
    batch_size: int = 8,
    statistics: Mapping[int, tuple[float, float]] | None = None,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.int64)
    if not len(points):
        return np.empty(0, dtype=np.float32)
    stats = dict(statistics or frame_statistics(volume, frames))
    device = next(model.parameters()).device
    probabilities = np.empty(len(points), dtype=np.float32)
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        batch = build_input_batch(volume, points[start:stop], frames[start:stop], stats)
        logits = model(torch.from_numpy(batch).to(device))
        probabilities[start:stop] = torch.sigmoid(logits).flatten().float().cpu().numpy()
    return probabilities
