from __future__ import annotations

import numpy as np
import torch

from src.divnet import CROP_SHAPE, DivNetUNet3DGAP, build_input_batch


def test_divnet_shape() -> None:
    model = DivNetUNet3DGAP()
    output = model(torch.zeros(2, 5, *CROP_SHAPE))
    assert output.shape == (2, 1)


def test_input_batch_uses_four_frames_and_marker() -> None:
    volume = np.arange(6 * 8 * 12 * 12, dtype=np.uint16).reshape(6, 8, 12, 12)
    frames = np.asarray([2])
    statistics = {frame: (0.0, float(volume[frame].max())) for frame in (1, 2, 3, 4)}
    batch = build_input_batch(
        volume,
        np.asarray([[3.5, 5.0, 6.0]]),
        frames,
        statistics,
    )
    assert batch.shape == (1, 5, *CROP_SHAPE)
    assert np.isfinite(batch).all()
    assert float(batch[0, 4].max()) > 0.9
