from types import SimpleNamespace

import numpy as np
import torch

from src.deepcenter_proposals import (
    d4_logits,
    find_heatmap_peaks,
    normalize_dynamic_range,
    pool_frame_xy,
    pooled_to_original,
)


def test_pool_and_coordinate_contract() -> None:
    volume = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    pooled = pool_frame_xy(volume, 4)
    assert pooled.shape == (2, 2, 2)
    assert pooled[0, 0, 0] == np.mean(volume[0, :4, :4])
    coords = pooled_to_original(np.asarray([[2, 3, 4]], np.float32), 4)
    np.testing.assert_allclose(coords, [[2, 13.5, 17.5]])


def test_normalization_uses_checkpoint_contract() -> None:
    cfg = SimpleNamespace(
        norm_lo_pct=50.0, norm_hi_pct=100.0, norm_clip_lo=-0.5, norm_clip_hi=6.0,
    )
    value = normalize_dynamic_range(np.arange(9, dtype=np.float32), cfg)
    assert value.dtype == np.float32
    assert value.min() == -0.5
    assert value.max() == 1.0


def test_peaks_are_thresholded_suppressed_and_sorted() -> None:
    heatmap = np.zeros((5, 5, 5), dtype=np.float32)
    heatmap[1, 1, 1] = 0.7
    heatmap[1, 1, 2] = 0.6
    heatmap[4, 4, 4] = 0.9
    coords, scores = find_heatmap_peaks(heatmap, threshold=0.4, min_distance=1)
    np.testing.assert_array_equal(coords, [[4, 4, 4], [1, 1, 1]])
    np.testing.assert_allclose(scores, [0.9, 0.7])


def test_d4_identity_model_is_equivariant() -> None:
    model = torch.nn.Identity()
    tensor = torch.randn(1, 1, 2, 4, 4)
    logits, views = d4_logits(model, tensor, enabled=True)
    assert views == 8
    torch.testing.assert_close(logits, tensor)


def test_batched_d4_matches_sequential() -> None:
    model = torch.nn.Conv3d(1, 1, 1)
    tensor = torch.randn(1, 1, 2, 4, 4)
    sequential, _ = d4_logits(model, tensor, enabled=True, batch_size=1)
    batched, views = d4_logits(model, tensor, enabled=True, batch_size=2)
    assert views == 8
    torch.testing.assert_close(batched, sequential)
