from __future__ import annotations

import torch
import numpy as np
import polars as pl

from validation.filter_residual_detector_nodes import residual_mask
from validation.run_cell_point_detector import extract_node_peaks


def test_extract_node_peaks_applies_threshold_and_local_maximum() -> None:
    logits = torch.full((1, 4, 4, 4), -10.0)
    logits[0, 1, 1, 1] = 3.0
    logits[0, 1, 1, 2] = 2.0
    logits[0, 3, 3, 3] = 4.0

    coordinates, probabilities = extract_node_peaks(logits, threshold=0.8)

    assert coordinates[0].tolist() == [[1, 1, 1], [3, 3, 3]]
    assert torch.all(probabilities[0] > 0.9)


def test_extract_node_peaks_rejects_even_kernel() -> None:
    try:
        extract_node_peaks(torch.zeros((1, 3, 3, 3)), threshold=0.5, kernel_size=2)
    except ValueError as error:
        assert "odd" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_residual_mask_requires_confidence_and_spatial_novelty() -> None:
    frames = np.asarray([0, 0, 1], dtype=np.int64)
    coords_um = np.asarray([[0, 0, 0], [5, 0, 0], [0, 0, 0]], dtype=np.float32)
    confidence = np.asarray([0.9, 0.9, 0.4], dtype=np.float32)
    baseline = pl.DataFrame({"t": [0], "z": [0.0], "y": [0.0], "x": [0.0]})

    keep, nearest = residual_mask(
        frames, coords_um, confidence, baseline,
        min_confidence=0.5, min_distance_um=3.0,
    )

    assert keep.tolist() == [False, True, False]
    assert nearest.tolist() == [0.0, 5.0, float("inf")]
