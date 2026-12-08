from __future__ import annotations

import numpy as np

from src.deepcenter_temporal_union import (
    filter_temporal_store_nodes,
    merge_proposal_nodes,
    spatial_topk_second_pairs,
)
from src.temporal_candidates import TemporalCandidateStore


def _temporal_store() -> TemporalCandidateStore:
    return TemporalCandidateStore(
        node_ids=np.asarray([0, 1], dtype=np.int64),
        frames=np.asarray([0, 1], dtype=np.int32),
        coords_um=np.asarray([[0, 0, 0], [0, 0.40625, 0]], dtype=np.float32),
        detector_score=np.ones(2, dtype=np.float32),
        embeddings=np.ones((2, 4), dtype=np.float16),
        edge_source_ids=np.asarray([0], dtype=np.int64),
        edge_target_ids=np.asarray([1], dtype=np.int64),
        forward_prob=np.asarray([0.8], dtype=np.float32),
        reverse_prob=np.asarray([0.7], dtype=np.float32),
        fused_prob=np.asarray([0.75], dtype=np.float32),
        target_rank=np.asarray([0], dtype=np.int16),
        source_rank=np.asarray([0], dtype=np.int16),
        distance_um=np.asarray([0.40625], dtype=np.float32),
    )


def test_merge_assigns_collision_free_ids(tmp_path) -> None:
    path = tmp_path / "second.npz"
    np.savez_compressed(
        path,
        frames=np.asarray([0, 1], dtype=np.int16),
        coords_zyx=np.asarray([[1, 1, 1], [1, 2, 1]], dtype=np.float32),
        confidence=np.asarray([0.4, 0.6], dtype=np.float32),
    )
    nodes = merge_proposal_nodes(_temporal_store(), path)
    assert nodes.node_ids.tolist() == [0, 1, 2, 3]
    assert nodes.second_ids == frozenset({2, 3})
    assert nodes.original_count == 2
    assert np.allclose(nodes.coords_um[2], [1.625, 0.40625, 0.40625])


def test_spatial_union_only_adds_pairs_touching_second_detector(tmp_path) -> None:
    path = tmp_path / "second.npz"
    np.savez_compressed(
        path,
        frames=np.asarray([0, 1], dtype=np.int16),
        coords_zyx=np.asarray([[0, 0, 0], [0, 1, 0]], dtype=np.float32),
        confidence=np.asarray([0.4, 0.6], dtype=np.float32),
    )
    nodes = merge_proposal_nodes(_temporal_store(), path)
    pairs = spatial_topk_second_pairs(nodes, k=2)
    assert (0, 1) not in pairs
    assert pairs
    assert all(source in nodes.second_ids or target in nodes.second_ids for source, target in pairs)


def test_filter_temporal_store_removes_latent_nodes_and_edges() -> None:
    temporal = _temporal_store()
    temporal.node_ids = np.asarray([0, 1, 2], dtype=np.int64)
    temporal.frames = np.asarray([0, 1, 0], dtype=np.int32)
    temporal.coords_um = np.asarray(
        [[0, 0, 0], [0, 0.40625, 0], [0, 2, 0]], dtype=np.float32,
    )
    temporal.detector_score = np.ones(3, dtype=np.float32)
    temporal.embeddings = np.ones((3, 4), dtype=np.float16)
    temporal.edge_source_ids = np.asarray([0, 2], dtype=np.int64)
    temporal.edge_target_ids = np.asarray([1, 1], dtype=np.int64)
    temporal.forward_prob = np.asarray([0.8, 0.4], dtype=np.float32)
    temporal.reverse_prob = np.asarray([0.7, 0.3], dtype=np.float32)
    temporal.fused_prob = np.asarray([0.75, 0.35], dtype=np.float32)
    temporal.target_rank = np.asarray([0, 1], dtype=np.int16)
    temporal.source_rank = np.asarray([0, 0], dtype=np.int16)
    temporal.distance_um = np.asarray([0.40625, 2.0], dtype=np.float32)

    filtered = filter_temporal_store_nodes(temporal, {0, 1})

    assert filtered.node_ids.tolist() == [0, 1]
    assert filtered.edge_source_ids.tolist() == [0]
    assert filtered.edge_target_ids.tolist() == [1]
