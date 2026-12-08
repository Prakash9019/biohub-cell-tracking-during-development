import numpy as np

from src.temporal_candidates import TemporalCandidateStore
from src.tracklet_consistency import residual_only_scores, tracklet_consistency_scores


def _store(
    node_ids: list[int],
    frames: list[int],
    coords: list[list[float]],
    edges: list[tuple[int, int]],
) -> TemporalCandidateStore:
    count = len(edges)
    embeddings = np.eye(len(node_ids), 4, dtype=np.float32)
    return TemporalCandidateStore(
        node_ids=np.asarray(node_ids, dtype=np.int64),
        frames=np.asarray(frames, dtype=np.int32),
        coords_um=np.asarray(coords, dtype=np.float32),
        detector_score=np.ones(len(node_ids), dtype=np.float32),
        embeddings=embeddings,
        edge_source_ids=np.asarray([edge[0] for edge in edges], dtype=np.int64),
        edge_target_ids=np.asarray([edge[1] for edge in edges], dtype=np.int64),
        forward_prob=np.full(count, 0.8, dtype=np.float32),
        reverse_prob=np.full(count, 0.8, dtype=np.float32),
        fused_prob=np.full(count, 0.8, dtype=np.float32),
        target_rank=np.zeros(count, dtype=np.int16),
        source_rank=np.zeros(count, dtype=np.int16),
        distance_um=np.asarray([
            np.linalg.norm(np.asarray(coords[node_ids.index(target)]) - np.asarray(coords[node_ids.index(source)]))
            for source, target in edges
        ], dtype=np.float32),
    )


def test_smooth_candidate_path_beats_zigzag_with_equal_edge_evidence() -> None:
    store = _store(
        [1, 2, 3, 4, 5],
        [0, 1, 1, 2, 2],
        [[0, 0, 0], [1, 0, 0], [1, 5, 0], [2, 0, 0], [2, 10, 0]],
        [(1, 2), (1, 3), (2, 4), (3, 5)],
    )
    scores, parts = tracklet_consistency_scores(store, np.ones(4), [])
    assert parts["future_support"][0] > parts["future_support"][1]
    assert scores[0] > scores[1]


def test_parental_competition_penalizes_ambiguous_target() -> None:
    store = _store(
        [1, 2, 3, 4],
        [0, 0, 1, 1],
        [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 2, 0]],
        [(1, 3), (2, 3), (2, 4)],
    )
    _scores, parts = tracklet_consistency_scores(store, np.asarray([1.0, 1.0, 1.0]), [])
    assert parts["parent_probability"][1] < parts["parent_probability"][2]


def test_scores_are_finite_and_deterministic() -> None:
    store = _store(
        [1, 2, 3], [0, 1, 2], [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [(1, 2), (2, 3)],
    )
    first, _ = tracklet_consistency_scores(store, np.asarray([0.5, 0.5]), [(1, 2)])
    second, _ = tracklet_consistency_scores(store, np.asarray([0.5, 0.5]), [(1, 2)])
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(first, second)


def test_residual_only_scores_preserve_untouched_source_groups() -> None:
    base = np.asarray([0.8, 0.7, 0.6, 0.5], dtype=np.float32)
    tracklet = np.asarray([0.1, 0.2, 0.9, 0.8], dtype=np.float32)
    source = np.asarray([1, 1, 2, 2], dtype=np.int64)
    second_touch = np.asarray([False, False, True, False])

    result = residual_only_scores(base, tracklet, source, second_touch)

    np.testing.assert_array_equal(result[:2], base[:2])
    np.testing.assert_array_equal(result[2:], tracklet[2:])
