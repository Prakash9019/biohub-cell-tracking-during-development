"""Compact five-frame records for higher-order temporal association."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


TEMPORAL_OFFSETS = (-2, -1, 0, 1, 2)
EDGE_SCALAR_NAMES = (
    "fused_logit",
    "forward_logit",
    "reverse_logit",
    "direction_agreement",
    "direction_disagreement",
    "target_rank",
    "source_rank",
    "distance_um",
    "embedding_similarity",
    "dz_um",
    "dy_um",
    "dx_um",
    "has_t_minus_2",
    "has_t_minus_1",
    "has_t_plus_2",
)


def _logit(values: np.ndarray) -> np.ndarray:
    probability = np.clip(np.asarray(values, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    return np.log(probability) - np.log1p(-probability)


def _single_links(
    pairs: Iterable[tuple[int, int]],
) -> tuple[dict[int, int], dict[int, int]]:
    incoming: dict[int, list[int]] = {}
    outgoing: dict[int, list[int]] = {}
    for source, target in pairs:
        outgoing.setdefault(int(source), []).append(int(target))
        incoming.setdefault(int(target), []).append(int(source))
    predecessor = {
        target: sources[0] for target, sources in incoming.items() if len(sources) == 1
    }
    successor = {
        source: targets[0] for source, targets in outgoing.items() if len(targets) == 1
    }
    return predecessor, successor


@dataclass(frozen=True)
class EdgeEventArrays:
    temporal_embeddings: np.ndarray
    temporal_mask: np.ndarray
    scalar_features: np.ndarray
    starts_um: np.ndarray
    ends_um: np.ndarray

    def validate(self) -> None:
        edge_count = self.scalar_features.shape[0]
        if self.temporal_embeddings.ndim != 3:
            raise ValueError("temporal_embeddings must have shape (edges, 5, dim)")
        if self.temporal_embeddings.shape[:2] != (edge_count, len(TEMPORAL_OFFSETS)):
            raise ValueError("temporal context must contain exactly five frames")
        if self.temporal_mask.shape != (edge_count, len(TEMPORAL_OFFSETS)):
            raise ValueError("temporal_mask shape does not match context")
        if self.scalar_features.shape[1] != len(EDGE_SCALAR_NAMES):
            raise ValueError("unexpected scalar feature width")
        if self.starts_um.shape != (edge_count, 3) or self.ends_um.shape != (edge_count, 3):
            raise ValueError("edge endpoints must have shape (edges, 3)")


def build_edge_event_arrays(
    *,
    node_ids: np.ndarray,
    frames: np.ndarray,
    coords_um: np.ndarray,
    embeddings: np.ndarray,
    edge_source_ids: np.ndarray,
    edge_target_ids: np.ndarray,
    fused_prob: np.ndarray,
    forward_prob: np.ndarray,
    reverse_prob: np.ndarray,
    target_rank: np.ndarray,
    source_rank: np.ndarray,
    distance_um: np.ndarray,
    baseline_pairs: Sequence[tuple[int, int]],
) -> EdgeEventArrays:
    """Build `[t-2, t-1, t, t+1, t+2]` context for every candidate edge."""
    node_ids = np.asarray(node_ids, dtype=np.int64)
    frames = np.asarray(frames, dtype=np.int32)
    coords_um = np.asarray(coords_um, dtype=np.float32)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    source_ids = np.asarray(edge_source_ids, dtype=np.int64)
    target_ids = np.asarray(edge_target_ids, dtype=np.int64)
    edge_count = len(source_ids)
    if len(target_ids) != edge_count:
        raise ValueError("edge source and target arrays must align")

    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]

    def offsets(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(values, dtype=np.int64)
        positions = np.searchsorted(sorted_ids, values)
        valid = positions < len(sorted_ids)
        valid_indices = np.flatnonzero(valid)
        valid[valid_indices] &= sorted_ids[positions[valid_indices]] == values[valid_indices]
        result = np.full(len(values), -1, dtype=np.int64)
        result[valid] = order[positions[valid]]
        return result, valid

    predecessor, successor = _single_links(baseline_pairs)
    context = np.zeros((edge_count, len(TEMPORAL_OFFSETS), embeddings.shape[1]), dtype=np.float32)
    mask = np.zeros((edge_count, len(TEMPORAL_OFFSETS)), dtype=bool)
    source_offsets, source_valid = offsets(source_ids)
    target_offsets, target_valid = offsets(target_ids)
    if not np.all(source_valid & target_valid):
        raise ValueError("candidate edge references an unknown node")
    if not np.all(frames[target_offsets] == frames[source_offsets] + 1):
        raise ValueError("submitted candidates must connect consecutive frames")

    predecessor_index = np.full(len(node_ids), -1, dtype=np.int64)
    successor_index = np.full(len(node_ids), -1, dtype=np.int64)
    if predecessor:
        pred_targets = np.fromiter(predecessor.keys(), dtype=np.int64)
        pred_sources = np.fromiter(predecessor.values(), dtype=np.int64)
        target_index, target_ok = offsets(pred_targets)
        source_index, source_ok = offsets(pred_sources)
        valid = target_ok & source_ok
        predecessor_index[target_index[valid]] = source_index[valid]
    if successor:
        succ_sources = np.fromiter(successor.keys(), dtype=np.int64)
        succ_targets = np.fromiter(successor.values(), dtype=np.int64)
        source_index, source_ok = offsets(succ_sources)
        target_index, target_ok = offsets(succ_targets)
        valid = source_ok & target_ok
        successor_index[source_index[valid]] = target_index[valid]

    previous = predecessor_index[source_offsets]
    previous2 = np.full(edge_count, -1, dtype=np.int64)
    has_previous = previous >= 0
    previous2[has_previous] = predecessor_index[previous[has_previous]]
    following = successor_index[target_offsets]
    temporal_indices = (previous2, previous, source_offsets, target_offsets, following)
    for slot, temporal_index in enumerate(temporal_indices):
        valid = temporal_index >= 0
        context[valid, slot] = embeddings[temporal_index[valid]]
        mask[valid, slot] = True
    starts = coords_um[source_offsets].copy()
    ends = coords_um[target_offsets].copy()

    displacement = ends - starts
    similarity = np.sum(context[:, 2] * context[:, 3], axis=1) / np.clip(
        np.linalg.norm(context[:, 2], axis=1) * np.linalg.norm(context[:, 3], axis=1),
        1e-6,
        None,
    )
    forward = np.asarray(forward_prob, dtype=np.float32)
    reverse = np.asarray(reverse_prob, dtype=np.float32)
    scalars = np.column_stack((
        _logit(fused_prob),
        _logit(forward),
        _logit(reverse),
        np.sqrt(np.clip(forward * reverse, 0.0, 1.0)),
        np.abs(_logit(forward) - _logit(reverse)),
        np.asarray(target_rank, dtype=np.float32),
        np.asarray(source_rank, dtype=np.float32),
        np.asarray(distance_um, dtype=np.float32),
        similarity.astype(np.float32),
        displacement,
        mask[:, 0].astype(np.float32),
        mask[:, 1].astype(np.float32),
        mask[:, 4].astype(np.float32),
    )).astype(np.float32)
    arrays = EdgeEventArrays(context, mask, scalars, starts, ends)
    arrays.validate()
    return arrays


def division_pair_features(
    parent_um: np.ndarray,
    daughter_a_um: np.ndarray,
    daughter_b_um: np.ndarray,
    edge_score_a: float,
    edge_score_b: float,
) -> np.ndarray:
    """Geometry and joint support for an atomic two-daughter event."""
    parent = np.asarray(parent_um, dtype=np.float32)
    daughter_a = np.asarray(daughter_a_um, dtype=np.float32)
    daughter_b = np.asarray(daughter_b_um, dtype=np.float32)
    vector_a, vector_b = daughter_a - parent, daughter_b - parent
    distance_a, distance_b = float(np.linalg.norm(vector_a)), float(np.linalg.norm(vector_b))
    mean_distance = max((distance_a + distance_b) / 2.0, 1e-6)
    opening = float(np.dot(vector_a, vector_b) / max(distance_a * distance_b, 1e-6))
    return np.asarray([
        min(edge_score_a, edge_score_b),
        abs(edge_score_a - edge_score_b),
        distance_a,
        distance_b,
        abs(distance_a - distance_b) / mean_distance,
        float(np.linalg.norm(daughter_a - daughter_b)),
        float(np.linalg.norm((daughter_a + daughter_b) / 2.0 - parent)),
        opening,
    ], dtype=np.float32)


def source_preserving_chunks(
    indices: Sequence[int], source_ids: np.ndarray, max_tokens: int,
) -> list[np.ndarray]:
    """Pack edge indices without splitting one parent's candidate set."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least two")
    by_source: dict[int, list[int]] = {}
    source_order: list[int] = []
    for index in indices:
        source = int(source_ids[int(index)])
        if source not in by_source:
            by_source[source] = []
            source_order.append(source)
        by_source[source].append(int(index))
    chunks: list[np.ndarray] = []
    current: list[int] = []
    for source in source_order:
        group = by_source[source]
        if current and len(current) + len(group) > max_tokens:
            chunks.append(np.asarray(current, dtype=np.int64))
            current = []
        if len(group) > max_tokens:
            for start in range(0, len(group), max_tokens):
                chunks.append(np.asarray(group[start : start + max_tokens], dtype=np.int64))
        else:
            current.extend(group)
    if current:
        chunks.append(np.asarray(current, dtype=np.int64))
    return chunks
