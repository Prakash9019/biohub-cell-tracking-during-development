"""Candidate-path consistency for conservative temporal edge reranking.

Unlike baseline-following motion features, this scorer evaluates every edge
against all available predecessor and successor candidates.  A quiet parental
normalization accounts for births, while compatible two-step paths reward
edges that belong to a smooth local tracklet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.graph_residual_optimizer import edge_utilities
from src.temporal_candidates import TemporalCandidateStore


@dataclass(frozen=True)
class TrackletConsistencyConfig:
    motion_scale_um: float = 6.0
    quiet_logit: float = 0.0
    base_weight: float = 0.60
    tracklet_weight: float = 0.25
    competition_weight: float = 0.15


def _offsets(node_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]
    positions = np.searchsorted(sorted_ids, values)
    valid = positions < len(sorted_ids)
    valid_indices = np.flatnonzero(valid)
    valid[valid_indices] &= sorted_ids[positions[valid_indices]] == values[valid_indices]
    result = np.full(len(values), -1, dtype=np.int64)
    result[valid] = order[positions[valid]]
    if np.any(result < 0):
        raise ValueError("candidate edge references an unknown node")
    return result


def _quiet_group_probability(
    logits: np.ndarray,
    group_ids: np.ndarray,
    quiet_logit: float,
) -> np.ndarray:
    """Softmax candidates within a group while retaining no-assignment mass."""
    result = np.zeros(len(logits), dtype=np.float32)
    order = np.argsort(group_ids, kind="stable")
    sorted_groups = group_ids[order]
    boundaries = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1], True])
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        take = order[start:stop]
        group_logits = logits[take]
        anchor = max(float(np.max(group_logits)), quiet_logit)
        numerator = np.exp(group_logits - anchor)
        denominator = float(np.exp(quiet_logit - anchor) + numerator.sum())
        result[take] = numerator / max(denominator, 1e-8)
    return result


def residual_only_scores(
    base_scores: Sequence[float],
    tracklet_scores: Sequence[float],
    source_ids: Sequence[int],
    second_touch: Sequence[bool],
) -> np.ndarray:
    """Limit tracklet reranking to source groups touched by residual nodes."""
    base = np.asarray(base_scores, dtype=np.float32)
    tracklet = np.asarray(tracklet_scores, dtype=np.float32)
    sources = np.asarray(source_ids, dtype=np.int64)
    touches = np.asarray(second_touch, dtype=bool)
    if not (base.shape == tracklet.shape == sources.shape == touches.shape):
        raise ValueError("residual score inputs must have identical shapes")
    residual_sources = np.unique(sources[touches])
    activate = np.isin(sources, residual_sources)
    return np.where(activate, tracklet, base).astype(np.float32)


def tracklet_consistency_scores(
    store: TemporalCandidateStore,
    association_logits: Sequence[float],
    baseline_pairs: Sequence[tuple[int, int]],
    config: TrackletConsistencyConfig = TrackletConsistencyConfig(),
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return fixed-weight edge scores and their auditable components."""
    store.validate()
    logits = np.asarray(association_logits, dtype=np.float32)
    if logits.shape != store.fused_prob.shape:
        raise ValueError("association logits must align with candidate edges")
    if not np.isclose(
        config.base_weight + config.tracklet_weight + config.competition_weight,
        1.0,
    ):
        raise ValueError("tracklet score weights must sum to one")

    base = edge_utilities(store, logits, baseline_pairs).astype(np.float32)
    source_offsets = _offsets(store.node_ids, store.edge_source_ids)
    target_offsets = _offsets(store.node_ids, store.edge_target_ids)
    positions = np.asarray(store.coords_um, dtype=np.float32)
    displacement = positions[target_offsets] - positions[source_offsets]

    by_source: dict[int, list[int]] = {}
    by_target: dict[int, list[int]] = {}
    for index, (source, target) in enumerate(zip(
        store.edge_source_ids, store.edge_target_ids, strict=True,
    )):
        by_source.setdefault(int(source), []).append(index)
        by_target.setdefault(int(target), []).append(index)

    past_support = np.full(len(logits), 0.5, dtype=np.float32)
    future_support = np.full(len(logits), 0.5, dtype=np.float32)
    has_past = np.zeros(len(logits), dtype=bool)
    has_future = np.zeros(len(logits), dtype=bool)
    motion_scale = max(float(config.motion_scale_um), 1e-6)
    for index, (source, target) in enumerate(zip(
        store.edge_source_ids, store.edge_target_ids, strict=True,
    )):
        previous = by_target.get(int(source), ())
        if previous:
            candidates = np.asarray(previous, dtype=np.int64)
            compatibility = np.exp(
                -np.linalg.norm(displacement[index] - displacement[candidates], axis=1)
                / motion_scale
            )
            past_support[index] = float(np.max(base[candidates] * compatibility))
            has_past[index] = True
        following = by_source.get(int(target), ())
        if following:
            candidates = np.asarray(following, dtype=np.int64)
            compatibility = np.exp(
                -np.linalg.norm(displacement[candidates] - displacement[index], axis=1)
                / motion_scale
            )
            future_support[index] = float(np.max(base[candidates] * compatibility))
            has_future[index] = True

    tracklet = np.sqrt(np.clip(past_support * future_support, 0.0, 1.0))
    source_probability = _quiet_group_probability(
        logits, np.asarray(store.edge_source_ids, dtype=np.int64), config.quiet_logit,
    )
    parent_probability = _quiet_group_probability(
        logits, np.asarray(store.edge_target_ids, dtype=np.int64), config.quiet_logit,
    )
    competition = np.sqrt(np.clip(source_probability * parent_probability, 0.0, 1.0))
    score = (
        config.base_weight * base
        + config.tracklet_weight * tracklet
        + config.competition_weight * competition
    ).astype(np.float32)
    return score, {
        "base": base,
        "tracklet": tracklet,
        "past_support": past_support,
        "future_support": future_support,
        "has_past": has_past,
        "has_future": has_future,
        "source_probability": source_probability,
        "parent_probability": parent_probability,
        "competition": competition,
    }
