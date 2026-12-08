"""Conservative higher-order optimization over exported temporal candidates.

The detector/ILP graph is treated as a strong prior, not discarded. Candidate
continuations may replace weak prior links only when their joint utility wins by
a configured margin. Division hypotheses are atomic two-child events and use
multi-frame trajectory evidence before they are allowed to modify the graph.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class RichLineageConfig:
    max_candidate_distance_um: float = 12.0
    max_target_rank: int = 2
    max_source_rank: int = 3
    baseline_bonus: float = 3.25
    replacement_margin: float = 1.25
    min_baseline_overlap: float = 0.94
    max_baseline_sanitize_fraction: float = 0.01
    division_parent_max_um: float = 9.9
    division_sister_max_um: float = 12.0
    division_max_asymmetry: float = 1.75
    division_context_frames: int = 5
    division_min_future_steps: int = 1
    division_min_divergence_um: float = 0.5
    division_min_support: float = 5.4
    division_morphology_weight: float = 0.0
    max_division_fraction: float = 0.00012
    max_divisions_per_frame: int = 2


@dataclass(frozen=True)
class RichCandidate:
    source_id: int
    target_id: int
    target_rank: int
    source_rank: int
    fused_prob: float
    forward_prob: float
    reverse_prob: float
    embedding_similarity: float
    distance_um: float
    utility: float = 0.0


@dataclass
class RichOptimizationResult:
    edges: list[dict[str, object]]
    used_fallback: bool
    fallback_reason: str | None
    stats: dict[str, int | float | str]


def _position_um(node: Mapping[str, object]) -> np.ndarray:
    return np.asarray(
        [float(node["z"]) * 1.625, float(node["y"]) * 0.40625, float(node["x"]) * 0.40625],
        dtype=np.float32,
    )


def _edge_probability(edge: Mapping[str, object]) -> float:
    value = edge.get("edge_prob")
    try:
        result = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        result = 0.0
    return result if np.isfinite(result) else 0.0


def _edge_distance(
    edge: Mapping[str, object], nodes: Mapping[int, Mapping[str, object]],
) -> float:
    value = edge.get("distance_um")
    try:
        distance = float(value) if value is not None else float("nan")
    except (TypeError, ValueError):
        distance = float("nan")
    if np.isfinite(distance):
        return distance
    return float(np.linalg.norm(
        _position_um(nodes[int(edge["source_id"])])
        - _position_um(nodes[int(edge["target_id"])])
    ))


def sanitize_baseline_edges(
    nodes: Mapping[int, Mapping[str, object]],
    edges: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], int]:
    """Return a consecutive-frame, one-parent, one-child continuation prior.

    Existing forks are not trusted blindly. They are reduced to their strongest
    continuation and may be reconstructed later as evidence-backed atomic events.
    """
    valid: list[dict[str, object]] = []
    for raw in edges:
        source_id, target_id = int(raw["source_id"]), int(raw["target_id"])
        if source_id == target_id or source_id not in nodes or target_id not in nodes:
            continue
        if int(nodes[target_id]["t"]) != int(nodes[source_id]["t"]) + 1:
            continue
        edge = dict(raw)
        edge["source_id"], edge["target_id"] = source_id, target_id
        edge["distance_um"] = _edge_distance(edge, nodes)
        valid.append(edge)

    # Resolve parent conflicts first, then source conflicts. Stable ids make the
    # result deterministic when probability and distance are identical.
    def rank(edge: Mapping[str, object]) -> tuple[float, float, int, int]:
        return (
            _edge_probability(edge),
            -float(edge["distance_um"]),
            -int(edge["source_id"]),
            -int(edge["target_id"]),
        )

    best_target: dict[int, dict[str, object]] = {}
    for edge in valid:
        target = int(edge["target_id"])
        if target not in best_target or rank(edge) > rank(best_target[target]):
            best_target[target] = edge
    best_source: dict[int, dict[str, object]] = {}
    for edge in best_target.values():
        source = int(edge["source_id"])
        if source not in best_source or rank(edge) > rank(best_source[source]):
            best_source[source] = edge
    result = sorted(
        best_source.values(), key=lambda edge: (int(edge["source_id"]), int(edge["target_id"]))
    )
    return result, len(valid) - len(result)


def load_rich_candidates(
    path: str | Path,
    nodes: Mapping[int, Mapping[str, object]],
    config: RichLineageConfig = RichLineageConfig(),
) -> list[RichCandidate]:
    """Stream and prune one movie's candidate CSV before allocating objects."""
    result: list[RichCandidate] = []
    positions = {node_id: _position_um(node) for node_id, node in nodes.items()}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source_id, target_id = int(row["source_id"]), int(row["target_id"])
            if source_id not in nodes or target_id not in nodes:
                continue
            if int(nodes[target_id]["t"]) != int(nodes[source_id]["t"]) + 1:
                continue
            target_rank = int(row.get("rank", -1))
            source_rank = int(row.get("source_rank", -1))
            if not (
                0 <= target_rank < config.max_target_rank
                or 0 <= source_rank < config.max_source_rank
            ):
                continue
            raw_distance = row.get("distance_um")
            distance = float(raw_distance) if raw_distance not in (None, "") else float(
                np.linalg.norm(positions[source_id] - positions[target_id])
            )
            if distance > config.max_candidate_distance_um:
                continue
            fused = float(row.get("prob", 0.0))
            forward = float(row.get("forward_prob", fused))
            reverse = float(row.get("reverse_prob", fused))
            similarity = float(row.get("embed_cos_sim", 0.0))
            result.append(RichCandidate(
                source_id=source_id,
                target_id=target_id,
                target_rank=target_rank,
                source_rank=source_rank,
                fused_prob=fused,
                forward_prob=forward,
                reverse_prob=reverse,
                embedding_similarity=similarity,
                distance_um=distance,
            ))
    return result


def score_candidates(
    candidates: Sequence[RichCandidate],
    baseline_pairs: set[tuple[int, int]],
    nodes: Mapping[int, Mapping[str, object]],
    baseline_edges: Sequence[Mapping[str, object]],
    config: RichLineageConfig = RichLineageConfig(),
) -> list[RichCandidate]:
    """Attach a calibrated ranking utility to sparse candidate edges."""
    predecessor = {int(edge["target_id"]): int(edge["source_id"]) for edge in baseline_edges}
    positions = {node_id: _position_um(node) for node_id, node in nodes.items()}

    best_target: dict[int, float] = {}
    best_source: dict[int, float] = {}
    for candidate in candidates:
        best_target[candidate.target_id] = max(
            best_target.get(candidate.target_id, 1e-8), candidate.fused_prob,
        )
        best_source[candidate.source_id] = max(
            best_source.get(candidate.source_id, 1e-8), candidate.fused_prob,
        )

    scored: list[RichCandidate] = []
    for candidate in candidates:
        probability = max(candidate.fused_prob, 1e-8)
        relative_target = np.log(probability / max(best_target[candidate.target_id], 1e-8))
        relative_source = np.log(probability / max(best_source[candidate.source_id], 1e-8))
        bidirectional = np.sqrt(max(candidate.forward_prob, 0.0) * max(candidate.reverse_prob, 0.0))
        rank_support = (
            1.0 / (1.0 + max(candidate.target_rank, 0))
            + 0.65 / (1.0 + max(candidate.source_rank, 0))
        )
        embedding_support = np.clip((candidate.embedding_similarity - 0.55) / 0.35, -1.0, 1.0)
        motion_penalty = 0.0
        previous = predecessor.get(candidate.source_id)
        if previous is not None:
            old_velocity = positions[candidate.source_id] - positions[previous]
            new_velocity = positions[candidate.target_id] - positions[candidate.source_id]
            motion_penalty = min(float(np.linalg.norm(new_velocity - old_velocity)) / 6.0, 2.0)
        utility = (
            2.25
            + 0.75 * rank_support
            + 0.35 * np.log1p(20.0 * bidirectional)
            + 0.45 * float(embedding_support)
            + 0.30 * float(relative_target)
            + 0.20 * float(relative_source)
            - 0.055 * candidate.distance_um
            - 0.35 * motion_penalty
            + (config.baseline_bonus if (candidate.source_id, candidate.target_id) in baseline_pairs else 0.0)
        )
        scored.append(RichCandidate(**{
            **candidate.__dict__, "utility": float(utility),
        }))
    return scored


def _trace_positions(
    start: int,
    successor: Mapping[int, int],
    positions: Mapping[int, np.ndarray],
    frames: int,
) -> list[np.ndarray]:
    path = [positions[start]]
    current = start
    for _ in range(max(0, frames - 1)):
        current = successor.get(current, -1)
        if current < 0 or current not in positions:
            break
        path.append(positions[current])
    return path


def _division_support(
    parent: int,
    edge_a: RichCandidate,
    edge_b: RichCandidate,
    successor: Mapping[int, int],
    positions: Mapping[int, np.ndarray],
    config: RichLineageConfig,
) -> tuple[float, float, int] | None:
    if max(edge_a.distance_um, edge_b.distance_um) > config.division_parent_max_um:
        return None
    mean_distance = max((edge_a.distance_um + edge_b.distance_um) / 2.0, 1e-6)
    asymmetry = abs(edge_a.distance_um - edge_b.distance_um) / mean_distance
    if asymmetry > config.division_max_asymmetry:
        return None
    sister_distance = float(np.linalg.norm(
        positions[edge_a.target_id] - positions[edge_b.target_id]
    ))
    if sister_distance > config.division_sister_max_um:
        return None

    path_a = _trace_positions(
        edge_a.target_id, successor, positions, config.division_context_frames,
    )
    path_b = _trace_positions(
        edge_b.target_id, successor, positions, config.division_context_frames,
    )
    future_steps = min(len(path_a), len(path_b)) - 1
    if future_steps < config.division_min_future_steps:
        return None
    future_distances = [
        float(np.linalg.norm(path_a[index] - path_b[index]))
        for index in range(1, future_steps + 1)
    ]
    divergence = max(future_distances) - sister_distance
    if divergence < config.division_min_divergence_um:
        return None

    min_prob = min(edge_a.fused_prob, edge_b.fused_prob)
    min_agreement = min(
        np.sqrt(max(edge_a.forward_prob, 0.0) * max(edge_a.reverse_prob, 0.0)),
        np.sqrt(max(edge_b.forward_prob, 0.0) * max(edge_b.reverse_prob, 0.0)),
    )
    embedding = min(edge_a.embedding_similarity, edge_b.embedding_similarity)
    support = (
        1.35 * min(edge_a.utility, edge_b.utility)
        + 0.55 * np.log1p(30.0 * min_prob)
        + 0.45 * np.log1p(30.0 * min_agreement)
        + 0.80 * np.clip((embedding - 0.60) / 0.30, -1.0, 1.0)
        + 0.30 * min(divergence / 3.0, 2.0)
        - 0.65 * asymmetry
        - 0.04 * sister_distance
    )
    return float(support), float(divergence), future_steps


def optimize_rich_graph(
    nodes: Mapping[int, Mapping[str, object]],
    baseline_edges: Sequence[Mapping[str, object]],
    candidates: Sequence[RichCandidate],
    config: RichLineageConfig = RichLineageConfig(),
    division_parent_scores: Mapping[int, float] | None = None,
) -> RichOptimizationResult:
    """Optimize continuations and atomic divisions with guarded fallback."""
    prior, dropped_prior = sanitize_baseline_edges(nodes, baseline_edges)
    if not prior:
        return RichOptimizationResult(list(map(dict, baseline_edges)), True, "empty baseline prior", {})
    sanitize_fraction = dropped_prior / max(len(baseline_edges), 1)
    if sanitize_fraction > config.max_baseline_sanitize_fraction:
        return RichOptimizationResult(
            list(map(dict, baseline_edges)), True,
            f"baseline sanitize fraction {sanitize_fraction:.4f} above guard",
            {"baseline_sanitize_fraction": sanitize_fraction},
        )
    prior_pairs = {(int(edge["source_id"]), int(edge["target_id"])) for edge in prior}
    scored = score_candidates(candidates, prior_pairs, nodes, prior, config)
    by_pair = {(edge.source_id, edge.target_id): edge for edge in scored}

    # Ensure every prior edge participates even when it was outside the cache gate.
    for edge in prior:
        pair = (int(edge["source_id"]), int(edge["target_id"]))
        if pair not in by_pair:
            by_pair[pair] = RichCandidate(
                source_id=pair[0], target_id=pair[1], target_rank=-1, source_rank=-1,
                fused_prob=_edge_probability(edge), forward_prob=_edge_probability(edge),
                reverse_prob=_edge_probability(edge), embedding_similarity=0.0,
                distance_um=float(edge["distance_um"]), utility=config.baseline_bonus + 1.0,
            )

    selected_source: dict[int, RichCandidate] = {
        source: by_pair[(source, target)] for source, target in prior_pairs
    }
    selected_target: dict[int, RichCandidate] = {
        edge.target_id: edge for edge in selected_source.values()
    }
    replacements = 0
    for candidate in sorted(by_pair.values(), key=lambda edge: edge.utility, reverse=True):
        if (candidate.source_id, candidate.target_id) in prior_pairs:
            continue
        displaced = {
            id(edge): edge for edge in (
                selected_source.get(candidate.source_id), selected_target.get(candidate.target_id),
            ) if edge is not None
        }
        gain = candidate.utility - sum(edge.utility for edge in displaced.values())
        if gain <= config.replacement_margin:
            continue
        for edge in displaced.values():
            selected_source.pop(edge.source_id, None)
            selected_target.pop(edge.target_id, None)
        selected_source[candidate.source_id] = candidate
        selected_target[candidate.target_id] = candidate
        replacements += 1

    # Division events are evaluated against the globally selected continuation
    # graph so future trajectories and target opportunity costs are coherent.
    successor = {source: edge.target_id for source, edge in selected_source.items()}
    positions = {node_id: _position_um(node) for node_id, node in nodes.items()}
    by_source: dict[int, list[RichCandidate]] = {}
    for candidate in by_pair.values():
        by_source.setdefault(candidate.source_id, []).append(candidate)
    proposals: list[tuple[float, int, RichCandidate, RichCandidate, float, int]] = []
    for parent, outgoing in by_source.items():
        ranked = sorted(outgoing, key=lambda edge: edge.utility, reverse=True)[:5]
        for index, edge_a in enumerate(ranked):
            for edge_b in ranked[index + 1:]:
                support = _division_support(
                    parent, edge_a, edge_b, successor, positions, config,
                )
                if support is None:
                    continue
                support_value, divergence, future_steps = support
                if division_parent_scores is not None:
                    parent_score = float(division_parent_scores.get(parent, 0.5))
                    parent_evidence = float(np.clip((parent_score - 0.5) / 0.25, -2.0, 2.0))
                    support_value += config.division_morphology_weight * parent_evidence
                if support_value >= config.division_min_support:
                    proposals.append((
                        support_value, parent, edge_a, edge_b, divergence, future_steps,
                    ))

    divisions = 0
    division_frames: dict[int, int] = {}
    used_division_children: set[int] = set()
    max_divisions = max(1, int(round(len(nodes) * config.max_division_fraction)))
    for support, parent, edge_a, edge_b, _divergence, _future_steps in sorted(
        proposals, key=lambda item: item[0], reverse=True,
    ):
        if divisions >= max_divisions or parent not in nodes:
            break
        frame = int(nodes[parent]["t"])
        if division_frames.get(frame, 0) >= config.max_divisions_per_frame:
            continue
        children = {edge_a.target_id, edge_b.target_id}
        if len(children) != 2 or children.intersection(used_division_children):
            continue
        conflicts = {
            id(edge): edge for edge in (
                selected_source.get(parent),
                selected_target.get(edge_a.target_id),
                selected_target.get(edge_b.target_id),
            ) if edge is not None
        }
        event_gain = edge_a.utility + edge_b.utility - sum(
            edge.utility for edge in conflicts.values()
        )
        if event_gain + 0.25 * (support - config.division_min_support) <= 0.0:
            continue
        for edge in conflicts.values():
            selected_source.pop(edge.source_id, None)
            selected_target.pop(edge.target_id, None)
        # Keep the first edge in the continuation map and append the second
        # separately; target occupancy still remains globally unique.
        selected_source[parent] = edge_a
        selected_target[edge_a.target_id] = edge_a
        selected_target[edge_b.target_id] = edge_b
        used_division_children.update(children)
        divisions += 1
        division_frames[frame] = division_frames.get(frame, 0) + 1

    selected = list(selected_source.values())
    selected.extend(
        edge for edge in selected_target.values()
        if edge.source_id in selected_source
        and edge.target_id != selected_source[edge.source_id].target_id
    )
    selected_pairs = {(edge.source_id, edge.target_id) for edge in selected}
    overlap = len(selected_pairs.intersection(prior_pairs)) / max(len(prior_pairs), 1)
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}
    for source, target in selected_pairs:
        outdegree[source] = outdegree.get(source, 0) + 1
        indegree[target] = indegree.get(target, 0) + 1
    reason = None
    if max(indegree.values(), default=0) > 1 or max(outdegree.values(), default=0) > 2:
        reason = "degree constraint violation"
    elif overlap < config.min_baseline_overlap:
        reason = f"baseline overlap {overlap:.4f} below guard"
    if reason:
        return RichOptimizationResult(
            list(map(dict, baseline_edges)), True, reason,
            {"baseline_overlap": overlap, "candidate_edges": len(candidates)},
        )

    output = [
        {
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "edge_prob": edge.fused_prob,
            "distance_um": edge.distance_um,
            "rich_utility": edge.utility,
        }
        for edge in sorted(selected, key=lambda item: (item.source_id, item.target_id))
    ]
    return RichOptimizationResult(output, False, None, {
        "candidate_edges": len(candidates),
        "scored_edges": len(by_pair),
        "baseline_continuations": len(prior),
        "baseline_edges_removed_during_sanitize": dropped_prior,
        "baseline_sanitize_fraction": sanitize_fraction,
        "continuation_replacements": replacements,
        "division_proposals": len(proposals),
        "selected_divisions": divisions,
        "morphology_scored_parents": len(division_parent_scores or {}),
        "baseline_overlap": overlap,
    })


def optimize_from_cache(
    nodes: Mapping[int, Mapping[str, object]],
    baseline_edges: Sequence[Mapping[str, object]],
    candidate_csv: str | Path,
    config: RichLineageConfig = RichLineageConfig(),
    division_parent_scores: Mapping[int, float] | None = None,
) -> RichOptimizationResult:
    candidates = load_rich_candidates(candidate_csv, nodes, config)
    return optimize_rich_graph(
        nodes, baseline_edges, candidates, config, division_parent_scores,
    )


def candidate_division_parents(
    candidates: Sequence[RichCandidate],
    nodes: Mapping[int, Mapping[str, object]] | None = None,
    baseline_edges: Sequence[Mapping[str, object]] | None = None,
    config: RichLineageConfig = RichLineageConfig(),
) -> list[int]:
    """Return sources with a plausible two-child event.

    With graph context this applies the same geometry and future-trajectory gate
    as the optimizer before any image crops are read. The context-free form is
    retained for lightweight callers and tests.
    """
    by_source: dict[int, list[RichCandidate]] = {}
    for candidate in candidates:
        by_source.setdefault(candidate.source_id, []).append(candidate)
    if nodes is None or baseline_edges is None:
        return sorted({
            source for source, outgoing in by_source.items()
            if len({edge.target_id for edge in outgoing}) >= 2
        })
    prior, _ = sanitize_baseline_edges(nodes, baseline_edges)
    successor = {int(edge["source_id"]): int(edge["target_id"]) for edge in prior}
    positions = {node_id: _position_um(node) for node_id, node in nodes.items()}
    plausible: list[int] = []
    for parent, outgoing in by_source.items():
        ranked = sorted(
            outgoing,
            key=lambda edge: (edge.fused_prob, -edge.distance_um),
            reverse=True,
        )[:5]
        found = False
        for index, edge_a in enumerate(ranked):
            for edge_b in ranked[index + 1:]:
                if _division_support(parent, edge_a, edge_b, successor, positions, config) is not None:
                    found = True
                    break
            if found:
                break
        if found:
            plausible.append(parent)
    return sorted(plausible)


def validate_lineage_edges(
    nodes: Mapping[int, Mapping[str, object]], edges: Iterable[Mapping[str, object]],
) -> tuple[int, int, int]:
    """Return max in-degree, max out-degree, and invalid temporal-edge count."""
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}
    invalid = 0
    for edge in edges:
        source, target = int(edge["source_id"]), int(edge["target_id"])
        if (
            source == target or source not in nodes or target not in nodes
            or int(nodes[target]["t"]) != int(nodes[source]["t"]) + 1
        ):
            invalid += 1
        outdegree[source] = outdegree.get(source, 0) + 1
        indegree[target] = indegree.get(target, 0) + 1
    return max(indegree.values(), default=0), max(outdegree.values(), default=0), invalid
