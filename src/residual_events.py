"""Learned, conservative residual edits for an existing lineage graph.

The baseline graph is authoritative.  A small calibrated model may propose an
edge replacement or an atomic second-daughter addition, but edits compete for
shared sources and targets and must pass overlap and topology guards.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.division_morphology import DivisionMorphologyModel


EDGE_FEATURES = (
    "fused_logit", "forward_logit", "reverse_logit", "agreement",
    "direction_disagreement", "target_rank", "source_rank", "distance_um",
    "embedding_similarity", "source_margin", "target_margin", "motion_residual",
    "is_baseline",
)

DIVISION_FEATURES = (
    "min_edge_probability", "edge_probability_gap", "min_fused_probability",
    "min_agreement", "min_embedding_similarity", "parent_distance_mean",
    "parent_distance_max", "parent_asymmetry", "sister_distance",
    "midpoint_offset", "opening_cosine", "future_divergence",
    "both_daughters_persist", "primary_is_baseline", "secondary_is_orphan",
)


def _probability(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return float(np.clip(result, 1e-7, 1.0 - 1e-7)) if np.isfinite(result) else 0.0


def _logit(value: object) -> float:
    probability = _probability(value)
    return math.log(probability / (1.0 - probability))


def _position(node: Mapping[str, object]) -> np.ndarray:
    return np.asarray(
        [float(node["z"]) * 1.625, float(node["y"]) * 0.40625,
         float(node["x"]) * 0.40625],
        dtype=np.float64,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 1e-8 else 0.0


@dataclass(frozen=True)
class ResidualEventModel:
    edge_model: DivisionMorphologyModel
    division_model: DivisionMorphologyModel
    edge_threshold: float = 0.95
    existing_edge_max: float = 0.35
    edge_margin: float = 0.35
    division_threshold: float = 0.90
    max_edit_fraction: float = 0.0015
    min_baseline_overlap: float = 0.998
    version: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "edge_model": self.edge_model.to_dict(),
            "division_model": self.division_model.to_dict(),
            "thresholds": {
                "edge_threshold": self.edge_threshold,
                "existing_edge_max": self.existing_edge_max,
                "edge_margin": self.edge_margin,
                "division_threshold": self.division_threshold,
                "max_edit_fraction": self.max_edit_fraction,
                "min_baseline_overlap": self.min_baseline_overlap,
            },
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ResidualEventModel":
        thresholds = dict(payload.get("thresholds", {}))
        return cls(
            edge_model=DivisionMorphologyModel.from_dict(payload["edge_model"]),
            division_model=DivisionMorphologyModel.from_dict(payload["division_model"]),
            version=int(payload.get("version", 1)),
            **{key: float(value) for key, value in thresholds.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "ResidualEventModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def prepare_candidate_context(
    candidates: Sequence[Mapping[str, object]],
) -> tuple[dict[int, float], dict[int, float]]:
    """Return the strongest fused probability for each source and target."""
    source_best: dict[int, float] = {}
    target_best: dict[int, float] = {}
    for candidate in candidates:
        source = int(candidate["source_id"])
        target = int(candidate["target_id"])
        probability = _probability(candidate.get("prob", candidate.get("fused_prob", 0.0)))
        source_best[source] = max(source_best.get(source, 0.0), probability)
        target_best[target] = max(target_best.get(target, 0.0), probability)
    return source_best, target_best


def edge_features(
    candidate: Mapping[str, object],
    *,
    baseline_pairs: set[tuple[int, int]],
    source_best: Mapping[int, float],
    target_best: Mapping[int, float],
    nodes: Mapping[int, Mapping[str, object]],
    predecessor: Mapping[int, int],
) -> dict[str, float]:
    source = int(candidate["source_id"])
    target = int(candidate["target_id"])
    fused = _probability(candidate.get("prob", candidate.get("fused_prob", 0.0)))
    forward = _probability(candidate.get("forward_prob", fused))
    reverse = _probability(candidate.get("reverse_prob", fused))
    motion_residual = 0.0
    previous = predecessor.get(source)
    if previous in nodes and source in nodes and target in nodes:
        old_velocity = _position(nodes[source]) - _position(nodes[previous])
        new_velocity = _position(nodes[target]) - _position(nodes[source])
        motion_residual = float(np.linalg.norm(new_velocity - old_velocity))
    return {
        "fused_logit": _logit(fused),
        "forward_logit": _logit(forward),
        "reverse_logit": _logit(reverse),
        "agreement": math.sqrt(forward * reverse),
        "direction_disagreement": abs(_logit(forward) - _logit(reverse)),
        "target_rank": float(max(int(candidate.get("rank", -1)), -1)),
        "source_rank": float(max(int(candidate.get("source_rank", -1)), -1)),
        "distance_um": float(candidate.get("distance_um", 0.0)),
        "embedding_similarity": float(candidate.get("embed_cos_sim", 0.0)),
        "source_margin": _logit(fused) - _logit(source_best.get(source, fused)),
        "target_margin": _logit(fused) - _logit(target_best.get(target, fused)),
        "motion_residual": motion_residual,
        "is_baseline": float((source, target) in baseline_pairs),
    }


def division_features(
    parent: int,
    first: Mapping[str, object],
    second: Mapping[str, object],
    *,
    edge_probabilities: Mapping[tuple[int, int], float],
    baseline_pairs: set[tuple[int, int]],
    successor: Mapping[int, int],
    predecessor: Mapping[int, int],
    nodes: Mapping[int, Mapping[str, object]],
) -> dict[str, float]:
    first_id, second_id = int(first["target_id"]), int(second["target_id"])
    parent_pos = _position(nodes[parent])
    first_pos, second_pos = _position(nodes[first_id]), _position(nodes[second_id])
    first_vector, second_vector = first_pos - parent_pos, second_pos - parent_pos
    first_distance = float(np.linalg.norm(first_vector))
    second_distance = float(np.linalg.norm(second_vector))
    distance_mean = max((first_distance + second_distance) / 2.0, 1e-6)
    sister_distance = float(np.linalg.norm(first_pos - second_pos))
    next_first, next_second = successor.get(first_id), successor.get(second_id)
    future_divergence = 0.0
    both_persist = float(next_first in nodes and next_second in nodes)
    if both_persist:
        future_divergence = float(
            np.linalg.norm(_position(nodes[next_first]) - _position(nodes[next_second]))
            - sister_distance
        )
    fused_first = _probability(first.get("prob", first.get("fused_prob", 0.0)))
    fused_second = _probability(second.get("prob", second.get("fused_prob", 0.0)))
    fwd_first = _probability(first.get("forward_prob", fused_first))
    fwd_second = _probability(second.get("forward_prob", fused_second))
    rev_first = _probability(first.get("reverse_prob", fused_first))
    rev_second = _probability(second.get("reverse_prob", fused_second))
    learned_first = edge_probabilities[(parent, first_id)]
    learned_second = edge_probabilities[(parent, second_id)]
    return {
        "min_edge_probability": min(learned_first, learned_second),
        "edge_probability_gap": abs(learned_first - learned_second),
        "min_fused_probability": min(fused_first, fused_second),
        "min_agreement": min(math.sqrt(fwd_first * rev_first), math.sqrt(fwd_second * rev_second)),
        "min_embedding_similarity": min(
            float(first.get("embed_cos_sim", 0.0)),
            float(second.get("embed_cos_sim", 0.0)),
        ),
        "parent_distance_mean": distance_mean,
        "parent_distance_max": max(first_distance, second_distance),
        "parent_asymmetry": abs(first_distance - second_distance) / distance_mean,
        "sister_distance": sister_distance,
        "midpoint_offset": float(np.linalg.norm((first_pos + second_pos) / 2.0 - parent_pos)),
        "opening_cosine": _cosine(first_vector, second_vector),
        "future_divergence": future_divergence,
        "both_daughters_persist": both_persist,
        "primary_is_baseline": float(
            (parent, first_id) in baseline_pairs or (parent, second_id) in baseline_pairs
        ),
        "secondary_is_orphan": float(
            first_id not in predecessor or second_id not in predecessor
        ),
    }


@dataclass(frozen=True)
class _Edit:
    kind: str
    confidence: float
    remove: frozenset[tuple[int, int]]
    add: frozenset[tuple[int, int]]
    resources: frozenset[tuple[str, int]]


@dataclass(frozen=True)
class ResidualResult:
    edges: tuple[tuple[int, int], ...]
    used_fallback: bool
    reason: str | None
    replacements: int
    divisions: int


def _valid_topology(
    pairs: set[tuple[int, int]], nodes: Mapping[int, Mapping[str, object]],
) -> tuple[int, int, int]:
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}
    invalid = 0
    for source, target in pairs:
        if (
            source == target or source not in nodes or target not in nodes
            or int(nodes[target]["t"]) != int(nodes[source]["t"]) + 1
        ):
            invalid += 1
        indegree[target] = indegree.get(target, 0) + 1
        outdegree[source] = outdegree.get(source, 0) + 1
    return max(indegree.values(), default=0), max(outdegree.values(), default=0), invalid


def optimize_residual_events(
    nodes: Mapping[int, Mapping[str, object]],
    baseline_edges: Sequence[Mapping[str, object] | tuple[int, int]],
    candidates: Sequence[Mapping[str, object]],
    model: ResidualEventModel,
) -> ResidualResult:
    """Apply globally conflict-free high-confidence edits to a frozen graph."""
    def pair(edge: Mapping[str, object] | tuple[int, int]) -> tuple[int, int]:
        if isinstance(edge, tuple):
            return int(edge[0]), int(edge[1])
        return int(edge["source_id"]), int(edge["target_id"])

    baseline = {pair(edge) for edge in baseline_edges}
    max_in, max_out, invalid = _valid_topology(baseline, nodes)
    if invalid or max_in > 1 or max_out > 2:
        return ResidualResult(tuple(sorted(baseline)), True, "invalid baseline topology", 0, 0)

    predecessor = {target: source for source, target in baseline}
    outgoing: dict[int, list[int]] = {}
    for source, target in baseline:
        outgoing.setdefault(source, []).append(target)
    editable_sources = {
        source for source, targets in outgoing.items() if len(targets) == 1
    }
    successor = {
        source: targets[0] for source, targets in outgoing.items() if len(targets) == 1
    }
    source_best, target_best = prepare_candidate_context(candidates)
    by_pair: dict[tuple[int, int], Mapping[str, object]] = {}
    for candidate in candidates:
        candidate_pair = int(candidate["source_id"]), int(candidate["target_id"])
        if (
            candidate_pair[0] in editable_sources
            and candidate_pair[0] in nodes and candidate_pair[1] in nodes
        ):
            current = by_pair.get(candidate_pair)
            if current is None or _probability(candidate.get("prob", 0.0)) > _probability(current.get("prob", 0.0)):
                by_pair[candidate_pair] = candidate
    candidate_rows = list(by_pair.values())
    edge_rows = {
        candidate_pair: edge_features(
            candidate, baseline_pairs=baseline, source_best=source_best,
            target_best=target_best, nodes=nodes, predecessor=predecessor,
        )
        for candidate_pair, candidate in by_pair.items()
    }
    edge_pairs = list(edge_rows)
    edge_scores = (
        model.edge_model.predict_proba(
            [edge_rows[candidate_pair] for candidate_pair in edge_pairs]
        )
        if edge_pairs else np.empty(0, dtype=np.float64)
    )
    edge_probabilities = dict(zip(edge_pairs, edge_scores.tolist(), strict=True))

    proposals: list[_Edit] = []
    division_proposals: list[tuple[int, int, dict[str, float]]] = []
    by_source: dict[int, list[Mapping[str, object]]] = {}
    for candidate in candidate_rows:
        by_source.setdefault(int(candidate["source_id"]), []).append(candidate)
    for source, targets in outgoing.items():
        if len(targets) != 1:
            continue
        old_target = targets[0]
        old_probability = edge_probabilities.get((source, old_target), 1.0)
        ranked = sorted(
            by_source.get(source, []),
            key=lambda row: edge_probabilities[(source, int(row["target_id"]))],
            reverse=True,
        )[:5]
        for candidate in ranked:
            new_target = int(candidate["target_id"])
            if new_target == old_target or new_target in predecessor:
                continue
            new_probability = edge_probabilities[(source, new_target)]
            if (
                new_probability >= model.edge_threshold
                and old_probability <= model.existing_edge_max
                and new_probability - old_probability >= model.edge_margin
            ):
                proposals.append(_Edit(
                    "replacement", new_probability - old_probability,
                    frozenset({(source, old_target)}), frozenset({(source, new_target)}),
                    frozenset({("source", source), ("target", old_target), ("target", new_target)}),
                ))

        primary = by_pair.get((source, old_target))
        if primary is None:
            continue
        for candidate in ranked:
            second_target = int(candidate["target_id"])
            if second_target == old_target or second_target in predecessor:
                continue
            features = division_features(
                source, primary, candidate, edge_probabilities=edge_probabilities,
                baseline_pairs=baseline, successor=successor, predecessor=predecessor,
                nodes=nodes,
            )
            division_proposals.append((source, second_target, features))

    division_scores = (
        model.division_model.predict_proba(
            [features for _source, _target, features in division_proposals]
        )
        if division_proposals else np.empty(0, dtype=np.float64)
    )
    for (source, second_target, _features), probability in zip(
        division_proposals, division_scores.tolist(), strict=True
    ):
        if probability >= model.division_threshold:
            proposals.append(_Edit(
                "division", probability, frozenset(),
                frozenset({(source, second_target)}),
                frozenset({("source", source), ("target", second_target)}),
            ))

    selected: list[_Edit] = []
    used_resources: set[tuple[str, int]] = set()
    edit_budget = max(1, int(math.ceil(model.max_edit_fraction * max(len(baseline), 1))))
    for proposal in sorted(proposals, key=lambda item: item.confidence, reverse=True):
        if len(selected) >= edit_budget or used_resources.intersection(proposal.resources):
            continue
        selected.append(proposal)
        used_resources.update(proposal.resources)

    output = set(baseline)
    for edit in selected:
        output.difference_update(edit.remove)
        output.update(edit.add)
    overlap = len(output.intersection(baseline)) / max(len(baseline), 1)
    max_in, max_out, invalid = _valid_topology(output, nodes)
    reason = None
    if invalid or max_in > 1 or max_out > 2:
        reason = "residual topology guard failed"
    elif overlap < model.min_baseline_overlap:
        reason = f"baseline overlap {overlap:.6f} below guard"
    if reason:
        return ResidualResult(tuple(sorted(baseline)), True, reason, 0, 0)
    return ResidualResult(
        tuple(sorted(output)), False, None,
        sum(edit.kind == "replacement" for edit in selected),
        sum(edit.kind == "division" for edit in selected),
    )
