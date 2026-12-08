"""Division-aware global optimization over sparse temporal candidates.

Unlike a strict 1:1 relink, a parent chooses one event: no child, one-child
continuation, or a two-child division. Children can belong to at most one
event. The resulting graph therefore has in-degree <= 1 and out-degree <= 2
by construction, without post-hoc topology repair.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Node:
    node_id: int
    frame: int
    position_um: tuple[float, float, float]
    embedding: np.ndarray | None = field(default=None, compare=False, repr=False)
    detector_score: float = 1.0


@dataclass(frozen=True)
class EdgeCandidate:
    source_id: int
    target_id: int
    score: float
    probability: float
    distance_um: float
    embedding_similarity: float | None = None


@dataclass(frozen=True)
class DivisionHypothesis:
    parent_id: int
    child_a_id: int
    child_b_id: int
    score: float
    edge_a: EdgeCandidate
    edge_b: EdgeCandidate

    @property
    def target_ids(self) -> tuple[int, int]:
        return self.child_a_id, self.child_b_id


@dataclass(frozen=True)
class LineageConfig:
    max_children_considered: int = 5
    max_parent_distance_um: float = 13.5
    max_sister_distance_um: float = 20.5
    max_distance_asymmetry: float = 0.75
    min_divergence_um: float = 2.0
    require_future_divergence: bool = True
    division_bias: float = -1.25
    symmetry_weight: float = 0.50
    divergence_weight: float = 0.20
    embedding_weight: float = 0.25
    min_event_score: float = 0.0
    solver_time_limit_seconds: float = 120.0
    max_division_fraction: float = 0.01
    min_edge_retention_fraction: float = 0.80


@dataclass(frozen=True)
class TwoPassConfig:
    lock_score: float = 2.0
    lock_margin: float = 0.65
    division_ambiguity_score: float = 0.35


@dataclass(frozen=True)
class _Event:
    source_id: int
    target_ids: tuple[int, ...]
    score: float
    edges: tuple[EdgeCandidate, ...]
    division: DivisionHypothesis | None = None


@dataclass
class OptimizationResult:
    edges: list[EdgeCandidate]
    divisions: list[DivisionHypothesis]
    objective: float
    backend: str
    used_fallback: bool = False
    fallback_reason: str | None = None


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-8 else None


def build_division_hypotheses(
    nodes: Mapping[int, Node],
    edges: Sequence[EdgeCandidate],
    config: LineageConfig = LineageConfig(),
) -> list[DivisionHypothesis]:
    """Enumerate a bounded set of biologically plausible daughter pairs."""
    by_parent: dict[int, list[EdgeCandidate]] = {}
    outgoing: dict[int, list[EdgeCandidate]] = {}
    for edge in edges:
        by_parent.setdefault(edge.source_id, []).append(edge)
        outgoing.setdefault(edge.source_id, []).append(edge)

    best_future: dict[int, EdgeCandidate] = {
        source_id: max(candidates, key=lambda item: item.score)
        for source_id, candidates in outgoing.items()
    }
    hypotheses: list[DivisionHypothesis] = []
    for parent_id, candidates in by_parent.items():
        parent = nodes[parent_id]
        ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
        ranked = [edge for edge in ranked if edge.distance_um <= config.max_parent_distance_um]
        ranked = ranked[: config.max_children_considered]
        for i, edge_a in enumerate(ranked):
            for edge_b in ranked[i + 1 :]:
                child_a, child_b = nodes[edge_a.target_id], nodes[edge_b.target_id]
                sister_distance = float(np.linalg.norm(
                    np.asarray(child_a.position_um) - np.asarray(child_b.position_um)
                ))
                if sister_distance > config.max_sister_distance_um:
                    continue
                mean_distance = max((edge_a.distance_um + edge_b.distance_um) / 2.0, 1e-6)
                asymmetry = abs(edge_a.distance_um - edge_b.distance_um) / mean_distance
                if asymmetry > config.max_distance_asymmetry:
                    continue

                divergence = None
                future_a = best_future.get(child_a.node_id)
                future_b = best_future.get(child_b.node_id)
                if future_a is not None and future_b is not None:
                    next_a = nodes[future_a.target_id]
                    next_b = nodes[future_b.target_id]
                    next_distance = float(np.linalg.norm(
                        np.asarray(next_a.position_um) - np.asarray(next_b.position_um)
                    ))
                    divergence = next_distance - sister_distance
                if config.require_future_divergence and (
                    divergence is None or divergence < config.min_divergence_um
                ):
                    continue

                embedding_values = [
                    value for value in (
                        edge_a.embedding_similarity,
                        edge_b.embedding_similarity,
                        _cosine(parent.embedding, child_a.embedding),
                        _cosine(parent.embedding, child_b.embedding),
                    ) if value is not None
                ]
                embedding_support = float(np.mean(embedding_values)) if embedding_values else 0.0
                score = (
                    edge_a.score + edge_b.score + config.division_bias
                    - config.symmetry_weight * asymmetry
                    + config.divergence_weight * max(0.0, divergence or 0.0)
                    + config.embedding_weight * embedding_support
                )
                hypotheses.append(DivisionHypothesis(
                    parent_id=parent_id,
                    child_a_id=edge_a.target_id,
                    child_b_id=edge_b.target_id,
                    score=score,
                    edge_a=edge_a,
                    edge_b=edge_b,
                ))
    return hypotheses


def _events(
    edges: Sequence[EdgeCandidate],
    divisions: Sequence[DivisionHypothesis],
    min_score: float,
) -> list[_Event]:
    result = [
        _Event(edge.source_id, (edge.target_id,), edge.score, (edge,))
        for edge in edges if edge.score >= min_score
    ]
    result.extend(
        _Event(div.parent_id, div.target_ids, div.score, (div.edge_a, div.edge_b), div)
        for div in divisions if div.score >= min_score
    )
    return result


def _conflicts(a: _Event, b: _Event) -> bool:
    return a.source_id == b.source_id or bool(set(a.target_ids).intersection(b.target_ids))


def _solve_exact(events: Sequence[_Event]) -> tuple[list[int], float]:
    """Small-instance exact solver used by tests and smoke validation."""
    order = sorted(range(len(events)), key=lambda i: events[i].score, reverse=True)
    suffix = np.cumsum([max(0.0, events[i].score) for i in reversed(order)])[::-1]
    best_score = 0.0
    best: list[int] = []

    def visit(pos: int, selected: list[int], used_sources: set[int], used_targets: set[int], score: float) -> None:
        nonlocal best_score, best
        if pos == len(order):
            if score > best_score:
                best_score, best = score, list(selected)
            return
        if score + float(suffix[pos]) <= best_score + 1e-12:
            return
        event_index = order[pos]
        event = events[event_index]
        if event.source_id not in used_sources and not used_targets.intersection(event.target_ids):
            selected.append(event_index)
            visit(
                pos + 1, selected,
                used_sources | {event.source_id},
                used_targets | set(event.target_ids),
                score + event.score,
            )
            selected.pop()
        visit(pos + 1, selected, used_sources, used_targets, score)

    visit(0, [], set(), set(), 0.0)
    return best, best_score


def _solve_greedy(events: Sequence[_Event]) -> tuple[list[int], float]:
    selected: list[int] = []
    used_sources: set[int] = set()
    used_targets: set[int] = set()
    order = sorted(
        range(len(events)),
        key=lambda i: (events[i].score / len(events[i].target_ids), events[i].score),
        reverse=True,
    )
    for index in order:
        event = events[index]
        if event.score <= 0.0 or event.source_id in used_sources or used_targets.intersection(event.target_ids):
            continue
        selected.append(index)
        used_sources.add(event.source_id)
        used_targets.update(event.target_ids)
    return selected, sum(events[index].score for index in selected)


def _solve_milp(events: Sequence[_Event], time_limit: float) -> tuple[list[int], float]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    source_ids = sorted({event.source_id for event in events})
    target_ids = sorted({target for event in events for target in event.target_ids})
    source_row = {node_id: i for i, node_id in enumerate(source_ids)}
    target_row = {node_id: len(source_ids) + i for i, node_id in enumerate(target_ids)}
    rows: list[int] = []
    cols: list[int] = []
    for col, event in enumerate(events):
        rows.append(source_row[event.source_id])
        cols.append(col)
        for target_id in event.target_ids:
            rows.append(target_row[target_id])
            cols.append(col)
    matrix = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(source_ids) + len(target_ids), len(events)))
    result = milp(
        c=-np.asarray([event.score for event in events]),
        integrality=np.ones(len(events)),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, -np.inf, 1.0),
        options={"time_limit": float(time_limit), "mip_rel_gap": 0.002},
    )
    if result.x is None:
        raise RuntimeError(f"MILP failed: {result.message}")
    selected = np.flatnonzero(result.x > 0.5).tolist()
    return selected, sum(events[index].score for index in selected)


def validate_degrees(edges: Iterable[EdgeCandidate]) -> tuple[int, int]:
    indegree: dict[int, int] = {}
    outdegree: dict[int, int] = {}
    for edge in edges:
        outdegree[edge.source_id] = outdegree.get(edge.source_id, 0) + 1
        indegree[edge.target_id] = indegree.get(edge.target_id, 0) + 1
    return max(indegree.values(), default=0), max(outdegree.values(), default=0)


def optimize_lineage(
    nodes: Mapping[int, Node],
    candidates: Sequence[EdgeCandidate],
    *,
    config: LineageConfig = LineageConfig(),
    fallback_edges: Sequence[EdgeCandidate] | None = None,
    division_hypotheses: Sequence[DivisionHypothesis] | None = None,
    backend: str = "auto",
) -> OptimizationResult:
    """Jointly select continuations and divisions, with guarded fallback."""
    divisions = (
        list(division_hypotheses)
        if division_hypotheses is not None
        else build_division_hypotheses(nodes, candidates, config)
    )
    events = _events(candidates, divisions, config.min_event_score)
    if not events:
        reason = "no positive candidate events"
        if fallback_edges is not None:
            return OptimizationResult(list(fallback_edges), [], 0.0, "fallback", True, reason)
        return OptimizationResult([], [], 0.0, "none", False, reason)

    try:
        if backend == "exact" or (backend == "auto" and len(events) <= 28):
            chosen, objective = _solve_exact(events)
            used_backend = "exact"
        elif backend in {"auto", "milp"}:
            try:
                chosen, objective = _solve_milp(events, config.solver_time_limit_seconds)
                used_backend = "scipy-milp"
            except (ImportError, ModuleNotFoundError):
                chosen, objective = _solve_greedy(events)
                used_backend = "greedy"
        elif backend == "greedy":
            chosen, objective = _solve_greedy(events)
            used_backend = "greedy"
        else:
            raise ValueError(f"unknown backend: {backend}")
    except Exception as exc:
        if fallback_edges is None:
            raise
        return OptimizationResult(list(fallback_edges), [], 0.0, "fallback", True, str(exc))

    selected_events = [events[index] for index in chosen]
    selected_edges = [edge for event in selected_events for edge in event.edges]
    selected_divisions = [event.division for event in selected_events if event.division is not None]
    max_in, max_out = validate_degrees(selected_edges)
    reason = None
    if max_in > 1 or max_out > 2:
        reason = f"degree violation: max_in={max_in}, max_out={max_out}"
    elif fallback_edges:
        baseline_count = max(1, len(fallback_edges))
        if len(selected_edges) < config.min_edge_retention_fraction * baseline_count:
            reason = "selected edge count fell below safety floor"
        elif len(selected_divisions) > config.max_division_fraction * max(1, len(nodes)):
            reason = "division count exceeded safety cap"
    if reason and fallback_edges is not None:
        return OptimizationResult(list(fallback_edges), [], 0.0, "fallback", True, reason)
    return OptimizationResult(selected_edges, selected_divisions, objective, used_backend)


def _plausible_second_child(
    source_id: int,
    ranked: Sequence[EdgeCandidate],
    nodes: Mapping[int, Node],
    config: LineageConfig,
    two_pass: TwoPassConfig,
) -> bool:
    if len(ranked) < 2 or ranked[1].score < two_pass.division_ambiguity_score:
        return False
    first, second = ranked[0], ranked[1]
    if max(first.distance_um, second.distance_um) > config.max_parent_distance_um:
        return False
    sister_distance = float(np.linalg.norm(
        np.asarray(nodes[first.target_id].position_um)
        - np.asarray(nodes[second.target_id].position_um)
    ))
    return sister_distance <= config.max_sister_distance_um


def optimize_lineage_two_pass(
    nodes: Mapping[int, Node],
    candidates: Sequence[EdgeCandidate],
    *,
    config: LineageConfig = LineageConfig(),
    two_pass: TwoPassConfig = TwoPassConfig(),
    fallback_edges: Sequence[EdgeCandidate] | None = None,
    division_hypotheses: Sequence[DivisionHypothesis] | None = None,
    backend: str = "auto",
) -> OptimizationResult:
    """Lock unambiguous tracklets, then solve ambiguous links and forks jointly."""
    by_source: dict[int, list[EdgeCandidate]] = {}
    by_target: dict[int, list[EdgeCandidate]] = {}
    for edge in candidates:
        source = nodes.get(edge.source_id)
        target = nodes.get(edge.target_id)
        if source is None or target is None or target.frame != source.frame + 1:
            continue
        by_source.setdefault(edge.source_id, []).append(edge)
        by_target.setdefault(edge.target_id, []).append(edge)

    source_ranked = {
        node_id: sorted(edges, key=lambda item: item.score, reverse=True)
        for node_id, edges in by_source.items()
    }
    target_ranked = {
        node_id: sorted(edges, key=lambda item: item.score, reverse=True)
        for node_id, edges in by_target.items()
    }
    lock_candidates: list[EdgeCandidate] = []
    for source_id, ranked in source_ranked.items():
        best = ranked[0]
        source_margin = best.score - (ranked[1].score if len(ranked) > 1 else 0.0)
        target_options = target_ranked[best.target_id]
        target_margin = best.score - (
            target_options[1].score if len(target_options) > 1 else 0.0
        )
        if (
            best.score >= two_pass.lock_score
            and source_margin >= two_pass.lock_margin
            and target_options[0] == best
            and target_margin >= two_pass.lock_margin
            and not _plausible_second_child(source_id, ranked, nodes, config, two_pass)
        ):
            lock_candidates.append(best)

    locked: list[EdgeCandidate] = []
    used_sources: set[int] = set()
    used_targets: set[int] = set()
    for edge in sorted(lock_candidates, key=lambda item: item.score, reverse=True):
        if edge.source_id in used_sources or edge.target_id in used_targets:
            continue
        locked.append(edge)
        used_sources.add(edge.source_id)
        used_targets.add(edge.target_id)

    residual = [
        edge for edge in candidates
        if edge.source_id not in used_sources and edge.target_id not in used_targets
    ]
    residual_pairs = {(edge.source_id, edge.target_id) for edge in residual}
    residual_divisions = None
    if division_hypotheses is not None:
        residual_divisions = [
            division for division in division_hypotheses
            if division.parent_id not in used_sources
            and not used_targets.intersection(division.target_ids)
            and (division.parent_id, division.child_a_id) in residual_pairs
            and (division.parent_id, division.child_b_id) in residual_pairs
        ]

    second = optimize_lineage(
        nodes,
        residual,
        config=config,
        division_hypotheses=residual_divisions,
        backend=backend,
    )
    selected_edges = locked + second.edges
    max_in, max_out = validate_degrees(selected_edges)
    reason = None
    if max_in > 1 or max_out > 2:
        reason = f"two-pass degree violation: max_in={max_in}, max_out={max_out}"
    elif fallback_edges is not None:
        fallback_pairs = {(edge.source_id, edge.target_id) for edge in fallback_edges}
        selected_pairs = {(edge.source_id, edge.target_id) for edge in selected_edges}
        overlap = len(fallback_pairs.intersection(selected_pairs)) / max(len(fallback_pairs), 1)
        if overlap < config.min_edge_retention_fraction:
            reason = f"two-pass baseline overlap {overlap:.6f} below safety floor"
        elif len(second.divisions) > config.max_division_fraction * max(1, len(nodes)):
            reason = "two-pass division count exceeded safety cap"
    if reason and fallback_edges is not None:
        return OptimizationResult(
            list(fallback_edges), [], 0.0, "fallback", True, reason,
        )
    return OptimizationResult(
        selected_edges,
        second.divisions,
        sum(edge.score for edge in locked) + second.objective,
        f"two-pass({len(locked)}-locked)+{second.backend}",
        second.used_fallback,
        second.fallback_reason,
    )
