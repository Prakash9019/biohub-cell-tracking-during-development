"""Baseline-relative local event optimization for conservative lineage edits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from src.temporal_candidates import TemporalCandidateStore


Edge = tuple[int, int]


@dataclass(frozen=True)
class GraphResidualConfig:
    max_alternatives: int = 5
    max_distance_um: float = 13.5
    edit_cost: float = 0.08
    component_margin: float = 0.15
    orphan_prior: float = 0.82
    no_parent_prior: float = 0.88
    division_prior: float = 1.15
    min_baseline_overlap: float = 0.995
    exact_component_limit: int = 10


@dataclass(frozen=True)
class EventProposal:
    kind: str
    removes: frozenset[Edge]
    adds: frozenset[Edge]
    delta_utility: float

    @property
    def touched_nodes(self) -> frozenset[int]:
        return frozenset(node for edge in self.removes | self.adds for node in edge)


@dataclass
class GraphResidualResult:
    edges: list[Edge]
    accepted: list[EventProposal]
    used_fallback: bool
    fallback_reason: str | None
    stats: dict[str, int | float | str]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -20.0, 20.0)))


def _node_offsets(node_ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]
    positions = np.searchsorted(sorted_ids, values)
    valid = positions < len(sorted_ids)
    valid_indices = np.flatnonzero(valid)
    valid[valid_indices] &= sorted_ids[positions[valid_indices]] == values[valid_indices]
    result = np.full(len(values), -1, dtype=np.int64)
    result[valid] = order[positions[valid]]
    return result


def edge_utilities(
    store: TemporalCandidateStore,
    association_logits: Sequence[float],
    baseline_pairs: Sequence[Edge],
) -> np.ndarray:
    """Combine bounded independent evidence; only utility differences drive edits."""
    logits = np.asarray(association_logits, dtype=np.float32)
    if logits.shape != store.fused_prob.shape:
        raise ValueError("association logits must align with candidate edges")
    source_offsets = _node_offsets(store.node_ids, store.edge_source_ids)
    target_offsets = _node_offsets(store.node_ids, store.edge_target_ids)
    if np.any(source_offsets < 0) or np.any(target_offsets < 0):
        raise ValueError("candidate references an unknown node")

    embeddings = np.asarray(store.embeddings, dtype=np.float32)
    source_embedding = embeddings[source_offsets]
    target_embedding = embeddings[target_offsets]
    embedding_similarity = np.sum(source_embedding * target_embedding, axis=1) / np.clip(
        np.linalg.norm(source_embedding, axis=1) * np.linalg.norm(target_embedding, axis=1),
        1e-6,
        None,
    )
    embedding_support = np.clip((embedding_similarity + 1.0) / 2.0, 0.0, 1.0)
    rank_support = 0.5 / (1.0 + np.maximum(store.target_rank, 0))
    rank_support += 0.5 / (1.0 + np.maximum(store.source_rank, 0))
    bidirectional = np.sqrt(
        np.clip(store.forward_prob, 0.0, 1.0)
        * np.clip(store.reverse_prob, 0.0, 1.0)
    )
    distance_support = np.exp(-np.asarray(store.distance_um, dtype=np.float32) / 8.0)

    predecessor = {int(target): int(source) for source, target in baseline_pairs}
    predecessor_ids = np.fromiter(
        (predecessor.get(int(source), -1) for source in store.edge_source_ids),
        dtype=np.int64,
    )
    predecessor_offsets = _node_offsets(store.node_ids, predecessor_ids)
    has_previous = predecessor_offsets >= 0
    motion_support = np.full(len(logits), 0.5, dtype=np.float32)
    if np.any(has_previous):
        positions = np.asarray(store.coords_um, dtype=np.float32)
        old_velocity = positions[source_offsets[has_previous]] - positions[
            predecessor_offsets[has_previous]
        ]
        new_velocity = positions[target_offsets[has_previous]] - positions[
            source_offsets[has_previous]
        ]
        acceleration = np.linalg.norm(new_velocity - old_velocity, axis=1)
        motion_support[has_previous] = np.exp(-acceleration / 6.0)

    confidence = _sigmoid(logits)
    utility = (
        0.35 * confidence
        + 0.20 * bidirectional
        + 0.10 * rank_support
        + 0.10 * distance_support
        + 0.15 * embedding_support
        + 0.10 * motion_support
    )
    return np.asarray(utility, dtype=np.float32)


def _division_joint_support(
    parent: int,
    child_a: int,
    child_b: int,
    division_logit: float,
    positions: Mapping[int, np.ndarray],
    successor: Mapping[int, int],
) -> float:
    parent_position = positions[parent]
    a_position, b_position = positions[child_a], positions[child_b]
    distance_a = float(np.linalg.norm(a_position - parent_position))
    distance_b = float(np.linalg.norm(b_position - parent_position))
    mean_distance = max((distance_a + distance_b) / 2.0, 1e-6)
    symmetry = float(np.exp(-abs(distance_a - distance_b) / mean_distance))
    sister_distance = float(np.linalg.norm(a_position - b_position))
    geometry = symmetry * float(np.exp(-sister_distance / 16.0))

    path_a, path_b = [a_position], [b_position]
    current_a, current_b = child_a, child_b
    for _ in range(3):
        current_a, current_b = successor.get(current_a, -1), successor.get(current_b, -1)
        if current_a not in positions or current_b not in positions:
            break
        path_a.append(positions[current_a])
        path_b.append(positions[current_b])
    persistence = (min(len(path_a), len(path_b)) - 1) / 3.0
    divergence = 0.0
    if len(path_a) > 1 and len(path_b) > 1:
        future = max(
            float(np.linalg.norm(a - b))
            for a, b in zip(path_a[1:], path_b[1:], strict=True)
        )
        divergence = float(np.clip((future - sister_distance) / 4.0, 0.0, 1.0))
    division_confidence = float(_sigmoid(np.asarray([division_logit]))[0])
    return (
        0.30 * division_confidence
        + 0.15 * geometry
        + 0.15 * divergence
        + 0.10 * persistence
    )


def _components(proposals: list[EventProposal]) -> list[list[EventProposal]]:
    if not proposals:
        return []
    parent = list(range(len(proposals)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first, second = find(first), find(second)
        if first != second:
            parent[second] = first

    owner: dict[int, int] = {}
    for index, proposal in enumerate(proposals):
        for node in proposal.touched_nodes:
            if node in owner:
                union(index, owner[node])
            else:
                owner[node] = index
    groups: dict[int, list[EventProposal]] = {}
    for index, proposal in enumerate(proposals):
        groups.setdefault(find(index), []).append(proposal)
    return list(groups.values())


def _solve_component(
    proposals: list[EventProposal],
    config: GraphResidualConfig,
) -> list[EventProposal]:
    ranked = sorted(proposals, key=lambda item: item.delta_utility, reverse=True)
    if len(ranked) > config.exact_component_limit:
        selected: list[EventProposal] = []
        touched: frozenset[int] = frozenset()
        for proposal in ranked:
            if proposal.delta_utility <= 0 or touched.intersection(proposal.touched_nodes):
                continue
            selected.append(proposal)
            touched |= proposal.touched_nodes
        return (
            selected
            if sum(item.delta_utility for item in selected) > config.component_margin
            else []
        )
    best_score = 0.0
    best: list[EventProposal] = []

    def visit(
        index: int,
        selected: list[EventProposal],
        touched: frozenset[int],
        score: float,
    ) -> None:
        nonlocal best_score, best
        if index == len(ranked):
            if score > best_score:
                best_score, best = score, list(selected)
            return
        proposal = ranked[index]
        if not touched.intersection(proposal.touched_nodes):
            selected.append(proposal)
            visit(
                index + 1,
                selected,
                touched | proposal.touched_nodes,
                score + proposal.delta_utility,
            )
            selected.pop()
        visit(index + 1, selected, touched, score)

    visit(0, [], frozenset(), 0.0)
    return best if best_score > config.component_margin else []


def optimize_graph_residual(
    store: TemporalCandidateStore,
    association_logits: Sequence[float],
    division_scores: Mapping[tuple[int, int, int], float],
    baseline_pairs: Sequence[Edge],
    config: GraphResidualConfig = GraphResidualConfig(),
    allowed_node_ids: set[int] | None = None,
    utility_override: Sequence[float] | None = None,
    proposal_support_override: Sequence[float] | None = None,
) -> GraphResidualResult:
    """Generate conservative local event alternatives and compare them to baseline."""
    store.validate()
    baseline = {(int(source), int(target)) for source, target in baseline_pairs}
    out_edges: dict[int, set[int]] = {}
    in_edge: dict[int, int] = {}
    for source, target in baseline:
        out_edges.setdefault(source, set()).add(target)
        if target in in_edge:
            return GraphResidualResult(
                sorted(baseline), [], True, "baseline in-degree violation", {},
            )
        in_edge[target] = source
    if max((len(values) for values in out_edges.values()), default=0) > 2:
        return GraphResidualResult(
            sorted(baseline), [], True, "baseline out-degree violation", {},
        )

    if utility_override is None:
        utilities = edge_utilities(store, association_logits, baseline_pairs)
    else:
        utilities = np.asarray(utility_override, dtype=np.float32)
        if utilities.shape != store.fused_prob.shape:
            raise ValueError("utility override must align with candidate edges")
        if not np.all(np.isfinite(utilities)):
            raise ValueError("utility override contains non-finite values")
    support_utilities = None
    if proposal_support_override is not None:
        support_utilities = np.asarray(proposal_support_override, dtype=np.float32)
        if support_utilities.shape != store.fused_prob.shape:
            raise ValueError("proposal support override must align with candidate edges")
        if not np.all(np.isfinite(support_utilities)):
            raise ValueError("proposal support override contains non-finite values")
    allowed = (
        {int(value) for value in allowed_node_ids}
        if allowed_node_ids is not None
        else {int(value) for value in store.node_ids}
    )
    pair_index = {
        (int(source), int(target)): index
        for index, (source, target) in enumerate(zip(
            store.edge_source_ids, store.edge_target_ids, strict=True,
        ))
        if int(source) in allowed and int(target) in allowed
    }
    by_source: dict[int, list[int]] = {}
    for index, source in enumerate(store.edge_source_ids):
        if (
            int(source) in allowed
            and int(store.edge_target_ids[index]) in allowed
            and store.distance_um[index] <= config.max_distance_um
        ):
            by_source.setdefault(int(source), []).append(index)
    for source in by_source:
        by_source[source] = sorted(
            by_source[source], key=lambda index: float(utilities[index]), reverse=True,
        )[: config.max_alternatives]
    positions = {
        int(node): np.asarray(position, dtype=np.float32)
        for node, position in zip(store.node_ids, store.coords_um, strict=True)
        if int(node) in allowed
    }
    successor = {
        source: next(iter(targets))
        for source, targets in out_edges.items() if len(targets) == 1
    }

    def utility(edge: Edge) -> float | None:
        index = pair_index.get(edge)
        return float(utilities[index]) if index is not None else None

    proposals: list[EventProposal] = []
    seen: set[tuple[frozenset[Edge], frozenset[Edge]]] = set()
    support_vetoes = 0

    def add(kind: str, removes: set[Edge], adds: set[Edge], evidence_delta: float) -> None:
        removes, adds = removes - adds, adds - removes
        if not removes and not adds:
            return
        key = frozenset(removes), frozenset(adds)
        if key in seen:
            return
        seen.add(key)
        changed = len(removes) + len(adds)
        proposals.append(EventProposal(
            kind, key[0], key[1], evidence_delta - config.edit_cost * changed,
        ))

    # Alternative continuations and two-parent swaps never dismantle a baseline division.
    for source, indices in by_source.items():
        current_targets = out_edges.get(source, set())
        if len(current_targets) == 1:
            current = (source, next(iter(current_targets)))
            current_utility = utility(current)
            if current_utility is None:
                continue
            for index in indices:
                alternative = (source, int(store.edge_target_ids[index]))
                if alternative in baseline:
                    continue
                owner = in_edge.get(alternative[1])
                removes = {current}
                removed_utility = current_utility
                if owner is not None:
                    if len(out_edges.get(owner, set())) != 1:
                        continue
                    displaced = (owner, alternative[1])
                    displaced_utility = utility(displaced)
                    if displaced_utility is None:
                        continue
                    removes.add(displaced)
                    removed_utility += displaced_utility
                add(
                    "alternative_continuation",
                    removes,
                    {alternative},
                    float(utilities[index]) - removed_utility,
                )
                if owner is not None and owner != source:
                    reverse = (owner, current[1])
                    reverse_utility = utility(reverse)
                    if reverse_utility is not None:
                        add(
                            "continuation_swap",
                            {current, (owner, alternative[1])},
                            {alternative, reverse},
                            float(utilities[index]) + reverse_utility
                            - current_utility - float(utility((owner, alternative[1]))),
                        )
        elif not current_targets:
            for index in indices[:2]:
                target = int(store.edge_target_ids[index])
                if target in in_edge:
                    continue
                add(
                    "orphan_repair",
                    set(),
                    {(source, target)},
                    float(utilities[index]) - config.orphan_prior,
                )

    for source, targets in out_edges.items():
        if len(targets) != 1:
            continue
        edge = (source, next(iter(targets)))
        value = utility(edge)
        if value is not None:
            add("no_parent", {edge}, set(), 1.0 - value - config.no_parent_prior)

    # A division is one atomic replacement event. Existing baseline divisions stay locked.
    for parent, indices in by_source.items():
        if len(out_edges.get(parent, set())) != 1 or len(indices) < 2:
            continue
        baseline_edge = (parent, next(iter(out_edges[parent])))
        baseline_utility = utility(baseline_edge)
        if baseline_utility is None:
            continue
        for first_position, first in enumerate(indices):
            for second in indices[first_position + 1 :]:
                child_a, child_b = sorted((
                    int(store.edge_target_ids[first]), int(store.edge_target_ids[second]),
                ))
                if child_a == child_b:
                    continue
                division_key = (parent, child_a, child_b)
                if division_key not in division_scores:
                    continue
                adds = {(parent, child_a), (parent, child_b)}
                removes = {baseline_edge}
                removed_utility = baseline_utility
                valid = True
                for child in (child_a, child_b):
                    owner = in_edge.get(child)
                    if owner is None or owner == parent:
                        continue
                    if len(out_edges.get(owner, set())) != 1:
                        valid = False
                        break
                    displaced = (owner, child)
                    displaced_utility = utility(displaced)
                    if displaced_utility is None:
                        valid = False
                        break
                    removes.add(displaced)
                    removed_utility += displaced_utility
                if not valid:
                    continue
                joint = _division_joint_support(
                    parent,
                    child_a,
                    child_b,
                    float(division_scores[division_key]),
                    positions,
                    successor,
                )
                added_utility = float(utilities[first] + utilities[second])
                add(
                    "division",
                    removes,
                    adds,
                    added_utility + joint - config.division_prior - removed_utility,
                )

    accepted: list[EventProposal] = []
    for component in _components([proposal for proposal in proposals if proposal.delta_utility > 0]):
        accepted.extend(_solve_component(component, config))
    if support_utilities is not None:
        supported: list[EventProposal] = []
        for proposal in accepted:
            if proposal.kind not in {"alternative_continuation", "continuation_swap"}:
                supported.append(proposal)
                continue
            removed_indices = [pair_index.get(edge) for edge in proposal.removes]
            added_indices = [pair_index.get(edge) for edge in proposal.adds]
            if any(index is None for index in removed_indices + added_indices):
                support_vetoes += 1
                continue
            support_delta = sum(
                float(support_utilities[index]) for index in added_indices
            ) - sum(float(support_utilities[index]) for index in removed_indices)
            if support_delta > 0.0:
                supported.append(proposal)
            else:
                support_vetoes += 1
        accepted = supported
    selected = set(baseline)
    for proposal in accepted:
        if not proposal.removes.issubset(selected):
            continue
        selected.difference_update(proposal.removes)
        selected.update(proposal.adds)

    selected_out: dict[int, int] = {}
    selected_in: dict[int, int] = {}
    for source, target in selected:
        selected_out[source] = selected_out.get(source, 0) + 1
        selected_in[target] = selected_in.get(target, 0) + 1
    max_in = max(selected_in.values(), default=0)
    max_out = max(selected_out.values(), default=0)
    frames = {
        int(node): int(frame)
        for node, frame in zip(store.node_ids, store.frames, strict=True)
    }
    overlap = len(selected & baseline) / max(len(baseline), 1)
    reason = None
    if max_in > 1 or max_out > 2:
        reason = f"degree violation in={max_in} out={max_out}"
    elif any(frames.get(target) != frames.get(source, -2) + 1 for source, target in selected):
        reason = "illegal temporal edge"
    elif overlap < config.min_baseline_overlap:
        reason = f"baseline overlap {overlap:.6f} below safety floor"
    if reason:
        return GraphResidualResult(
            sorted(baseline), [], True, reason,
            {"proposals": len(proposals), "baseline_overlap": overlap},
        )
    kind_counts = {
        kind: sum(proposal.kind == kind for proposal in accepted)
        for kind in (
            "alternative_continuation", "continuation_swap", "orphan_repair",
            "no_parent", "division",
        )
    }
    return GraphResidualResult(
        sorted(selected),
        accepted,
        False,
        None,
        {
            "proposals": len(proposals),
            "positive_proposals": sum(item.delta_utility > 0 for item in proposals),
            "components": len(_components([item for item in proposals if item.delta_utility > 0])),
            "accepted_events": len(accepted),
            "support_vetoes": support_vetoes,
            "baseline_overlap": overlap,
            "max_in_degree": max_in,
            "max_out_degree": max_out,
            **kind_counts,
        },
    )
