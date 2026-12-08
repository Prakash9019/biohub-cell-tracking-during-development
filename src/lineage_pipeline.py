"""End-to-end adapter from preserved candidates to a lineage graph."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.lineage_optimizer import (
    DivisionHypothesis,
    EdgeCandidate,
    LineageConfig,
    Node,
    OptimizationResult,
    TwoPassConfig,
    optimize_lineage,
    optimize_lineage_two_pass,
)
from src.temporal_candidates import TemporalCandidateStore


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-8 else None


def candidate_recall_report(
    store: TemporalCandidateStore,
    ground_truth_edges: Sequence[tuple[int, int]],
) -> dict[str, float | int]:
    """Measure the representational ceiling before scoring or optimization.

    Ground-truth ids must already be mapped into the predicted-node id space.
    A division is recoverable only when both daughter edges are in the store.
    """
    candidate_pairs = set(zip(
        map(int, store.edge_source_ids), map(int, store.edge_target_ids), strict=True,
    ))
    gt_pairs = {(int(source), int(target)) for source, target in ground_truth_edges}
    found = gt_pairs.intersection(candidate_pairs)
    gt_children: dict[int, set[int]] = {}
    for source, target in gt_pairs:
        gt_children.setdefault(source, set()).add(target)
    divisions = {source: children for source, children in gt_children.items() if len(children) == 2}
    recoverable_divisions = sum(
        all((source, child) in candidate_pairs for child in children)
        for source, children in divisions.items()
    )
    return {
        "ground_truth_edges": len(gt_pairs),
        "candidate_edges": len(candidate_pairs),
        "ground_truth_edges_found": len(found),
        "edge_candidate_recall": len(found) / len(gt_pairs) if gt_pairs else float("nan"),
        "ground_truth_divisions": len(divisions),
        "recoverable_divisions": recoverable_divisions,
        "division_candidate_recall": (
            recoverable_divisions / len(divisions) if divisions else float("nan")
        ),
    }


def optimize_candidate_store(
    store: TemporalCandidateStore,
    association_scores: Sequence[float],
    *,
    division_scores: Mapping[tuple[int, int, int], float] | None = None,
    fallback_pairs: Sequence[tuple[int, int]] | None = None,
    config: LineageConfig = LineageConfig(),
    two_pass_config: TwoPassConfig = TwoPassConfig(),
    use_two_pass: bool = True,
    backend: str = "auto",
) -> OptimizationResult:
    """Build and optimize a graph using externally learned edge scores.

    Scores are deliberately required. Fused transformer probabilities remain
    features, not assumed calibrated graph utilities. This prevents a silent
    return to the raw-argmax experiment that already regressed validation.
    """
    store.validate()
    scores = np.asarray(association_scores, dtype=np.float64)
    if scores.shape != store.fused_prob.shape:
        raise ValueError("association_scores must contain one value per candidate edge")
    if not np.all(np.isfinite(scores)):
        raise ValueError("association_scores must be finite")

    nodes: dict[int, Node] = {}
    node_index: dict[int, int] = {}
    for index, node_id in enumerate(store.node_ids):
        numeric_id = int(node_id)
        node_index[numeric_id] = index
        nodes[numeric_id] = Node(
            node_id=numeric_id,
            frame=int(store.frames[index]),
            position_um=tuple(float(value) for value in store.coords_um[index]),
            embedding=np.asarray(store.embeddings[index], dtype=np.float32),
            detector_score=float(store.detector_score[index]),
        )

    candidates: list[EdgeCandidate] = []
    by_pair: dict[tuple[int, int], EdgeCandidate] = {}
    for index, score in enumerate(scores):
        source_id = int(store.edge_source_ids[index])
        target_id = int(store.edge_target_ids[index])
        source_embedding = np.asarray(store.embeddings[node_index[source_id]], dtype=np.float32)
        target_embedding = np.asarray(store.embeddings[node_index[target_id]], dtype=np.float32)
        edge = EdgeCandidate(
            source_id=source_id,
            target_id=target_id,
            score=float(score),
            probability=float(store.fused_prob[index]),
            distance_um=float(store.distance_um[index]),
            embedding_similarity=_cosine(source_embedding, target_embedding),
        )
        candidates.append(edge)
        by_pair[(source_id, target_id)] = edge

    fallback_edges = None
    if fallback_pairs is not None:
        fallback_edges = []
        for source_id, target_id in fallback_pairs:
            source_id, target_id = int(source_id), int(target_id)
            edge = by_pair.get((source_id, target_id))
            if edge is None:
                source = nodes[source_id]
                target = nodes[target_id]
                distance = float(np.linalg.norm(
                    np.asarray(source.position_um) - np.asarray(target.position_um)
                ))
                edge = EdgeCandidate(source_id, target_id, 0.0, 0.0, distance)
            fallback_edges.append(edge)

    learned_divisions = None
    if division_scores is not None:
        learned_divisions = []
        for (parent_id, child_a_id, child_b_id), score in division_scores.items():
            parent_id = int(parent_id)
            child_a_id, child_b_id = sorted((int(child_a_id), int(child_b_id)))
            numeric_score = float(score)
            if not np.isfinite(numeric_score):
                raise ValueError("division_scores must be finite")
            edge_a = by_pair.get((parent_id, child_a_id))
            edge_b = by_pair.get((parent_id, child_b_id))
            if edge_a is None or edge_b is None:
                continue
            learned_divisions.append(DivisionHypothesis(
                parent_id, child_a_id, child_b_id, numeric_score, edge_a, edge_b,
            ))

    if use_two_pass:
        return optimize_lineage_two_pass(
            nodes,
            candidates,
            config=config,
            two_pass=two_pass_config,
            fallback_edges=fallback_edges,
            division_hypotheses=learned_divisions,
            backend=backend,
        )
    return optimize_lineage(
        nodes,
        candidates,
        config=config,
        fallback_edges=fallback_edges,
        division_hypotheses=learned_divisions,
        backend=backend,
    )
