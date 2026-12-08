"""EXPERIMENT 1 -- ILP graph preservation.

Minimal degree-constrained assembly that replaces the strict-1:1 Hungarian
motion relink (`motion_relink_edges` in the production notebook, cell 11)
with a pass that ONLY resolves genuine degree-constraint violations in the
ILP's own edge set, preferring higher-confidence edges, and otherwise
preserves every ILP edge untouched.

This is NOT a new tracker and does NOT run a second global optimization
(no `linear_sum_assignment`, no learned model). It answers exactly one
question: does the existing ILP already contain useful division/association
structure that the downstream Hungarian relink is destroying?

Constraints enforced (per the experiment spec):
  - in-degree  <= 1
  - out-degree <= 2
  - no self-loops
  - temporal direction is preserved by construction (the caller,
    `filter_output_graph` in cell 11, already filters `raw_edges` to
    consecutive-frame + max-distance BEFORE this function ever runs --
    see lines 1472-1486 of the flattened cell 11 source)
  - edge_prob / distance_um are carried through unchanged, never recomputed
  - every ILP edge survives unless it violates a degree constraint

Tie-break when multiple edges compete for one slot: higher edge_prob wins;
edges with edge_prob=None are treated as the lowest priority (sorted after
every real probability); among equal/missing probabilities, the shorter
distance_um wins; any remaining tie breaks deterministically on
(source_id, target_id) so results are reproducible.
"""
from __future__ import annotations

import math
from typing import Any


def _sort_key(edge: dict[str, Any]) -> tuple[float, float, int, int]:
    """Higher edge_prob first; None treated as worst. Shorter distance next.
    Final tie-break on ids for full determinism."""
    prob = edge.get("edge_prob")
    prob_rank = -float(prob) if prob is not None and math.isfinite(prob) else float("inf")
    dist = edge.get("distance_um")
    dist_rank = float(dist) if dist is not None and math.isfinite(dist) else float("inf")
    return (prob_rank, dist_rank, int(edge["source_id"]), int(edge["target_id"]))


def assemble_ilp_graph_preserving(
    edges: list[dict[str, Any]],
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Resolve in-degree/out-degree violations in `edges` while preserving
    every edge that doesn't conflict. `edges` is expected to already be
    consecutive-frame-only (temporal direction already enforced upstream).

    Returns a new list; does not mutate the input list or its dicts.
    """
    if stats is None:
        stats = {}
    stats.setdefault("ilp_preserve_input_edges", 0)
    stats.setdefault("ilp_preserve_self_loops_dropped", 0)
    stats.setdefault("ilp_preserve_in_degree_dropped", 0)
    stats.setdefault("ilp_preserve_out_degree_dropped", 0)
    stats.setdefault("ilp_preserve_output_edges", 0)

    stats["ilp_preserve_input_edges"] += len(edges)

    # --- no self loops (defensive; consecutive-frame filtering upstream
    # already makes this essentially impossible, since a self-loop would
    # require t == t+1) ---
    no_self = []
    for edge in edges:
        if int(edge["source_id"]) == int(edge["target_id"]):
            stats["ilp_preserve_self_loops_dropped"] += 1
            continue
        no_self.append(edge)

    # --- in-degree <= 1: at most one incoming edge per target ---
    by_target: dict[int, list[dict[str, Any]]] = {}
    for edge in no_self:
        by_target.setdefault(int(edge["target_id"]), []).append(edge)

    after_in_degree: list[dict[str, Any]] = []
    for target_id, group in by_target.items():
        if len(group) == 1:
            after_in_degree.append(group[0])
            continue
        group.sort(key=_sort_key)
        after_in_degree.append(group[0])
        stats["ilp_preserve_in_degree_dropped"] += len(group) - 1

    # --- out-degree <= 2: at most two outgoing edges per source ---
    by_source: dict[int, list[dict[str, Any]]] = {}
    for edge in after_in_degree:
        by_source.setdefault(int(edge["source_id"]), []).append(edge)

    result: list[dict[str, Any]] = []
    for source_id, group in by_source.items():
        if len(group) <= 2:
            result.extend(group)
            continue
        group.sort(key=_sort_key)
        result.extend(group[:2])
        stats["ilp_preserve_out_degree_dropped"] += len(group) - 2

    stats["ilp_preserve_output_edges"] += len(result)
    return result


# ---------------------------------------------------------------------------
# Diagnostics helpers (used both by the self-test and by the real kernel run)
# ---------------------------------------------------------------------------

def graph_diagnostics(edges: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the diagnostics the experiment spec asks for, given ONLY an
    edge list (node-count/track-length diagnostics that need node identities
    are computed separately in the real kernel run where nodes_by_id exists)."""
    out_degree: dict[int, int] = {}
    in_degree: dict[int, int] = {}
    probs = []
    for edge in edges:
        out_degree[int(edge["source_id"])] = out_degree.get(int(edge["source_id"]), 0) + 1
        in_degree[int(edge["target_id"])] = in_degree.get(int(edge["target_id"]), 0) + 1
        prob = edge.get("edge_prob")
        if prob is not None and math.isfinite(prob):
            probs.append(float(prob))

    n_edges = len(edges)
    max_out = max(out_degree.values()) if out_degree else 0
    max_in = max(in_degree.values()) if in_degree else 0
    n_divisions = sum(1 for v in out_degree.values() if v >= 2)

    return {
        "n_edges": n_edges,
        "n_divisions_out_degree_2": n_divisions,
        "max_out_degree": max_out,
        "max_in_degree": max_in,
        "in_degree_violations": sum(1 for v in in_degree.values() if v > 1),
        "out_degree_violations": sum(1 for v in out_degree.values() if v > 2),
        "edge_prob_count": len(probs),
        "edge_prob_mean": (sum(probs) / len(probs)) if probs else float("nan"),
        "edge_prob_min": min(probs) if probs else float("nan"),
        "edge_prob_max": max(probs) if probs else float("nan"),
    }


# ---------------------------------------------------------------------------
# Self-test -- the CRITICAL SANITY CHECK required before any Kaggle run
# ---------------------------------------------------------------------------

def _e(source_id: int, target_id: int, prob: float | None = 0.9, dist: float = 1.0) -> dict[str, Any]:
    return {"source_id": source_id, "target_id": target_id, "edge_prob": prob, "distance_um": dist}


def _selftest() -> None:
    # --- Scenario 1: a genuine division must survive intact ---
    #   P -> A
    #   P -> B
    #   A -> C
    #   B -> D
    # P has out-degree 2 (a real fork); A and B each have out-degree 1.
    # No node has in-degree > 1. Nothing here should be dropped.
    edges = [
        _e(0, 1, prob=0.9),   # P -> A
        _e(0, 2, prob=0.85),  # P -> B
        _e(1, 3, prob=0.95),  # A -> C
        _e(2, 4, prob=0.92),  # B -> D
    ]
    stats: dict[str, int] = {}
    result = assemble_ilp_graph_preserving(edges, stats)
    pairs = {(e["source_id"], e["target_id"]) for e in result}
    assert pairs == {(0, 1), (0, 2), (1, 3), (2, 4)}, (
        f"Scenario 1 FAILED: a genuine division was not preserved intact. Got {pairs}"
    )
    assert stats["ilp_preserve_out_degree_dropped"] == 0
    assert stats["ilp_preserve_in_degree_dropped"] == 0
    diag = graph_diagnostics(result)
    assert diag["n_divisions_out_degree_2"] == 1, "P should be counted as exactly one division"
    assert diag["max_out_degree"] == 2

    # --- Scenario 2: a spurious THIRD child must be rejected deterministically ---
    #   P -> A (prob 0.9)
    #   P -> B (prob 0.85)
    #   P -> C (prob 0.40)   <- lowest-confidence third child, must be dropped
    edges2 = [
        _e(0, 1, prob=0.9),
        _e(0, 2, prob=0.85),
        _e(0, 3, prob=0.40),
    ]
    stats2: dict[str, int] = {}
    result2 = assemble_ilp_graph_preserving(edges2, stats2)
    pairs2 = {(e["source_id"], e["target_id"]) for e in result2}
    assert pairs2 == {(0, 1), (0, 2)}, (
        f"Scenario 2 FAILED: the third outgoing edge was not rejected correctly. Got {pairs2}"
    )
    assert stats2["ilp_preserve_out_degree_dropped"] == 1
    # Re-run to confirm determinism (no reliance on dict/set iteration order)
    result2b = assemble_ilp_graph_preserving(edges2, {})
    pairs2b = {(e["source_id"], e["target_id"]) for e in result2b}
    assert pairs2b == pairs2, "Scenario 2 is not deterministic across repeated runs"

    # --- Scenario 3: in-degree > 1 must be resolved by confidence ---
    #   P1 -> T (prob 0.6)
    #   P2 -> T (prob 0.9)   <- should win, P1->T dropped
    edges3 = [
        _e(10, 99, prob=0.6),
        _e(11, 99, prob=0.9),
    ]
    stats3: dict[str, int] = {}
    result3 = assemble_ilp_graph_preserving(edges3, stats3)
    pairs3 = {(e["source_id"], e["target_id"]) for e in result3}
    assert pairs3 == {(11, 99)}, f"Scenario 3 FAILED: wrong parent kept. Got {pairs3}"
    assert stats3["ilp_preserve_in_degree_dropped"] == 1

    # --- Scenario 4: self-loop must be dropped ---
    edges4 = [_e(5, 5, prob=0.99)]
    stats4: dict[str, int] = {}
    result4 = assemble_ilp_graph_preserving(edges4, stats4)
    assert result4 == []
    assert stats4["ilp_preserve_self_loops_dropped"] == 1

    print("ALL SELF-TESTS PASSED")
    print("Scenario 1 (genuine division P->A, P->B, A->C, B->D): preserved intact ->", pairs)
    print("Scenario 2 (spurious third child P->A, P->B, P->C): third child rejected ->", pairs2)
    print("Scenario 3 (in-degree conflict, higher prob wins):", pairs3)
    print("Scenario 4 (self-loop dropped):", result4)


if __name__ == "__main__":
    _selftest()
