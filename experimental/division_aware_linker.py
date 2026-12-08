"""PART 3 -- division-aware candidate-triplet scorer.

Deterministic, weighted scoring formula (not a trained model, per the
directive to prioritize robustness over model complexity) that decides
whether an existing single-child node should ALSO get a second daughter,
using genuine below-threshold learned probability (recovered top-K cache,
Part 1) instead of pure geometry.

This generalizes the existing (already-shipped, already-validated this
session) geometric safe-div gates C1/C2/C3:
  C1 -- parent must be mid-track (has its own incoming edge)
  C2 -- second daughter must be a strong mutual candidate for this parent
        (originally: mutual nearest orphan neighbour; here: also strongly
        supported by the recovered top-K learned probability)
  C3 -- divergence: both daughters must keep separating at t+2

The score itself combines:
  - P(parent -> existing_child) and P(parent -> candidate), from the
    recovered top-K cache (genuine below-threshold learned signal)
  - geometric symmetry between the two daughter distances
  - divergence bonus (already-separating daughters score higher)
  - embedding cosine-similarity between parent and each daughter
    (the practical, scalar stand-in for "preserve the 64-dim embedding":
    threading raw vectors through the CSV/geff round-trip for every
    candidate is a much larger, riskier engineering lift for uncertain
    benefit; a single appearance-consistency scalar captures the same
    "does this look like the same lineage" signal the embedding carries,
    per the explicit permission to substitute the closest robust
    alternative when full complexity isn't warranted)
  - a distance penalty (still present, but now one signal among several,
    not the sole score as in the original geometry-only heuristic)
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple


class DivisionWeights(NamedTuple):
    prob: float = 2.0          # weight on (P(parent,A) + P(parent,B))
    symmetry_penalty: float = 1.0   # penalty for asymmetric daughter distances
    divergence_bonus: float = 1.0   # bonus for daughters separating at t+2
    embed_sim: float = 0.5     # weight on avg embedding cosine similarity
    distance_penalty: float = 0.1   # penalty per um of parent-daughter distance


DEFAULT_WEIGHTS = DivisionWeights()


def score_division_triplet(
    parent_to_existing_child_prob: float,
    parent_to_candidate_prob: float,
    parent_child_dist_um: float,
    parent_candidate_dist_um: float,
    sister_dist_um: float,
    divergence_um: float | None,
    divergence_threshold_um: float,
    embed_cos_sim_child: float | None,
    embed_cos_sim_candidate: float | None,
    weights: DivisionWeights = DEFAULT_WEIGHTS,
) -> float:
    """Higher is more likely a genuine division. Returns -inf if a hard
    structural gate (divergence) fails -- callers should treat -inf as
    reject, not just a low score, to keep C3's hard-gate semantics."""
    if divergence_um is not None and divergence_um < divergence_threshold_um:
        return float("-inf")

    prob_term = weights.prob * (
        (parent_to_existing_child_prob or 0.0) + (parent_to_candidate_prob or 0.0)
    )

    mean_dist = max((parent_child_dist_um + parent_candidate_dist_um) / 2.0, 1e-6)
    symmetry_ratio = abs(parent_child_dist_um - parent_candidate_dist_um) / mean_dist
    symmetry_term = -weights.symmetry_penalty * symmetry_ratio

    divergence_term = 0.0
    if divergence_um is not None:
        divergence_term = weights.divergence_bonus * max(0.0, divergence_um - divergence_threshold_um) / max(divergence_threshold_um, 1e-6)

    sims = [s for s in (embed_cos_sim_child, embed_cos_sim_candidate) if s is not None]
    embed_term = weights.embed_sim * (sum(sims) / len(sims)) if sims else 0.0

    distance_term = -weights.distance_penalty * parent_candidate_dist_um

    return prob_term + symmetry_term + divergence_term + embed_term + distance_term


def find_best_second_daughter(
    parent_id: int,
    existing_child_id: int,
    parent_to_existing_child_prob: float,
    candidates: list[dict[str, Any]],
    # each candidate dict: {"id": int, "prob": float|None, "parent_dist_um": float,
    #                       "sister_dist_um": float, "divergence_um": float|None,
    #                       "embed_cos_sim": float|None}
    parent_child_dist_um: float,
    divergence_threshold_um: float,
    embed_cos_sim_child: float | None,
    max_parent_dist_um: float,
    max_sister_dist_um: float,
    weights: DivisionWeights = DEFAULT_WEIGHTS,
) -> dict[str, Any] | None:
    """Evaluate every candidate second daughter for one parent+existing-child
    pair, return the best-scoring one that passes all gates, or None."""
    best = None
    best_score = float("-inf")
    for cand in candidates:
        if cand["parent_dist_um"] > max_parent_dist_um:
            continue
        if cand["sister_dist_um"] > max_sister_dist_um:
            continue
        score = score_division_triplet(
            parent_to_existing_child_prob=parent_to_existing_child_prob,
            parent_to_candidate_prob=cand.get("prob"),
            parent_child_dist_um=parent_child_dist_um,
            parent_candidate_dist_um=cand["parent_dist_um"],
            sister_dist_um=cand["sister_dist_um"],
            divergence_um=cand.get("divergence_um"),
            divergence_threshold_um=divergence_threshold_um,
            embed_cos_sim_child=embed_cos_sim_child,
            embed_cos_sim_candidate=cand.get("embed_cos_sim"),
            weights=weights,
        )
        if score == float("-inf"):
            continue
        if score > best_score:
            best_score = score
            best = {**cand, "score": score}
    return best


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _selftest() -> None:
    # A clean, symmetric, well-supported, diverging division should win over
    # a closer-but-asymmetric, unsupported, non-diverging distractor.
    genuine = {
        "id": 1, "prob": 0.42, "parent_dist_um": 5.0, "sister_dist_um": 6.0,
        "divergence_um": 8.0, "embed_cos_sim": 0.9,
    }
    distractor = {
        "id": 2, "prob": 0.05, "parent_dist_um": 3.0, "sister_dist_um": 9.0,
        "divergence_um": 1.0, "embed_cos_sim": 0.1,
    }
    result = find_best_second_daughter(
        parent_id=0, existing_child_id=10,
        parent_to_existing_child_prob=0.5,
        candidates=[genuine, distractor],
        parent_child_dist_um=4.5,
        divergence_threshold_um=2.25,
        embed_cos_sim_child=0.85,
        max_parent_dist_um=9.0,
        max_sister_dist_um=14.0,
    )
    assert result is not None, "should find a valid second daughter"
    assert result["id"] == 1, f"should prefer the genuine division, got {result}"

    # A candidate whose divergence is below threshold must be hard-rejected,
    # even if every other signal looks perfect.
    non_diverging_but_otherwise_perfect = {
        "id": 3, "prob": 0.9, "parent_dist_um": 5.0, "sister_dist_um": 6.0,
        "divergence_um": 1.0, "embed_cos_sim": 0.99,
    }
    result2 = find_best_second_daughter(
        parent_id=0, existing_child_id=10,
        parent_to_existing_child_prob=0.5,
        candidates=[non_diverging_but_otherwise_perfect],
        parent_child_dist_um=4.5,
        divergence_threshold_um=2.25,
        embed_cos_sim_child=0.85,
        max_parent_dist_um=9.0,
        max_sister_dist_um=14.0,
    )
    assert result2 is None, "divergence gate must hard-reject regardless of other signals"

    # Distance gates must still apply even to a high-probability candidate.
    too_far = {
        "id": 4, "prob": 0.99, "parent_dist_um": 50.0, "sister_dist_um": 6.0,
        "divergence_um": 8.0, "embed_cos_sim": 0.9,
    }
    result3 = find_best_second_daughter(
        parent_id=0, existing_child_id=10,
        parent_to_existing_child_prob=0.5,
        candidates=[too_far],
        parent_child_dist_um=4.5,
        divergence_threshold_um=2.25,
        embed_cos_sim_child=0.85,
        max_parent_dist_um=9.0,
        max_sister_dist_um=14.0,
    )
    assert result3 is None, "distance gate must reject a too-far candidate regardless of score"

    print("ALL SELF-TESTS PASSED")
    print("genuine-vs-distractor winner:", result["id"])
    print("non-diverging correctly rejected:", result2)
    print("too-far correctly rejected:", result3)


if __name__ == "__main__":
    _selftest()
