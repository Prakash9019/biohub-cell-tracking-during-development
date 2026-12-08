"""Experiment B: a simple, deliberately non-Hungarian learned edge linker.

Tests one narrow question: is the SimpleNodeTransformer's own per-target
probability ranking, used directly (argmax, no geometric re-optimisation),
better than the current geometric motion relink?

Algorithm, exactly as specified (per research/AUDIT_LEARNED_EDGES.md section 3-4):
for every target j, take argmax_i P(i -> j); keep the edge only if that
probability >= prob_threshold AND the physical distance <= max_distance_um.
No Hungarian, no fallback -- a target with no qualifying source is left
unlinked, so the learned graph's true recall/precision is measured honestly
rather than being patched over.

This module is pure numpy so it can be tested standalone (see
`_selftest` below) and is also mirrored, edge-for-edge identical logic, into
the Kaggle-side monkeypatch in kaggle_pkg/kernel_v2/patch_learned_edge_experiment.py
(that script runs as a separate subprocess and cannot import this repo's
`experimental` package, so the same math is duplicated there -- see that
file's module docstring for the consistency note).

Deliberately NOT implemented here: division handling, Hungarian assignment,
motion-based cost, any geometric optimisation. This is Experiment A's
replacement for the motion relink ONLY -- divisions are left to the existing,
unmodified safe-division mechanism downstream, per the experiment's scope.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)  # (z, y, x)
DEFAULT_PROB_THRESHOLD = 0.5
DEFAULT_MAX_DISTANCE_UM = 7.0


@dataclass
class LinkerStats:
    candidate_targets: int = 0
    selected: int = 0
    rejected_no_candidate_above_threshold: int = 0
    rejected_distance: int = 0
    selected_probs: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        probs = np.asarray(self.selected_probs, dtype=float)
        return {
            "learned_edge_candidate_count": self.candidate_targets,
            "learned_edges_selected": self.selected,
            "learned_edges_rejected_threshold": self.rejected_no_candidate_above_threshold,
            "learned_edges_rejected_distance": self.rejected_distance,
            "mean_selected_edge_probability": float(probs.mean()) if probs.size else float("nan"),
            "median_selected_edge_probability": float(np.median(probs)) if probs.size else float("nan"),
        }


def learned_edge_linker(
    source_coords_um: np.ndarray,   # (n_src, 3) z,y,x already in physical microns
    target_coords_um: np.ndarray,   # (n_tgt, 3) z,y,x already in physical microns
    source_ids: np.ndarray,         # (n_src,) global node ids
    target_ids: np.ndarray,         # (n_tgt,) global node ids
    probs: np.ndarray,              # (n_src, n_tgt) post-softmax, column-normalised (sum_i probs[i,j] == 1)
    prob_threshold: float = DEFAULT_PROB_THRESHOLD,
    max_distance_um: float = DEFAULT_MAX_DISTANCE_UM,
) -> tuple[list[tuple[int, int, float, float]], LinkerStats]:
    """Return (edges, stats). edges is a list of
    (source_id, target_id, probability, distance_um). No fallback: a target
    that fails either gate is simply absent from the output.
    """
    n_src, n_tgt = probs.shape
    assert source_coords_um.shape == (n_src, 3)
    assert target_coords_um.shape == (n_tgt, 3)
    assert len(source_ids) == n_src and len(target_ids) == n_tgt

    stats = LinkerStats(candidate_targets=n_tgt)
    edges: list[tuple[int, int, float, float]] = []

    if n_src == 0 or n_tgt == 0:
        return edges, stats

    argmax_i = np.argmax(probs, axis=0)          # (n_tgt,) best source per target
    best_prob = probs[argmax_i, np.arange(n_tgt)]  # (n_tgt,)

    for j in range(n_tgt):
        p = float(best_prob[j])
        if p < prob_threshold:
            stats.rejected_no_candidate_above_threshold += 1
            continue
        i = int(argmax_i[j])
        dist = float(np.linalg.norm(source_coords_um[i] - target_coords_um[j]))
        if dist > max_distance_um:
            stats.rejected_distance += 1
            continue
        edges.append((int(source_ids[i]), int(target_ids[j]), p, dist))
        stats.selected += 1
        stats.selected_probs.append(p)

    return edges, stats


def voxel_to_um(coords_vox: np.ndarray, scale: tuple[float, float, float] = VOXEL_SCALE_UM) -> np.ndarray:
    """coords_vox: (..., 3) in (z, y, x) voxel units -> physical microns."""
    return coords_vox.astype(np.float64) * np.asarray(scale, dtype=np.float64)


def gt_edge_rank_diagnostics(
    source_ids: np.ndarray,
    target_ids: np.ndarray,
    probs: np.ndarray,
    gt_pairs: list[tuple[int, int]],   # (gt_source_id, gt_target_id) pairs ALREADY mapped to predicted node ids
) -> dict:
    """For each GT (source, target) pair expressed in the SAME predicted-node-id
    space as source_ids/target_ids: find target's column, rank the true source
    within it (1 = best), and record whether it was top-1/top-3/top-5 and
    whether it cleared the 0.5 threshold. Ranks are 1-indexed; a GT source not
    present in the candidate source list for that frame pair is recorded as
    rank = n_src + 1 (i.e. worse than every real candidate) so it still drags
    down the mean/median honestly instead of being silently dropped.
    """
    src_index = {int(s): k for k, s in enumerate(source_ids)}
    tgt_index = {int(t): k for k, t in enumerate(target_ids)}
    n_src = len(source_ids)

    ranks: list[int] = []
    top1 = top3 = top5 = 0
    probs_at_gt: list[float] = []
    above_threshold = 0
    within_gate = 0
    n_considered = 0

    for gs, gt in gt_pairs:
        j = tgt_index.get(int(gt))
        if j is None:
            continue
        i = src_index.get(int(gs))
        n_considered += 1
        col = probs[:, j]
        order = np.argsort(-col)  # descending probability
        if i is None:
            ranks.append(n_src + 1)
            probs_at_gt.append(0.0)
            continue
        rank = int(np.where(order == i)[0][0]) + 1  # 1-indexed
        p = float(col[i])
        ranks.append(rank)
        probs_at_gt.append(p)
        top1 += rank == 1
        top3 += rank <= 3
        top5 += rank <= 5
        above_threshold += p >= DEFAULT_PROB_THRESHOLD

    n = len(ranks)
    return {
        "gt_pairs_considered": n_considered,
        "gt_pairs_with_target_present": n,
        "gt_edge_top1_accuracy": top1 / n if n else float("nan"),
        "gt_edge_top3_accuracy": top3 / n if n else float("nan"),
        "gt_edge_top5_accuracy": top5 / n if n else float("nan"),
        "gt_edge_mean_rank": float(np.mean(ranks)) if n else float("nan"),
        "gt_edge_median_rank": float(np.median(ranks)) if n else float("nan"),
        "gt_edge_probability_mean": float(np.mean(probs_at_gt)) if n else float("nan"),
        "gt_edge_probability_median": float(np.median(probs_at_gt)) if n else float("nan"),
        "gt_edge_frac_above_threshold": above_threshold / n if n else float("nan"),
    }


def _selftest() -> None:
    """Synthetic sanity check -- no Kaggle, no GPU, runs in milliseconds."""
    rng = np.random.default_rng(0)
    n_src, n_tgt = 5, 4
    src_ids = np.arange(100, 100 + n_src)
    tgt_ids = np.arange(200, 200 + n_tgt)
    src_um = rng.uniform(0, 20, size=(n_src, 3))
    tgt_um = src_um[:n_tgt] + rng.normal(0, 1.0, size=(n_tgt, 3))  # targets near sources 0..3

    raw = rng.normal(0, 0.3, size=(n_src, n_tgt))
    for j in range(n_tgt):
        raw[j, j] += 5.0  # make source j the clear winner for target j (identity-ish)
    probs = np.exp(raw) / np.exp(raw).sum(axis=0, keepdims=True)
    assert np.allclose(probs.sum(axis=0), 1.0), "column softmax must sum to 1"

    edges, stats = learned_edge_linker(src_um, tgt_um, src_ids, tgt_ids, probs,
                                       prob_threshold=0.5, max_distance_um=7.0)
    print(f"selftest: {len(edges)} edges, stats={stats.summary()}")
    assert stats.candidate_targets == n_tgt
    assert stats.selected + stats.rejected_no_candidate_above_threshold + stats.rejected_distance == n_tgt
    for s, t, p, d in edges:
        assert p >= 0.5 and d <= 7.0

    gt_pairs = [(int(src_ids[j]), int(tgt_ids[j])) for j in range(n_tgt)]
    diag = gt_edge_rank_diagnostics(src_ids, tgt_ids, probs, gt_pairs)
    print(f"selftest gt-rank diagnostics: {diag}")
    assert diag["gt_edge_top1_accuracy"] == 1.0, "constructed case must have GT as top-1"

    print("learned_edge_linker self-test PASSED")


if __name__ == "__main__":
    _selftest()
