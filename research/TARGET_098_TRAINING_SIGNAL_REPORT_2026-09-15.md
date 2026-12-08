# Biohub T=5 training-signal report

Date: 2026-09-15

## Decision

**NO SHIP.** The sparse-label correction removed the previous 6bba ranking
regression, but the retrained model did not improve the actual graph metric.
All 16 movie optimizations triggered the exact baseline fallback, so the T=5
OOF graph remained at `0.923010`. The validated division-residual solution at
`0.927739` remains the best local candidate and `BASELINE_0947` remains intact.

No Kaggle notebook or competition submission was created from these weights.

## What was wrong

Continuation unknowns were already masked correctly when either endpoint could
not be mapped to sparse Biohub annotations. The important defects were:

- Hard negatives were selected only around positive sources, omitting strong
  same-target alternative parents.
- Division pairs from sources with only one annotated child were forced to
  zero, although sparse labels cannot prove that a second daughter is absent.
- The no-parent head had no training loss.
- The model relearned absolute continuation scores and could overwrite a linker
  whose raw top-1 accuracy was already approximately `0.999`.
- Inference initially used calibrated edge utilities as division feature inputs
  and applied edge temperature to the division head; both were aligned with the
  training definition before graph evaluation.

The fix keeps T=5 edge-token attention and frozen embeddings, adds same-source
and same-target hard alternatives, masks ambiguous division pairs, adds a
low-weight no-parent objective, learns only a bounded `+/-0.25` residual around
the linker logit, and fits one temperature on training-embryo continuation
labels only. The current attention already compares nearby edge tokens within a
frame tile, so no SuperGlue-style rewrite was justified.

## Evidence

The label audit covers 16 movies and `3,548,485` raw candidates:

| Signal | Count |
|---|---:|
| Known continuation positives | 10,767 |
| Known continuation negatives | 7,325 |
| Unknown candidates with an unmapped endpoint | 3,530,393 |
| Ambiguous one-child division pairs previously forced negative | 107,760 |
| Supervised division pairs after masking | 60 |
| Positive division pairs | 34 |
| Real no-parent negatives | 17,921 |
| Low-weight no-parent pseudo positives | 16 |
| Unknown no-parent examples | 127 |

Unknown candidates are now excluded from the continuation loss. One-child
division pairs remain model context but are excluded from division loss. Real
annotations always override pseudo targets.

| Candidate set | Edge recall given matched nodes | Complete two-daughter recall |
|---|---:|---:|
| K=1 | 0.982215 | 0.647059 |
| K=2 | 0.989126 | 0.882353 |
| K=4 | 0.991614 | 0.970588 |
| K=8 | 0.992167 | 1.000000 |

All 34 divisions whose parent and daughters were detected have both daughters
at K=8. Division representation is therefore not the current bottleneck;
scoring and graph utility are. The difficult `44b6_c50204e0` movie has only
`0.9605` K=8 edge recall given matched nodes, versus `0.9922` overall, and its
baseline score is `0.812851`. Existing localization evidence also shows 44b6
has lower node recall (`0.9803`) and higher p95 localization error (`4.8919 um`)
than 6bba (`0.9894`, `3.6788 um`). This supports a future small localization
correction, not a detector rebuild.

## Retrain and graph gate

Exactly one fixed `signal_v2` run trained two embryo-held-out folds on the
system GTX 1650. No K, threshold, loss-weight, or public-leaderboard sweep was
performed.

| Held out | Raw top-1 | T=5 top-1 | Delta | Top-2 / top-4 | Division P / R |
|---|---:|---:|---:|---:|---:|
| 44b6 | 0.998856 | 0.998856 | 0 | 1.0 / 1.0 | 1.000 / 1.000 |
| 6bba | 0.999630 | 0.999630 | 0 | 1.0 / 1.0 | 0.469 / 1.000 |

The wrong-promotion audit found zero changed top-1 targets and zero GT-rank
regressions. No-parent precision and recall remained zero, so that head is not
yet useful. The 6bba division head also overcalls at zero logit with 23 TP and
26 FP.

The complete K=8 graph pass took `1161.0 s` (`19.35 min`) on the local GPU.
Every attempted joint graph retained only `88.9%` to `96.7%` of baseline links,
below the fixed `98%` safety floor, and therefore fell back unchanged. The
result has legal `t -> t+1` edges, maximum in-degree 1 and out-degree 2.

| Final measure | T=5 retrained graph |
|---|---:|
| Competition score | 0.923010 |
| Adjusted edge Jaccard | 0.921397 |
| Division Jaccard | 0.016129 |
| Delta versus baseline | 0.000000 |
| Delta versus division residual | -0.004729 |
| 44b6 mean movie score | 0.916153 |
| 6bba mean movie score | 0.936374 |
| Mean movie score | 0.926264 |
| Median movie score | 0.939785 |
| Worst movie | 44b6_c50204e0, 0.812851 |

The graph release gate fails because neither total score nor division Jaccard
improved. Relaxing fallback or tuning thresholds would turn a calibration defect
into private-leaderboard risk and is not justified.

For the required three-way comparison, the frozen baseline is `0.923010`, T5
signal-v2 is `0.923010`, and the division residual is `0.927739`. Therefore the
current-best production fallback remains the division residual; T5 is not
layered into it and the T5 OOF CSV is a validation artifact only.

## Dense supervision and next action

Dense pseudo supervision is potentially useful only for contested links and
unassigned events that sparse Biohub labels cannot resolve. Existing baseline
tracks can provide low-authority consistency targets, but they cannot be treated
as ground truth because doing so merely distills current errors. Synthetic data
is lower authority still.

FOCUS-3D can generate offline instance and confidence maps. The implemented
evaluator can measure centroid recall, localization, annotation-unmatched rate,
and daughter coverage, but no FOCUS outputs are present, so there is no measured
benefit and it was not used. See `research/FOCUS3D_OFFLINE_TEACHER_AUDIT.md`.

The next highest-value change is not another model run. First replace absolute
graph event costs with baseline-relative replacement utilities and vectorize
five-frame record construction. Then validate a division-aware residual edit
against the stronger `0.927739` division-residual fallback. The model should be
retrained again only after genuinely denser, embryo-disjoint supervision exists.

```text
TARGET: 0.98
CURRENT VERIFIED PUBLIC BASELINE: 0.947
BEST LOCAL VALIDATED CANDIDATE: 0.927739 division residual
T5 SIGNAL-V2 LOCAL GRAPH SCORE: 0.923010
PRIVATE-LB RISK: HIGH if T5 graph costs are enabled; LOW when fallback is retained
SHIP: NO
```
