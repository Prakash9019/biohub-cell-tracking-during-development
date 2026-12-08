# Biohub final graph-level optimization pass

Date: 2026-09-15

## Decision

The baseline-relative graph residual is the new best local artifact, but it is
**not a Kaggle submission candidate** under the predeclared gate.

```text
BASELINE:          0.923010 local / 0.947 public
DIVISION RESIDUAL: 0.927739 local
GRAPH RESIDUAL:    0.928074 local
DELTA VS RESIDUAL: +0.000334
SHIP:              NO
```

It beats the division residual and improves adjusted edge Jaccard, so it can be
retained as the local graph candidate. It does not reach the required `0.94`
local score for Kaggle preparation. No notebook was packaged and no submission
was made.

## Implementation

The detector, embeddings, K=8 cache, T=5 checkpoints, and division-residual
graph were frozen. The new pass adds only graph-level behavior:

- Five-frame event record construction is vectorized without changing features.
- The division residual is the prior; doing nothing has zero delta utility.
- Continuation, swap, orphan, no-parent, and atomic-division hypotheses pay an
  explicit edit cost and must clear a component-level safety margin.
- Existing validated divisions are locked against continuation replacements.
- Connected small components use exact selection; large components use
  deterministic conflict-safe selection to avoid exponential runtime.
- At least 99.5% of prior edges must survive or the movie falls back exactly.
- Candidate endpoints must exist in the submitted node set and use authoritative
  submission frame/coordinate metadata.

The last constraint fixed a material cache identity problem. Many apparently
strong alternatives referenced detector-side nodes that had been removed from
the final submission. Two hard-movie node IDs also had sidecar frame values that
differed from the authoritative submission. Invalid candidates are now excluded
before graph construction.

## Results

| Metric | Baseline | Division residual | Graph residual |
|---|---:|---:|---:|
| Competition score | 0.923010 | 0.927739 | **0.928074** |
| Raw edge Jaccard | 0.916659 | 0.916847 | **0.917180** |
| Adjusted edge Jaccard | 0.921397 | 0.921585 | **0.921920** |
| Division Jaccard | 0.016129 | **0.061538** | **0.061538** |
| Node recall | 0.985551 | 0.985551 | 0.985551 |

| Graph-residual statistic | Value |
|---|---:|
| Mean movie score | 0.942699 |
| Median movie score | 0.940709 |
| Worst movie score | 0.812851 |
| 44b6 mean | 0.948676 |
| 6bba mean | 0.936722 |
| Worst movie delta | 0.000000 |
| Best movie delta | +0.001848 |
| Changed edges | 108 |
| Added edges | 54 |
| Removed edges | 54 |
| Divisions added / removed | 0 / 0 |

Only `6bba_09961292` and `6bba_12665c0e` improved. No validation movie
regressed. The accepted graph contains 52 local events, preserves all existing
division counts, and changes approximately `0.04%` of prior edges.

The score-cache graph pass took `147.47 s` (`2.46 min`) on the GTX 1650. The
measured cold full-K=8 reference remains approximately `19.35 min`; both are
well below two hours and the Kaggle 12-hour limit. The score cache is an offline
validation acceleration and is not required for correctness.

## Counterfactual headroom

The graph contains `10,565` edge TP, `480` edge FP, and `474` edge FN. A
micro-Jaccard estimate gives:

- Adding one missing true edge: approximately `+0.000087` edge Jaccard.
- Replacing one wrong edge with the true edge: approximately `+0.000166`.
- Adding one missing correct division: approximately `+0.001538` competition score.
- Replacing one false division with a true division: approximately `+0.001659`.

Correct divisions remain roughly an order of magnitude more valuable per event,
but the current T=5 division evidence did not clear the conservative graph
margin. Increasing division count or weight without new evidence would be unsafe.

Across all validation GT edges, the remaining error classification is:

| Category | Count |
|---|---:|
| Node missing beyond 7 um | 171 |
| Localization/matching conflict | 16 |
| K=8 candidate missing | 85 |
| Correct candidate not rank 1 | 212 |
| Rank-1 candidate omitted without conflict | 0 |
| Division error | 34 |
| Graph occupancy conflict | 16 |

For `44b6_c50204e0`, 277 of 325 GT edges are present. Its 48 errors decompose
into 21 missing-node/radius failures, 14 ranking failures, 12 missing candidates,
and 1 division error. There are zero plain optimizer omissions and zero graph
constraint errors. The graph residual changed one continuation in this movie
and neither improved nor regressed its `0.812851` score.

## Final conclusion

Graph-level relative hypothesis testing works and provides a real, stable
`+0.000334` gain over the division residual, but it does not provide the scale
of improvement needed for `0.98`. The most important remaining bottleneck is
hard-movie node/candidate quality, followed by full-candidate continuation
ranking. Graph optimization is not the dominant error source after endpoint
identity alignment.

The requested stopping condition is met: this pass was tested once, did not
reach `0.94`, and should not trigger another model, K, threshold, or public-LB
experiment.
