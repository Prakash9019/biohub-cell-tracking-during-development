# Target 0.98 deep research decision

Date: 2026-09-15

## Executive decision

Select a hybrid architecture that keeps the proven detector and replaces the
information-losing association tail:

```text
frozen TemporalUNet3D detector and dual-seed baseline
  -> sub-voxel node refinement without encoder drift
  -> full learned node embeddings and morphology
  -> bidirectional pre-threshold top-K candidate union
  -> T=5 node context and HOCT-style edge-token attention
  -> continuation head plus atomic two-daughter event head
  -> parental softmax with an explicit no-parent state
  -> two-pass sparse global optimization
  -> in-degree <= 1 and out-degree <= 2
  -> per-movie safety gate and exact 0.947 fallback
```

This is not a claim that 0.98 has been reached. It is the largest realistic
upside that keeps implementation and runtime risk manageable. The current
division-only residual is a safe milestone candidate, not the final route.

## Leaderboard and metric reality

- The live public leaderboard is based on about 29% of test data; about 71% is
  private. On 2026-09-15 the visible leader was 0.970 and the top ten spanned
  roughly 0.958 to 0.970. No visible public entry had reached 0.98.
- Moving from the proven public 0.947 graph to 0.98 requires +0.033. Public and
  local evidence do not support obtaining that from thresholds or division
  post-processing alone.
- The fixed-threshold local division residual improved total score by +0.004729,
  mostly through division Jaccard. It changed adjusted edge Jaccard by only
  +0.000188 and is supported by two embryo families. Its private risk is medium.
- Competition analysis found that correcting selection with the current feature
  representation is worth only about +0.005 adjusted edge score. The remaining
  gap requires better representations, localization, and multi-frame decisions.
- A public paired-ablation estimate of division Jaccard around 0.22 is not
  identifiable from the leaderboard delta because division edges also affect
  edge Jaccard. Use the official local scorer and report both terms separately.

## What the evidence says

### Detection and localization

The present detector has measured node recall around 0.981 to 0.986. Replacing
it with an unproven segmenter risks losing both nodes and compatibility with the
linker. Competition evidence is especially important here: fine-tuning a dense
label head reduced detection loss from 0.1139 to 0.0107, but total tracking score
fell from 0.9462 to 0.9085 when the shared representation drifted under a frozen
linker.

Preserve the detector as the default. Add a small offset/confidence head on top
of stop-gradient features to improve centroid localization without changing the
embedding distribution consumed by the current linker. Promote it only if
matched-node localization and graph score improve on both held-out embryos.

### Candidate generation

The rich-cache diagnostic measured continuation candidate recall of 0.9940 at
top-K8 conditional on both endpoints being detected. Candidate generation for
ordinary edges is nearly saturated. Complete two-daughter coverage was only 2/3
in the smoke tier, so source-centric second-daughter coverage is the immediate
candidate bottleneck.

Use the union of target-centric top-K8 and source-centric top-K8 before any
probability threshold. Retain raw logits, forward and reverse probabilities,
128-D node embeddings in float16, detector confidence, coordinates in microns,
and compact crop morphology. Never serialize only the final thresholded edges.

### Association representation

HOCT gives the strongest architectural evidence. Candidate tracking graphs have
adjusted homophily near 0.01, and 71% of a true edge's incident neighbors carry
a conflicting label. This explains why ordinary topology-based GNN aggregation
is a poor bet. HOCT instead builds one token per candidate edge and compares
edges through line-to-line geometry. Its controlled ablation scored 0.926 CLB,
versus 0.922 for a geometry-free edge transformer, 0.916 for GAT, and 0.909 for
FAGCN.

Implement a compact HOCT-style scorer rather than integrating the full package:

- T=5 temporal windows centered on each t -> t+1 decision.
- Node inputs: preserved learned embedding, confidence, physical coordinates,
  intensity, local contrast, volume/radius proxy, and trajectory velocity.
- Edge tokens: parent and child node states, displacement, forward/reverse logit,
  motion residual, temporal gap, and local density.
- Edge attention: sparse neighborhood by edge-midpoint distance with line-to-line
  distance bias. Do not aggregate only by shared-node graph adjacency.
- Outputs: calibrated continuation logit, no-parent logit, and an event embedding
  used by the division-pair head.

### Division modeling

Division cannot be isolated by a distance gate. In 73 labeled files, division
steps had median 4.57 um, but useful distance bands contained 24 to 38 ordinary
continuations per division step. Predicted-node distance also includes detector
localization error, so tuning a gate on predictions confounds biology and error.

Score division as an atomic `(parent, daughter_a, daughter_b)` event. The pair
head consumes both edge embeddings plus sister separation, distance symmetry,
pre-split and post-split appearance trajectories, divergence through t+2/t+3,
and child persistence. Use class-balanced focal loss and hard negatives drawn
from high-scoring continuation pairs. The optimizer must select zero, one, or
two children jointly; do not add an independent second edge after matching.

The limited labeled evidence suggests parent peak intensity has some signal
(reported AUC about 0.73), while simple elongation did not. This is a feature,
not a rule. The model should learn it jointly and validation must remain
embryo-disjoint.

### Global optimization

Use two passes:

1. Solve only consecutive-frame edges to create high-confidence tracklets.
2. Solve a sparse tracklet graph for orphan repair, short gaps, and divisions.

HOCT's ablation is decisive: long links alone reduced CLB by 3.2%, while long
links plus the two-pass solver produced the best result. Therefore t+2/t+3
candidates are allowed only in pass two and only to repair missing detections.
The final submitted lineage must use legal graph semantics and pass all schema
and degree checks.

## External methods decision

| Method | Decision | Reason |
|---|---|---|
| HOCT | Adapt core design | Best evidence for edge representation, division-aware constraints, and multi-frame sparse optimization. Full default inference is not used blindly. |
| Trackastra | Borrow T=5 and parental softmax | Strong evidence that temporal context and one-parent normalization matter. Pairwise similarity alone is not enough for division events. |
| CELLECT | Borrow contrastive node training | Its 64-D contrastive embeddings and lightweight inter-frame classifier align closely with our preserved-embedding requirement and runtime target. |
| FOCUS-3D | Offline teacher only | Useful for pseudo-labels or selective sub-voxel refinement, but a full test-time detector replacement risks representation drift and extra runtime. |
| Ultrack | External validation and hypothesis teacher | Multiple segmentation hypotheses and ILP are powerful, but a full-volume replacement is high risk and segmentation-dependent. |
| Cellpose | Reject full-volume use | Violates the runtime preference and has no evidence of sufficient competition gain. |
| Plain GNN | Reject | Candidate edge topology is effectively non-homophilic; message passing aggregates conflicting labels. |
| Final Hungarian overwrite | Reject | Enforces one-to-one assignment and destroys valid two-child events. |

## External data policy

Use external data only when the competition rules permit it and only for
pretraining or validation:

- The public Ultrack zebrafish embryo has matching reported voxel scale
  `(1.625, 0.40625, 0.40625)` and 522 frames, making it the most relevant source
  for self-supervised temporal embeddings and morphology priors.
- Curated DaXi/Ultrack lineages can be an external robustness check if their
  provenance is separate from competition test labels and rule-compliant.
- Synthetic divisions may pretrain pair geometry, but real Biohub labels must
  dominate final calibration. No synthetic-only threshold is eligible to ship.
- Do not pseudo-label Kaggle test movies for supervised selection. That would
  weaken the private-LB argument and may create leakage or transductive risk.

## Validation and ship gate

Primary validation is leave-one-embryo-out: train on `44b6`, validate on `6bba`,
then reverse. Within each held-out embryo report movie and developmental-stage
strata. Random frame splits are prohibited.

For baseline and candidate, report node precision/recall, localization bins,
adjusted edge Jaccard, division TP/FP/FN/Jaccard, total score, mean, median,
worst movie, standard deviation, edge count, division count, graph constraints,
runtime, and peak GPU memory.

A final candidate ships only if all conditions pass:

- Both embryo-family means are nonnegative relative to the exact 0.947 graph.
- Worst-movie regression is no worse than 0.001 unless explained by scorer noise.
- Adjusted edge Jaccard improves; a division-only gain is insufficient for 0.98.
- Division TP improves without a cross-embryo false-positive explosion.
- Performance is stable under one predeclared sensitivity check: top-K 6/8/10
  and event threshold +/-10%. This is a robustness audit, not a tuning sweep.
- Full runtime is below 12 hours; target below 2 hours; peak memory fits Kaggle GPU.
- Every movie passes schema, time, coordinate, and degree invariants.
- Any per-movie exception or safety failure returns that movie's exact baseline.

## Implementation plan without experimentation sprawl

### Wave 1: representation and scorer

1. Freeze and checksum the exact 0.947 code, weights, inputs, and output graph.
2. Repair the rich-cache exporter using semantic model hooks rather than brittle
   notebook source anchors; add an end-to-end Kaggle smoke test for cache shape.
3. Add T=5 sparse event training records from the existing top-K store.
4. Implement a compact node-context plus edge-token transformer and atomic
   division-pair head. Train exactly two embryo-held-out folds with one fixed
   configuration derived from the paper evidence.
5. Calibrate logits out-of-fold and save one model per training embryo fold.

### Wave 2: optimizer and deployment

1. Replace strict Hungarian overwrite with the existing joint event optimizer.
2. Add pass-one tracklet construction and pass-two orphan/gap/division solving.
3. Run one screen-tier paired evaluation, then one confirm-tier run only if the
   screen gate passes. Do not run a parameter grid.
4. Package baseline and final candidate behind one switch with per-movie fallback.
5. Profile the complete inference path before Kaggle submission.

## Honest score outlook

The proven public baseline is 0.947 and the public leader is 0.970. A robust
division residual may move the score into the low-to-mid 0.95 range, but the
evidence does not justify claiming 0.98 from that layer. Reaching 0.98 requires
the T=5 edge-event representation to recover most of the remaining association
errors while preserving node recall and improving division precision. This is
possible in architecture, but it remains unproven until embryo-disjoint scoring.

The practical target ladder is:

- `0.95`: residual division milestone.
- `0.96-0.97`: successful multi-frame edge representation and two-pass solver.
- `0.98`: stretch objective requiring both association and localization gains
  that survive the private-distribution validation gates.

## Sources

- Kaggle leaderboard: https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/leaderboard
- Kaggle private-LB discussion: https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739570
- Kaggle division metric discussion: https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739516
- Kaggle division base-rate analysis: https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/740573
- HOCT paper: https://arxiv.org/html/2607.11754
- HOCT implementation: https://github.com/royerlab/hoct
- Trackastra paper: https://arxiv.org/abs/2405.15700
- Ultrack paper: https://www.nature.com/articles/s41592-025-02778-0
- CELLECT paper: https://www.nature.com/articles/s41592-025-02886-x
