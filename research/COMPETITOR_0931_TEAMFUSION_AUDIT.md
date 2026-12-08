# Audit: evgendvorkin/biohub-0-931-lb ("Dual-Seed + Harmonic Bidirectional Fusion", Team Fusion v3)

Pulled via `kaggle kernels pull evgendvorkin/biohub-0-931-lb`. Note: the user's
originally-given URL/slug ("biohub-0-923-lb") and score (0.928) do not match
what's actually on Kaggle -- the real, current kernel is `biohub-0-931-lb`,
titled "Biohub 0.931 LB", same author, same lineage. Same shared-ancestor
codebase as our own fork and kunaldesale2408's (identical env var names,
identical function names like `add_safe_divisions_postlink`,
`filter_short_track_components`, `motion_relink_edges`).

25 cells (vs. kunaldesale2408's 8) -- substantially more elaborate: extensive
checksum/integrity verification on every model+source file, a self-contained
internal validator (held-out train videos, reimplements the official metric),
and the two named new mechanisms (dual-seed, harmonic bidirectional fusion).

Audited via 5 parallel agents reading cell8 (imports), cell10 (dependency +
artifact discovery), cell12 (inference patches), cell14 (graph
post-processing, in two halves), cell16 (audit) and cell20 (internal
validator/metric). Findings below are from direct code reads, not comments or
titles.

## 1. Harmonic bidirectional fusion -- CONFIRMED, exact formula found

Lives inside a source-patch to the vendored `predict_unet_transformer.py`
(cell12 rewrites the file on disk via exact-substring replace + `compile()`
syntax check + single-match-count guard, then runs it as a subprocess -- not
runtime monkeypatching). Not present anywhere in cell14 (the post-processing
cell) -- confirmed by whole-file grep for "harmonic"/"BIDIRECTIONAL": zero
hits there.

Mechanism, per frame pair (t, t+1):
- Forward: `edge_logits_pair = model.predict_edges(src, tgt, ...)` (primary
  model, normal direction) -- unchanged from before.
- Reverse: **the same primary model**, called again with source/target
  swapped: `reverse_logits_native = model.predict_edges(tgt, src, ...)`, then
  `.transpose(1, 2)` back into `(n_src, n_tgt)` shape.
- Reverse logits are scale-calibrated to the forward logits (mean/std match,
  ratio clamped to [0.5, 2.0]).
- Fusion, in **probability space** (post-softmax, not on raw logits):
  ```
  forward_prob = softmax(edge_logits_pair, dim=1).clamp_min(1e-8)
  reverse_prob = softmax(reverse_aligned, dim=1).clamp_min(1e-8)
  harmonic_prob = 1.0 / ((1 - w) / forward_prob + w / reverse_prob)   # w = 0.30
  ```
  then renormalized, converted back to logits, and re-calibrated to the
  forward logit scale before overwriting `edge_logits_pair` (so everything
  downstream -- threshold, dual-seed blend, ILP -- is unaware anything
  changed).
- `w` is a **hard-guarded constant**: the patch itself asserts
  `math.isclose(BIOHUB_BIDIRECTIONAL_EDGE_WEIGHT, 0.30, abs_tol=1e-12)` or
  raises -- this specific value is load-bearing/pinned, not a knob meant to
  be swept freely.
- Code comment: "require mutual forward/reverse support in probability space.
  The harmonic mean penalizes a candidate when either temporal direction
  assigns it very low probability."

**This confirms our task's stated hypothesis almost exactly** -- true harmonic
mean of forward and reverse per-edge probability, weighted 70/30 toward
forward, computed by literally re-running the SAME model in the reverse
temporal direction (not a second model, not a heuristic).

**Cost**: this is 2x the edge-scoring forward passes per frame pair (forward +
reverse), on top of whatever dual-seed multiplies it by. Real compute cost,
not free.

## 2. Dual-seed -- confirmed to be a second checkpoint, same architecture

`BIOHUB_SECONDARY_WEIGHTS` points to a second `unet_transformer/split_0/
edge_predictor_best.pth` -- **same architecture, same training method, a
different random seed** (dataset slug: `pilkwang/biohub-temporal-unet3d-
seed314159-v1`, which we already know about and could attach today). It is
NOT a second detection/segmentation network.

Two separate blend sites, both with real hyperparameters:
- **Detection-stage blend**: `BIOHUB_SECONDARY_DETECTION_WEIGHT=0.80`(!),
  mean/std-calibrated, applied to raw per-frame detection logits before NMS/
  thresholding. Guarded by a **"frozen candidate-retention guard"**: if
  blending would drop the detected-candidate count for a frame by more than
  10% relative to primary-only (`retention < 0.90`), that frame silently
  falls back to primary-only detection, logged per-frame to a JSONL audit
  file. (Note: "frozen"/"frame-retention" here is a naming coincidence again
  -- confirmed independently on this notebook too, see section 5 below --
  nothing to do with duplicate/frozen video frames.)
- **Edge-stage blend**: `BIOHUB_SECONDARY_EDGE_WEIGHT=0.15`,
  `BIOHUB_SECONDARY_LINK_MODE=low_margin_consensus`,
  `BIOHUB_SECONDARY_LOW_MARGIN_MAX=0.35`, `BIOHUB_DUAL_SEED_EDGE_THRESHOLD=
  0.48`. The exact blend math isn't in the audited cells (it's inside the
  patched predict script, not shown), but the "low_margin_consensus" naming
  plus the low_margin_max cutoff strongly implies the secondary model is only
  consulted to break ties when the primary's edge-probability margin is
  ambiguous, not blanket-averaged -- consistent with the "calibrated/
  adaptive/low_margin_consensus" mode names we already found in
  kunaldesale2408's notebook (COMPETITOR_0926_COMPARISON.md, Difference 3).
  Same technique, same mode name, independently confirmed.

## 3. Safe-division structural constraints -- THE highest-value finding

A code comment in `add_safe_divisions_postlink` states verbatim:

> `=== PORTED from kunaldesale2408/biohub-cell-tracking (6 div TP vs our 0) ===`
> `Our rule already used orphans, the same d(p,q)+0.15*d(c1,q) score and the`
> `same caps, but had NO structural constraints - which is why it produced`
> `hundreds of forks and never a single TP. Three constraints added below.`

**This is exactly our own situation.** Our `add_safe_divisions_postlink` uses
the identical base formula (orphan search, `parent_dist + 0.15*sister_dist`
scoring, frame/global fraction caps) and has produced 0 TP / dozens of FP all
session (A0: 0/46/23). The base geometry was never the problem -- the missing
piece is three structural gates:

- **C1 -- parent must be mid-track**: `if source_id not in incoming: continue`
  -- a division parent must itself have an incoming edge (not be a
  track-start node). Trivial to add: we already build `incoming` as a set.
- **C2 -- mutual-nearest-neighbor sister test**: the candidate second
  daughter must be the *existing* child's mutual nearest orphan neighbor
  (checked both directions via a KD-tree query from the existing child back
  onto candidates), not merely "within SISTER_MAX_UM". We already build a
  cKDTree over candidates for the parent-distance query; this needs one more
  query from the child's side.
- **C3 -- divergence check** (already hypothesized correctly, now verified
  exact):
  ```python
  s1 = single_successor(existing_child_id)   # None if not exactly 1 out-edge
  s2 = single_successor(candidate_id)
  if s1 is None or s2 is None: continue
  if t[s1] != t+2 or t[s2] != t+2: continue
  if dist(s1, s2) - sister_dist < SAFE_DIV_DIVERGE_UM: continue
  ```
  Both daughters must have an unambiguous single successor exactly one frame
  further out, and their separation must have *grown* by at least
  `SAFE_DIV_DIVERGE_UM` (this variant: 2.0um, tuned down from a prior 2.25um
  -- the value itself isn't hyper-sensitive, both work).

None of C1/C2/C3 need a new model, a new dataset, or new inference -- they're
pure graph-logic additions to a function we already have, using data
structures (`incoming`, `out_by_source`, node `t`/position) we already build
in that same function. **This is the cheapest, most-validated (two
independent teams, both reporting it fixed 0-TP division precision), and
lowest-risk difference in the entire audit** -- cheaper than DeepCenter
(needs a new dataset attachment + real inference cost) and far cheaper than
dual-seed or harmonic fusion (both need new checkpoints and/or patching the
vendored inference script).

A second, separate mechanism -- `OUTPUT_DIVISION_GEOMETRY_FILTER` -- then acts
as a final sanity pass on ANY node that ends up with >1 outgoing edge
(upstream graph, gap-recovery, or safe-div): keeps only the top-2 edges by
score, validates `max(d1,d2) <= DIV_PARENT_MAX_UM` and
`sister <= DIV_SISTER_MAX_UM`, and collapses to a single edge if invalid
(when `DIV_DROP_TO_SINGLE_IF_BAD` is set). We don't have this either -- a
second, independent layer worth porting alongside C1-C3 but lower priority
since it's a backstop, not the primary fix.

## 4. ADAPTIVE_SHORT_TRACK_RESCUE -- confirmed exact, already dormant in our own code

Matches the hypothesis precisely: gated on the base short-track filter having
removed an unusually large fraction of the graph
(`SHORT_TRACK_RESCUE_TRIGGER_REMOVED_FRAC`), then rescues removed components
that are `>= SHORT_TRACK_RESCUE_MIN_LEN` (4) and pass BOTH a mean-edge-
probability floor (`>= 0.88`) and mean-edge-distance ceiling (`<= 3.0um`),
subject to a node budget (`min(150, 1.2% of total nodes)`). Already fully
coded in our own fork (`ADAPTIVE_SHORT_TRACK_RESCUE`, `SHORT_TRACK_RESCUE_*`
all present, count>0), currently off (A0 default 0) -- untested this session,
zero porting cost.

## 5. Frame-retention guard -- confirmed (again) to be an ensembling sanity check, not frozen frames

Same conclusion as the independent check on the OTHER public notebook
earlier: "frame-retention" measures per-frame detected-candidate count after
dual-seed blending vs. primary-only, falls back to primary-only if retention
drops below 90%. Nothing to do with duplicate/frozen video frames (our own
A1 finding). "Frozen" in the code's own naming refers to the hardcoded 0.90
threshold constant, "label-free" to running without GT labels.

## 6. Their internal validator -- edge/adj_edge_jaccard formula verified exact, division-matching has a real bug

Fetched the official `metrics.md` externally to cross-check. Their node
matching (bipartite Hungarian on scaled centroid distance, gated at 7.0um)
and `adjusted_jaccard = max(0, J * (1 - 0.1*(t_pred-t_true)/t_true))` are
byte-for-byte consistent with the real formula (including the
under-prediction-gives-a-small-bonus property we already knew about).

**Their division-matching is NOT a faithful reimplementation**: instead of a
bounded, symmetric ±1-frame bipartite match, it uses whole-graph weakly-
connected-component membership (a lineage graph over an entire video is often
one giant component, making this far more permissive than a windowed check),
extends tolerance backward only (GT division node or its parent, never a
child), and doesn't enforce 1:1 matching between predicted forks and GT
divisions. **Any locally-reported division_jaccard number from this notebook
should not be trusted as LB-calibrated** -- their edge/adj_edge numbers are
trustworthy, their division numbers are not. (Their own official-LB score is
still real, obviously -- this only affects any internal/local division
metric they might print, not what Kaggle scored them.)

## 7. Things not found / not confirmed in the audited cells

- `ILP_DIVISION_WEIGHT=1.2` is never referenced anywhere in cell14 -- the
  actual graph-building/ILP step must happen in an earlier, unaudited cell
  (analogous to our own detection/edge-scoring stage, likely inside the
  patched `predict_unet_transformer.py`). Not yet worth chasing further.
- NMS implementation not found in any audited cell -- must be inside the
  patched vendored script, not shown to us.
- Node extraction from raw detection output is likewise upstream of every
  cell we read (cell14 only ever loads an already-built `.geff` graph).

## Recommended reordering

The user's stated experiment order was B0.1 (DeepCenter, in progress) ->
B0.2 (dual-seed) -> B0.3 (harmonic fusion) -> B0.4 (safe-div) -> B0.5
(combined). Given this audit, **safe-div structural constraints (C1/C2/C3)
are cheaper, lower-risk, and more independently-validated than either
dual-seed or harmonic fusion** -- zero new dependencies, zero new inference
cost, ~20-30 lines in a function we already own, and two separate public
teams both report it as the fix for the exact 0-TP problem we've hit
ourselves all session. Recommend running it right after B0.1 concludes,
ahead of B0.2/B0.3, pending the user's confirmation since they specified an
exact order.
