# Phase 1B: is 0.945+ reachable, and what would it take?

## 1. Verified >=0.945 notebook search: exhaustive, and empty

Three independent discovery strategies were run in parallel: (a) title-keyword
search ("0.95"/"0.96"/"0.97") across the Code tab, (b) inspecting every
notebook from authors with visible experiment ladders (aagneye's v23-v25
series, lepus2's rescore analysis), (c) cross-referencing the top-20 real
leaderboard team names against Kaggle's own user/notebook search. ~24
candidate notebooks were opened and their actual Kaggle "Public
Score"/"Best Score" page fields read directly (never trusting a title).

**Result: zero genuine >=0.945 public notebooks found.** Every candidate
fell into one of these buckets:

- **Never actually submitted / no score field at all**: `nekkon/the-linking-radius-is-8-4-um`
  (pure GT-statistics essay, placeholder submission.csv), `busyaprime/...doubled-in-two-days`
  (leaderboard-dynamics analysis, 3 PNGs only, 0 predictions),
  `tomasa2/what-i-measured-and-what-i-got-wrong` (0 output files),
  `harshitsama/biohub-0-950-baseline-explained-reproducible` (successful run,
  real output files, but genuinely **no Public Score badge anywhere on the
  page** — the claimed 0.950 cannot be verified through Kaggle's own scoring
  UI at all), several `aagneye` notebooks (explicitly self-labeled
  `official_score_claim=false` in their own output receipt).
- **Run literally failed**: `amanatar/0-966-biohub-top-0-1-solution-exploit`
  ("51.8 second run - failure", 0 output files) and
  `saitejabandaruin/biohub-masterpiece-tracker-version-21` (crashed after
  partial output).
- **Genuinely scored, but well below 0.945**: everything else checked scored
  0.829-0.940 (`anvithpothula/biohub-x56` at 0.940 sits exactly at the known
  ceiling; `queystanle/biohub-first-place` at 0.829 is the title's irony
  taken to its logical extreme).
- **The single most important negative-but-clarifying finding**: two
  notebooks (`amanatar/improved-metric-hack-last-call`,
  `kaiwalyaatulraut/biohub-solution`) show **0.966 in Kaggle's own Code-tab
  search-result listing** (sorted by score) but **0.885 on their own,
  individually-loaded page**. The list view is serving a stale,
  pre-metric-patch cached score; the notebook's real, current page reflects
  the post-patch reality. This is a live, first-hand confirmation of exactly
  the "metric hack" cluster this session already knew about from memory (a
  pre-rescore inflated band that collapsed after the fix) — and it means
  **any score seen in a Code-tab list view, not the notebook's own page,
  must be treated as potentially stale and re-verified individually.**
- **Confirms real top scorers do not share their code**: `Pilkwang Kim` is
  genuinely rank #30 on the live leaderboard at 0.946 (re-verified this
  session), but none of his ~4 public notebooks exceed 0.912. `enddl22`
  (username `inkyusa`) is genuinely rank #18 at 0.949, but both of his public
  notebooks score only 0.901-0.902. **The real 0.94+ techniques are not
  publicly inspectable anywhere we could find** — this negative result is
  itself the deliverable, not a failure to search hard enough.

## 2. `lepus2`'s rescore analysis (read in full — the most substantive single
source found this pass, even though it's not itself a scored submission)

Cites the actual metric patch directly from the host's repo
(`github.com/royerlab/kaggle-cell-tracking-competition`): before the patch,
division matching used weak-connectivity topology with **no distance
constraint to the real ground-truth division location** — a fork could be
manufactured anywhere in the same connected component and still count. The
patch added the same `max_distance=7.0um` constraint already used for node
matching. Using a real 1,428-row LB snapshot from *before* the final
rescore, the author found 150 teams (10.5%) clustered in 0.945-0.955 with
suspiciously low variance (122 teams tied at exactly 0.950, std dev
0.00096) — a signature of shared/copied exploit code, not independent
solutions. A simulated ~-0.10 correction on that band would drop bronze
cutoff from 0.950 to 0.903 and silver from 0.952 to 0.918. This is
consistent with — and gives concrete mechanism for — this session's own
memory fact that the post-rescore leaderboard top is 0.942, not the
higher figures that circulated pre-patch.

The author's own priority ordering for **genuine** (non-exploited) gains,
for what it's worth as a data point: (1) detection quality/threshold —
largest observed effect; (2) tracking/ILP linking weights; (3)
gap-closing/motion relinking; (4) division handling — lowest weight, easiest
to lose points on. A rule-based (no-ML) DoG-blob-detection + Hungarian
baseline reached 0.826; a "3D U-Net centre head + node transformer + ILP"
pipeline (i.e. architecturally identical to ours) reached ~0.90-0.91 in
~15 minutes on a free T4x2 — consistent with our own verified 0.909.

**Important calibration point this reveals**: given the live leaderboard's
current top scores (Sergio Alvarez #1 0.970, top 50 all >=0.944, re-verified
directly this session, well after the metric patch and presumably reflecting
the genuine post-patch state) — and given this pass found no trace of a
surviving exploit cluster at the top of the CURRENT live leaderboard (unlike
the pre-rescore snapshot lepus2 analyzed) — **the current 0.95-0.97 tier
appears to be real, not a metric artifact.** This doesn't contradict the
0.940-0.941 public-code ceiling finding; it sharpens it: the real 0.95-0.97
solutions exist, they're just never shared as public notebooks (see
Pilkwang Kim / enddl22 above).

## 3. Exact reason our current pipeline is capped

(Synthesized from `research/AUDIT_LEARNED_EDGES.md`, a full read-only code
audit already completed this session — not new research, just applied here.)

There are two separate, sequential discard points, in two different
codebases, and BOTH must be fixed for the division term to ever score above
~0, independent of any post-processing tuning:

**Discard A (upstream, inside the vendored `predict_unet_transformer.py`,
GPU-side, before the ILP ever runs):** the transformer produces a dense
`(n_src, n_tgt)` probability matrix via `softmax(dim=0)` — normalized per
TARGET column, so two different daughters CAN legitimately each place their
highest probability on the same parent (one-to-many is representable at this
stage). But immediately after, every candidate below `probs[i,j] > 0.5` is
dropped, and because a column that sums to 1 can have at most one entry
above 0.5, **at most one parent can ever survive per target** — this
threshold, not any downstream logic, is what makes the raw signal
effectively 1:1 before anything else runs. The full dense matrix is never
written anywhere; nothing downstream can ever recover a below-threshold or
losing candidate.

**Discard B (downstream, inside our own notebook, cell 11):** whatever
sparse, ILP-selected edge set survives Discard A is then **wholesale
replaced** by `motion_relink_edges` — a fresh `scipy.optimize.linear_sum_assignment`
(strict Hungarian, enforced 1:1) built from geometry + a small learned-prob
bonus that only applies to pairs the ILP already happened to pick (0.0
otherwise). Because Hungarian assignment is mathematically incapable of
producing a node with two outgoing edges, **any fork structure that
survived Discard A cannot survive this step even in principle** — currently
moot only because Discard A + the ILP's own division weight already forced
zero forks anyway (independently verified this session: at production ILP
weights, the fork-emission bar is mathematically unsatisfiable,
`p2 >= 1.51`), but this would remain a hard blocker even after that specific
weight is fixed.

**Net effect**: our pipeline is not "bad at divisions" due to weak geometric
heuristics (the geometric safe-div bolt-on this session already tuned
extensively) — it structurally cannot ever claim the division term at all
via its current architecture, by two independent, compounding mechanisms.
This matches, exactly, the discussion-forum finding (Luka Duvanov, this
session's prior research pass) that a strict 1:1 linker gets EXACTLY
division_jaccard=0.000 by construction. Since division_jaccard can
contribute at most 0.1 to the combined score, this alone caps our
architecture roughly 0.1 point below whatever a fully-solved division term
would add — consistent with, but not the sole explanation for, the observed
0.90/0.94 plateau (the edge term itself also has real room: our screen32
edge_jaccard is ~0.884-0.885, and the community's own reports put top real
scorers' adjusted_edge_jaccard around 0.92+).

## 4. Where the same information gets discarded a second, independent way

Beyond the discard-A/discard-B "which edges are kept" question, there is a
SEPARATE information loss: the transformer's 64-dim per-node feature vector
(32-dim UNet features + 32-dim positional embedding) is consumed entirely
inside `predict_edges` and never persisted past the dense-probability-matrix
step. Every downstream stage (ILP, motion relink, safe-div, gap-closing)
operates purely on (z,y,x) geometry plus the single scalar `edge_prob` that
survived Discard A — the rich per-node embedding itself is gone. This is
exactly the gap hengck23's highest-engagement discussion thread (this
session's prior research pass) identifies: *"forward the temporal-U-Net's
learned feature channels... into the downstream linking network instead of
discarding them."* Nothing in our pipeline, nor in any public notebook
audited this session (all of which share this same discard pattern), does
this.

## 5. HOCT deep-dive: the actual repo/paper, read directly

Answers to the user's 9 specific questions, grounded in the actual HOCT
paper (arXiv 2607.11754) and repo (`github.com/royerlab/hoct`) code, not
speculation:

1. **Input required**: per-frame integer-labeled instance segmentation masks
   are mandatory (`labels` shape `(T,Z,Y,X)`); raw image is optional (only
   feeds 4 of 19 features); **bare point coordinates are NOT a working input
   path today** — `create_graph_from_points()` exists as a named function but
   its body is a literal `# TODO ... pass` stub.
2. **Can our point-centroid detector feed it?** Not as-is. 15 of 19 node
   features come from mask geometry (equivalent diameter, the 3x3 inertia
   tensor, border distance); a synthetic sphere at a point centroid gives a
   degenerate, near-isotropic inertia tensor, unlike the diverse real-shape
   distribution the pretrained model's standardization stats were fit on —
   this is confirmed as the likely mechanism behind the one prior failed
   attempt on this exact competition. A distance-transform/watershed-from-seeds
   approach is architecturally the right kind of fix (restores real shape
   variation) but is unproven — nobody has tried it here.
3. **Data-format compatibility**: yes, no red flags. Native Zarr/OME-Zarr
   support, lazy dask loading, and **explicit anisotropic voxel-scale
   support** — the README's own worked example uses a (1, 0.5, 0.5, 0.5)
   t/z/y/x scale, i.e. exactly our kind of anisotropic spacing. Auto-tiling
   kicks in above 2500 edges/timepoint. Untested specifically on this
   dataset's actual volume sizes (host confirms this directly).
4. **Runtime**: no clean 3D-CTC benchmark exists in the paper (only a ~2min
   bacteria benchmark). The solver's own default ILP timeout is **2 hours**
   — meaning the documented ~45min/movie prior attempt is well inside what
   the tool is designed to tolerate, not obviously anomalous. Plausible
   (not proven) that OOD sphere features flattened the similarity
   distribution and drove slower ILP convergence.
5. **Division support**: **first-class, not a bolt-on.** The ILP has an
   explicit per-node binary division variable with focal loss upweighting
   divisions 3.5x during training; the code's own comment for disabling
   divisions is "set to a very high value (1e6)" — i.e. turning divisions
   *off* is the special case, on is the default.
6. **CAN IT REPLACE JUST OUR RELINK STAGE — YES, ARCHITECTURALLY DECOUPLED
   (the single most actionable finding of this investigation):** HOCT's
   neural network and its ILP/tracking-solver are separate, independently
   usable pieces. `hoct.tracking.solve_tracking(graph, config)` only
   requires a graph carrying a `similarity` edge attribute and an
   `orphan_prob` node attribute — **it never touches pixels, masks, or the
   neural network.** This means we could populate those two attributes
   directly from our OWN already-trained TemporalUNet+SimpleNodeTransformer
   edge probabilities and hand the result straight to HOCT's native,
   division-first-class, two-pass ILP solver — **entirely bypassing the
   segmentation-mask requirement that sank the one prior attempt.** This is
   unverified as an accuracy win (no one has benchmarked "foreign edge
   probabilities + HOCT's ILP" anywhere), but it is real, code-supported,
   and removes the biggest cost/risk (real instance segmentation) from the
   HOCT option entirely.
7. **Auxiliary embeddings**: no. Current pretrained checkpoints use a fixed,
   standardized 19-dim hand-crafted feature vector; the paper explicitly
   frames avoiding "powerful pre-trained visual encoders" as a selling
   point, not a gap. No config path exists to concatenate our own learned
   embeddings into the neural network without retraining from scratch
   (training code is unreleased). This does not block finding #6 above,
   which bypasses the neural network entirely.
8. **Root cause of the one prior failure, re-examined**: the "OOD masks"
   explanation is the original poster's own inference ("almost certainly"),
   not an isolated/ablated finding. Two additional, previously-unstated
   confounds surfaced: (a) that attempt used `general_v0`, an older
   checkpoint kept only "for reproducibility" — the current default
   `general_v1` and a CTC-specific `ctc_v0` model both exist and were not
   tried; (b) OOD features plausibly interact with the 2-hour ILP timeout
   to compound rather than isolate the accuracy problem. The failure is
   real but may not generalize to a corrected setup.
9. **Is a real-mask path feasible without training our own segmenter?
   Yes, with precedent on this exact competition** — hengck23's discussion
   thread already ran the external FOCUS-3D segmentation model on our own
   train volumes and fed the result toward HOCT, confirming the mechanics
   work. But nobody has reported HOCT's own tracking accuracy on those real
   masks (only a separate, unrelated custom transformer's accuracy was
   measured), and a third user reported FOCUS-3D itself timing out inside a
   Kaggle submission — a real added-runtime risk stacking on top of
   whatever HOCT itself costs.

## 6. Ranked top 3 architectural alternatives (revised after the HOCT deep-dive)

Finding #6 above changes the picture: HOCT's ILP solver, fed with our own
edge probabilities, is a legitimate low-cost integration path that doesn't
require solving segmentation at all — it now sits alongside, not below,
the custom degree-constrained relink option.

Ranked by: (A) evidence of a real, verified path to >=0.945 — none of these
three has direct on-this-dataset evidence, since no public 0.945+ code
exists to compare against; ranked instead by mechanism-level plausibility
and how directly each addresses a *proven* structural limitation above.
(B) expected improvement. (C) runtime. (D) implementation complexity.
(E) compatibility with the current pipeline. (F) fits Kaggle's 12h GPU limit.

### Rank 1 — Degree-constrained joint assignment replacing the Hungarian relink (Point 1 from the existing audit)

Directly fixes Discard B. Keep detection, keep the transformer, keep the
ILP's sparse edge set with real `edge_prob` intact; replace
`motion_relink_edges`'s strict-1:1 Hungarian pass with a degree-constrained
assembly (`in-degree<=1`, `out-degree<=2`) that consumes the ILP's edges
directly instead of discarding them, combined with lowering
`ILP_DIVISION_WEIGHT` (already verified this session to restore fork supply
at `division_weight -> 0.0`, since the current weight makes fork emission
mathematically unsatisfiable). **Not sufficient alone** — Discard A's
0.5 threshold plus per-target softmax still caps what reaches this stage —
but it removes a compounding, independently-fatal blocker at effectively
zero new cost.
- Evidence: mechanism-level (from our own verified code audit + ILP-weight
  math), not a copied technique — but directly derived from a documented,
  reproducible failure mode, not speculation.
- Expected improvement: recovers the division term only insofar as Discard A
  already left usable signal — likely small on its own (single-digit
  division TPs at best, matching v17's already-tested learned-argmax
  finding of real-but-noisy division signal), needs pairing with Rank 2 to
  matter.
- Runtime: **zero additional GPU cost** — notebook-only change, no
  re-inference.
- Complexity: **low** — one function rewrite, no new model, no new dataset.
- Compatibility: high, isolated to one already-well-understood function.
- 12h limit: not a concern at all.

### Rank 2 — Capture the dense pre-threshold probability matrix (Point 2 from the existing audit) and build a proper division-triplet scorer on top of it

Directly fixes Discard A. Monkey-patch `predict_unet_transformer.py` (same
mechanism our cell 9 already uses for TTA/NMS patches) to dump top-K
per-target candidates BEFORE the 0.5 threshold — this is the only place the
genuine below-threshold signal (e.g. a true second daughter that legitimately
lost the per-target softmax competition to a false positive) still exists.
Feed this into a real division-triplet classifier (parent, daughter-A,
daughter-B feature vector: both forward probabilities, geometric symmetry,
divergence-at-t+2, DeepCenter score) rather than the current geometry-only
heuristic — directly targets the discussion-forum finding that division
misses "fail 2-3 independent checks simultaneously" (kevin park) and that
divisions need ~3um effective localization precision (kevin
park/Lime1123), not the nominal 7um.
- Evidence: mechanism is verified (the audit confirms exactly where and how
  to intercept); the *value* of the recovered signal is unverified until
  captured — this is the acknowledged next step from the existing audit,
  not yet executed.
- Expected improvement: potentially the largest of the three, since it's the
  only option that recovers information current genuinely destroys, but
  magnitude is unmeasured until the cache exists.
- Runtime: **real GPU re-inference required** — full 199-dataset caching
  job estimated ~2.3 min/dataset from an earlier session estimate (~7.6h
  total for a full corpus dump; a 32-movie diagnostic-only pass is
  proportionally ~25 min, well within budget for iteration).
- Complexity: medium — requires patching the vendored script (established
  pattern, already used for TTA/NMS) plus a new small classifier trained on
  the recovered candidates; no new external model/dataset.
- Compatibility: high with our own stack; does not depend on any public
  notebook's specific config.
- 12h limit: comfortable even for a full 199-dataset dump; trivial for
  diagnostic-scale runs.

### Rank 3 — HOCT's decoupled ILP solver, fed with our own edge probabilities (revised after reading the actual repo)

**Not** "run HOCT end-to-end" (which does require real instance segmentation
masks and is what previously failed) — this is the narrower, newly-confirmed
integration point: `hoct.tracking.solve_tracking(graph, config)` only
requires a graph with a `similarity` edge attribute and an `orphan_prob`
node attribute, and never touches pixels, masks, or HOCT's neural network.
We already produce a calibrated edge probability per candidate
(`edge_prob`, from our own TemporalUNet+SimpleNodeTransformer) — populating
HOCT's two required attributes from that and calling its solver directly
would replace our Hungarian relink with HOCT's native, focal-loss-trained-
for-divisions, two-pass ILP formulation (explicit binary division variable,
in-degree<=1/out-degree<=2 built into the constraints) **without needing any
segmentation stage at all.** This directly targets the same structural gap
as Rank 1 (a 1:1 linker forfeits the division term by construction) but with
a more mature, published, division-tuned solver instead of a custom
degree-constrained assembly we'd write ourselves.
- Evidence: the decoupling is confirmed directly from the solver's actual
  function signature and code, not inferred — but "foreign edge
  probabilities + HOCT's ILP" has never been benchmarked by anyone, so the
  *accuracy* outcome is unverified.
- Expected improvement: plausibly higher than Rank 1 for the division term
  specifically, since HOCT's ILP was purpose-built and loss-weighted for
  divisions (3.5x during training) rather than being our own quick
  degree-constrained bolt-on — but this is a hypothesis to test, not a
  guarantee.
- Runtime: unknown without testing, but the risk profile is much better
  than running HOCT end-to-end — no segmentation stage, no neural-network
  inference, "only" an ILP solve over a graph of a similar size to what our
  own ILP already handles today. The 45min/movie figure from the one prior
  attempt is NOT expected to apply here, since that number is tied to
  mask-derived (and plausibly degenerate) features feeding the solver, not
  to the solver's cost in isolation.
- Complexity: medium — requires installing/importing the `hoct` package,
  understanding its `ILPSolverConfig`/graph-attribute conventions well
  enough to populate them correctly, but no model training, no mask
  generation, no external segmentation dependency.
- Compatibility: high — sits at exactly the same point in the pipeline our
  own motion-relink stage already occupies, consuming the same edge
  probabilities we already compute.
- 12h limit: low risk given no added segmentation/neural-network stage.

### Rank 4 — Full HOCT (neural network + real segmentation masks), if Rank 3 proves the ILP is worth it

The end-to-end version actually attempted before and found wanting — real
per-frame instance segmentation (e.g. borrowed from FOCUS-3D, cellpose3d,
or stardist3d, all discussed on this competition's forum; training our own
segmenter is out of scope) feeding HOCT's neural network for both edge
similarity AND orphan probability, rather than supplying our own. Only
worth pursuing if Rank 3 (our own probabilities + HOCT's solver) shows the
solver itself is a real win, at which point it becomes worth asking whether
HOCT's own learned similarity is *also* better than ours — otherwise this
carries all of Rank 3's complexity plus a real added segmentation-runtime
risk (one user reported FOCUS-3D itself timing out inside a Kaggle
submission) for an unproven additional gain. Demoted from the original
Rank 3 slot now that the cheaper, decoupled Rank 3 option is confirmed to
exist.
- Evidence: precedent exists for generating real masks on this data
  (hengck23), but HOCT's own tracking accuracy on those masks was never
  measured by anyone.
- Expected improvement: unknown, potentially the ceiling if the neural
  similarity model + real masks meaningfully beats our own transformer.
- Runtime: real risk — segmentation-stage timeouts already reported by a
  third party, on top of whatever the neural network + ILP cost.
- Complexity: highest of all options considered.
- Compatibility: lowest — a genuinely separate pipeline stage.
- 12h limit: the binding constraint; needs careful budgeting or sharding
  across datasets if pursued.

## STOP — awaiting the user's choice of which architecture to implement

Per explicit instruction, no implementation code has been written and no
Kaggle kernel has been modified.
