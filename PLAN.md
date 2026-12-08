# Biohub Cell Tracking — Implementation Plan (REV 3)

Competition: **Biohub – Cell Tracking During Development** (CZ Biohub / Royer Lab)
Team `lakshmisayyapureddy` · deadline **2026-09-29** · 5 submissions/day
This revision written **2026-08-22**. Supersedes REV 2.

REV 3 keeps REV 2's structure and strategy. What changed: every load-bearing claim
was checked against the live Kaggle API and the data on disk. Most held. **Three did
not**, and one important structural fact was missing entirely. Those are §1.

Evidence tags used throughout:
**[LB]** verified Kaggle score · **[LOCAL]** our offline proxy · **[VERIFIED]** checked
this session against API/disk/executed code · **[PUBLIC]** claimed by a public notebook ·
**[UNVERIFIED]** inherited from REV 2, not yet checked

---

## 0. Current position [VERIFIED 2026-08-22, live LB pull]

| | value |
|---|---|
| Best verified score | **0.909** (submission `55242275`, 2026-08-04) |
| Rank | **898 / 2618** |
| Board top | **0.958** |
| Bronze / Silver / Gold cutoffs | **0.917** (r261) / **0.920** (r130) / **0.939** (r15) |
| Gap to bronze / silver | **+0.008** / **+0.011** |
| Submissions used | 7 (5/day available) |
| Days left | ~38 |

Working baseline: det `0.96875` / `GAP_CLOSE_UM 5.8` / `ILP_APPEARANCE 0.0` /
`ILP_DISAPPEARANCE 1.5`, ~15 min/run.

⚠️ **Cutoffs drift up ~1–2 points/month.** REV 2's targets (bronze 0.913, silver 0.914,
"0.95 is above #1 = 0.948") are all stale. Standing still loses rank: the score has not
moved since 2026-08-04 and the rank fell 460 → 898 in that window.

---

## 1. Corrections to REV 2 [VERIFIED]

### 1.1 Confirmed true
- **F1 — the instrument is one embryo wide.** Independently recomputed from GT:
  Kish n_eff of the current 4-dataset proxy = **2.14** (REV 2 said 2.09); 6bba is
  **95.3%** of edge weight within those 4 (REV 2 said 95.6%). ✅
- **All three public artifacts exist**, confirmed via `kaggle datasets files`:
  `pilkwang/biohub-local-association-ranker-unet300-v1` (ships
  `model/local_association_ranker.pt`), `busyaprime/biohub-local-scoring-support-pack`
  (ships `dataset_stats.csv`, `local_score.py`), `pilkwang/biohub-tracking-support-pack-50ep-v1`. ✅
- **199 datasets · 87 division-bearing · 151 GT divisions · 2.82% GT coverage** —
  all four numbers reproduced exactly from disk. ✅

### 1.2 Wrong
- **`experiments/p3_division_ilp_sweep.py` does not exist.** REV 2 says it is "on disk
  and was never run". There is no `experiments/` directory. §1B.1 must be **written**,
  not merely run.
- **LB numbers ~3 weeks stale** — see §0.

### 1.3 Impossible as specified
- **`MAX_EMBRYO_SHARE = 0.15` cannot be satisfied. There are exactly 2 embryos:**
  `6bba` (128 datasets, 84.6% of GT edges) and `44b6` (71, 15.4%). The floor for
  max-embryo-share is **0.5**. Replaced by an explicit `natural` / `balanced` switch
  (§3.1). This also constrains Phase 3: "group-hold-out by embryo" means training on
  **one** embryo and validating on the other.

### 1.4 Missing from REV 2 — and it matters
**The leaderboard scores the same 4 movies that exist in `train/` with GT.**
`test/` contains `44b6_0113de3b`, `44b6_0b24845f`, `6bba_05b6850b`, `6bba_05db0fb1`
— all four also present as `train/<name>.geff` + `.zarr`. [VERIFIED]

Consequence: the LB target is **those specific movies**, scored against denser GT than
our sparse local copies (local GT covers 0.16%–13.5% of them). So every dataset added
beyond the 4 buys **statistical power but is off-target**. The tier ladder therefore
pins the 4 as anchors and reports their subtotal separately from the tier aggregate —
otherwise "better estimate" gets conflated with "estimate of a different thing".

### 1.5 A second, independent instrument failure [LOCAL, this session]
The ÷3.2 local→LB calibration rests on **one** paired point (baseline→A1). The second
pair contradicts it in **direction**:

| config | local | LB |
|---|---|---|
| A1 | 0.8923 | 0.908 |
| A2 | **0.8895** (lower) | **0.909** (higher) |

The proxy got the sign wrong on A2. It is usable for large moves (A1's +0.023),
useless in the ±0.003 band. This is the same conclusion as F1 by a different route.

---

## 2. Target math (unchanged — still drives everything)

```
score = adj_edge_jaccard + 0.1 · division_jaccard
now:    0.909 = ~0.909 (edge) + 0.1 × 0.0000 (divisions)
```

| divJ | adj_edge needed for 0.95 | vs current |
|---|---|---|
| 0.00 | 0.9500 | +0.041 — requires halving every edge error |
| 0.42 | 0.9080 | **±0.000 — 0.95 with zero edge improvement** |
| 0.60 | 0.8900 | −0.019 — 0.95 even if edges get worse |

**The division term is the whole 0.95 target.** REV 2's ceiling argument (34% of the
dense dataset's FP is gate-independent; dense `J_adj` caps at 0.9279) makes edge-only
insufficient. [UNVERIFIED — worth re-deriving on the rebuilt instrument, since it is
the single claim that rules out the edge-only route.]

`divJ = 0.42` ≈ 90 TP / 60 FP / 60 FN of ~150 test divisions. **No public notebook has
non-zero divisions.** Phase 3 is research, not porting.

---

## 3. Phase 0 — fix the instrument, then gate the strategy

### 3.0 [DONE] Manifest over all 199 datasets
`validation/build_manifest.py` → `validation/manifest.csv`. Free, no GPU.

**The prize:** the current proxy uses **1.65%** of the GT you already have on disk
(2,127 of 128,883 edges) and **3 of 151** divisions.

### 3.1 [DONE] PPS-systematic tier ladder
`validation/build_tiers.py` → `validation/tiers.csv`. Anchors pinned; PPS draw on
`n_gt_edges` sorted by `est` (implicit density stratification); certainty-unit handling.

| tier | N | GT edges | n_eff | divisions | floor local | floor LB | GPU |
|---|---|---|---|---|---|---|---|
| current | 4 | 2,127 | 2.14 | 3 / 1 ds | ±0.0230 | ±0.0072 | 0.2 h |
| smoke | 8 | 5,876 | 5.89 | 3 / 1 ds | ±0.0139 | ±0.0043 | 0.3 h |
| **screen** | 32 | 27,601 | 25.36 | 23 / 11 ds | **±0.0067** | **±0.0021** | 1.2 h |
| confirm | 96 | 80,814 | 77.56 | 79 / 44 ds | ±0.0038 | ±0.0012 | 3.7 h |
| full | 199 | 128,883 | 143.0 | 151 / 87 ds | ±0.0030 | ±0.0009 | 7.7 h |

Floors take the **worse** of two noise models (Kish n_eff ratio and GT-edge-count
ratio), so they run ~2× more conservative than REV 2's. They are extrapolations; §3.3
tests them.

`balanced` variants exist for the Phase-3 group-holdout (N=32 → 34 divisions across
18 datasets, embryo split ~69/31).

### 3.2 [DONE 2026-08-22] Smoke run — plumbing check PASSED
Kernel v6, 8 datasets. All three questions answered:

1. **`train/` IS mounted.** Probe output: `COMP_DIR/test: 4 zarr`,
   **`COMP_DIR/train: 199 zarr`**. The main risk to the whole cache plan is cleared —
   no need to attach train as a user dataset.
2. **Tier restriction works.** `VALIDATION MODE: 8 tier datasets (of 8 requested)`.
3. **Offline scoring works** on an 8-dataset submission.

**Bonus result — the pipeline is deterministic and train/test zarrs are identical
for the 4 anchors.** Predicting the anchors out of `train/` reproduced the A2 run's
per-dataset numbers *exactly* (47/2/3 adjJ 0.9054 · 49/0/0 adjJ 1.0366 ·
836/7/9 adjJ 0.9850 · 1088/142/95 adjJ 0.8219). So tier runs are directly comparable
to previous runs, and run-to-run noise is zero — every measured delta is signal.

**Timing: 17.64 min for 8 = 2.2 min/dataset**, confirming the ladder's GPU estimates
(screen ~70 min, confirm ~3.5 h, full ~7.3 h).

⚠️ **Absolute scores are not comparable across tiers.** smoke-8 scores **0.9244** vs
the current-4's 0.8895 purely because the 4 added movies are easier (adjJ 0.92–0.97).
Only deltas *within a fixed tier* mean anything.

**Supports 1B.3 [LOCAL]:** across the 8 datasets divisions are **TP=0, FP=9, FN=3** —
the geometric safe-division addition emits metric-visible false forks on datasets that
contain *no* GT divisions at all (FP=1–2 each), while scoring zero TP anywhere.

### 3.3 [TODO] Validate the instrument on the A1 pair
Two runs over `screen` (pre-A1 config, A1 config) = ~2.4 h GPU.
Pre-registered: **Δ_screen ∈ [0.004, 0.010] refutes the 3.24× inflation.** State it as
refutation, not proof — it cannot show the instrument is "fixed", only that the old
calibration is wrong. Also re-check the A2 sign inversion (§1.5) at the new resolution.

### 3.4 [TODO] Re-screen the "dead" levers — free, off the tier
All four verdicts sat below the old ±0.023 floor: **unmeasured, not dead.**
gap-2 on/off · `MIN_TRACK_LEN ∈ {6,8,10,12,14}` · node-count calibration at
`{1.00, 0.95, 0.90, 0.85}×est` · `GAP_CLOSE_UM ∈ {5.4, 5.8, 6.0, 6.4}`.
Paired cluster-bootstrap over datasets. Expected +0.000 to +0.005.

### 3.5 [RUN 2026-08-22 on screen-32 — 23 of 151 divisions] THE DIVISION ORACLE

`validation/division_oracle.py`. Injects the ideal fork for every GT division
(parent -> nearest predicted node to each true daughter, within 7um), bypassing
the relink, then scores with `summarise`.

⚠️ **Implementation trap, cost me a wrong conclusion.** The metric requires each
fork child to have EXACTLY ONE predecessor - the fork itself
(`_branch_component_evidence`: `predecessors(child) != {pred_div}` -> *malformed*
-> the entire fork is discarded). ~98% of nodes already have a parent, so the
daughter must be **detached from its previous parent** before injection. Without
that detach, every injected fork was silently thrown away and the oracle reported
41% conversion / divJ 0.065. With it: **100% conversion**.

**Result on 23 divisions (11 datasets):**

| | TP | FP | FN | divJ |
|---|---|---|---|---|
| baseline | 1 | 46 | 22 | 0.0145 |
| oracle | **17** | 46 | 6 | 0.2464 |
| oracle, **if 1B.3 removes the pipeline's safe-div FPs** | 17 | **0** | 6 | **0.7391** |

Three things follow, and they reshape the strategy:

1. **The structural half is solved: 17/17 well-placed forks convert, and the
   oracle adds ZERO false forks of its own.** B1 is not the hard part.
2. **All 46 division FPs come from the pipeline's own geometric safe-division
   addition** - none from fork placement. 1B.3 is therefore not a marginal edge-FP
   tidy-up; it is a **precondition for the division term scoring at all**.
3. **B3 caps the ceiling at divJ = 17/23 = 0.739.** 6 of 23 divisions are
   unreachable before linking: 3 daughters unmatched beyond 7um, and 3 where
   **both GT daughters collapse onto a single predicted node**. §6.5's "every
   parent and all 6 daughters were detected" came from 3 divisions and does not
   survive at 23.

**GATE: deconfounded oracle divJ = 0.739 >= 0.60 -> the 0.95 route is LIVE.**
(The raw 0.2464 reads as "stop" only because of the removable safe-div confound.)

**But the real problem is now precisely located, and it is B2 (ranking), not B1.**
To reach the divJ = 0.42 that 0.95 needs, with 17 TP and 6 FN, the budget is
`FP <= 17/0.42 - 23 = 17.5`. So a real ranker must find divisions at roughly
**50% precision** while the base rate is ~1 in 23,000 nodes. That is the whole
game, and nothing in the public field does it.

⚠️ Caveats: 23 of 151 divisions (15%); one config (S1, pre-A1); and 1B.3's ability
to remove *all* 46 safe-div FPs is assumed, not yet measured.

---

## 4. Why divisions score exactly 0.0000 — three blockers

| blocker | evidence | fix |
|---|---|---|
| **B1** — the ILP cannot emit a fork at all. A fork is preferred iff `p2 > division_weight − appearance_weight`; post-A1 that is `p2 > 1.0`, unsatisfiable. So there is nothing for the relink to destroy. The relink discarding forks is a *second, independent* issue. | §4.1 [UNVERIFIED — task #7] | §5.1 constants, then Phase 2 |
| **B2** — geometry cannot rank division candidates. `SAFE_DIV_MAX_UM=4.66` vs real splits 7.8–12.9 µm; the "no incoming edge" rule fails against 98% of nodes. Widening radius alone → 468 forks, **0 TP**. | log §6.5 [LOCAL] | Phase 3 learned ranker |
| **B3** — localisation degrades at mitosis (daughter error 6.63 µm vs the 7.0 µm cap). | log §6.5 [LOCAL] | measured by §3.5; Phase 3c if binding |

Detection is **not** a blocker: every GT parent and all 6 daughters were detected.

### 4.1 The ILP fork threshold [VERIFIED 2026-08-22 — REV 2's rule is WRONG]

Re-executed the real `tracksdata` ILP solver over a 240-point grid
(`validation/verify_ilp_forks.py`). REV 2's rule `p2 > division_weight −
appearance_weight` is **incomplete**, and the fix it prescribes does not work as
described.

**Corrected rule (236/240 solves; the 4 exceptions are exact ties at the bar,
which the solver breaks in favour of the fork):**

```
fork iff  p2 >= max( div - app ,  div + dis - p_down )
```

REV 2 compared a fork against only one alternative — d2 starting its own track
(cost `app`). But `node_weight = 0.0`, so the solver has a **third, free option:
drop d2 and its whole continuation entirely.** That adds the `div + dis - p_down`
term, where `p_down` is the gain from d2's onward edge. Post-A1 that second term
**dominates**.

Measured, at production `app 0.0 / dis 1.5`, with `p_down = 0.99`:

| div | bar | p2=0.51 | 0.75 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|
| 1.0 (today) | 1.51 | . | . | . | . | . |
| 0.9 | 1.41 | . | . | . | . | . |
| 0.5 | 1.01 | . | . | . | . | . |
| **0.4** (REV 2's fix) | **0.91** | . | . | . | FORK | FORK |
| **0.0** | **0.51** | . | FORK | FORK | FORK | FORK |

**Three consequences that change §5.1's 1B.1:**

1. **The binding term is `disappearance`, not `division_weight`.** REV 2's table
   claims `div 0.9` yields forks at p2 ≥ 0.95 — it yields **zero**. So does 0.5.
2. **REV 2's headline "div 0.4 → forks at every p2" is false.** Measured: no fork at
   0.51 or 0.90; only at ≥0.95, because the true bar is 0.91, not 0.40.
3. **`division_weight = 0.0` is strictly better than 0.4** if you want to keep A1's
   `dis = 1.5` intact — it opens forks from p2 ≥ 0.75 instead of ≥ 0.95, at no cost to
   the node-count pruning that A1's gain actually came from.

**And a genuine tension REV 2 missed:** A1's +0.007 came ~66–100% from the node-count
penalty driven by `dis = 1.5`, and `dis` is precisely what suppresses forks. Lowering
`dis` 1.5 → 1.0 (with div 0.4) opens forks at **every** p2 tested including 0.51 — but
gives back A1's mechanism. Divisions and A1's gain pull against each other through the
same constant.

**Revised 1B.1:** sweep `division_weight ∈ {0.0, 0.1, 0.2, 0.4}` **jointly** with
`disappearance ∈ {1.0, 1.5}` — not REV 2's `{0.0 … 1.0}` on division alone, which
spends most of its points in a region that provably emits nothing. Confirms the
long-standing `divTP = 0`: at production weights the bar is p2 > 1.51, unreachable.

⚠️ Fork *supply* is not fork *quality*. §6.5 already showed 468 added forks → 0 TP.
This unblocks B1; B2 (ranking) is still what decides whether it scores.

Also claimed [UNVERIFIED]: `probs = softmax(raw, dim=0)` normalises per target column,
so at most one parent per target can exceed 0.5 — the candidate graph is a forest with
no in-degree competition, making the ILP a node/track filter rather than a linker.
Measure `frac_targets_with_colmax <= 0.5` before assuming the linker is fixable
downstream.

---

## 5. Phase 1 — edge gains (0.909 → ~0.918–0.921)

### 5.1 Phase 1B — free instrumentation + three untouched ILP constants (DO FIRST)
Zero submissions; all screened off the rebuilt instrument.

- **1B.0 — instrument.** After `solver.solve(graph)` log to `run_stats.csv`:
  `n_candidate_edges`, `n_ilp_forks` (**expect 0 — a regression assert, not an
  experiment**), `n_candidate_forks` (out-degree ≥2 pre-solve = true fork supply),
  `candidate_coverage` stratified by density, `frac_targets_with_colmax <= 0.5`.
  ⚠️ Set `os.environ["BIOHUB_PRESET"]` or the row is mislabelled (§8 trap).
- **1B.1 — `ilp_division_weight` 1.0 → 0.4.** Write the sweep script (it does *not*
  exist); sweep `{0.0, 0.25, 0.4, 0.5, 0.6, 1.0}` with a **fork-overlay mode**
  (`edges = motion_edges + ILP forks not already present`), since production discards
  the ILP graph.
- **1B.2 — sweep `ilp_disappearance_weight` `{1.5, 2.0, 3.0, 5.0}`.** A1 moved it once
  and never swept. A1's gain decomposes as ~66–100% node-count penalty, ≤+0.001 edge
  quality — i.e. the ILP is a *junk filter*, >20× cleaner than random pruning. That is
  why blind node-count calibration lost 0.011 while A1 gained 0.007. Expected +0.002–0.006.
- **1B.3 — DISABLE the geometric safe-division addition.** With `divTP = 0` it buys
  zero `divJ` and costs edge FP (~5 visible FP/dataset against a ~60 budget). It is also
  a **confound** — leave it on during any ILP A/B and you measure it instead.
  Expected +0.001–0.007.

⚠️ **Sequencing:** E1 and E4 tune the relink and become partial no-ops under any variant
that promotes ILP edges. Conversely `max_edge` — an exact no-op today because the
relink's 10 µm gate dominates — becomes load-bearing under ILP edges. **Decide the
edge-source question (1B.1) before spending submissions on E1/E4.**

### 5.2 Edge levers, in execution order

| id | change | expected | notes |
|---|---|---|---|
| **E1** | `MOTION_RELINK_TIGHT_UM` 6.0 → **4.0**; leave `RELAXED_UM` at **10.0** | +0.003–0.005 | ⚠️ **Never collapse the cascade** — a single gate is −0.014 [LOCAL]. Bracket (4.5,10) and (3.5,10). Do not submit if the rebuilt proxy moves < +0.007 |
| **E3** ★ | read `edge_prob` from the **dense all-pairs matrix**, not just ILP-emitted edges | +0.005–0.015 | The learned term is ~97% inert (flat 0.9 µm flip-radius vs a 4.3–4.7 µm geometric margin). `w` is a snap-to-ILP dial, not a confidence dial. **The only edge change that can plausibly clear silver.** ~200 MB fp32 |
| **E2** ★ | adopt `pilkwang` 22-feature association ranker; blend `0.85·ranker + 0.15·primary` | +0.003–0.006 | **Mandatory guard:** preflight raising on any unsupported feature name + a 3-row probe assert. Feature-name aliasing silently produces garbage |
| **E5** | node refinement (intensity-centroid snap, reject > 2.0 µm) + pre-link duplicate merge at 1.15 µm | +0.001–0.004 | Take for **localisation only** — see §6 |
| **E4** | log-odds rescale with **neutral 0.5** imputation, λ=0.68 | 0 to +0.003 | Only if E3's bracket shows the channel is live. Free bracket first: run `w=0.0` and `w=5.0` locally; spread < 0.010 ⇒ inert |
| **E6** | `ILPSolver(node_weight=…)` from detector confidence + lower `DET_THRESHOLD` | unknown | Untouched by the entire public ladder — that is its appeal |

---

## 6. Closed: the NMS radius [LOCAL, this session]

The bug was real — isotropic 1.625 µm grid, `round(3.0/1.625)=2` → odd-bump → kernel
`(3,3,3)` → suppression radius **1.625 µm, half the intent**. The knob is also
quantised: every `pool_kernel_um ∈ [3.0, 5.0]` gives the same kernel.

Fixed properly (env-driven `legacy`/`cube`/`sphere` patch, unit-tested against the real
Kaggle source) and measured: **local 0.8895 → 0.8808 (−0.0086). Reverted, not submitted.**
`node_recall` fell 0.9818 → 0.9748; the dense dataset worsened on *both* sides
(eFP 142→150, eFN 95→120) — the signature of merging real nuclei. A cube of radius 2
voxels reaches 5.63 µm on diagonals while the 1st-percentile NN distance is 4.3–6.2 µm.

Independently confirms REV 2's "NMS duplicates as the dense-FP cause — refuted".
**Take E5 for localisation, not as the FP fix.**

Method note worth keeping: the scope was mis-estimated **8×** (predicted 0.6% of nodes
removed, actual ~5%) because it was measured on the *final* submission — post-ILP,
post-`MIN_TRACK_LEN` — while NMS acts on **raw detections**. Never size a
detection-stage change from a post-processed node set.

---

## 7. Phases 2–4 (unchanged from REV 2 in substance)

- **Phase 2 — let divisions survive the linker (B1).** Port `beicicc/exp041`
  lines 1731–1776 (second-daughter slot inside the Hungarian) rather than inventing it:
  require `prob ≥ 0.42`, parent distance ≤ 7.2 µm, sister ≤ 8.5 µm; rank
  `−prob + 0.015·raw + 0.006·sister + 0.004·motion`; cap 0.006/frame. Add the parent
  ledger + `assert out-degree ≤ 2` before CSV write. Expected +0.000–0.003 — it is the
  **unblocker, not the win**. Division FP is the known failure mode (2 → 12).
- **Phase 3 — learned division detection. THE 0.95 LEVER.** Target `divJ ≥ 0.42`.
  - *3a, free first:* a true division shows both daughters assigning high probability to
    the same parent. Needs E3 to expose the dense matrix. Gate on precision@k vs the
    1-in-23,000 base rate.
  - *3b, classifier:* both edge probs + agreement, UNet 32-d features at all three
    nodes, µm geometry (parent→child, sister–sister, **symmetry**), local density,
    optionally a 3D patch at t−1,t,t+1 (mitosis = condensation → rounding + brightening).
  - *Hard constraint: only 151 labelled divisions, in 2 embryos.* Augment (XY only,
    **never Z-flip**; swap daughter order — the classifier must be symmetric);
    hard-negative mining (random negatives are useless at this base rate);
    semi-supervised expansion (~5,000 unlabelled real divisions implied by 2.82%
    coverage); **group-hold-out by embryo — which here means train on one, validate on
    the other.**
  - *Threshold:* sweep against `division_jaccard` from the official scorer including
    edge-FP side-effects. Optimise `0.1·divJ − edge damage`, **never AUC.**
    `divJ ≥ 0.25` ⇒ +0.025 LB, proceed.
- **Phase 4 — retraining (margin / fallback).** Train to convergence; division-aware
  loss (`div_upweight: 3.0`); density/hard-example weighting; wider temporal window.
  Dual-seed logit blend ranked **last** — it targets detection, and `node_recall = 0.982`
  says detection is not the bottleneck (⚠️ confirm per-density-bin first).
  Train offline → upload weights as a Kaggle dataset → keep inference load-only.

---

## 8. Operating rules

**Submission protocol**
- ~258 submissions remain. The LB is the only trustworthy signal until §3.3 lands.
- Paired same-day A/B; **one factor at a time**.
- **Never submit a lever whose rebuilt-proxy delta is below 2× the tier's floor.**
- Require a **mechanistic explanation**, not just a positive local delta. Locally-positive
  levers invert on LB.
- Keep one robust fallback submission selected at all times.
- Discount borrowed single-knob estimates from public notebooks by **~3×** — a score in
  someone's title is their whole stack, not that knob.

**Traps (all verified)**
- Score with `summarise`, **never** `evaluate_datasets` (the latter drops the node penalty).
- `BIOHUB_PRESET` in cell 4 is a Python local; cell 5 reads `os.environ` → set both.
- `GAP_CLOSE_MAX_GAP=2` is silently clamped to 1.
- `BIOHUB_RUN_OUTPUT_DIAGNOSTICS` is dead code; `run_stats.csv` is written
  unconditionally → pull diagnostics from any scored run at **zero submission cost**.
- A validation-mode run predicts train movies — its `submission.csv` is diagnostic.
  **Never submit it.**

**Environment**
- Interpreter `C:\Users\plspr\biohub-venv\Scripts\python.exe` (store python is broken).
- Kernel `lakshmisayyapureddy/biohub-motion-division-calibration-fork`, T4, internet off.
- Score offline: `python score_csv.py <submission.csv> [--compare <other.csv>]`.
- Back up the notebook per experiment: `*.ipynb.bak_<tag>`.
- GPU quota ~30 h/week; a normal 4-movie run is ~15 min, a 199-dataset run ~7.7 h.

---

## 9. Sequencing

```
[DONE] manifest (199)  ->  [DONE] tier ladder  ->  [RUNNING] smoke-8 plumbing check
   |
   +-> §3.3 validate instrument on the A1 pair      (2 runs, ~2.4 h GPU)
   +-> §3.4 re-screen the four "dead" levers        (free, off the tier)
   +-> task #7 re-execute the ILP fork threshold    (free, local)
   v
§3.5 DIVISION ORACLE  ->  GATE   ( <0.30 = abandon 0.95, bank ~0.92 )
   v
§5.1 Phase 1B: 1B.0 instrument -> 1B.1 division_weight -> 1B.2 disappearance -> 1B.3 disable safe-div
   v
§5.2 Phase 1: E1 -> E3 -> E2 -> E5 -> E4 -> E6                      ~0.918-0.921
   v
Phase 2: exp041 second-daughter slot (unblocks B1)
   v
Phase 3: learned divisions                          <-- THE 0.95 LEVER
   v
Phase 4: retraining (margin / fallback)
```

---

## 10. Honest assessment

**0.95 is now roughly rank 4** (top is 0.958, so unlike REV 2's read it is no longer
above the leader). It remains reachable **only** through the division term:
`divJ = 0.42` delivers it with zero edge improvement.

The division route is blocked by **structure, not signal** — every parent and daughter
is detected. `beicicc/exp041` solves the structural half in public code. The ranking
half (Phase 3) is the genuine open problem, and **nobody visible has solved it**: no
public notebook has non-zero divisions.

**Realistic expectation:** Phase 0 + Phase 1 reach **~0.918–0.921**, which is bronze and
possibly silver at today's cutoffs — with reasonable confidence, because those levers
are mostly ports of measured public work. **0.95 rides entirely on Phase 3**, and the
§3.5 oracle is what tells you whether to spend the remaining weeks on it or bank the
medal. Run the gate before committing.

**Do these first, in order:** (1) finish rebuilding the instrument — exactly one
experiment (A1) has ever been genuinely measured; (2) run the division oracle.
