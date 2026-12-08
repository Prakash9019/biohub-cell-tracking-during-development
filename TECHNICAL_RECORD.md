# Biohub Cell Tracking — Consolidated Technical Record

Single-file technical account of everything attempted on this competition: what
worked, what failed, why it failed, and what the failures taught. Consolidates
`EXPERIMENT_LOG.md` (submissions 1–7, experiments A1–A3) and `PLAN.md`
(instrument rebuild, division oracle, ILP solver verification).

**Written 2026-08-22.** Every number is tagged by evidence class:

| tag | meaning |
|---|---|
| **[LB]** | measured on the Kaggle leaderboard — the only unimpeachable signal |
| **[LOCAL]** | measured by the local proxy scorer, which has a known sign inversion |
| **[SOLVER]** | produced by executing the real `tracksdata` ILP solver, not reasoned about |
| **[COUNT]** | a direct count from `run_stats.csv` or a CSV, not a score |
| **[UNVERIFIED]** | asserted in a plan document, never measured |

---

## 1. Snapshot

| | value |
|---|---|
| Competition | Biohub — Cell Tracking During Development (CZ Biohub / Royer Lab) |
| Task | Detect nuclei in 3D+time zebrafish zarr movies, link into lineages with divisions |
| Best verified score | **0.909 [LB]** (submission `55242275`, 2026-08-04) |
| Rank | **898 / 2618** (live pull 2026-08-22) |
| Started at | 0.901 [LB] → +0.008 total |
| Submissions used | **7** of ~265; 0 spent since 2026-08-04 |
| Medal cutoffs | bronze **0.917** (r261) · silver **0.920** (r130) · gold **0.939** (r15) · top **0.958** |
| Deadline | 2026-09-29 |

**Rank decay is real.** The score has been static since 2026-08-04 and rank fell
**460 → 898** in 18 days. Cutoffs drift up ~1–2 points/month; standing still loses
ground.

---

## 2. The metric — five non-obvious properties

```
score            = adj_edge_jaccard + 0.1 · division_jaccard
adj_edge_jaccard = max(0, J · (1 − 0.1 · (N_pred − est)/est))
matching         = DistanceMatching(max_distance=7.0, scale=(1.625, 0.40625, 0.40625))
```

Every one of these cost real time to learn, and several invalidate intuitions
imported from other tracking competitions:

1. **Unmatched predicted nodes are NOT false positives.** An edge is FP only if an
   endpoint matched a GT node that itself carries GT edges. With **2.82% GT
   coverage, ~97% of predicted edges are invisible to the edge term.** This is why
   adding hundreds of speculative forks is nearly free — and why it is also nearly
   worthless.
2. **Non-consecutive edges are silently dropped.** `t_target ≠ t_source + 1` → gone.
   Gap closing must *interpolate intermediate nodes*, not just draw a long edge.
3. **Under-prediction is a bonus**, capped at ×1.10. Over-prediction is penalised.
4. `adj_edge_jaccard` is **weight-averaged** by `w_i = TP+FP+FN`, so dense volumes
   dominate. `division_jaccard` is **micro-averaged**.
5. ⚠️ **Two aggregators exist in `metrics.py`.** `summarise` is leaderboard-faithful;
   `evaluate_datasets` micro-averages the *unadjusted* Jaccard with **no node
   penalty**. A/B-ing with the latter silently measures a different objective.

### 2.1 The rescore — why "0.95" and "0.97" targets in old notes are void

The pre-2026-07-20 board (top 0.982, **122 teams at exactly 0.950**) was inflated by
a **division-metric exploit**: division matching leaned on weakly-connected-component
structure without requiring a predicted fork to be physically near a real one, so
division credit was manufacturable from topology. Hosts patched `division_metrics.py`
to enforce `max_distance=7.0` on forks and **rescored everything** (discussion 727154).

Any target inherited from the pre-patch board is meaningless. The vendored local
scorer contains the **patched** matching — confirmed at `division_metrics.py:122,156`.

⚠️ Public notebook titles like `det-0-9690` / `det-0-96875` are **detection
thresholds, not scores.** Easy to misread as leaderboard results.

---

## 3. Architecture

Current stack (a fork of `praxel/biohub-0-902-motion-division-calibration`,
kernel `lakshmisayyapureddy/biohub-motion-division-calibration-fork`, T4, internet off):

```
TemporalUNet3D detection  →  SimpleNodeTransformer edge scoring  →  ILP graph (tracksdata)
    →  motion relink (REPLACES the edge set)  →  11 post-processing levers  →  submission.csv
```

Runtime **~15 min** for the 4 test movies. `VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)`.

Post-processing levers in execution order — active ones only: drop non-consecutive /
over-long edges (`EDGE_MAX_UM=14.0`) → **motion relink** (tight 6.0, relaxed 10.0,
velocity weight 0.5, learned bonus 1.0) → single-parent repair (a no-op after the
relink) → 1-frame gap closing *with node interpolation* (`GAP_CLOSE_UM=5.8`) →
strict gap-2 recovery → safe division addition (parent 4.66, sister 8.5) → prune
isolated nodes → short-track filter (`MIN_TRACK_LEN=6`) → linefit smoothing.

**Architectural note that explains most failures below:** the motion relink
*discards the ILP graph's edge set and rebuilds it*. So any ILP-side improvement is
invisible unless it survives the relink, and the ILP's real function in this
pipeline is as a **node/track filter**, not a linker.

---

## 4. Submission history — all 7

| # | ref | date | ver | change | score |
|---|---|---|---|---|---|
| 1 | `54992671` | 07-26 | — | Cellpose 2.5D + Trackastra | **no score** — runtime exceeded |
| 2 | `54992688` | 07-26 | — | same, re-run | **no score** — runtime exceeded |
| 3 | `55032345` | 07-27 | — | + fixed double zarr-read, dropped torch downgrade | **no score** — runtime exceeded |
| 4 | `55086247` | 07-29 | v1 | verbatim fork of praxel's public 0.902 | **0.901** |
| 5 | `55100431` | 07-30 | v2 | `GAP2_RECOVERY=1` | **0.901** (neutral) |
| 6 | `55102485` | 07-30 | v3 | **A1: ILP appearance 0.0, disappearance 1.5** | **0.908** ✅ |
| 7 | `55242275` | 08-04 | v4 | **A2: det 0.96875, GAP_CLOSE_UM 5.8** | **0.909** |

---

## 5. What worked

### 5.1 A1 — ILP persistence asymmetry · **+0.007 [LB]**, the only large win

`ILP_APPEARANCE_WEIGHT 0.1 → 0.0`, `ILP_DISAPPEARANCE_WEIGHT 0.1 → 1.5`.

**Mechanism is a precision push, not recall.** Appearance is free and disappearance
is costly, so the solver prefers *dropping a doubtful track entirely* over
terminating it. Nodes −6.4%, edges −6.4%; edge TP still rose 2010 → 2023 while FP
fell 179 → 147 [LOCAL]. Also ~0.8 min faster.

**Decomposition [UNVERIFIED, arithmetic]:** `J · 0.1 · 0.064 · (N/est)` accounts for
**+0.0047 to +0.0070 of the +0.007 — i.e. 66–100% is the node-count penalty term**,
leaving ≤+0.001 attributable to genuine edge quality. Break-even contamination is
0.124% against a 2.82% base rate, so the ILP prunes **>20× cleaner than random**.
That single fact explains why blind node-count calibration lost 0.011 while A1
gained 0.007 — *same term of the metric, opposite selectivity*.

### 5.2 A2 — detection threshold + gap radius · **+0.001 [LB]**

`DET_THRESHOLD 0.9700 → 0.96875`, `GAP_CLOSE_UM 6.0 → 5.8`. Estimated +0.003, got
+0.001. Two axes moved at once so the split is unknown, but the ceiling on *either*
is +0.001. Kept (not negative). **Reading: the detection threshold is already on its
optimum plateau**, consistent with `node_recall = 0.982`.

---

## 6. What failed — the substantive section

### 6.1 Cellpose 2.5D + Trackastra · **architectural failure, 3 submissions burned**

Per-frame Cellpose detection took **~2.9 h/volume × 4 volumes ≈ 11.8 h** [COUNT,
from kernel logs] against the code-runtime limit. Three submissions returned
COMPLETE with no score.

**Why it failed:** not a bug — the wrong shape of model. Cellpose runs a full
segmentation network per frame; the competition needs sparse centroid detection
across a temporal window. The public field had converged on a much lighter
**TemporalUNet3D + node transformer**, which does the same job in ~15 min.

**Cost beyond the submissions:** it also burned the weekly GPU quota (~30 h) down to
~1 h. **Lesson: benchmark one volume end-to-end before running four.**

### 6.2 Gap-2 two-frame recovery · **0.000 [LB]**

`GAP2_RECOVERY=1`: 0.901 → 0.901, exactly neutral. Settled at the time — though see
§7.1: this verdict sat below the instrument's noise floor and is more honestly
*unmeasured* than dead.

### 6.3 Node-count calibration · **−0.011 [LOCAL]**, predicted +0.003

Motivated by `estimated_number_of_nodes` appearing **nowhere** in the notebook, and
under-prediction paying up to ×1.10.

| config | local | Δ | edge TP | edge FN |
|---|---|---|---|---|
| baseline (A1) | 0.8923 | — | 2023 | 104 |
| prune to 0.90 × est | 0.8813 | **−0.0110** | 1988 | 139 |
| prune to 0.75 × est | 0.8753 | **−0.0170** | 1942 | 185 |

**Why it failed:** pruning loses edge TP far faster than the node bonus repays. The
bonus is capped at ×1.10 while edge loss is unbounded. **The lever is real but the
sign is negative** — and A1 proves the *same* term pays handsomely when the pruning
is selective rather than blind.

### 6.4 Division radius widening · **0 TP out of 468 forks [LOCAL]**

| config | local | divJ | div TP | div FP | forks added |
|---|---|---|---|---|---|
| baseline | **0.8923** | 0.000 | 0 | 2 | 0 |
| radii 9/11 | 0.8909 | 0.000 | **0** | 12 | 468 |
| radii 14/15 | 0.8909 | 0.000 | **0** | 12 | 468 |

**Why it failed — the base rate.** ~3 real divisions per ~69,000 nodes = **1 in
23,000**. Geometry cannot rank at that selectivity: our 188 baseline forks landed
**38–73 µm** from the nearest real division. Reaching useful precision needs ~6
forks, several orders of magnitude better than geometry gives.

Independently reproduces the public warning that honest division-chasing is
negative EV. **This is the single most important negative result in the project** —
it is what redirects division work from *geometry* to *learned ranking* (§9).

### 6.5 A3 — NMS suppression radius fix · **−0.0086 [LOCAL], not submitted**

The underlying bug is genuine: `pool_kernel_um=3.0` is consumed as a kernel
**extent**, not a radius, so `round(3.0/1.625)=2` → odd-bumped → kernel (3,3,3) →
suppression radius **1.625 µm, half the intent**. The knob is also quantised: every
`pool_kernel_um ∈ [3.0, 5.0]` yields the same (3,3,3).

Fixing it to a radius-accurate k=5 cube made things **worse**:

| dataset | adjJ | eFP | eFN | node Δ |
|---|---|---|---|---|
| 44b6_0113de3b | 0.9054 → 0.9072 | 2→2 | 3→3 | −1.96% |
| 44b6_0b24845f | 1.0366 → 0.9765 | 0→1 | 0→2 | −3.58% |
| 6bba_05b6850b | 0.9850 → 0.9956 | 7→6 | 9→5 | −5.02% |
| 6bba_05db0fb1 | 0.8219 → 0.8029 | 142→150 | 95→120 | −5.91% |

**Why it failed:** `node_recall` fell 0.9818 → 0.9748 — the cube footprint reaches
**5.63 µm corner-to-corner** while the 1st-percentile nearest-neighbour distance is
only **4.3–6.2 µm**, so it eats into the real distribution and merges genuine nuclei.
The dense dataset got worse on **both** sides (eFP 142→150 *and* eFN 95→120), which
is the signature of over-merging, not duplicate removal.

**Scope was mis-estimated 8×, and the mistake is instructive.** We predicted ~0.6%
of nodes removed; actual ~5%. The prediction was measured on the *final* A2
submission — post-ILP, post-`MIN_TRACK_LEN` nodes — but **NMS acts on raw
detections, a far denser population.** Never size a detection-stage change from a
post-processed node set.

Caveat honestly stated: −0.0086 is itself below the old instrument's ±0.023 floor, so
the *score* delta is unresolvable. The `node_recall` and node-count drops are direct
counts and are real regardless.

### 6.6 Post-hoc graph levers · **noise [LOCAL]**

| config | local Δ | note |
|---|---|---|
| `min_track_len` 8 | +0.0019 | ≈ +0.0006 LB — noise |
| `min_track_len` 10 | −0.0001 | |
| `min_track_len` 14 | −0.0106 | |
| `max_edge` 10 µm | **0.0000** | **exact no-op** — no edge exceeds 8 µm; the relink's 10 µm gate already dominates the 14 µm filter |
| `max_edge` 8 µm | **0.0000** | same |

### 6.7 Two plan claims that turned out to be false

Worth recording because both were stated confidently in a handoff document and both
would have wasted days:

- **"`experiments/p3_division_ilp_sweep.py` already exists on disk, never run."**
  It does not exist anywhere in the repo. It has to be written.
- **"Every parent and all 6 daughters were detected"** (so B3/localisation is not a
  blocker). True at n=3, **refuted at n=23**: 3 daughters are unmatched beyond 7 µm
  and 3 more have **both GT daughters collapse onto a single predicted node**. B3 is
  partially binding and caps the division oracle at 0.739 (§8.2).

---

## 7. The measurement problem — the most expensive lesson

### 7.1 The instrument was broken far worse than "4 datasets" suggests

Validation ran on the 4 movies that exist in both `train/` (with sparse GT) and
`test/`. But **`6bba` is 95.6% of the total edge weight** — it is effectively **one
embryo**.

- Kish effective sample size: **2.09 datasets / 1.09 embryos**
- True resolution floor: **±0.023 local ≈ ±0.007 LB**

**Consequence: A1 (+0.0227 local) is the only experiment ever genuinely measured.**
Gap-2 "neutral", `min_track_len` "noise", node-count "negative", `max_edge` "no-op",
A3 "−0.0086" — *every one of those verdicts sits below the noise floor.* They are
**unmeasured, not dead.**

### 7.2 The proxy also inverts sign

Calibration on two paired points suggested a clean ~3.2× inflation:

| | LB | local | |
|---|---|---|---|
| baseline | 0.901 | 0.8696 | offset −0.031 |
| A1 | 0.908 | 0.8923 | offset −0.016 |
| **delta** | **+0.007** | **+0.0227** | **ratio ≈ 3.2** |

The third point **contradicts it in direction**: A2 measured **0.8895 local (lower
than A1)** but scored **0.909 LB (higher than A1's 0.908)**. So the proxy is usable
for large moves and **useless in the ±0.003 band** — which is exactly the band every
remaining lever lives in.

**Operating rule:** trust direction and ranking only; divide local deltas by ~3 for
an LB estimate; never submit a lever whose local delta is below 2× the tier's floor;
and require a *mechanistic* explanation, not just a positive local number.

### 7.3 Our own estimation track record

| lever | predicted | actual |
|---|---|---|
| node-count calibration | +0.003 | **−0.011 [LOCAL]** |
| A2 det threshold + gap | +0.003 | **+0.001 [LB]** |
| gap-2 recovery | "worth trying" | **0.000 [LB]** |
| A3 NMS fix | ~0.6% nodes removed | **~5% removed, −0.0086** |

**Systematic over-estimation, with a single identified cause:** a score quoted in a
public notebook's title is that author's *whole stack*, not the marginal value of
the one knob being copied. **Discount borrowed single-knob estimates by ~3×** unless
the source isolates the axis.

---

## 8. What was built and verified (2026-08-22)

### 8.1 Instrument rebuild — done

- `validation/build_manifest.py` → `manifest.csv`: all **199** datasets with
  `est, n_gt_nodes, n_gt_edges, n_gt_div, n_frames, embryo, nn_um`.
- `validation/build_tiers.py` → `tiers.csv`: PPS-systematic tiers in cumulative-GT-edge
  space with a hard embryo-share cap — **smoke 8 / screen 32 / confirm 96 / full 199**,
  plus `is_lb_anchor` pinning the original 4 so the anchor subtotal stays separable.
- Kernel gained a **validation mode** (`BIOHUB_TEST_DIR=train` + `BIOHUB_DATASET_LIST`)
  that predicts train movies, so `submission.csv` becomes a diagnostic artifact.
  ⚠️ **A validation-mode run must never be submitted.**
- `kaggle_pkg/kernel_v2/set_config.py` — one command per experiment, auto-backup,
  printed one-axis diff; `--mode test` explicitly `pop()`s the validation vars so a
  stale env cannot leak a diagnostic run onto the board.

⚠️ **Absolute scores are not comparable across tiers.** smoke-8 scores 0.9244 vs
the current-4's 0.8895 purely because the added movies are easier. Only deltas
*within a fixed tier* mean anything.

**Not done:** the 199-dataset detection/pair-prob cache (so sweeps still cost GPU
runs), and the pre-registered A1 re-measure that would refute the 3.24× calibration.

### 8.2 The division oracle — the strategy gate · **PASSED**

`validation/division_oracle.py`. Injects the ideal fork for every GT division
(parent → nearest predicted node to each true daughter, within 7 µm), bypassing the
relink, then scores with `summarise`. Run on screen-32, **23 of 151 divisions**.

⚠️ **Implementation trap that produced a wrong conclusion first.** The metric
requires each fork child to have **exactly one predecessor — the fork itself**
(`_branch_component_evidence`: `predecessors(child) != {pred_div}` → *malformed* →
the whole fork is discarded). Since ~98% of nodes already have a parent, the
daughter must be **detached from its previous parent** before injection. Without the
detach, every injected fork was silently thrown away and the oracle reported 41%
conversion / divJ 0.065. With it: **100% conversion.**

| | TP | FP | FN | divJ |
|---|---|---|---|---|
| baseline | 1 | 46 | 22 | 0.0145 |
| oracle | **17** | 46 | 6 | 0.2464 |
| oracle, if the pipeline's safe-div FPs are removed | 17 | **0** | 6 | **0.7391** |

**GATE: deconfounded divJ = 0.739 ≥ 0.60 → the 0.95 route is LIVE.** The raw 0.2464
reads as "stop" only because of a removable confound.

Three consequences that reshape strategy:

1. **The structural half is solved.** 17/17 well-placed forks convert and the oracle
   adds **zero** false forks of its own. Fork placement is not the hard part.
2. **All 46 division FPs come from the pipeline's own geometric safe-division
   addition.** Disabling it is therefore a **precondition for the division term
   scoring at all**, not a marginal FP tidy-up.
3. **Ceiling is divJ = 17/23 = 0.739**, because 6 of 23 divisions are unreachable
   before linking (3 daughters unmatched beyond 7 µm; 3 where both daughters collapse
   onto one predicted node).

**The problem is now precisely located: ranking, not structure.** To hit the
divJ = 0.42 that 0.95 needs, with 17 TP and 6 FN, the FP budget is
`17/0.42 − 23 ≈ 17.5` — a ranker must find divisions at **~50% precision against a
1-in-23,000 base rate.** Nothing in the public field does this; no public notebook
has non-zero divisions.

### 8.3 The ILP fork threshold · **[SOLVER] — the handoff plan's rule is wrong**

`validation/verify_ilp_forks.py` re-executed the real `tracksdata` solver over a
**240-point grid** (236/240 solves clean; the 4 exceptions are exact ties at the bar,
broken in favour of the fork).

The plan's rule `fork iff p2 > division_weight − appearance_weight` is **incomplete**.
It compares a fork against only one alternative — the second daughter starting her
own track at cost `appearance`. But **`node_weight = 0.0`, so the solver has a third,
free option: drop that daughter and her entire continuation.** Corrected rule:

```
fork iff  p2 >= max( div − app ,  div + dis − p_down )
```

where `p_down` is the gain from the daughter's onward edge. **Post-A1 the second term
dominates.** At production `app 0.0 / dis 1.5` with `p_down = 0.99`:

| div | bar | forks at p2 = 0.51 / 0.75 / 0.90 / 0.95 / 0.99 |
|---|---|---|
| **1.0 (today)** | **1.51** | none — **unsatisfiable** |
| 0.9 | 1.41 | none |
| 0.5 | 1.01 | none |
| 0.4 (the plan's prescribed fix) | 0.91 | only at 0.95, 0.99 |
| **0.0** | **0.51** | 0.75 and above |

**Two findings.** First, **A1 silently made ILP forks impossible** — pre-A1 the bar
was ~0.9, routinely cleared, so forks *were* being produced and then destroyed by the
relink; A1 removed the supply. Second, **the plan's prescribed fix (`div → 0.4`) does
not work as described** — it only forks at p2 ≥ 0.95. Restoring a usable fork supply
needs `div → 0.0`.

Also structurally confirmed: `probs = torch.softmax(raw, dim=0)` normalises **per
target column**, so `probs[i,j] > 0.5` admits at most one parent per target. The
candidate graph is a forest of chains-and-forks with **no in-degree competition at
all** — the ILP's assignment/merge machinery is 100% slack, confirming its role as a
node filter. In dense volumes the column softmax splits across ~2.6 competitors and
the target gets zero candidates → **guaranteed FN**.

---

## 9. Bugs, dead code and traps

| finding | status |
|---|---|
| NMS suppression radius is **1.625 µm**, not the intended 3.0 | real, but **fixing it is negative** (§6.5) |
| `GAP_CLOSE_MAX_GAP=2` **silently clamped to 1** | documented; the preset's env line is misleading |
| `BIOHUB_RUN_OUTPUT_DIAGNOSTICS` is a **dead variable** — `run_stats.csv` is written unconditionally | **exploited**: diagnostics from any scored run at zero submission cost |
| `BIOHUB_PRESET` in cell 4 is a **Python local**; cell 5 reads `os.environ` | must set both, or `experiment_tag` is stale and rows are mislabelled |
| `evaluate_datasets` vs `summarise` disagree (no node penalty in the former) | never A/B with `evaluate_datasets` |
| Division fork children must have **exactly one predecessor** or the fork is discarded | cost one wrong oracle conclusion (§8.2) |
| `--unet-batch-size 4` threaded through but never referenced | cosmetic |
| DeepCenter veto checked **zero** candidates by construction | disabled |
| CSV coords clamped at 0 but not at `shape−1` | unfixed — a node can be emitted outside the volume |
| Local GT is **sparser than scoring GT**; no subset re-weighting reproduces 0.901 | proxy is biased, §7.2 |

---

## 10. Current state

### 10.1 S3 result (kernel v10, completed 2026-08-22 19:25) — **one axis confirmed, one confounded**

Screen-32 diagnostic, A1-era anchor + `BIOHUB_OUTPUT_SAFE_DIVISIONS=0`.

| | S1 | S3 | Δ |
|---|---|---|---|
| score | 0.8762 | **0.8870** | **+0.0108** |
| adj_edge_jaccard | 0.8753 | 0.8870 | +0.0117 |
| division_jaccard | 0.0088 | **0.0000** | −0.0088 |
| node_recall | 0.9883 | 0.9812 | −0.0071 |

**Confirmed — the oracle's precondition holds.** `safe_divisions_added` went
2,322 → **0** and division TP/FP/FN went to **0/0/·** on every dataset. All 46
division FPs came from the geometric safe-division addition, exactly as the oracle
said. `divJ` → 0.0000 was predicted and costs only 0.00088.

⚠️ **But S1 is the wrong baseline, and the isolated 1B.3 value is still unmeasured.**
`raw_nodes` moved 741,390 → 686,904 — a *detection-stage* count that a post-processing
flag cannot touch. Cause: **S1 is `P0_screen32_S1_preA1` with
`ILP_DISAPPEARANCE_WEIGHT = 0.1`**, not 1.5. So S1→S3 spans **two** axes, A1 *and*
1B.3, and the +0.0108 is their sum. The correct baseline is **S2
(`P0_screen32_S2_A1`), which was configured on 2026-08-22 12:56 but never run** —
there is no `kernel_out_S2`.

This is the §7 lesson recurring: the confound was invisible in the score and only
showed up in a raw count. **Always diff `raw_nodes` before believing a
post-processing A/B.**

**Queued:** A4 = submission-7 config + safe-div off, test mode — **kernel v11 pushed
19:41**. It is a clean single axis *against the leaderboard*, because it differs from
the scored 0.909 run by exactly the safe-div flag. Then S2, to close the pair and
recover both the isolated 1B.3 number and the pre-registered A1 Δ_screen (§3.3).

**Then, in order:** `ILP_DISAPPEARANCE_WEIGHT` sweep {2.0, 3.0, 5.0} (A1's actual
mechanism, moved once and never swept) → `MOTION_RELINK_TIGHT_UM` 6.0 → 4.5 with
relaxed held at 10.0 (**never collapse the cascade — a single gate is −0.014 [LOCAL]**)
→ re-screen the four "unmeasured, not dead" levers on the rebuilt instrument.

**The 0.95 question.** Edge work alone cannot get there: the dominant dataset's
`J_adj` caps around 0.9279 [UNVERIFIED], and `divJ = 0.42` would deliver 0.95 with
*zero* edge improvement. The oracle says that route is live and that the remaining
obstacle is a **learned division ranker at ~50% precision on a 1-in-23,000 base
rate** — a genuine research problem nobody visible has solved, against 151 labelled
divisions total. Realistic expectation from the edge ladder alone is **0.918–0.921**,
which is bronze and possibly silver at today's cutoffs.

---

## 11. Reproduction

```bash
# interpreter (the store python is broken)
C:\Users\plspr\biohub-venv\Scripts\python.exe

# configure one experiment (auto-backup + printed one-axis diff)
cd kaggle_pkg/kernel_v2
python set_config.py --preset A4_safediv_off --axis "1B.3 vs A2" --mode test \
    --set BIOHUB_DET_THRESHOLD=0.96875 --set BIOHUB_GAP_CLOSE_UM=5.8 \
    --set BIOHUB_OUTPUT_SAFE_DIVISIONS=0

# push, then submit that kernel version
export KAGGLE_USERNAME=lakshmisayyapureddy; export KAGGLE_KEY="$KAGGLE_API_TOKEN"
python -m kaggle kernels push -p .
python -m kaggle competitions submit biohub-cell-tracking-during-development \
    -k lakshmisayyapureddy/biohub-motion-division-calibration-fork -v <N> \
    -f submission.csv -m "<message>"

# diagnostics from any run (run_stats.csv is always written)
python -m kaggle kernels output lakshmisayyapureddy/biohub-motion-division-calibration-fork

# score offline (~1 min for 4 datasets, ~4 min for 32)
python score_csv.py <submission.csv> [--compare <other.csv>]
```

One variable per experiment. Back up the notebook per experiment
(`*.ipynb.bak_<tag>`). Keep one robust fallback submission selected at all times.

---

## 12. The division economics, recomputed (2026-08-22, later session)

Two corrections to the numbers this whole plan rests on. Both are arithmetic, both
are checkable, and together they move Phase 3 from "research moonshot" to
"demanding but ordinary detection problem".

### 12.1 The "1-in-23,000 base rate" is a population error · **the real rate is 1 in 883**

§6.4 and every plan document since derive the difficulty of division ranking from
"~3 real divisions per ~69,000 nodes = **1 in 23,000**". That divides
**GT-annotated divisions** by **predicted nodes** — two populations separated by
exactly the 2.82% annotation coverage. It is not a base rate of anything.

From `validation/manifest.csv`, over all 199 datasets:

| quantity | value |
|---|---|
| GT divisions | **151** |
| GT nodes | **133,318** |
| `est` (estimated true nodes) | **4,725,117** |
| GT coverage (`gt_nodes/est`) | **0.0282** |
| **divisions per GT node** | **1 in 883** |

GT is a ~2.82% sample of the lineage, so the division rate *per node* is 1 in 883
and the true number of divisions across the 199 movies is ≈ `4,725,117/883` ≈
**5,350**, of which 151 are labelled. Per tier: smoke-8 1-in-2025, screen-32
1-in-1244, confirm-96 1-in-1060, full-199 1-in-883.

**A mitosis detector running over predicted nodes faces a 1-in-883 base rate, not
1-in-23,000 — the difficulty was overstated ~26x.**

### 12.2 Division FP is gated by GT coverage · **a spurious fork costs ~2% of face value**

Read `_pred_division_fork_sets` in `src/eval/tracking_cellmot/division_metrics.py`.
`fp_forks = (considered | evaluable_forks | invalid_forks) - tp_forks`, and the
dominant term is

```python
evaluable_forks = {p for p in pred_forks
                   if p in pred_to_gt and gt_graph.out_degree(pred_to_gt[p]) >= 1}
```

— a predicted fork is FP **only if its parent matched a GT node within 7 µm and
that GT node has at least one GT child.** A fork on a node GT never annotated is
invisible, exactly as for edges (§2 property 1).

Confirmed empirically: the pipeline's geometric safe-division addition emitted
**2,322 forks and produced 46 visible FP** on screen-32 → **1.98%**, matching the
2.82% coverage times the fraction of GT nodes that are not track-ends.

⚠️ One FP term is **not** coverage-gated: `malformed_forks`, added for any fork
whose child has a predecessor other than the fork itself
(`set(predecessors(child)) != {pred_div}`), over *all* forks regardless of
matching. Our forks are well-formed today, so this term is empty — but any
division mechanism that attaches a daughter which already has a parent pays full
price. **Detach before forking** (the same rule that cost one wrong oracle
conclusion, §8.2).

### 12.3 What divJ = 0.42 therefore requires

With oracle recall capped at 0.739 (§8.2), for `D` labelled divisions:
`divJ = 0.74D / (D + FP) ≥ 0.42` → `FP ≤ 0.762·D`. At 2% visibility that permits
`0.762·D/0.02 ≈ 38·D` spurious forks, against `0.74·D/0.0282 ≈ 26·D` correct ones.

> **Target: ~41% precision at ~74% recall against real mitoses** — node-level
> TPR 0.74 at FPR 0.0012, or equivalently **precision@(1.8·D) = 41%** on a
> candidate list. On screen-32 (D=23): ~17 TP, ≤17.5 visible FP, ~875 spurious
> forks permitted — versus the 2,322 forks the pipeline emits today for 1 TP.

This is the same ~50% figure §8.2 quotes, but now with the base rate corrected it
is a normal detection operating point rather than an impossible one.

### 12.4 Measured: a mitosis image signal exists, but morphology is under-resolved

`validation/division_signal_probe.py` — all 151 GT dividers vs 1,225
**frame-matched** mid-track controls (negatives drawn from the *same timepoints*
as the positives, so developmental brightness/size drift is held constant and
cannot be scored as mitosis). 3.5 µm half-cube, foreground restricted to the blob
touching the centre. ROC-AUC per hand feature:

| feature | AUC | pos median | neg median |
|---|---|---|---|
| `d_mean_next` (mean intensity, t minus t+1) | **0.813** | 0.095 | 0.015 |
| `r_fg_next` (foreground voxels, t / t+1) | **0.675** | 1.990 | 1.015 |
| `contrast` | 0.646 | 0.398 | 0.307 |
| `i_peak` | 0.632 | 0.770 | 0.671 |
| `d_elong_next` | 0.341 | −0.355 | 0.093 |
| `bimodal` (two-lobed along major axis) | 0.599 | 0.113 | 0.076 |
| `elong` | 0.557 | 2.234 | 2.157 |

**Read carefully — what carries the signal is not what the plan assumed.** The two
strong features are both *temporal vacancy*: at a divider the parent's position is
brighter and has ~2× more foreground at `t` than at `t+1`, because both daughters
have moved off the parent centroid (real splits are 7.8–12.9 µm apart, against a
3.5 µm cube). The genuinely mitosis-*morphological* features — bimodality 0.599,
elongation 0.557 — are **weak**, which is expected: Z sampling is 1.625 µm and a
nucleus minor axis measures ~0.82 µm here, so sub-nuclear chromatin structure is
barely resolved. The disabled DeepCenter/"image-based mitosis evidence" route
(§6.4's third option) should therefore be **discounted** — that evidence largely
is not in these images at this sampling.

"The cell vacated this spot" is necessary but not sufficient — a fast-moving cell
or a track ending does the same. AUC 0.813 at the node level is nowhere near
TPR 0.74 @ FPR 0.0012.

**But the probe deliberately withheld the strongest available evidence: the
two-daughter pair geometry** (symmetry about the parent, and the transformer's
`edge_prob` on *both* candidate daughters). A ranker operates on candidate
*triplets*, not nodes, and a generator emitting ~30 candidates per real division
raises the in-candidate base rate to ~3%, so the requirement becomes
precision@6%-of-candidates = 41%, a ~13× lift. That is the measurement that
decides Phase 3, and it needs predicted nodes over many datasets.

### 12.5 The blocking artifact

Everything above converges on the one Phase-0.0 deliverable left undone: the
**199-dataset detection + pair-probability cache**. It unblocks 3a (is the
transformer's `edge_prob` on both daughters discriminative?), the triplet-ranker
training set, and every threshold sweep as a cache filter instead of a GPU run.

Sizing: ~4.7M nodes × (4 coords + 32 UNet features) × 4 B ≈ 680 MB; top-5 pair
probs ≈ 23.5M rows ≈ 280 MB. Runtime ~2.3 min/dataset on a T4 → ~7.7 h total, so
**split across ~4 kernel runs of ~50 datasets** (a single run risks the 9–12 h
limit). Costs GPU quota (~30 h/week) but **zero submissions**.

---

## 13. The second-daughter ranker — first non-zero division_jaccard (2026-08-23)

### 13.1 A4's real cause: safe-div is not "strictly dominated" — it's a short-track rescue

Submission `55693052` (A4: A2 baseline + `BIOHUB_OUTPUT_SAFE_DIVISIONS=0`) scored
**0.898 [LB] — down 0.011 from A2's 0.909**, far larger than the division term could
possibly explain (0.1 times divJ, with divJ near zero either way). Reading
`filter_short_track_components` in the kernel (cell 11) explains it exactly: a
component-wide flag `has_division = any(out_count[node] >= 2 for node in members)`
combined with `OUTPUT_KEEP_DIVISION_COMPONENTS=1` (our config) EXEMPTS an entire
weakly-connected component from the `MIN_TRACK_LEN=6` filter if ANY node anywhere
in it has out-degree 2 or more. Since union-find chains everything downstream of a
fork into one component, a single safe-division fork can rescue a large,
otherwise-too-short tail of genuinely correct edges elsewhere in the same lineage.
**Safe-div's real function in this pipeline is majority a short-track-rescue
device, only secondarily a division-scoring device** — its forks cost ~2-6%
visible FP but the exemption side effect is worth far more. This reconciles the
earlier "radius widening is negative" result (widening trades more FP for
diminishing rescue value) with A4 (removing it entirely loses the rescue value
wholesale). **Conclusion: never disable OUTPUT_SAFE_DIVISIONS. Any replacement
division mechanism must run ADDITIONALLY, not instead of it.**

### 13.2 The base-rate correction that actually matters, and the FP-visibility math

`validation/manifest.csv` over all 199 datasets: **151 GT divisions / 133,318 GT
nodes = 1 per 883**, not "1 in 23,000" (that older figure divided GT divisions by
PREDICTED nodes, a population differing by the 2.82% GT-coverage factor). Division
FP is coverage-gated the same way edges are: a fork counts as a visible false
positive only if its parent matches an annotated GT node that itself has a GT
child (`evaluable_forks` in `division_metrics.py`). Measured directly: 2,322
safe-div forks produced 46 FP = **1.98%**. One exception: `malformed_forks` is NOT
coverage-gated — any fork whose child already has a different predecessor is FP
at full price regardless of matching, so a daughter must always be DETACHED
before being forked.

### 13.3 Real GT division geometry, calibrated over all 199 datasets (n=151)

Direct geometry measurement from GT positions:

| quantity | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|
| max(d1,d2) parent-to-daughter (um) | 5.90 | 7.13 | 8.47 | 10.05 | 13.53 |
| sister-sister distance (um) | 8.01 | 10.57 | 12.68 | 14.36 | 20.30 |
| ordinary (non-division) parent motion (um) | 1.15 | 1.86 | 3.35 | 4.04 | -- |

The shipped SAFE_DIV_MAX_UM=4.7 / SAFE_DIV_SISTER_MAX_UM=7.2 are far tighter than
real geometry -- most real divisions cannot pass the gate at all. Confirmed
directly on a real predicted graph (`validation/division_candidates.py`,
screen-32, 15 divisions with both daughters detected): 0% candidate recall at the
shipped 4.66um radius, 100% by 13um. But **60% of recoverable second daughters
are already wrongly claimed by another (poacher) parent** -- an orphan-only rule
(the shipped mechanism's eligibility condition) caps recall at roughly 40% of
what's reachable regardless of radius.

### 13.4 Deep-research: the correct architecture is parental softmax + degree-constrained linking, not Hungarian 1:1

Verified against Gallusser and Weigert, "Trackastra" (ECCV 2024, arXiv 2405.15700):
normalise candidate-edge logits per TARGET (child) over candidate parents at
t-1, with an added constant in the denominator (allows "no parent" i.e.
appearance). This permits one-to-many (division) but forbids many-to-one, by
construction -- no detach logic needed. Link with degree-constrained greedy/ILP
(out-degree <= 2, in-degree <= 1), never a 1:1 assignment. Ablating this
normalisation costs roughly 20% AOGM and roughly doubles missed divisions in
their reported numbers. This is the principled fix; our shipped pipeline's
Hungarian 1:1 relink is exactly the wrong shape and is why forks must be bolted
on post-hoc instead of surviving naturally. Not implemented this session (would
mean rewriting the relink, a much larger change) -- see section 13.6 for what was
implemented instead.

### 13.5 Offline validation harness and the first non-zero divJ

`validation/second_daughter_ranker.py` loads a safe-div-OFF submission.csv
(`kaggle_pkg/kernel_out_S3/submission.csv`, screen-32, 23 real divisions), adds
candidate second-daughter forks, scores the result with the real vendored metric
(`tracking_cellmot.metrics` / `division_metrics`, not the biased local proxy).

Calibration check (mode=original, radius 4.7/7.2, matches shipped ranking
exactly): 1421 forks added, 47 FP (3.3%), 0 TP -- reproduces the known
real-pipeline FP rate almost exactly, confirming the harness is trustworthy, and
reconfirms that the original tight-radius mechanism catches zero real divisions
no matter how faithfully run.

With detach enabled (candidate may be poached from a weak existing link,
weak-link threshold 8.0um) and widened geometry (parent distance up to 13.5um,
sister distance up to 20.5um, matching measured real percentiles), scored against
the real division metric:

| | baseline | plus ranker | delta |
|---|---|---|---|
| score | 0.8870 | 0.8895 | +0.0025 |
| edge_jaccard | 0.8838 | 0.8814 | -0.0024 |
| division_jaccard | 0.0000 | 0.0495 | +0.0495 |

Division TP/FP/FN: 0/0/23 to 5/78/18 (precision 6.0%, recall 21.7%). **This is the
first-ever non-zero division_jaccard measured in this project**, and the local
score net-improved despite only 6% division precision, because the metric weights
divJ by only 0.1 while a fork is FP-visible just 2-6% of the time -- the asymmetry
works in the ranker's favour even at low precision.

Reproduced with weak-link threshold 11um (no change -- the frame/global caps, not
the weak-link gate, are the binding constraint) and with tighter caps and radius
(11.0/16.0um, caps 0.003/0.0015: divJ 0.0339, score +0.0022, roughly proportional
scale-down, not a precision improvement). Adding a hard requirement that the
candidate itself continue to t+2, and a hard score cutoff, also did not move
precision -- confirms the ranking signal (pure geometry, no learned probability
available post-ILP) has hit its ceiling. Getting materially closer to the
roughly-41%-precision target established in section 12.3 needs either the
transformer's dense per-target probabilities (not retained past the ILP stage in
the current architecture, would need a detection-stage code change) or real image
evidence (weak at this Z-sampling per section 12.4) -- not more geometric tuning.

### 13.6 Shipped as an opt-in, off-by-default kernel patch

`kaggle_pkg/kernel_v2/patch_second_daughter.py` inserts
`add_second_daughter_ranker_postlink` into cell 11 (called immediately after the
existing `add_safe_divisions_postlink`, so the section 13.1 rescue behaviour is
preserved, not replaced) and its config block into cell 5, gated by
`BIOHUB_SECOND_DAUGHTER_RANKER` (default "0", so the scored 0.909 baseline is
unchanged unless explicitly enabled). Mirrors the validated offline logic
exactly. Idempotent backup at `*.ipynb.bak_pre_seconddaughter`; revert with
`--revert`.

Status: kernel v13 pushed 2026-08-23, screen-32 diagnostic (real A2 production
config plus BIOHUB_SECOND_DAUGHTER_RANKER=1), queued. Purpose: confirm the real
in-notebook code path matches the offline simulation (no crash, comparable divJ)
before spending a real submission. Config: SD1_screen32 preset, single axis vs
A2 (det 0.96875 / gap 5.8 / ILP 0.0-1.5 / safe-div at production defaults plus
ranker on).

Next: if the diagnostic confirms non-zero divJ with local score at or above
baseline, reconfigure to `--mode test` (real 4 LB movies) with the identical A2
plus ranker config, push, and submit as a clean single-axis test against the
scored 0.909.

**Real kernel v13 result (SD1_screen32, screen-32, real production A2 config
plus ranker on):** scored against real GT with `score_real_run.py`: score
0.8868, divJ 0.0214, division TP/FP/FN 3/117/20 (precision 2.5%, recall 13%) --
worse than the offline simulation's estimate (0.0495 divJ, 6.0% precision). No
clean paired baseline was captured before the plan pivoted to section 14's audit
work, so the true delta from this specific run is still unmeasured.

---

## 14. Learned-edge-linker audit and Experiment A/B (2026-08-24)

Full read-only audit of the transformer -> ILP -> motion-relink chain, done at
the user's explicit request, in `research/AUDIT_LEARNED_EDGES.md`. Headline
finding: there are TWO separate discard points, in two different codebases.
Discard A is inside the vendored `predict_unet_transformer.py` (runs on Kaggle
GPU, before the ILP): the dense `(n_src, n_tgt)` post-softmax probability
matrix (`torch.softmax(raw, dim=0)`, confirmed at the source line to normalise
per TARGET column) is thresholded at `>0.5` and never written to disk -- only
survivors reach the ILP. Discard B is our own notebook cell 11: the ILP's
sparse, `edge_prob`-bearing output is replaced wholesale by
`scipy.optimize.linear_sum_assignment` (strict 1:1), which cannot preserve a
fork even in principle regardless of what the ILP produced. Point 1 (bypass
discard B only, notebook-side, zero GPU cost) was identified as the correct
first experiment; Point 2 (recover discard A, needs GPU re-inference and a
199-dataset cache) was explicitly deferred.

**Experiment A/B implemented:**
- `experimental/learned_edge_linker.py` -- standalone module, argmax_i P(i->j)
  per target, threshold>=0.5, distance<=7.0um, no Hungarian, no fallback (a
  target with no qualifying source is left unlinked). Self-test passes.
- `kaggle_pkg/kernel_v2/patch_learned_edge_experiment.py` -- adds this exact
  logic into cell 9's existing monkeypatch of the vendored script, gated by
  `BIOHUB_LEARNED_EDGE_EXPERIMENT` (default "0", so production is untouched
  when off). Also dumps two small per-dataset diagnostic files (candidate/
  selected/rejected counts, and a top-8-per-target probability list, NOT a
  dense cache) to `learned_edge_diagnostics/`. Anchors verified against both
  the local reference copy and a real pulled kernel copy of the vendored
  script before touching the live notebook; AST-parse-verified after.
  ⚠️ Correctness note: the distance gate uses `voxel_size` (the per-axis
  spacing of the DOWNSAMPLED detection grid, effectively isotropic 1.625um
  after the `[1,4,4]` downsample cancels the native anisotropy), not the raw
  native voxel scale -- at the point in the loop where this gate runs,
  coordinates are still in the downsampled grid, so the native
  `(1.625, 0.40625, 0.40625)` scale would be wrong by the downsample factor.
- Node-id continuity verified empirically before trusting the diagnostic
  dump's cross-referencing: `InMemoryGraph.bulk_add_nodes` assigns `0..N-1` in
  insertion order, and the full `save_graph` -> `.geff` -> `IndexedRXGraph.
  from_geff` round-trip preserves those exact ids (tested directly, not
  assumed) -- so positional indices recorded Kaggle-side match
  `submission.csv`'s `node_id` column exactly for this pipeline.
- `validation/evaluate_learned_linker.py` -- scores both experiment outputs
  with the real `tracking_cellmot.metrics.summarise` (never
  `evaluate_datasets`), computes graph stats (nodes/edges/components), and
  cross-references the top-8 dump against real GT for top-1/3/5 accuracy and
  rank (explicitly reporting the not-found-in-top-8 fraction rather than
  fabricating a rank beyond what was captured). Writes
  `research/LEARNED_LINKER_V1.md`.

**Configuration:** `EXPB_screen32_learned_linker` preset -- identical to the
real A2 production screen-32 baseline (`SD0_screen32_baseline`) except
`BIOHUB_USE_ILP=0`, `BIOHUB_LEARNED_EDGE_EXPERIMENT=1`,
`BIOHUB_LEARNED_EDGE_MAX_DIST_UM=7.0`, `BIOHUB_LEARNED_EDGE_PROB_THRESHOLD=0.5`.
Second-daughter ranker OFF, safe divisions ON (unchanged), pushed as kernel v15.

⚠️ **Process error, corrected:** kernel v14 (`SD0_screen32_baseline`, meant to
be the paired "A" baseline) was pushed and ran for over an hour without
reaching COMPLETE before v15 was pushed on top of it. `kaggle kernels output`
only ever exposes the latest version's result, so v14's run is not
separately retrievable -- **the "A" baseline for this comparison was not
actually captured and must be re-run** once v15 (Experiment B) finishes.
Lesson: always confirm a kernel reaches COMPLETE and pull its output before
pushing the next version, even under time pressure.

## 15. FIRST EXPERIMENT (2026-08-29): frame artifact scan + global registration

### 15.1 Frame artifact scan (E1) -- real, clean result

`validation/frame_artifact_scan.py`, all 199 train datasets, 19,701 consecutive
frame pairs. Fast metrics (mean abs diff, correlation, identical-voxel fraction)
at native resolution; FFT phase-correlation global translation on a (2,8,8)
block-mean coarsened volume for speed (all 3 axes coarsen to exactly 3.25um per
coarse-voxel: 2*1.625 = 8*0.40625 = 3.25).

Initial threshold (corr >= 0.5) produced obvious false positives -- calibrated up
to corr >= 0.85 after a 3-dataset smoke test showed 0.3-0.6-correlation "shifts"
were indistinguishable from ordinary biological frame-to-frame change, not real
acquisition artifacts.

**Result: 1,929 GLOBAL_SHIFT (9.8%) and 947 FROZEN_REPEATED (4.8%) of 19,701
pairs; 162/199 datasets (81%) affected.** Both categories are unambiguous:
FROZEN_REPEATED pairs are bit-exact (`identical_frac=1.0`, `mean_abs_diff=0.0`);
GLOBAL_SHIFT pairs have corr 0.85-0.96 (median 0.91) with shifts up to 19um --
more than 2x the 7um division-matching radius. One dataset
(`6bba_05b6850b`) has 10+ recurring frozen pairs at semi-regular intervals,
suggesting a systematic acquisition issue, not random noise. This independently
confirms (with our own numbers, not just a forum claim) the Kaggle thread
"beware of jumps in ground truth track" (hengck23, 40 upvotes).

### 15.2 Global registration patch -- shipped a real bug, caught it, fixed it

`kaggle_pkg/kernel_v2/patch_global_registration.py`: corrects the motion relink's
COST CALCULATION ONLY for per-frame-pair global shift (FFT phase correlation,
same method as 15.1, reusing the existing `read_test_frame` blosc2-chunk reader).
Detected/reported node positions (`nodes_by_id`, CSV output, gap-closing,
safe-division) are never touched -- only `motion_relink_edges`'s local
`position_um` lookup is shifted, per-transition, with no cumulative drift
tracking needed (each (t, t+1) pair is corrected independently since sources are
always frame t and targets always frame t+1 within one relink iteration). Gated
by `BIOHUB_GLOBAL_REGISTRATION` (default "0").

**Kernel v18 (first attempt) ERRORED.** Root cause: the patch's call site
referenced `repair_frame_cache` for the registration frame cache, but that
variable is declared LATER in the function (right before
`close_single_frame_gaps`), not yet in scope at the motion-relink call site --
a plain `NameError`, crashing on the very first dataset (confirmed:
`submission.csv` contained only the header row, while several datasets' full
`.geff` predictions had already been written by the earlier detection/ILP
stage, pinpointing the crash to cell 11's post-processing). Kaggle's kernel
execution log/traceback is not retrievable via `kaggle kernels output` (that
only pulls `/kaggle/working` data files) and the web log page requires
authenticated login the browser session doesn't have -- diagnosed instead by
(a) noting which prediction files existed vs didn't, (b) re-reading the patch's
own anchors for variable-scope ordering, which found the bug directly, and
(c) independently re-verifying the core phase-correlation logic against real
zarr data locally (blosc2 chunk-read path specifically, matching the kernel's
actual reader, not just the offline scan's plain `zarr.open` path) before
re-shipping.

**Fixed:** call site now declares its own `_registration_frame_cache = {}`
immediately before the call, independent of `repair_frame_cache`. Verified: (a)
anchor ordering, decl-before-use, in the patched source text; (b) the exact
blosc2+coarsen+FFT pipeline runs correctly end-to-end against real local zarr
data. Reverting the broken patch also reverted cell 4's config (single
full-notebook backup covers both cells) -- re-applied as
`A1_screen32_global_registration_v2`, same single-axis diff vs A0. Pushed as
kernel v19.

**Kernel v19 completed -- catastrophic regression, a second real bug (not a
finding about registration itself).** score 0.7985 vs A0's 0.8873 (-0.089),
edge_jaccard 0.7949, node_recall 0.9641 (vs A0's 0.9814), division TP/FP/FN
0/50/23 (vs A0's 0/46/23). Root cause: `_shift_for` applied the FFT-estimated
shift to EVERY frame-pair transition with **no confidence gate at all**. Phase
correlation always returns *some* "best fit" shift even for a pair with no
real global motion -- for the ~85-90% of ordinary/frozen pairs, that best-fit
is pure noise, and applying it corrupted the relink cost matrix for nearly
every transition, not just the ~10-15% of genuinely GLOBAL_SHIFT-affected
pairs from 15.1.

**Fix attempt 1 (caught before shipping):** changed `estimate_global_shift_um`
to also return a correlation value and gated `_shift_for` on
`GLOBAL_REGISTRATION_MIN_CORR=0.85` (matching 15.1's calibrated threshold).
But the correlation was computed on `np.roll`-aligned, COARSENED data
(post-shift-compensation) -- a different metric than 15.1's offline
calibration (raw, unaligned, full-resolution). Verified locally against real
data (dataset `6bba_05db0fb1`, offline-confirmed GLOBAL_SHIFT pairs at corr
0.83-0.91) that this mismatched metric read those same pairs at 0.765-0.838 --
below the 0.85 gate, incorrectly rejecting genuine shifts.

**Fix attempt 2 (shipped as kernel v20):** redesigned
`estimate_global_shift_um` to compute correlation on the raw, unaligned,
full-resolution frames (matching 15.1's `frame_artifact_scan.py` exactly),
using the coarsened data only for the FFT shift estimate itself. Re-verified
locally: 0/20 mismatches against `frame_artifact_report.csv`'s already-scored
values on the same real dataset (shift magnitude and correlation both matched
to <0.01). Reverted v19's patch (full-notebook backup restore), re-applied the
corrected patch, reconfigured as `A1_screen32_global_registration_v3`
(single-axis diff vs A0: only `BIOHUB_GLOBAL_REGISTRATION=1` +
`BIOHUB_GLOBAL_REGISTRATION_MIN_CORR=0.85` added). Pushed as kernel v20,
completed 2026-08-30.

| | A0 (production) | v19 (ungated, buggy) | v20/A1 v3 (corrected, gated) |
|---|---|---|---|
| score | **0.8873** | 0.7985 | 0.8369 |
| edge_jaccard | 0.8843 | 0.7949 | 0.8337 |
| adj_edge_jaccard | 0.8873 | 0.7985 | 0.8369 |
| division_jaccard | 0.0000 | 0.0000 | 0.0000 |
| node_recall | 0.9814 | 0.9641 | 0.9777 |
| division TP/FP/FN | 0/46/23 | 0/50/23 | 0/49/23 |

The gate fix itself is now verified correct (division FP/FN close to A0
instead of far off, node_recall much closer to A0), so v19's -0.089 was
purely an implementation bug, not evidence against the registration idea.
**But v20's still-real -0.0504 vs A0 means correctly-gated global-shift
correction is, on net, harmful on this screen-32 sample -- not just
previously broken.** Per the decision rule set for this phase (helps
affected, hurts normal -> conditional; helps both -> keep; does nothing ->
remove), the aggregate number alone cannot distinguish "hurts affected pairs
too" from "helps affected pairs but hurts normal pairs by more" -- the
per-edge affected/unaffected breakdown (cross-referencing
`frame_artifact_report.csv` classifications against which edges changed) is
the next step, not a new experiment axis.

### 15.3 Decision: A1 REJECTED, A0 frozen at 0.8873

Two independent end-to-end kernel runs (v19 ungated: -0.089; v20 correctly
gated and metric-matched: -0.0504) both regress against A0. The gate fix
itself is verified correct (0/20 local mismatches against offline-calibrated
data; v20's division FP/FN and node_recall are both close to A0, unlike v19's).
**This rules out "the gate is still broken" as an explanation.** Global
registration correction of the motion-relink cost is a real, working
implementation of a strategy that does not help this pipeline.

**A0 = 0.8873 is frozen as the reference baseline.** A1 (global registration,
all variants) is marked **FAILED / REJECTED** -- not to be resubmitted, not to
be retried with new thresholds, not carried into any other experiment's
config. `kaggle_pkg/kernel_v2/patch_global_registration.py` and its
`BIOHUB_GLOBAL_REGISTRATION` flag remain in the notebook (default off, exactly
0.8873-equivalent when disabled) as inert, documented dead code -- not
reverted-and-deleted, in case the affected/unaffected breakdown below (15.4)
finds a narrower conditional variant worth a single future retest. No further
Kaggle run will be spent on arbitrary registration threshold sweeps.

### 15.4 Affected-vs-unaffected breakdown (in progress)

`validation/breakdown_by_frame_category.py` (new script, written for this
decision) re-buckets the SAME tp/fp/fn/node-match results
`validation/score_real_run.py` already computes -- no new distance-matching
logic, no new scoring formula -- by which frame-pair category
(`validation/frame_artifact_report.csv`: NORMAL / FROZEN_REPEATED /
GLOBAL_SHIFT) each edge's `(t_source, t_source+1)` transition falls into, and
similarly for GT node recall (a node touching two different-category
transitions counts in both). `adj_edge_jaccard` per category reuses each
dataset's own whole-movie `total_node_ratio` (node count isn't a per-category
quantity) and aggregates the same weighted-average way `summarise()` does.
Smoke-tested on 2 datasets against the known-good aggregate numbers before
running the full 32; running now, comparing `kaggle_pkg/kernel_out_SD0/submission.csv`
(A0) against v20's pulled output (A1) across all 32 screen-tier datasets.
Decision rule per the standing plan: if A1 is worse even on GLOBAL_SHIFT pairs
-> registration is permanently dead, no conditional variant is worth building.
If A1 helps GLOBAL_SHIFT but hurts NORMAL -> keep the code path as a
conditional-registration candidate for a future, lower-priority experiment,
but do not use it as-is.

**Results (all 32 screen-tier datasets, 19,701 GT-classified frame-pair edges):**

| category | A0 edgeJ | A1 edgeJ | delta | A0 node_recall | A1 node_recall | delta |
|---|---|---|---|---|---|---|
| NORMAL (16,825 pairs) | 0.8928 | 0.8880 | -0.0048 | 0.9824 | 0.9798 | -0.0026 |
| FROZEN_REPEATED (947) | 0.9461 | 0.9327 | -0.0134 | 0.9792 | 0.9727 | -0.0065 |
| GLOBAL_SHIFT (1,929) | 0.7804 | 0.4612 | **-0.3192** | 0.9793 | 0.9635 | -0.0159 |

**A1 is worse in every single category, and catastrophically so on the exact
pairs it was designed to help** (GLOBAL_SHIFT edge_jaccard collapses 0.7804 ->
0.4612, a loss an order of magnitude larger than either other category). This
answers the decision rule decisively: registration is not "helps affected,
hurts normal" (which would justify a conditional variant) -- it actively
destroys the affected pairs. **No conditional/narrower variant is worth
building.** Most likely mechanism (not yet verified, not worth verifying
given the result is this one-sided): `motion_relink_edges` already applies a
velocity-weighted predicted-position motion model per §3's architecture
description; subtracting a second, independently-estimated global shift on
top of that existing per-cell motion compensation double-corrects, pushing
genuinely-matching candidates further from their true nearest source rather
than closer. **Global registration correction is permanently closed as a
research direction for this pipeline.** Next priority per the user's explicit
ordering: Experiment B0, reproducing the public 0.926 notebook's advantage
(see `research/COMPETITOR_0926_COMPARISON.md`, already-completed Phase 0.5
audit) instead of any further registration threshold tuning.

## 16. B0.1 -- DeepCenter veto (kernel v21): ACCEPTED, small real positive

Re-enabled `USE_DEEPCENTER_VETO`/`REQUIRE_DEEPCENTER_VETO`/`DEEPCENTER_GAP_VETO`/
`DEEPCENTER_SAFE_DIV_VETO` (dead code, present but off since inception) with
`DEEPCENTER_GAP_THRESHOLD=0.25`, matching the reverse-engineered public 0.926
notebook (`research/COMPETITOR_0926_COMPARISON.md`). Attached
`pilkwang/biohub-deepcenter-unet3d-center-prior-v1` as a new dataset source.
Single-axis vs A0. Runtime: ~68 minutes (vs. 15-25 min baseline) -- DeepCenter's
per-candidate 3D UNet inference is genuinely expensive, not a hang.

| metric | A0 | v21 DeepCenter | delta |
|---|---|---|---|
| score | 0.8873 | **0.8875** | +0.0002 |
| edge_jaccard | 0.8843 | 0.8844 | +0.0001 |
| adj_edge_jaccard | 0.8873 | 0.8875 | +0.0002 |
| node_recall | 0.9814 | 0.9811 | -0.0003 |
| division TP/FP/FN | 0/46/23 | 0/**2**/23 | FP -44 (-95.7%) |

Passes the acceptance rule (score improves, edge quality does not regress).
The category/density breakdown (NORMAL/FROZEN_REPEATED/GLOBAL_SHIFT x
CROWDED/NON_CROWDED, all 32 datasets) shows the effect is surgical: every
category's edge_jaccard delta is within +-0.002 with no directional pattern --
DeepCenter's safe-div veto is filtering the tiny number of previously-
unconstrained safe-div false positives without touching ordinary edge
linking anywhere. Division TP is still 0 (division_jaccard still 0.0) -- this
fixes precision, not recall; a real but modest win, first non-registration
positive result since the 0.909->0.908 baseline plateau.

Note: as designed, the gap-closing veto path barely fired (structurally
narrow, only triggers on the `middle_reused` sub-case -- see the audit doc);
essentially all of this improvement is attributable to the safe-div veto
path, which is unconditional and fires on every geometric candidate.

## 17. B0.4 -- safe-div structural gates (kernel v22, running)

Audit of a second, higher-scoring public notebook
(`research/COMPETITOR_0931_TEAMFUSION_AUDIT.md`, evgendvorkin/biohub-0-931-lb,
0.931 -- not 0.928 as originally reported to us, and not at the URL/slug
originally given either) found its `add_safe_divisions_postlink` uses the
IDENTICAL base scoring formula we already ship (`parent_dist + 0.15 *
sister_dist`, same caps), with a code comment stating it was "PORTED from
kunaldesale2408/biohub-cell-tracking (6 div TP vs our 0)" specifically
because the bare formula "produced hundreds of forks and never a single TP" --
our own exact situation all session. Three structural gates fix it: C1
(division parent must itself be mid-track, i.e. have an incoming edge), C2
(the second daughter must be the existing child's MUTUAL nearest orphan
neighbor, not merely within SISTER_MAX_UM), C3 (both daughters need an
unambiguous single successor at exactly t+2, separating by
>= SAFE_DIV_DIVERGE_UM more than at t+1 -- verified exact from source,
2.0um in this notebook's tuned variant).

Ported as `kaggle_pkg/kernel_v2/patch_safe_div_structural_gates.py`, gated
behind `BIOHUB_SAFE_DIV_STRUCTURAL_GATES` (default off), dry-run verified
(anchors matched exactly once, patched source parses) before touching the
live notebook. Pushed as kernel v22 (`B0_4_screen32_safediv_structural_gates`),
single-axis vs A0 -- DeepCenter reverted to off (tested separately as v21,
not combined here, per explicit one-experiment-at-a-time instruction).
SAFE_DIV_DIVERGE_UM=2.0 (the "first experiment" value specified; not tuned).

**Result: ACCEPTED, small real positive, same surgical pattern as v21.**

| metric | A0 | v22 GATES | delta |
|---|---|---|---|
| score | 0.8873 | **0.8876** | +0.0003 |
| edge_jaccard | 0.8843 | 0.8845 | +0.0002 |
| adj_edge_jaccard | 0.8873 | 0.8876 | +0.0003 |
| node_recall | 0.9814 | 0.9813 | -0.0001 |
| division TP/FP/FN | 0/46/23 | 0/**18**/23 | FP -28 (-60.9%) |

`run_stats.csv` counters: candidates generated collapsed 1713->585 (-66%),
additions 1591->578 (-64%) -- the gates are filtering at proposal time, not
just at final acceptance, exactly as designed. Category/density breakdown
(all 32 datasets) again shows every bucket's edge_jaccard delta within
+-0.0004 with no directional pattern -- surgical, same as v21, no collateral
damage anywhere.

**Division TP is still 0 (division precision exactly 0%, division_jaccard
exactly 0.0)** -- per the user's own pre-declared stop condition ("if
division precision < ~5% or division_jaccard remains near zero, STOP
investing in hand-written geometric division rules"), this triggers a full
stop on the geometric-division axis. Both DeepCenter veto (v21) and
structural gates (v22) are real, additive precision fixes worth keeping, but
neither -- nor their combination -- is expected to produce a single division
TP. The division axis needs a learned/global-association approach, not more
geometric rules. Moving to Phase H (dual-seed / harmonic bidirectional
fusion / local association ranker) accordingly.

## 18. Phase H reference audit -- score corrections (2026-09-06)

Before auditing, independently verified (browser, not CLI -- kernel-metadata
doesn't expose competition public score) every reference notebook's actual
public score, since this session has now found THREE separate cases of a
user-supplied slug/score not matching reality (evgendvorkin's "biohub-0-923-lb"
was actually "biohub-0-931-lb"; the claimed "second 0.926 notebook with a
biological-constraint stage" didn't exist as described; now this).

**flexonafft/biohub-harmonic-fusion (given as "Igor, 0.932-0.933") is
actually Public Score 0.940 (Best Score 0.940, version 27 of 27, 40m54s on
2xT4).** A second, more recent sibling notebook by the same author,
**flexonafft/biohub-agreement-gated-dual-seed-fusion (not mentioned by the
user at all) is ALSO 0.940** (best at v17 of 20). Both share the identical
dataset_sources as every other notebook in this lineage (DeepCenter, seed
314159, tracking support pack). 0.940 is remarkably close to the previously
recorded post-rescore leaderboard top (0.942, see project-competition-state
memory) -- this is very likely at or near the actual current public
frontier, not a mid-tier reference. Milestone framing corrected: the real
near-term target is **0.940**, not 0.933.

**Our own real leaderboard position, verified directly (browser, 2026-09-06):
rank 1372, score 0.909** -- not the 0.8873 screen32 local-diagnostic baseline
this session has been optimizing against (that's an offline proxy on 32
labelled train movies, not the real submitted score). No experiment from this
session (v21 DeepCenter, v22 structural gates, or anything earlier) has been
submitted -- 0.909 is whatever was last actually submitted, unchanged. The
leaderboard itself has moved substantially since project-competition-state
memory was last updated: re-checked directly, #1 Sergio Alvarez 0.970, #2
Soheil Ayati 0.965, #3 unicellular 0.963, top 50 all >= 0.944. **Pilkwang Kim
himself is #29 at 0.946** -- the same person whose checkpoints (DeepCenter,
TemporalUNet seed314159, tracking-support-pack) every public notebook in this
lineage reuses. His own score barely exceeds the public forks built on his
shared assets (0.94), confirming the shared checkpoints are legitimately
strong but the 0.94->0.97 gap lives entirely in unshared components.

---

**Status as of the below (superseded by 15.2 above): kernel v15 (Experiment B) running on Kaggle,
screen-32, real GT available for scoring once complete. Experiment A must be
re-run (same `SD0_screen32_baseline` config, unchanged) afterward before the
paired analysis can run.**

**Kernel v15 (Experiment B, v1) completed and scored -- but the result is
INVALID, a real implementation bug, not a finding.** Real numbers: score
0.8482, edge_jaccard 0.8549, divJ 0.0000 (0 TP / 117 FP / 23 FN), node_recall
0.9903. Substantially below production's typical screen-32 score (~0.887).
**Cause: cell 11's own `motion_relink_edges` (`BIOHUB_OUTPUT_MOTION_RELINK`,
default "1") was never disabled for this run.** The experimental config only
touched the VENDORED script's behaviour (`BIOHUB_USE_ILP=0`,
`BIOHUB_LEARNED_EDGE_EXPERIMENT=1`) and forgot that our own notebook
unconditionally re-runs a strict Hungarian relink on whatever edges it loads
from the `.geff`, regardless of their source. So v15 actually tested "argmax
edges, then STILL relinked" against "ILP edges, then relinked" -- never the
intended "argmax vs relink" comparison at all. Confirmed directly:
`run_stats.csv` for v15 shows a populated, non-trivial `motion_relink_edges`
column (724,922 total) that should not exist if the relink were truly bypassed.

Fixed: `EXPB2_screen32_learned_linker_norelink` preset adds
`BIOHUB_OUTPUT_MOTION_RELINK=0` on top of the v1 config. Verified in code
(`if OUTPUT_MOTION_RELINK: ... edges = motion_relink_edges(...)`, cell 11
~line 2293) that this cleanly skips the whole relink block, leaving `edges`
as whatever the learned linker produced. Staged locally, NOT pushed yet --
kernel v16 (the Experiment A re-run, needed after v14 was lost) was still
QUEUED at the time this bug was found, and pushing over it would repeat the
exact same mistake. Waiting for v16 to reach COMPLETE and be pulled before
pushing the corrected v2 of Experiment B.

Lesson, for the record: when an experimental config only patches an upstream
stage (the vendored script), always audit every downstream stage for
default-on behaviour that assumes the old upstream shape -- "same
post-processing" in the user's spec meant safe-div + short-track-filter +
linefit, explicitly NOT relink, and that exclusion should have been enforced
in the config, not just implied by the surrounding prose.

**Experiment A, clean and real (kernel v16, `SD0_screen32_baseline_rerun`,
completed 2026-08-26 after an unusually long Kaggle queue wait, ~5h QUEUED
before RUNNING):**

| | A (production) | B v1 (buggy -- relink still ran) |
|---|---|---|
| score | **0.8873** | 0.8482 |
| edge_jaccard | 0.8843 | 0.8549 |
| adj_edge_jaccard | 0.8873 | 0.8482 |
| division_jaccard | 0.0000 | 0.0000 |
| node_recall | 0.9814 | 0.9903 |
| division TP/FP/FN | 0/46/23 | 0/117/23 |

A's division FP count (46) matches the historically-established safe-div FP
rate almost exactly (cf. section 12.2's measured 46/2322 = 1.98%), confirming
this run is a faithful, uncorrupted production baseline. Note B v1's HIGHER
node_recall (0.9903 vs 0.9814) despite its much worse edge/adj_edge score --
detection-level correctness was fine or better; the loss was entirely in
linking, and adj_edge_jaccard's larger gap than edge_jaccard's suggests B v1
over-predicted node count relative to `est` (the ILP's absence removes its
pruning effect on node survival). This is context only -- B v1 is confounded
by the relink bug and should not be used to answer the experiment's actual
question.

**Kernel v17 (`EXPB2_screen32_learned_linker_norelink`, the corrected
Experiment B with `BIOHUB_OUTPUT_MOTION_RELINK=0` added) pushed 2026-08-26,
running.** This is the first run that will actually test the intended
question. Once complete: pull, score with `validation/score_real_run.py`,
then run `validation/evaluate_learned_linker.py --a kernel_out_SD0 --b
kernel_out_EXPB2 --gt-dir train` for the full paired analysis and to populate
`research/LEARNED_LINKER_V1.md` (superseding the un-filled-in template from
the v1 run). The GT-rank diagnostic (top-8 dump cross-reference) needs a
fresh pull too -- v1's diagnostic tree pull was truncated at 7/32 datasets by
the download tool, unrelated to the relink bug, so it should be retried
against v17's output once available.

## 19. Objective correction: 0.98, rich temporal lineage architecture (2026-09-13)

The competition objective is **0.98**. `0.95` is an intermediate milestone,
not a stopping condition. The architecture and promotion gates are recorded in
`research/TARGET_098_ARCHITECTURE.md`.

Repository evidence makes association the first bottleneck to attack while the
current detector remains the fallback: screen-32 node recall is about 0.9814,
but adjusted edge Jaccard is 0.8873; the no-Hungarian raw learned-edge run
regressed to 0.8589 with 8 division TP / 981 FP. Therefore topology preservation
without better candidate scoring is explicitly rejected.

Implemented opt-in infrastructure:

- bidirectional child- and parent-centric top-K candidate retention before the
  0.5 cut;
- full float16 128-D cross-attended transformer node embeddings, not a scalar
  cosine substitute;
- joint parent-event optimization over disappearance, one-child continuation,
  and two-child division hypotheses, enforcing in-degree <= 1 and out-degree
  <= 2 by construction;
- explicit learned-score input, candidate edge/division recall diagnostics,
  degree/count safety guards, and per-movie fallback to the frozen graph.

The live notebook is staged as `TARGET098_H0_RICH_CACHE_SMOKE8`: production
Hungarian graph output remains enabled and the new side channel only captures
rich candidates. This is deliberately an acquisition/smoke run, not a score
claim. Promotion requires real paired validation of adjusted edge Jaccard and
division Jaccard; no synthetic or assumed leaderboard gain is recorded.

## 20. Public-evidence audit and measured top-K ceiling (2026-09-13)

The authenticated Kaggle API was used to inspect current hot/top/new notebooks
and full discussion threads. Sources were downloaded under
`research/public_notebooks/`; the evidence table and decisions are in
`research/KAGGLE_PUBLIC_EVIDENCE_2026-09-13.md`. Credentials were supplied only
as process environment variables and were not written to the repository.

The public field still largely shares one dual-seed TemporalUNet + pairwise
transformer + ILP lineage. Two claimed 0.948 notebooks are byte-identical and
differ from their base mainly by secondary edge weight 0.15 -> 0.20. More
structural public variants add HOCT as a hard post-hoc edge veto or DivNet as a
top-three direct fork rewire. We retain those signals as prospective event
features, but reject their overwrite mechanics for the target architecture.

Kernel v25 (`TARGET098_H0_RICH_CACHE_SMOKE8`) completed successfully and
produced 1,853,144 bidirectional candidates and 226,674 float16 128-D node
embeddings across eight real training videos. The frozen graph scored 0.9246 on
those videos (`adj_edge_jaccard=0.9246`, `division_jaccard=0.0`, node recall
0.9848); the cache was a side channel and therefore receives no attribution for
that score.

New `validation/evaluate_topk_candidates.py` maps GT through the official 7 um
matcher before measuring cache coverage. On smoke-8:

| ceiling metric | result |
|---|---:|
| node recall for candidate audit | 6011 / 6075 = 0.9895 |
| all GT edges present in cache | 5763 / 5876 = 0.9808 |
| GT edges present, endpoints matched | 5763 / 5798 = **0.9940** |
| complete two-daughter events present | 2 / 3 = **0.6667** |

This changes the immediate diagnosis: continuation candidate generation is
near saturation, while division-hypothesis coverage is not. The next cache
widens source-centric K from 4 to 8; target-centric K remains 8. The exporter
now also stores frames, voxel/physical coordinates, and per-candidate physical
distance so the cache is self-contained for offline scoring and optimization.

Kernel v26 completed on all test data and code submission `56207373` was
accepted. It remains pending in Kaggle's scorer as of this update; no score is
recorded or inferred, and no duplicate submission was made.

## 21. Division-only residual OOF gate and final candidate (2026-09-15)

H4 produced complete rich caches for 16 labelled training movies across two
embryo families (`44b6`, `6bba`). A deployment-equivalent leave-one-embryo-out
evaluation was run with one fixed OOF-derived threshold and with continuation
replacement mechanically disabled. The baseline score `0.9230103` improved to
`0.9277392` (`+0.0047289`); adjusted edge Jaccard improved by `+0.0001880` and
division Jaccard by `+0.0454094`. Division TP/FP/FN moved from `1/18/43` to
`4/21/40`; node recall was unchanged. The worst movie delta was `-0.0007186`,
both embryo means were nonnegative, and structural validation passed all 16
movies with max in-degree 1 and max out-degree 2.

The released model is
`kaggle_pkg/models/residual_event_h4_division_only.json`. Its edge threshold is
`2.0`, so it cannot rewrite a continuation. The final notebook builder is
`kaggle_pkg/kernel_target098_final/build_final_candidate.py`; it starts from
the exact SHA-pinned public-`0.947` notebook and exposes one activation flag,
`BIOHUB_FINAL_CANDIDATE`. A missing cache, model rejection, or exception falls
back to the exact `0.947` graph independently for each movie. Eleven relevant
unit/integration tests pass.

Risk remains medium: only two embryo families are available and sparse labels
make the 242 accepted graph additions much larger than the three matched OOF
division positives. The local gain must not be presented as a `0.98` score or
as proof of private-LB improvement.
