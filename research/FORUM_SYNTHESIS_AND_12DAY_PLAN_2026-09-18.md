# Forum synthesis + 12-day plan — 2026-09-18

Two new findings were established from our own code and run stats this session.
Both change the plan. Nothing protected was modified; no submission was made.

---

## Finding A — the Hungarian relink destroys every fork, and safe-div is the only division source

Lê Quang Cảnh (rank 43, verified 0.952) claimed: *"the motion-relink stage rebuilds
the edge list from a one-to-one Hungarian assignment before safe-div runs, so every
fork the ILP produced is destroyed there."* **Confirmed on our own 0.947 pipeline.**

Mechanism, `kaggle_pkg/kernel_public0947_rescue/biohub-public0947-verbatim-rescue.ipynb`
(cell 2):

- `motion_relink_edges(nodes_by_id, stats, learned_edge_probs)` at line 2162 takes
  **only the node set**. It rebuilds the whole edge list from scratch, frame-pair by
  frame-pair, with two `linear_sum_assignment` passes (tight `6.0` um then relaxed
  `10.0` um, line 2249), each strictly 1:1. Learned association probabilities enter
  only as a cost bonus, `cost = motion + 0.05*raw - LEARNED_BONUS*prob` (line 2228).
- Line 2986: `edges = motion_edges` — total replacement.
- Stage order in `filter_output_graph` (line 2943): edge filter → **motion relink
  (2965)** → single-parent repair (2990) → single-child repair (3003, default OFF) →
  gap closing (3018-3019) → **`add_safe_divisions_postlink` (3021)**.

Run stats, `kaggle_pkg/kernel_out_public0947_verbatim/run_stats.csv`, 4 datasets:

| stat | value |
|---|---:|
| `motion_relink_replaced_raw_edges` | 118,389 |
| `motion_relink_fallback_raw` | **0** |
| `motion_relink_skipped_large_frame` | **0** |
| `dropped_multi_child_edges` | 0 (nothing left to drop) |
| `division_like_sources` | **124** |
| `safe_divisions_added` | **124** |

The relink fires on every dataset and replaces 100% of the edge list. Out-degree is
<= 1 by construction of the assignment. `division_like_sources == safe_divisions_added`
exactly: **100% of divisions in the 0.947 submission are produced by
`add_safe_divisions_postlink`; zero survive from the ILP, the linker or top-K.**

### Consequences

Dead code on the 0.947 stack (any fork produced here is annihilated at line 2986):
- the division-aware linker (`experimental/division_aware_linker.py`)
- `BIOHUB_ILP_DIVISION_WEIGHT = 1.2`
- top-K = 4 edge candidates, for division purposes
- `src/graph_residual_optimizer.py` division proposals

This is the mechanical explanation for why every division experiment has returned
nothing, and for the concurrent session's `0/31` divisions recovered across all four
variants.

**Safe-div is not dead code** — it runs after, and it is the only division generator.
Its funnel, same run stats:

```
proposals -> mutual-NN reject 377 -> DIVERGENCE REJECT 4,172
          -> 730 geometric candidates -> DEEPCENTER VETO REJECT 414 (57%)
          -> 316 -> symmetry reject 167 -> 149 candidates
          -> frac-cap skipped 0 -> 124 ADDED
```

Binding constraints are `SAFE_DIV_DIVERGE_UM = 2.25` and the DeepCenter safe-div veto
at `0.20`. The frame/global fraction caps are **not** binding (0 skipped). Gates are
`SAFE_DIV_MAX_UM = 9.0`, `SAFE_DIV_SISTER_MAX_UM = 14.0`,
`SAFE_DIV_SISTER_SYMMETRY_TAU = 0.6` (notebook env overrides, lines 55-57 — the
`4.7 / 7.2` values at lines 448-449 are defaults that are overridden).

---

## Finding B — the node-count multiplier is the one metric term the local proxy measures without bias, and the public sweep never touches it

`src/eval/tracking_cellmot/metrics.py`:

```python
total_node_ratio = (er.num_pred_nodes - n_total) / n_total          # line 440
adj_edge_jaccard = max(0.0, edge_jaccard * (1 - ALPHA*total_node_ratio))  # line 447
```
aggregated as a per-film mean weighted by each film's scoreable-edge count
(`weights = edge_tp + edge_fp + edge_fn`, line 499). `n_total` is
`estimated_number_of_nodes` read straight from `.geff` metadata (`scorer.py:48`).

**The multiplier depends only on `N_pred` (exactly known) and `N_est` (metadata).
No sparse ground truth enters it.** Every CV-vs-LB decoupling complaint in the forum
is about `edge_jaccard`; the multiplier term is exempt from that bias entirely.

Measured on our actual 0.947 submission:

| dataset | N_pred | N_est | ratio | multiplier |
|---|---:|---:|---:|---:|
| 44b6_0113de3b | 25,637 | 25,755 | -0.005 | 1.0005 |
| 44b6_0b24845f | 20,729 | 32,795 | -0.368 | 1.0368 |
| 6bba_05b6850b | 6,152 | 6,362 | -0.033 | 1.0033 |
| 6bba_05db0fb1 | 70,290 | 69,800 | +0.007 | 0.9993 |
| **edge-weighted** | 122,808 | 134,712 | -0.088 | **1.0059** |

Three of four films sit at ratio ~ 0. We collect almost nothing from a term capped at
x1.1. (Michael Hernandez, rank ~20, independently reports ratio ~ -0.29 on
`44b6_0b24845f` — that film's `N_est` is simply far above any detector's output, a
property of the film, not of our pipeline.)

Headroom if `edge_jaccard` were preserved: **+0.0086 of adj_edge per 10% of nodes cut**
(linear; 20% cut -> +0.017).

### The correction that matters

`pred_valid = out_valid | in_valid` (line 194) — an edge is scoreable if **either**
endpoint matched a GT node, not both. So:
- deleting a node whose neighbours are all unmatched: **free** (N_pred down, no edge change)
- deleting a node adjacent to a matched node: removes an **FP** edge — helps edge Jaccard
- deleting a matched node: removes **TP** edges — hurts

The right cut therefore removes whole short low-confidence track components, not
individual nodes. Our pipeline already has that knob: `BIOHUB_OUTPUT_MIN_TRACK_LEN`
(currently 6; it already removed 3,349 nodes).

**The 0.947 sweep never optimises this term.** Its 7 candidates
(`ppsweep_results.csv`) are `MOTION_RELINK_TIGHT_UM`, `DEEPCENTER_GAP_THRESHOLD`,
`GAP_CLOSE_UM`, `MOTION_RELINK_LEARNED_BONUS`, `GAP2_MAX_STEP_UM`,
`GAP_CLOSE_REUSE_UM`, `MOTION_RELINK_RELAXED_UM` — total spread 0.9480-0.9511, and
`division_jaccard` is identical (`0.23077` = 3/13) in 7 of 8. Neither
`OUTPUT_MIN_TRACK_LEN` nor `DET_THRESHOLD` appears.

### The caveat, stated honestly

Antonoof (team TWEAK, rank 18, verified 0.957) ran the paired test: identical pipeline,
121,782 -> 67,292 nodes (-44.7%), public LB **0.954 both times**, unmoved to three
decimals. Sergio Alvarez (#1) replied that his own node/edge removals always did reflect
in his score, and that the hosts consider the unbounded behaviour expected. Unresolved
publicly. Antonoof deleted whole tracks by an undisclosed rule at ratio ~ -0.5; a
calibrated -0.15 cut with local verification is the informative probe, and is
diagnostic either way.

---

## Is the remaining gap EDGE or DIVISION? Edge, roughly 90/10

Three independent estimates put `division_jaccard` at 0.22-0.23 for this pipeline
family: our own `ppsweep` (0.23077), Hammad Farooq running the same public stack
(0.23077, identical), and hikaggler's paired-submission LB ablation (0.929 with
divisions vs 0.907 without => ~0.22). Nobody in the forum reports above ~0.28.

- our LB adj_edge ~ 0.947 - 0.023 = **0.924**
- #1 at 0.970 with divJ 0.28 -> adj_edge 0.942; with divJ 0.23 -> adj_edge 0.947

So the gap is **+0.018 to +0.023 on the edge term**, and at most +0.005 is reachable
from division. The division term is *not* unclaimed on the 0.947 pipeline — we already
hold about as much of it as the field does.

And `adj_edge = edge_jaccard x multiplier`, with our multiplier at 1.0059. The required
+0.023 is available either as a 2.3% relative `edge_jaccard` gain (which every team
reports is saturated in post-processing and needs a detector rebuild) **or** as a 2.3%
relative multiplier gain (free, no training, one submission to test).

### Reconciling my +0.0077-per-division with hikaggler's +/-0.001

No contradiction. The +0.0077 was computed on n=13 events (TP/FP/FN = 3/1/9) from 8
movies — correct for that sample. hikaggler's divJ 0.07 -> 0.19 was on *his local
split*; the LB did not move because the gain did not transfer, not because the term is
worth less than `0.1 x divJ`. His own paired ablation proves the term is worth a real
0.022 at divJ 0.22. The lesson is that division changes validated on ~13 local events
do not transfer — which is exactly why the 6bba `division_prior` probe correctly failed
its gate.

---

## Is there a verified public notebook at >= 0.95? No

Every forum thread with activity in ~3 weeks was read. The entire public output of the
current top 6 is four short comments. Zero posts anywhere from yu4u (#2), unicellular
(#5), slime (#6), z7777, Ryo Hasegawa, tatsutaka or enddl22. No thread anywhere
describes a move from ~0.94 into the 0.95-0.97 band; every stated before/after number
comes from rank 16 or below.

The forum's own description of the current public meta (Hammad Farooq, rank 265;
Rishavendra Sharma, 932nd) is "dual-seed UNet-transformer + DeepCenter + HOCT veto" —
the same family as our 0.947, with numbers identical to ours. **The best documented
public notebook is what we already run.** There is nothing to copy.

What the top three did disclose, in full:
- **Tang (#4, 0.966):** work in the order detection -> linking -> division; "most of
  the gains come from model improvements". No numbers, no architecture.
- **Soheil Ayati (#3, 0.968):** split missed edges into missing-endpoint vs
  wrong-association; "many linking issues actually originated earlier during node
  selection"; always validate complete movies with the official scorer and movie-level
  OOF splits.
- **Sergio Alvarez (#1, 0.970):** tried synthetic volumes ~2 weeks, no clear
  improvement, dropped it. Confirms the public Ultrack embryo data is legal and has the
  same spacing.

---

## Plan for the remaining 12 days

### 1. Node-count calibration — first, today
Zero training, zero GPU, locally measurable without bias, ~+0.009 to +0.017 at stake.
Sweep `OUTPUT_MIN_TRACK_LEN` (6 -> 8, 10, 12) and `DET_THRESHOLD` (0.965 -> 0.970,
0.975) over the 16 local movies with the official scorer, reporting `edge_jaccard`,
`total_node_ratio`, `adj_edge_jaccard`, `division_jaccard` **separately** per movie.

Promotion gate (pre-declared): `adj_edge_jaccard` rises; the `edge_jaccard` loss is
strictly smaller than the multiplier gain; no movie regresses by more than 0.004.
Then one submission. Diagnostic either way — if it moves roughly as predicted the lever
is real and we tune toward ratio -0.20; if it moves 0.000 like Antonoof's, the server
clamps and we stop, one submission spent.

### 2. Wall-clock safety for the private LB — free, do regardless
Hardcode the sweep winner (`MOTION_RELINK_TIGHT_UM = 5.5`; the sweep only sees train
movies so it picks the same winner every run) and drop the validator + sweep stages:
~75 min freed. The hidden set is larger than the public 29% implies (the hosts ship
dummies in `test/`). If a late stage runs out of wall clock, later videos are written
degraded in a way the public score never reveals.

### 3. Safe-div divergence gate — cheap, second
The only live division lever, since everything upstream is destroyed by the Hungarian.
`SAFE_DIV_DIVERGE_UM = 2.25` rejects 4,172 proposals, the single largest filter. Probe
1.75 / 2.75, and the DeepCenter safe-div threshold 0.20 -> 0.15. Only fold in if (1)
already succeeded. Cap the expectation at +0.005.

### 4. Do not do — each measured dead, with numbers
| direction | measured result | source |
|---|---|---|
| widen/deepen UNet, train longer | no gain; node-count term eats it | hikaggler (173) |
| trained division head | divJ 0.07->0.19 local, +/-0.001 LB | hikaggler |
| fine-tune detector on sparse labels | adj_J **-0.0161** | Lê Quang Cảnh (43) |
| move the encoder in any retraining | **-0.0377** (our edge transformer + TTA read it) | Lê Quang Cảnh |
| constant dzyx offset correction | -0.0031 | Lê Quang Cảnh |
| velocity extrapolation gap closing | picks true child **0/381** | Lê Quang Cảnh |
| synthetic pretraining | #1: 2 weeks, nothing. Juan Neira: -0.004 LB | Sergio Alvarez (1) |
| more forum hunting | no top-tier recipe exists there | this session |

If anything is ever retrained: **detection head only, encoder frozen.**

### 5. Final submission selection — two slots
The 0.94-0.96 band is one undifferentiated cluster all post-processing the same
`biohub-tracking-support-pack` detections, on a 29%/71% split. A shakeup helps us only
if we hold something the crowd does not. Pair: (a) the protected 0.947 as-is,
(b) the best node-count-calibrated variant with the wall-clock fix. 0.947 stays
recoverable in both cases.

---

## One open thread worth recording

Our association forensics (`validation/association_forensics/FINAL_REPORT.md`:
A=40 endpoint unavailable, B=0 candidate absent, C=146 mis-ranked, **D=259 correct
rank-1 rejected**) were run on the *in-house 0.928* pipeline's graph optimizer. On the
0.947 pipeline the analogous stage is the Hungarian. A 1:1 assignment's global optimum
is *expected* to disagree with the per-edge rank-1 in some cases — that is correct
behaviour for the constraint, not a calibration bug. So the "graph selection is
mis-calibrated" hypothesis, which holds for the in-house optimizer, may not transfer to
the 0.947 stack at all. Worth one measurement before any further selection work:
re-run the D-class count against the relink output rather than the optimizer output.
