# BioHub Cell Tracking — Full Experiment Log & Technical Record

Competition: **Biohub – Cell Tracking During Development** (CZ Biohub / Royer Lab)
Kaggle team: `lakshmisayyapureddy` · Final deadline **2026-09-29** · 5 submissions/day
Document generated **2026-08-04**. All leaderboard numbers pulled live via the Kaggle API.

Legend for evidence class, used throughout:
**[LB]** = verified Kaggle public score · **[LOCAL]** = our offline proxy scorer
**[PUBLIC]** = a number claimed by a public notebook · **[CODE]** = read from source

---

## 1. Executive summary

| | value |
|---|---|
| Starting verified score | **0.901** (rank 634 / 1959) |
| Current best verified score | **0.909** (rank 460 / 1984, 2026-08-05) |
| Gain achieved | **+0.008** = **+174 places** |
| Pending | none |
| Bronze cutoff | **0.913** (rank 166) · Silver **0.914** (rank 73) · #1 **0.948** |
| Gap to silver | **+0.005** |
| Total submissions used | 7 |

Almost the entire gain came from **two ILP constants** (A1, +0.007). Everything
else we tried was neutral, marginal, or measurably negative.

---

## 2. Submission history (every submission, in order)

| # | ref | date (UTC) | kernel ver | technique | status | **score** |
|---|---|---|---|---|---|---|
| 1 | `54992671` | 2026-07-26 05:38 | — | Cellpose 2.5D + Trackastra, no post-processing levers | COMPLETE | **no score** — runtime exceeded |
| 2 | `54992688` | 2026-07-26 05:39 | — | same, re-run | COMPLETE | **no score** — runtime exceeded |
| 3 | `55032345` | 2026-07-27 15:21 | — | Cellpose+Trackastra v2 (fixed double zarr-read, dropped stale torch downgrade) | COMPLETE | **no score** — runtime exceeded |
| 4 | `55086247` | 2026-07-29 15:38 | v1 | Verbatim fork of `praxel/biohub-0-902-motion-division-calibration` | COMPLETE | **0.901** |
| 5 | `55100431` | 2026-07-30 05:22 | v2 | + `GAP2_RECOVERY=1` (two-frame gap recovery) | COMPLETE | **0.901** (neutral) |
| 6 | `55102485` | 2026-07-30 07:11 | v3 | **A1: `ILP_APPEARANCE=0.0`, `ILP_DISAPPEARANCE=1.5`** | COMPLETE | **0.908** ✅ |
| 7 | `55242275` | 2026-08-04 14:16 | v4 | **A2: + `DET_THRESHOLD=0.96875`, `GAP_CLOSE_UM=5.8`** | COMPLETE | **0.909** (+0.001) |

### Why submissions 1–3 scored nothing

Cellpose per-frame detection took **~2.9 h per volume × 4 volumes ≈ 11.8 h**
(confirmed from kernel logs), exceeding the competition code-runtime limit. The
approach was abandoned, not fixed — the bottleneck was architectural, not a bug.
For contrast the current pipeline runs in **~15 min**.

---

## 3. Kaggle reference material used

### 3.1 Forked / attached (in the submitted kernel)

| resource | role |
|---|---|
| `praxel/biohub-0-902-motion-division-calibration` | **The notebook we forked.** Author states 0.902 public LB; provenance submission `54633411`, CSV sha256 `8c73d776abca799a37c2bd24768a1bbb510418c3327192430730540d56cea698`. Author's own claim: *"the model weights are unchanged; the 0.902 result comes from a small, validation-backed calibration of the output graph."* |
| `pilkwang/biohub-tracking-support-pack-50ep-v1` | Weights + inference repo + offline wheels. **349,480,810 bytes.** Contains `weights/unet_transformer/split_0/edge_predictor_best.pth`, `repo/scripts/predict_unet_transformer.py`, `repo/src/biohub_tracking/models/{temporal_unet,simple_node_transformer}.py`, `ARTIFACT_MANIFEST.json`, `wheels/` |
| `pilkwang/pilkwang-public-dataset-for-notebooks-figures` | Attached by the fork; figures only |

Our kernel: `lakshmisayyapureddy/biohub-motion-division-calibration-fork`
(`kaggle_pkg/kernel_v2/`), T4 GPU, `enable_internet: false`.

### 3.2 Studied for evidence (not submitted)

| notebook | what we took from it |
|---|---|
| `lepus2/the-0-950-cluster-what-happens-after-the-rescore` | **The single most important find.** Documented the division-metric exploit, the host patch, and the rescore. Source of the "detection first, divisions are negative EV" ordering. |
| `mige551/biohub-clean-122-det-0-9690` | **Source of the A1 change.** States notebook 120 scored **0.909 [PUBLIC]** via "a stronger ILP persistence cost", `appearance 0.0 / disappearance 1.5`. Also introduces density-adaptive gap closing. |
| `mige551/biohub-dualseed-001-detection-logit-blend` | 50/50 detection-logit blend of two independently seeded TemporalUNet3D models. Our next planned step. |
| `beicicc/biohub-exp084-det-0-96875-gap-5-8-public` | **Source of the A2 change.** det `0.96875`, `GAP_CLOSE_UM 5.8`, gap2 **off**. |
| `beicicc/biohub-exp103-det09650-gap58-public` | det `0.9650` variant of the same axis |
| `beicicc/biohub-exp0xx` ladder (~30 notebooks) | A systematic public experiment ladder; used to see which axes had already been explored |
| `yusuketogashi/clean-approach-lightweight-local-cv-no-hack` | States **0.908 [PUBLIC]** is the legitimate clean baseline; det 0.96875, ILP `0.0 / 1.575`, motion gates `6.0 / 9.5`, and an **in-kernel fixed-8 CV**. Also the length-5 short-track rescue idea. |
| `pilkwang/biohub-cell-tracking-two-seeds-logit-blend` | Formal ILP objective statement (see §4.4) |
| `harshitsama/biohub-0-950-baseline-explained-reproducible`, `kirneo/metric-hack-last-call-update`, `outwrest/metric-hack-minimal-baseline-tta-2gpu`, `xiaoleilian/biohub-ct-mix-divaug` | Pre-rescore exploit lineage — **inspected and deliberately not used** |
| `pilkwang/biohub-temporal-unet3d-seed314159-v1` | Public second-seed model for the dual-seed blend |

### 3.3 Literature / host code

- **Trackastra** — Gallusser & Weigert, ECCV 2024, arXiv `2405.15700`. Transformer that learns pairwise associations in a temporal window; ships `div_upweight: 3.0`, evidence that divisions are handled at *training* time.
- **Ultrack** — Nature Methods `s41592-025-02778-0` (Royer Lab). Joint segmentation+tracking as an ILP over multiple segmentation hypotheses.
- **Host metric** — `github.com/royerlab/kaggle-cell-tracking-competition`, vendored at `src/eval/`. Verified post-patch (§4.5).

---

## 4. Technical specification of the pipeline

All **[CODE]**, read from `src/eval/ref/predict_unet_transformer.py` (vendored copy of
the support-pack script) and the notebook cells.

### 4.1 Data

| property | value |
|---|---|
| Format | zarr **v3** (`zarr.json`; no `.zattrs`) |
| Array | `<name>.zarr/0`, shape **[100, 64, 256, 256]** = (T, Z, Y, X) |
| dtype / chunks | `uint16` / `[1, 64, 256, 256]` (1 chunk = 1 timepoint = 8.39 MB) |
| Codecs | `bytes(little)` → `blosc{zstd, clevel:1, bitshuffle, typesize:2}` |
| Voxel scale | `[1.0, 1.625, 0.40625, 0.40625]` µm → physical volume 104³ µm |
| Anisotropy | Z is **4×** coarser than Y/X |
| Train set | **199** `.zarr` + `.geff` pairs, **79.82 GB**, 24,477 files |
| Extra attrs | `image_statistics.quantiles` at 0.0/0.001/0.01/0.1/0.9/0.99/0.999/1.0 — precomputed, free to read |

**Ground truth is extremely sparse per cell, dense in time:**

| quantity | total (199 datasets) | mean |
|---|---|---|
| GT nodes | 133,318 | 669.9 |
| GT edges | 128,883 | 647.7 |
| `estimated_number_of_nodes` | 4,725,117 | 23,744 |
| **GT coverage** | **2.82 %** of real nodes | — |
| GT divisions | **151** | 0.76 (112/199 datasets have **zero**) |
| Weak components (tracklets) | 4,435 | 22.3 (median length 21 frames) |

- Frames with ≥1 GT node: mean **95.1/100**; 140/199 annotate all 100 frames.
- GT nodes per annotated frame: mean **6.89** vs ~**237** real nuclei/frame.
- **All 128,883 GT edges are strictly `t+1`** (`dt>1` count = 0).
- 96.56 % of GT nodes have a successor.
- Frame-to-frame displacement: mean **2.130 µm**, median **1.817**, p95 5.343, **2.10 % exceed the 7 µm matching cap**.
- True inter-nuclear spacing implied by density: **~11.4 µm** (do *not* use the 27 µm nearest-neighbour figure among annotated nodes — it oversamples).

⚠️ The local `test/` directory holds 4 volumes whose names and chunk hashes match
volumes in `train/`. It is a hand-built smoke harness, not the hidden test set.

### 4.2 Detection

```
TemporalUNet3D(in_channels=1, out_channels=32, layers=[32, 64, 128])
UNetNodeTransformer(unet, unet_out_channels=32, pos_feat_dim=4*_POS_EMBED_DIM)
config: downsample=[1,4,4], window_size=2
```

- **Whole-frame input, not patches**: strided read `zarr[t, ::1, ::4, ::4]` → **(64,64,64)**. The `[1,4,4]` factor exactly cancels the anisotropy, making the network grid **isotropic at 1.625 µm**.
- Temporal window W=2, stride 1 → **99 windows per movie**.
- Normalisation: `(img − q0.001)/(q0.999 − q0.001 + 1e-6)` then `.clamp(0.0)` — **lower bound only**, so the bright tail (max 4319 vs q999 2145) passes through above 1.
- Output: per-voxel detection **logit heatmap**. No segmentation, no offset head.
- Peak extraction: `F.max_pool3d(logits, kernel, stride=1, padding=k//2)`, `is_peak = (logits == pooled) & (sigmoid(logits) > det_threshold)`.
- **TTA: 8-way** (monkey-patched from the shipped 4-way): 3 flips + `rot90` k=1,3 + `transpose(-1,-2)` + `rot90(1)∘transpose`. **Z-flips deliberately excluded** — 4× coarser Z would be out-of-distribution. Cost: **792 forward passes per movie**.
- Coordinates stored `int16` on the downsampled grid, rescaled at the end → **Y/X quantised to 1.625 µm**; only linefit smoothing yields sub-grid positions.

🐛 **NMS radius bug (found by us, unfixed):** `pool_kernel_um = 3.0`, but on the
isotropic 1.625 µm grid `round(3.0/1.625) = 2` → bumped to odd → kernel `(3,3,3)` →
**effective suppression radius 1.625 µm, not 3.0**. Detections 1.6–3 µm apart both
survive. Not exposed as a CLI flag or env var, so unreachable from the notebook.

### 4.3 Edge scoring

- **Dense all-pairs**: for each consecutive frame pair, one `n_src × n_tgt` matrix. No radius gating, no kNN.
- Features: 32-d UNet appearance sampled at each detection + coordinates in original-voxel index space (**not µm**) + sinusoidal position features using **window-relative** time + masks.
- Activation `softmax(dim=0)` — normalised **over candidate parents per target**, so at most one source per target can exceed 0.5. Threshold `0.5`. Neither is configurable.

### 4.4 Graph solving (ILP)

`tracksdata.solvers.ILPSolver` (pulls `pyscipopt` / `ilpy`). Objective, as stated
formally in `pilkwang/biohub-cell-tracking-two-seeds-logit-blend`:

```
min  −Σ p_ij·x_ij  +  0·Σ a_i  +  1.5·Σ b_i  +  1.0·Σ v_i
```
x = edges, a = appearance, b = disappearance, v = division.

| constant | baseline | **A1 (current)** |
|---|---|---|
| `ilp_edge_weight` | −1.0 × `edge_prob` | unchanged |
| `ilp_appearance_weight` | 0.1 | **0.0** |
| `ilp_disappearance_weight` | 0.1 | **1.5** |
| `ilp_division_weight` | 1.0 | unchanged |
| `node_weight` | **not passed at all** | unchanged |

**Critical structural finding (ours):** the ILP solution is then **discarded**.
`filter_output_graph` executes `edges = motion_edges`, replacing the entire solved
edge set with a per-frame **Hungarian** assignment on

```
cost = motion + 0.05·raw_dist − 1.0·edge_prob
```

Units are mismatched: `motion` and `raw` are µm (up to ~10) while the learned term
is capped at 1.0. **The transformer can shift a decision by at most ~1 µm**, and
only for pairs the ILP already emitted (`learned_prob` defaults to 0.0 otherwise).
Geometry decides the links; the learned model is a tie-breaker. The relink is
strictly **1:1**, which structurally **destroys every division** the ILP found.

This is why the ILP weights still matter despite being overridden — they change
*which* pairs receive the bonus, and which nodes survive.

### 4.5 Post-processing — 11 levers, in execution order

| # | lever | active | key constants |
|---|---|---|---|
| 1 | drop non-consecutive / over-long edges | ✅ | `OUTPUT_EDGE_MAX_UM=14.0` |
| 2 | **motion relink (replaces edge set)** | ✅ | tight **6.0**, relaxed **10.0**, velocity weight 0.5, learned bonus **1.0**, max frame nodes 2600 |
| 3 | single-parent repair | ✅ | no-op after #2 |
| 4 | single-child repair | ❌ | — |
| 5 | 1-frame gap closing (**interpolates nodes**) | ✅ | `GAP_CLOSE_UM` **6.0→5.8 (A2)**, reuse 3.2 µm, cap 5 %/2000 |
| 6 | strict gap-2 recovery | ✅ | total 10.2, step 4.4, caps 0.45 %/180, cos > −0.25 |
| 7 | safe division addition | ✅ | parent **4.66**, sister **8.5**, existing child **7.65**, caps 0.76 %/frame, 0.375 % global |
| 8 | division geometry filter | ❌ | dead constants 10.5 / 8.0 |
| 9 | prune isolated nodes | ✅ | — |
| 10 | short-track component filter | ✅ | `MIN_TRACK_LEN=6`, keep division components |
| 11 | linefit smoothing | ✅ | weight **0.8**, window 2, skips nodes adjacent to divisions |

- `VOXEL_SCALE_UM = (1.625, 0.40625, 0.40625)` throughout.
- 🐛 **`GAP_CLOSE_MAX_GAP=2` is silently clamped to 1** (`effective_gap_max = min(GAP_CLOSE_MAX_GAP, 1)`), so the preset's own env line is misleading.
- DeepCenter veto branch fully disabled; the notebook itself documents that it checked **zero** nodes because every candidate bypassed the gate by construction.
- Emitted CSV clamps z/y/x at 0 only — **no upper clamp**, so an extrapolated node can be emitted outside the volume.

### 4.6 The metric (verified post-patch)

```
score            = adj_edge_jaccard + 0.1 · division_jaccard
adj_edge_jaccard = max(0, J · (1 − 0.1 · (N_pred − est)/est))
matching         = DistanceMatching(max_distance=7.0, scale=(1.625,0.40625,0.40625))
```

- `adj_edge_jaccard` is **weight-averaged** by `w_i = TP+FP+FN`; `division_jaccard` is **micro-averaged**.
- **Unmatched predicted nodes are NOT false positives.** An edge is FP only if an endpoint matched a GT node that itself has GT edges — so with 2.82 % GT coverage, **~97 % of our predicted edges are invisible to the edge term**.
- Predicted edges with `t_target ≠ t_source + 1` are **silently dropped**, so gap closing must interpolate intermediate nodes.
- **Under-prediction is a bonus**, capped at ×1.10.
- Our vendored copy contains the **patched** division matching (`DistanceMatching(max_distance=..., scale=...)` in `division_metrics.py:122,156`) — confirmed post-rescore.

⚠️ Two aggregators exist in `metrics.py`. `summarise` is leaderboard-faithful;
`evaluate_datasets` micro-averages the **unadjusted** Jaccard with no node penalty.
Do not A/B with the latter.

---

## 5. Leaderboard context — the rescore

The pre-2026-07-20 board (top 0.982, **122 teams at exactly 0.950**) was inflated by
a **division-metric exploit**. Before the patch, division matching leaned on
weakly-connected-component structure without requiring a predicted fork to be
physically near a real one, so division credit could be manufactured from topology.
The hosts patched it to enforce `max_distance = 7.0 µm` on division matching and
**rescored every submission** (competition discussion 727154).

**Consequence: the 0.95 / 0.97 targets no longer exist.** Post-rescore:

Live pull 2026-08-05, **1984 teams** (top: 0.948, 0.944, 0.942, 0.942, 0.938):

| score | rank | | score | rank |
|---:|---:|---|---:|---:|
| 0.948 | 1 | | 0.912 | 332 |
| 0.920 | 25 | | 0.910 | 452 |
| 0.915 | 54 | | **0.909** | **460 ← us** |
| **0.914** | **73 (silver)** | | 0.908 | 474 |
| **0.913** | **166 (bronze)** | | 0.901 | ~640 (our start) |

**Bronze 0.913 · Silver 0.914 · 1984 teams.** Scores are extremely packed, so
rank leverage per unit score is enormous — but note the packing cuts both ways:
0.909 → 0.912 is worth only 128 places, while the single step **0.912 → 0.913
is worth 166** and **0.913 → 0.914 another 93**. Nearly all the medal value sits
in the last +0.002. **+0.004 reaches bronze, +0.005 reaches silver.**

⚠️ Public notebook titles like `det-0-9690` / `det-0-96875` are **detection
thresholds, not scores**. Easy to misread as 0.969 LB.

---

## 6. Experiments — what worked, what didn't

### 6.1 A1 — ILP persistence asymmetry ✅ **+0.007 [LB]**

`ILP_APPEARANCE_WEIGHT 0.1 → 0.0`, `ILP_DISAPPEARANCE_WEIGHT 0.1 → 1.5`.
Evidence: `mige551` nb120 **0.909 [PUBLIC]**, corroborated by `pilkwang` and
`yusuketogashi` (who uses 1.575).

**Verified: 0.901 → 0.908.** Predicted range was 0.906–0.910.

**The mechanism was not what we predicted.** We expected *more* edges (recall).
Measured from `run_stats.csv`:

| stat | baseline (0.901) | A1 (0.908) | Δ |
|---|---|---|---|
| nodes (total) | 129,463 | **121,217** | **−6.4 %** |
| edges (total) | 125,012 | **117,072** | **−6.4 %** |
| `short_track_components_removed` | 120/1213/108/435 | 87/615/59/281 | large drop |
| `predict_minutes_total` | 10.13 | **9.31** | −0.82 |

It is a **precision push, not a recall push**. With appearance free and
disappearance costly, the cheapest option for a marginal short track is to **drop
it entirely** (paying neither cost) rather than extend it. The ILP prunes what the
length-6 filter used to catch. Edge quality improved on every axis anyway
(§7 table), which is why the score rose.

### 6.2 Gap2 two-frame recovery ❌ **0.000 [LB]**

`GAP2_RECOVERY=1`. Result **0.901 → 0.901**, exactly neutral. Settled; do not revisit.

### 6.3 Node-count calibration ❌ **negative [LOCAL]**

Motivated by `estimated_number_of_nodes` appearing **nowhere** in the notebook, so
the ±10 % adjustment is uncalibrated, and under-prediction pays up to ×1.10.
We estimated **+0.003**. Measured:

| config | local score | Δ | edge TP | edge FN |
|---|---|---|---|---|
| baseline (A1) | 0.8923 | — | 2023 | 104 |
| prune to 0.90 × est | 0.8813 | **−0.0110** | 1988 | 139 |
| prune to 0.75 × est | 0.8753 | **−0.0170** | 1942 | 185 |

Pruning loses edge TP far faster than the bonus repays. **Our +0.003 estimate was
wrong; the lever is negative.** Dead.

### 6.4 Other post-hoc levers ❌ **noise [LOCAL]**

| config | local Δ | note |
|---|---|---|
| `min_track_len` 8 | **+0.0019** | ≈ +0.0006 LB — noise |
| `min_track_len` 10 | −0.0001 | |
| `min_track_len` 14 | −0.0106 | |
| `max_edge` 10 µm | **0.0000** | **no-op — no edge exceeds 8 µm**; the relink's 10 µm gate already dominates the 14 µm filter |
| `max_edge` 8 µm | **0.0000** | same |

**The post-hoc graph space is exhausted.** Everything remaining acts upstream.

### 6.5 Division term ❌ **investigated in depth, deprioritised**

`division_jaccard = 0.0000` (TP=0, FP=2, FN=3) despite the pipeline adding
**304–418 forks**. Superficially "0.1 sitting unclaimed". It is not cheaply winnable.

**Diagnosis — all 3 GT divisions in the local set:**

| GT division | parent detected | out-degree | missing daughter dist | in-degree | blocked by |
|---|---|---|---|---|---|
| t=24 | 2.07 µm ✓ | 1 | **8.64 µm** | 0 | radius only |
| t=52 | 5.14 µm ✓ | 1 | **12.90 µm** | 1 | radius + in-degree |
| t=62 | 1.86 µm ✓ | 1 | **7.84 µm** | 1 | radius + in-degree |

1. **Not detection** — every parent and **all 6 daughters** were detected.
2. **Topology only** — `SAFE_DIV_MAX_UM = 4.66` versus real split distances of 7.8–12.9 µm; plus the hardcoded "candidate must have no incoming edge" rule against **98.0 %** of nodes already having one.
3. The linked daughter sits 0.00–1.82 µm from the parent while its sister is 7.8–12.9 µm away — the 1:1 relink follows the near one and the far one is unreachable.
4. Our 188 forks are noise: nearest one is **38–73 µm** from a real division.
5. **Localisation degrades at mitosis** — daughter error up to **6.63 µm** against the 7.0 µm matching cap, so some divisions fail *matching*, not just linking.
6. Neighbourhoods are **not** crowded (0–1 distractors), so the failure is candidate *ranking*, not ambiguity.

**Attempted fix, measured:**

| config | local score | divJ | div TP | div FP | forks added |
|---|---|---|---|---|---|
| baseline | **0.8923** | 0.000 | 0 | 2 | 0 |
| radii 9/11 | 0.8909 | 0.000 | **0** | 12 | 468 |
| radii 14/15 | 0.8909 | 0.000 | **0** | 12 | 468 |

**468 forks, zero caught, division FP 2→12, score down.** The base rate defeats it:
~3 real divisions per ~69,000 nodes = **1 in 23,000**. Reaching useful precision
would need ~6 forks, several orders of magnitude better selectivity than geometry
can give. This independently reproduces the public warnings that honest
division-chasing is negative EV.

**Only viable routes** (all need evidence geometry lacks): the transformer's
`edge_prob` on *both* daughters (cheapest test, needs a kernel change to dump
probs); image-based mitosis evidence (the disabled DeepCenter hook is this shape);
or division-aware training (cf. Trackastra `div_upweight: 3.0`).

### 6.6 A2 — detection threshold + gap radius ⚠️ **+0.001 [LB]**

`DET_THRESHOLD 0.9700 → 0.96875`, `GAP_CLOSE_UM 6.0 → 5.8`, stacked on A1.
Evidence: `beicicc` exp084/exp103, `mige551`. Estimate was **+0.003** → ~0.911.

**Measured: 0.908 → 0.909 (+0.001).** A third of the estimate. Two axes moved at
once, so the split is unknown, but the ceiling on *either* is +0.001.

Reading: the detection threshold is **already at its optimum plateau**. This is
consistent with §7's `node_recall = 0.982` — a threshold nudge cannot buy what
detection is not losing. Likewise `GAP_CLOSE_UM 6.0 → 5.8` only *tightens* an
already-conservative gate. Both were **calibration polish on a solved axis**.

**Lesson for estimating.** Our three post-A1 predictions were +0.003 (node-count,
actual −0.011 local), +0.003 (A2, actual +0.001), and "worth trying" (gap2, actual
0.000). We are **systematically over-estimating public-notebook levers**, because a
number quoted in someone's notebook title is their *whole stack's* score, not the
marginal contribution of the one knob we copied. Discount borrowed single-knob
estimates by ~3× unless the source isolates that axis.

**A2 is kept** (it is not negative), so the working baseline is now
det `0.96875` / gap `5.8` / ILP `0.0` / `1.5` at **0.909**.

---

### 6.7 A3 - NMS suppression radius fix (cube k=5) X **NEGATIVE, not submitted**

The §8 bug is real: on the isotropic 1.625um grid `round(3.0/1.625)=2` -> odd-bump ->
kernel (3,3,3) -> suppression radius **1.625um, half the intent**. Also confirmed:
the knob is quantised - every `pool_kernel_um` in [3.0, 5.0] yields the same (3,3,3).
Only two settings are reachable near the intent: radius 1.625um (k=3) or 3.25um (k=5).

Implemented as an env-driven monkey-patch in cell 9 (`BIOHUB_NMS_MODE` =
legacy|cube|sphere, `BIOHUB_NMS_RADIUS_UM`), unit-tested against the real Kaggle
source. Kernel v5 ran clean (`kernel=(5,5,5)` confirmed in log, predict 9.30 min -
unchanged, so the bigger max-pool is not a runtime risk).

**Result: local 0.8895 -> 0.8808 (-0.0086).** Not submitted.

| dataset | adjJ | eFP | eFN | nodes |
|---|---|---|---|---|
| 44b6_0113de3b | 0.9054 -> 0.9072 | 2->2 | 3->3 | -1.96% |
| 44b6_0b24845f | 1.0366 -> 0.9765 | 0->1 | 0->2 | -3.58% |
| 6bba_05b6850b | 0.9850 -> 0.9956 | 7->6 | 9->5 | -5.02% |
| 6bba_05db0fb1 | 0.8219 -> 0.8029 | 142->150 | 95->120 | -5.91% |

**`node_recall` fell 0.9818 -> 0.9748** - the cube footprint merges genuine nuclei.
It reaches 5.63um corner-to-corner while the 1st-percentile NN distance is only
4.3-6.2um, so it eats into the real distribution. The dense dataset got worse on
*both* sides (eFP 142->150 AND eFN 95->120), which is the signature of over-merging,
not duplicate removal.

**Scope was mis-estimated 8x, and the mistake is instructive.** Predicted ~0.6% of
nodes removed; actual was ~5%. The prediction was measured on the *final* A2
submission - i.e. post-ILP, post-MIN_TRACK_LEN nodes - but NMS acts on **raw
detections**, a much denser population. Never size a detection-stage change from a
post-processed node set.

Independently corroborates REV2's "NMS duplicates as the dense-FP cause -
arithmetically refuted". Take node refinement (E5) for *localisation* only.

Caveat: -0.0086 is itself below the old instrument's +/-0.023 floor, so the *score*
delta is not resolvable. The `node_recall` and node-count drops are direct counts on
3-4 of 4 datasets and are real regardless.

---

## 7. The local proxy scorer

Built by us; scores any `submission.csv` against `train/*.geff` offline in ~1 min.
Script `score_csv.py` inlines `build_graph_from_rows` from
`src/eval/ref/csv_to_geffs.py` (that module imports `tracking_cellmot.io`, which
exists only in the Kaggle support pack), then calls `evaluate` →
`node_recall(pred, gt)` (**no** scale/max_distance kwargs) → `per_sample_metrics` →
`summarise`.

**It is a biased proxy, not an oracle, and it inflates deltas ~3×:**

| | LB | local | |
|---|---|---|---|
| baseline | 0.901 | 0.8696 | offset −0.031 |
| A1 | 0.908 | 0.8923 | offset −0.016 |
| **delta** | **+0.007** | **+0.0227** | **ratio ≈ 3.2** |

**Usage rule: trust direction and ranking; divide local deltas by ~3 for an LB
estimate.** A config needs ~+0.015 locally to be worth +0.005 on the board.

### Per-dataset detail, A1 vs baseline

| dataset | N_pred | est | factor | eTP | eFP | eFN | J_adj |
|---|---|---|---|---|---|---|---|
| 44b6_0113de3b | 25,291 | 25,755 | 1.0018 | 47 | 2 | 3 | 0.9055 |
| 44b6_0b24845f | 20,692 | 32,795 | **1.0369** | 49 | 0 | 0 | **1.0369** |
| 6bba_05b6850b | 6,123 | 6,362 | 1.0038 | 836 | 7 | 9 | 0.9849 |
| 6bba_05db0fb1 | 69,111 | 69,800 | 1.0010 | 1091 | 138 | 92 | 0.8267 |

Totals baseline → A1: **eTP 2010 → 2023, eFP 179 → 147, eFN 117 → 104**;
`edge_jaccard` 0.8716 → 0.8896; `node_recall` 0.9830 → 0.9822.

**`node_recall = 0.982` is the headline diagnostic: detection is NOT our
bottleneck**, contradicting the common public advice to focus on detection. Our
losses are in **edges**, concentrated in `6bba_05db0fb1` (J=0.827, 138 FP, 92 FN).

---

## 8. Bugs and dead code found (not all fixed)

| finding | status |
|---|---|
| NMS suppression radius is **1.625 µm**, not the intended 3.0 (`round(3.0/1.625)=2` → odd-bumped to kernel 3) | **unfixed**, no env var exists |
| `GAP_CLOSE_MAX_GAP=2` silently clamped to 1 | documented |
| `BIOHUB_RUN_OUTPUT_DIAGNOSTICS` is a **dead variable** — read once, never used; `run_stats.csv` is written **unconditionally** | we exploited this to get diagnostics from an already-scored run at zero cost |
| `BIOHUB_PRESET` set in cell 4 is a **Python local only**; cell 5 reads `os.environ`, so `run_stats.csv`'s `experiment_tag` keeps the stale default | needs `os.environ["BIOHUB_PRESET"]=...` |
| `--unet-batch-size 4` is threaded through but **never referenced** in `predict_video` — batching is unimplemented | cosmetic |
| DeepCenter veto checked **zero** candidates by construction | disabled |
| CSV coordinates clamped at 0 but not at `shape-1` | unfixed |
| `evaluate_datasets` vs `summarise` disagree (no node penalty in the former) | avoid the former |

---

## 9. Reproduction

```bash
# interpreter (store python is broken)
C:\Users\plspr\biohub-venv\Scripts\python.exe

# push + submit
cd kaggle_pkg/kernel_v2
python -m kaggle kernels push -p .
python -m kaggle competitions submissions -c biohub-cell-tracking-during-development

# retrieve diagnostics from any scored run (run_stats.csv is always written)
python -m kaggle kernels output lakshmisayyapureddy/biohub-motion-division-calibration-fork

# score offline
python score_csv.py <submission.csv>          # local proxy, ~1 min
python src/eval/scorer.py --pred-dir <geffs> --gt-dir train
```

Backups of each experiment's notebook state: `*.ipynb.bak_A1`, `*.ipynb.bak_A2`.
Each experiment changed **exactly one physical line** (line 73, the cell-4 source).

---

## 10. Assessment and next steps

**Achieved:** 0.901 → **0.908**, rank 634 → **457** (+177), runtime 10.13 → 9.31 min
prediction (~15 min total, an order of magnitude inside budget).

**Immediate:** A2 result (pending) → expected ~0.911.

**Then:** dual-seed detection logit blend using the public
`pilkwang/biohub-temporal-unet3d-seed314159-v1`; estimate +0.003 → **~0.914 = silver**.
Runtime cost ~+12 min, still comfortable.

**Honest position on 0.95.** It is **above the current #1 (0.948)** and no
post-rescore submission has reached it. The only lever large enough to bridge
0.908 → 0.95 in one move was the division term, and we measured it to be
inaccessible by post-processing (§6.5). Realistic target from here is **silver at
~0.914**. Anything beyond ~0.92 requires work nobody has published: fixing the NMS
radius, a linker that preserves divisions through relinking, image-based mitosis
evidence, or a better-trained detector.

**Deliberately avoided:** the pre-rescore metric exploit, in any form.
