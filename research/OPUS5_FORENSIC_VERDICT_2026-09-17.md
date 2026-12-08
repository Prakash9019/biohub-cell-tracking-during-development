# Opus 5 Forensic Verdict — 2026-09-17

## Decision

**STOP. Do not submit. Preserve 0.947 and 0.9280736583.**

The bottleneck is confirmed to be graph-optimizer selection, not association,
detection, or candidate coverage. One experiment was run against it and
**failed its own pre-declared promotion gate**. A stronger attack on the same
bottleneck is already executing in a concurrent session and is further along.

Separately, an audit finding invalidates the premise of the ~0.98 target: the
`0.947` Kaggle artifact and the `0.9280736583` local fallback **are not the
same pipeline**, so the implied `+0.0189` local→Kaggle offset is not a valid
conversion and must not be used to project any local number onto the
leaderboard.

Nothing protected was modified. No Kaggle submission was made. No 44b6 label
was inspected by this work.

---

## 1. Current system map

| Layer | State | Evidence |
|---|---|---|
| Detector | TemporalUNet, node recall `0.995897` on `6bba_09961292`, mean localization `1.564` um | `validation/detector_distillation_24h/FINAL_REPORT.md` |
| Candidates | K8, **candidate recall given endpoints = `1.000000`, candidate absent = 0** | `validation/association_forensics/FINAL_REPORT.md` |
| Association | frozen T=5 linker. Correct target ranked #1 for `8,094/8,289` (98.12%). Mean correct score `0.881802` vs mean best-wrong `0.047954` | same |
| Graph selection | `src/graph_residual_optimizer.py`, baseline-relative conservative editor | code read in full |
| Local fallback | `0.9280736583`, 16 movies (8× 6bba + 8× 44b6) | `validation/graph_residual_oof.csv` |
| Kaggle proven | `0.947` — **a different pipeline** (see §7) | `kaggle_pkg/BASELINE_0947/manifest.json` |

## 2. Bottleneck table (6bba, 8,289 GT edges)

| Class | Count | % of GT edges |
|---|---:|---:|
| A: endpoint unavailable | 40 | 0.483% |
| B: candidate absent | **0** | 0.000% |
| C: present but ranked incorrectly | 146 | 1.761% |
| D: **correct rank-1 rejected by final graph** | **259** | **3.125%** |
| Selected correct | 7,844 | 94.631% |

Of 405 endpoint-available misses, **317 (78.27%) have an occupied source or
target** in the final graph. Divisions are starker still: all 31 GT divisions
have both daughters inside K8 (pair recall `1.000000`), independent scoring
ranks both daughters first for **21/31**, and the final graph selects both for
**0/31**.

**The information is present and correctly ranked. Selection discards it.**
This refutes the mission's working hypothesis that association/event scoring is
the bottleneck, and confirms the alternative the mission explicitly allowed.

## 3. Why selection discards it — measured, not inferred

New instrumentation (`validation/audit_residual_proposal_separability.py`)
captured **every** proposal the frozen optimizer generates on the 8 6bba
movies, including rejected ones, and labelled each against GT:

| | count | delta_utility median | max | accepted |
|---|---:|---:|---:|---:|
| GT-beneficial | 414 | -1.0121 | +0.3899 | **1** |
| GT-harmful | 112,762 | -1.2261 | -0.0093 | **0** |
| neutral | 1,056,442 | -1.1949 | +0.4265 | 33 |

Precision is perfect (zero harmful accepted); **recall is 0.24%**. Only 9 of
414 beneficial proposals (2.17%) score positive at all. The two distributions
overlap almost completely — the pre-registered stop rule in
`DEEPCENTER_CLEAN_INTEGRATION_2026-09-17.md:168` ("If these distributions are
not separable, stop rather than retrain broadly") is therefore **triggered**.

For divisions the best GT-correct proposal across all 8 movies scores
`+0.1422`, which is *below* `component_margin = 0.15`. **Zero of 249 correct
division proposals can clear the margin even alone in a component.**

## 4. Experiment run, and its result

Pre-declared probes re-ran the frozen optimizer over cached frozen-linker
scores and measured the **real** local score (not a proxy):
`validation/probe_residual_config_6bba.py`.

| config | 6bba score | vs frozen | Δ adj-edge | Δ divJ | events |
|---|---:|---:|---:|---:|---:|
| frozen baseline | 0.9317913 | — | — | — | 47 |
| `division_prior` 0.85 | **0.9370918** | **+0.0053** | **-0.000086** | +0.0606 | 216 |
| `division_prior` 0.65 | 0.9365237 | +0.0047 | -0.0012 | +0.0662 | 1,127 |
| `orphan_prior` 0.70 | 0.9312250 | -0.0006 | -0.0006 | 0.0 | 46 |

The headline `+0.0053` **does not survive inspection**:

| movie | Δ |
|---|---:|
| 6bba_df673a83 | **+0.036307** |
| 6bba_debd7bfa | +0.011947 |
| 6bba_48816121 / 5c039895 / cdcfe533 | 0.000000 |
| 6bba_09961292 | -0.001372 |
| 6bba_afb141ff | -0.004475 |
| 6bba_12665c0e | -0.005878 |

Three movies regress, three are unchanged, and **one movie supplies ~80% of
the aggregate gain**. Division TP rises by only 3 while division FP rises by 4.

**Promotion gate: FAIL.** "Edge Jaccard improves" fails (-0.000086). "Hard
movies do not materially regress" fails (two movies worse than -0.004). Per
Phase 14, this stops here, and per Phase 15 the held-out 44b6 set was therefore
**not opened**.

## 5. Concurrent work — do not duplicate

`validation/joint_event_optimizer/` was being written **during this session**
(timestamps 22:04–22:26) by a concurrent effort attacking the same bottleneck
structurally rather than by calibration. Its audit (`optimizer_audit.md`)
correctly identifies the real mechanisms: locked baseline divisions, no
explicit CONTINUE/DIVIDE/TERMINATE choice per parent, touched-node conflicts
stricter than the biological degree constraints, utility-locking of
non-candidate baseline edges, and whole-movie fallback.

Its measured 6bba results are **better than the calibration probe above**:

| variant | edge TP | edge FP | edge FN | edge Jaccard | recovered | divisions | worst movie Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (baseline) | 7,975 | 320 | 314 | 0.92636 | 0 | 0/31 | 0.0 |
| B | 8,014 | 239 | 275 | **0.93973** | 39 | **0/31** | 0.0 |
| C | 8,015 | 242 | 274 | 0.93951 | 40 | **0/31** | 0.0 |
| D | 8,000 | 267 | 289 | 0.93502 | 25 | **0/31** | 0.0 |

Variant B is `+0.0134` edge Jaccard with zero newly-lost correct edges and zero
worst-movie regression — strictly better than the `division_prior` probe, which
should be abandoned in its favour. **Note all variants still recover 0/31
divisions**; the division term remains unclaimed by that line of work.

## 6. Division: the one genuinely unclaimed term

`division_jaccard` is `0.0615384615` across 16 movies (~4 TP of 65). The
label-cheating oracle in `DEEPCENTER_GRAPH_FAILURE_FORENSICS_2026-09-16.md` §8
shows `0.215385` is reachable from existing candidates — worth `+0.0154` score.
Independent public measurement (Lê Quang Cảnh, n=7) finds parent and both
daughters detected 7/7, both parent→daughter edges present 0/7, predicted
parent out-degree 1 every time, and concludes the second arc needs a **wider
gate than the first** (both steps inside 7.0 um only 2/7; inside 12.0 um 6/7).

This is the highest-leverage *unclaimed* term, and no current work-stream is
addressing it. It is the natural next hypothesis **after** variant B settles.

## 7. The finding that invalidates the 0.98 premise

`0.947` and `0.9280736583` are **different pipelines**:

- **0.947** = public notebook (reyhanksatria → `zhincez/biohub-0-947-lb-runnable-with-public-datasets`), re-run byte-identically by this account. Architecture: **dual-seed** TemporalUNet (+`seed314159`), **harmonic bidirectional fusion**, 8-view D4 TTA on detection *and* edge features, DeepCenter gate @0.20, **safe-div parent 9.0 um / sister 14.0 um / symmetry 0.6**.
- **0.9280736583** = in-house praxel-0.902 fork lineage (own-account verified LB `0.909`), `det 0.96875`, **safe-div 4.7/7.2**, DeepCenter **off**. Token counts confirm `seed314159: 0`, `DUAL_SEED: 0`, `harmonic: 0`.

Consequences:

1. The `0.947 − 0.9281 = +0.0189` offset is a **pipeline-identity error**, not a conversion. No local number may be projected onto the LB with it.
2. The 0.947 pipeline's **own** local proxy is `0.9510944`, with **divJ `0.2308`** — i.e. it has already largely solved the division term that the in-house pipeline leaves at `0.0615`, via wide safe-div geometry.
3. All graph-optimizer work (mine and the concurrent session's) is being done on the **weaker** pipeline. Variant B's `+0.0134` would land the in-house pipeline near `0.941` local — still below the 0.947 pipeline's own `0.951` local proxy.

Local↔LB pairs in this repo are also mutually inconsistent: local below LB by
`0.031`, `0.016`, `0.020`, `0.022` in four cases, and **above** LB by `+0.0041`
in the 0.947 case, with one ranking inversion (A1 vs A2). A public competitor
reports local-CV↔LB correlation `r ≈ -0.2` in the 0.93–0.95 band.

## 8. External data — clean negative

- **Synthetic 18.5 GB / 165k divisions** (thread 732103): exists, but is a notebook *output*, Kaggle-licensed Apache-2.0 while CC0 is asserted only in prose. Used for divisions it has **regressed twice**: the author's own LB fusions scored 0.82/0.75/0.827 vs his plain baseline 0.836, and Juan Neira's division gate took LB 0.910→0.906. Real fork rate is ~0.13%, not the quoted 0.26% — a ~30× prior mismatch, not 15.7×. **Do not train a division model on it.**
- **Cell Tracking Challenge**: blocked by its own terms for non-CTC use; no CC license.
- **BBBC035**: CC-BY-3.0 and redistributable, but lineage GT unconfirmed and HL60 domain is a poor match.
- **New, genuinely useful**: Ultrack pretrained UNet weights are public and BSD-3-Clause (`unet-daxi.pt` 20 MB, `unet-simview.pt` 88 MB, both verified HTTP 200). These are the DaXi/SiMView modalities behind the host lab's data and produce the foreground/contour maps Ultrack turns into **dense instance hierarchies** — the exact input HOCT needs and whose absence blocked `HOCT_SEGMENTATION_BREAKTHROUGH_2026-09-17.md`. Also a likely explanation for the zero-gain detector distillation: the competition's annotations are Ultrack-derived and can sit on "cell corners", whereas FOCUS-3D/NIS3D centroids are cell centres — a **label-convention offset**, not a capacity problem.

## 9. Verdict on ~0.98

**Not credible, and the premise is unsound.** The label-cheating oracle — which
uses ground truth to pick edges and is therefore an upper bound no model can
reach — tops out at `0.963133` local on this pipeline. The local→LB mapping
that would be needed to translate any local number to `0.98` does not exist and
is demonstrably unstable. Manufacturing a 0.98 claim from these artifacts would
be unsupported.

## 10. Recommended next action (not executed here)

1. **Let variant B settle** and run it through the unchanged promotion gate; it is the strongest live candidate and already under way.
2. **Port the 0.947 pipeline's wide safe-div geometry** (parent 9.0 / sister 14.0 / symmetry 0.6) into the in-house pipeline as the single highest-value one-line division experiment — it is the component most directly responsible for the 0.2308-vs-0.0615 division gap, costs no training, and is already validated at 0.947 on the real leaderboard.
3. **Stop projecting local scores onto the leaderboard** until a same-pipeline (local, LB) pair exists.

---

## Final output

```
CURRENT BEST        = 0.947 Kaggle (public notebook, re-run byte-identically)
LOCAL FALLBACK      = 0.9280736583 (different pipeline; 16 movies)
BOTTLENECK          = graph-optimizer selection (D = 259 rank-1 rejections, 3.125%;
                      0/31 divisions selected despite 21/31 ranked first)
BEST NEW HYPOTHESIS = structural joint event optimizer (concurrent variant B),
                      then wide safe-div geometry for the division term
EXPERIMENT          = graph-residual config recalibration (division/orphan priors)
LOCAL SCORE         = 0.9370918 on 6bba (frozen baseline 0.9317913)
DELTA               = +0.0053, but one movie supplies ~80% and 3/8 regress
44B6 RESULT         = NOT RUN — 6bba gate failed, held-out set correctly unopened
RUNTIME             = ~95 s per config over 8 movies, CPU only, no GPU, no training
GRAPH VALID         = YES (in/out-degree and temporal legality held; 0 fallbacks)
DETERMINISTIC       = YES (cached frozen-linker scores; no sampling)
PROMOTION           = NO — fails "edge Jaccard improves" and "no material
                      hard-movie regression"
KAGGLE SUBMISSION   = NO
```

Protected artifacts verified untouched: Kaggle `0.947`
(`d34533806b3153ddd4f33f3bbc1dea70af2d5406bb1ea48e42c135a97c213f60`) and local
`0.9280736583` (`4957592e0f9796f330bd72f81c8e9af092a37906ab77a1270fa5a3b39a15fb50`).
