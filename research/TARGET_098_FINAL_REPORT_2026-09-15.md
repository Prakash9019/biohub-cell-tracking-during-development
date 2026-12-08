# Biohub target 0.98 final research and implementation report

Date: 2026-09-15

## Decision

Select one hybrid architecture:

```text
immutable BASELINE_0947 detector and graph prior
  -> preserved 128-D learned node embeddings
  -> bidirectional pre-threshold target/source top-K union
  -> T=5 tracklet context
  -> sparse HOCT-style edge-token attention with 3D segment-distance bias
  -> continuation score plus explicit no-parent score
  -> atomic (parent, daughter A, daughter B) division score
  -> two-pass component optimization
  -> legal t -> t+1 edges, in-degree <= 1, out-degree <= 2
  -> per-movie safety gate and exact baseline fallback
```

This is the largest-upside architecture with manageable runtime and integration
risk. It preserves the detector because node recall is already high and prior
encoder fine-tuning caused linker representation drift. It rejects a final
Hungarian overwrite because one-to-one assignment cannot represent divisions.

## Method ranking

Scores are `0..10`, where higher is better except `risk`, where `10` is highest
risk. Runtime scores include suitability for the Kaggle limit.

| Candidate | Edge | Division | Localization | Private robustness | Runtime | Feasibility | Risk | Evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A. current baseline | 7 | 3 | 7 | 9 | 10 | 10 | 2 | 10 |
| B. detector improvement | 2 | 1 | 6 | 4 | 6 | 5 | 8 | 3 |
| C. T=5 learned edge representation | 9 | 6 | 0 | 6 | 9 | 8 | 6 | 7 |
| D. HOCT-style edge-token transformer | 9 | 8 | 0 | 7 | 8 | 7 | 6 | 9 |
| E. Trackastra-style temporal context | 8 | 6 | 0 | 8 | 8 | 8 | 5 | 9 |
| F. atomic division model | 4 | 10 | 0 | 7 | 9 | 8 | 6 | 8 |
| G. FOCUS-3D to tracker | 3 | 2 | 9 | 5 | 4 | 4 | 9 | 4 |
| H. full HOCT integration | 9 | 9 | 0 | 6 | 5 | 3 | 8 | 7 |
| I. external-data pretraining | 6 | 6 | 3 | 6 | 7 | 4 | 8 | 6 |
| J. ensemble | 7 | 6 | 3 | 7 | 5 | 5 | 7 | 6 |

The selected architecture combines C, D, E, and F behind A's immutable
fallback. Full HOCT, FOCUS-3D replacement, external pretraining, and an ensemble
are not selected because they add deployment or distribution risk without
competition-specific held-out evidence.

## Implementation status

- `kaggle_pkg/BASELINE_0947` freezes the public `0.947` notebook identity and
  SHA-256. The final builder independently verifies the same hash.
- `src/temporal_candidates.py` preserves bidirectional top-K candidates,
  physical coordinates, ranks, directional scores, and full embeddings.
- `src/edge_event_records.py` creates legal edge records with five temporal
  slots and atomic fork features.
- `src/edge_event_model.py` implements sparse edge-token attention,
  continuation, no-parent, and division heads.
- `src/edge_event_inference.py` provides GPU fold ensembling.
- `src/lineage_optimizer.py` and `src/lineage_pipeline.py` implement two-pass
  division-aware optimization and exact fallback.
- `validation/validate_submission.py` rejects schema errors, nulls, NaNs,
  invalid row payloads, coordinate violations, duplicate/dangling/illegal
  edges, and degree violations.
- `validation/audit_edge_event_sensitivity.py` performs the single predeclared
  `K=6/8/10`, threshold `0.45/0.50/0.55` audit.
- `validation/audit_localization.py` reports anisotropic physical localization
  and embryo/stage/density/difficulty breakdowns.

## Measured validation

The official local scorer on 16 embryo-held-out movies gives the frozen H4
graph baseline and the guarded division-only residual below. This is a local
validation score, not the public `0.947` score.

| Metric | Local baseline | Division residual | Delta |
|---|---:|---:|---:|
| Competition score | 0.923010 | 0.927739 | +0.004729 |
| Adjusted edge Jaccard | 0.921397 | 0.921585 | +0.000188 |
| Division Jaccard | 0.016129 | 0.061538 | +0.045409 |
| Node recall | 0.985551 | 0.985551 | 0 |
| Division TP / FP / FN | 1 / 18 / 43 | 4 / 21 / 40 | +3 / +3 / -3 |

Per-movie candidate score: mean `0.942525`, median `0.939785`, worst
`0.812851` on `44b6_c50204e0`, standard deviation `0.072674`. Mean per-movie
delta is `+0.016261`; median delta is `0`; worst delta is `-0.000719`.
Embryo-family mean deltas are `44b6 +0.032523` and `6bba 0`.

Physical localization uses scale `(1.625, 0.40625, 0.40625)` micrometres in
`(z,y,x)` order. Scorer-compatible matched recall is `0.987192`; nearest-node
error has mean `1.7667 um`, median `1.6750 um`, and p95 `3.9177 um`.

| Localization band | Fraction |
|---|---:|
| 0-1 um | 0.3306 |
| 1-2 um | 0.4106 |
| 2-3 um | 0.1234 |
| 3-5 um | 0.1051 |
| 5-7 um | 0.0184 |
| >7 um | 0.0118 |

Recall is `0.9803` on `44b6` and `0.9894` on `6bba`; `0.9909/0.9863/0.9847`
for early/mid/late frames; `0.9861/0.9882` for high/low density; and
`0.9946/0.9805` for easy/hard movies. Node precision is not identifiable from
sparse ground truth because unlabelled predictions are not known false cells.

## Full T=5 promotion gate

The fixed GPU training used two embryo-held-out folds and no public-LB tuning.

| Held out | Learned top-1 | Raw top-1 | Delta | Division precision | Division recall |
|---|---:|---:|---:|---:|---:|
| 44b6 | 0.998856 | 0.998856 | 0 | 0.4091 | 0.8182 |
| 6bba | 0.999383 | 0.999630 | -0.000247 | 0.3103 | 0.3913 |

The T=5 model fails the required association gate. `K=6` and `K=8` produce the
same top-1 deltas, so candidate count is not the cause. Threshold changes from
`0.45` to `0.55` trade division recall for precision but do not change ranking.
The existing cache contains only eight ranks, so `K=10` is explicitly unavailable
and the sensitivity audit is incomplete. Future cache generation now retains
ten ranks, but no new detector run was launched merely to complete this report.

GPU sensitivity scoring took `8.27 s` with `12.75 MB` peak allocated memory on
an NVIDIA GeForce GTX 1650. The exact public-`0.947` notebook recorded `8.8846`
minutes for all four visible test movies. Full hidden-scale runtime and complete
pipeline peak memory are not directly measurable locally, so they remain a
deployment uncertainty despite substantial headroom under 12 hours.

All `592,320` rows in the 16-movie OOF candidate graph pass exhaustive schema,
coordinate, consecutive-time, edge-reference, duplicate, and degree assertions.
The complete automated suite passes `46` tests plus `2` subtests at the time of
this report.

## Final report

```text
BASELINE SCORE: 0.923010 local OOF; 0.947 verified public baseline
FINAL VALIDATION SCORE: 0.927739 division-residual OOF
EDGE JACCARD: 0.921585 adjusted
DIVISION JACCARD: 0.061538
NODE RECALL: 0.985551 official local summary; 0.987192 localization audit
LOCALIZATION: median 1.6750 um, p95 3.9177 um, >7 um 1.184%
MEAN HELD-OUT MOVIE SCORE: 0.942525; mean delta +0.016261
MEDIAN: 0.939785
WORST MOVIE: 44b6_c50204e0 at 0.812851; worst delta -0.000719
STD: 0.072674
PUBLIC LB: 0.947 baseline; selected architecture not submitted
RUNTIME: baseline 8.8846 min/4 movies; T=5 audit 8.27 s/16 cached movies
GPU MEMORY: T=5 audit 12.75 MB allocated; full-pipeline peak not recorded
ARCHITECTURE: frozen detector + top-K embeddings + T=5 edge tokens + atomic divisions + two-pass optimizer
WHY THIS ARCHITECTURE: highest realistic edge and division upside without detector drift
PRIVATE-LB GENERALIZATION RISK: HIGH for current T=5 weights; MEDIUM for guarded residual
SHIP: NO for the full target architecture
```

The actual validated gain is `+0.004729`, not evidence of `0.98`. The remaining
primary bottleneck is association generalization on `6bba`; the next
architectural bottleneck is hard-movie localization and complete second-daughter
coverage. The design still has credible upside, but the current weights do not.
Do not run a threshold grid. Any next model change must target contested wrong
links and hard-movie localization while preserving the exact fallback.

## Research basis

- HOCT supports edge-centric tokens and 3D geometric attention rather than
  ordinary graph homophily: https://arxiv.org/abs/2607.11754
- Trackastra supports multi-frame association and a parental softmax with an
  explicit unassigned state: https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09819.pdf
- Ultrack supports scalable joint event optimization on large 3D developmental
  data: https://www.nature.com/articles/s41592-025-02778-0
- CELLECT supports sparse-label 3D embeddings and lightweight inter-frame
  classifiers: https://www.nature.com/articles/s41592-025-02886-x
- Competition organizers list these methods and emphasize sparse annotation:
  https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/716062
