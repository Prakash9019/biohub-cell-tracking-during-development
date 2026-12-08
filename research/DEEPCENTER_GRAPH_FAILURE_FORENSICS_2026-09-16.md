# DeepCenter Graph-Gate Failure Forensics

Date: 2026-09-16

## 1. Reproduction Status

The failed Phase-5 hard-movie integration was reproduced deterministically with the frozen threshold (`0.20`), Temporal K=8 candidates, frozen linker, unchanged optimizer, and unchanged `0.995` overlap gate.

| Item | Reproduced value |
|---|---:|
| Hard movie | `44b6_c50204e0` |
| Candidate edges | 1,216,545 |
| Linker proposals | 526,344 |
| Baseline overlap | 0.9924109107 |
| Required overlap | 0.995 |
| Outcome | safe fallback |
| Local fallback score | 0.9280736583 |

The exact checkpoint was `validation/deepcenter_44b6_oof/best.pt` (SHA-256 `97F7AAE87B045CB81D150A08D662E17BA309EC815A2123B295DD8B23A9139258`). The exact split manifest was `validation/deepcenter_44b6_oof/split_manifest.json` (SHA-256 `119073DC9D37C060A76C82BEF5C18F406A365B820118DE228E35FEA9316AEE24`). It trained on 128 `6bba` movies and evaluated the eight held-out `44b6` movies with zero training overlap.

Inputs and intermediate artifacts:

- DeepCenter proposals: `validation/deepcenter_44b6_oof_proposals/<movie>.npz`
- Temporal proposals/embeddings: `kaggle_pkg/kernel_out_target098_h4_training_cache/topk_cache/`
- Merged candidate stores: `validation/deepcenter_union_cache/<movie>.npz`
- Frozen linker scores: `validation/deepcenter_union_score_cache/<movie>.npz`
- Exact eight-movie optimizer output: `validation/deepcenter_union_44b6_forensic.csv`
- Exact metrics and attribution: `validation/deepcenter_graph_forensics.json`

No Kaggle submission was made. The proven 0.947 Kaggle configuration and `validation/graph_residual_oof.csv` (SHA-256 `4957592E0F9796F330BD72F81C8E9AF092A37906AB77A1270FA5A3B39A15FB50`) were not overwritten.

## 2. Detector Metrics

Across 2,797 held-out GT nodes, TemporalUNet recall was 0.980336, DeepCenter-only proposal recall was 0.947444, and their detector union recall was 0.993207. The union recovered 33 GT nodes unavailable to TemporalUNet and introduced zero measured localization conflicts.

At K=8, Temporal candidate edge recall was 0.957818 (2,634/2,750), while the audited Temporal+DeepCenter union reached 0.987273 (2,715/2,750). Complete daughter coverage improved from 11/13 to 13/13. DeepCenter added 81 label-established correct candidates, but increased candidate volume from 2,065,832 to 5,036,343 (2.438x).

Localization also supports complementarity rather than replacement: Temporal mean/p95 error was 1.756/4.892 um, DeepCenter was 2.408/6.808 um, and the detector union was 1.410/3.690 um.

## 3. Graph Metrics

`B` has no DeepCenter-only linker/lineage graph artifact. Its detector nodes and candidates are audited, but edge/division graph metrics are deliberately marked unavailable in the JSON instead of being fabricated.

| Movie | A adj-edge | A div | A score | C adj-edge | C div | C score | Changed edges | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 44b6_341df25f | 0.986619 | 1.000000 | 1.086619 | 0.986565 | 1.000000 | 1.086565 | 12 | pass |
| 44b6_996155de | 0.960188 | 1.000000 | 1.060188 | 0.959994 | 1.000000 | 1.059994 | 30 | pass |
| 44b6_a21120c2 | 0.879753 | 0.000000 | 0.879753 | 0.879753 | 0.000000 | 0.879753 | 0 | fallback |
| 44b6_c50204e0 | 0.812851 | 0.000000 | 0.812851 | 0.812851 | 0.000000 | 0.812851 | 0 | fallback |
| 44b6_d2f34f90 | 0.991423 | 0.500000 | 1.041423 | 0.991423 | 0.500000 | 1.041423 | 0 | fallback |
| 44b6_d5e7d891 | 0.850245 | 0.000000 | 0.850245 | 0.850245 | 0.000000 | 0.850245 | 0 | fallback |
| 44b6_d754aa59 | 0.899406 | 0.000000 | 0.899406 | 0.899406 | 0.000000 | 0.899406 | 0 | fallback |
| 44b6_e28840c6 | 0.958926 | 0.000000 | 0.958926 | 0.958808 | 0.000000 | 0.958808 | 200 | pass |

Across all 16 local movies, the safe union changed adjusted edge Jaccard from 0.9219198121 to 0.9219091646 and score from 0.9280736583 to 0.9280630107. Division Jaccard remained 0.0615384615. Thus the only accepted changes were slightly harmful; five movies were protected by fallback. Every final graph had zero in-degree violations, zero out-degree violations, and zero illegal temporal edges. Exact per-movie edge/division TP, FP, FN, node recall, localization, candidate totals, selected totals, and constraint checks are in `validation/deepcenter_graph_forensics.json`.

## 4. Hard Movie: 44b6_c50204e0

The full 325-edge GT-relevant trace is `validation/deepcenter_hard_forensic_edges.csv`.

| Category | Previous Temporal audit | Failed union trace |
|---|---:|---:|
| A missing node | 21 | 0 |
| B localization conflict | 0 | 0 |
| C candidate absent | 12 | 0 |
| D ranking error | 14 | 19 |
| E graph occupancy/conflict | 0 | 36 |
| F division error | 1 | 2 |
| OK | 277 | 268 |

All 325 GT edge endpoints and all corresponding edge candidates became representable in the actual merged store. DeepCenter added 32 correct candidates, but 11 edges also saw a higher-scored DeepCenter competitor. The correct candidate ranked first for 303/325 edges. The graph gate fell back, so the final graph retained 268 correct edges, identical to the Temporal baseline. Twenty-four traced preferred pairs involved latent Temporal cache nodes, showing that the failed union was not the intended `validated Temporal graph + DeepCenter` experiment.

## 5. Eight-Movie Aggregate

| Movie | Temporal K8 | Audited union K8 | Actual merged-store recall | Node-coverage ceiling | Deep recovered | Latent Temporal nodes | Final changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 44b6_341df25f | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | 770 | 12 |
| 44b6_996155de | 0.984085 | 0.984085 | 0.984085 | 0.984085 | 0 | 1,628 | 30 |
| 44b6_a21120c2 | 0.968531 | 0.996503 | 1.000000 | 1.000000 | 9 | 1,033 | 0 |
| 44b6_c50204e0 | 0.898462 | 0.990769 | 1.000000 | 1.000000 | 32 | 14,700 | 0 |
| 44b6_d2f34f90 | 0.982206 | 1.000000 | 1.000000 | 1.000000 | 5 | 5,082 | 0 |
| 44b6_d5e7d891 | 0.947368 | 0.977604 | 0.996641 | 0.997760 | 35 | 10,780 | 0 |
| 44b6_d754aa59 | 0.971429 | 1.000000 | 1.000000 | 1.000000 | 2 | 905 | 0 |
| 44b6_e28840c6 | 0.954693 | 0.983819 | 0.983819 | 0.987055 | 9 | 10,234 | 200 |

The merged-store recall is diagnostic only: it is inflated by the unintended latent Temporal nodes and by separate detector mappings. It must not replace the leakage-free audited union recall for promotion decisions.

## 6. Pipeline Loss Counts

These event counts are diagnostic and can overlap; they are not a partition of GT edges.

| Code | Failure mode | Count |
|---|---|---:|
| A | DeepCenter detection not reaching candidate graph | 0 |
| B | Deep-representable edge removed/missing after candidate filtering | 5 |
| C | Linker ranking error on a DeepCenter-recovered edge | 16 |
| D | Correct Temporal edge displaced | 0 |
| E | Detector localization conflicts introduced | 0 |
| F | False DeepCenter competition around divisions | 3 |
| G | Useful DeepCenter edge not present in final graph | 75 |
| H | Harmful DeepCenter-touching edge accepted | 51 |
| I | Division TP lost in safe final graph | 0 |
| J | Unintended latent Temporal nodes enabled | 45,132 |
| J | Candidate edges touching latent Temporal nodes | 1,252,456 |
| J | Selected edges touching latent Temporal nodes | 66 |

The mutually exclusive final GT-edge categories were: OK 2,502; A 8; B 4; C 2; D 52; E 172; F 10. The dominant residual after coverage is ranking/graph occupancy, not missing candidate generation.

## 7. Candidate Counterfactual

Across 2,750 GT edges:

- Temporal K=8 candidate recall: 0.957818 (2,634 edges).
- Leakage-free audited Temporal+DeepCenter K=8 recall: 0.987273 (2,715 edges).
- Actual merged-store preferred-mapping recall: 0.994909 (2,736 edges), contaminated by latent Temporal cache admission and therefore diagnostic only.
- If all edges whose endpoints are covered are assumed available: 0.995636 (2,738 edges).
- Remaining after node coverage: 12 node-limited edges, 2 candidate-limited edges, and 234 ranking/final-graph errors.

Candidate generation is no longer the dominant bottleneck once complementary detections are admitted. Ranking and graph selection dominate.

## 8. Protected-Edge Counterfactual

The label-only protected-edge oracle keeps every already-correct Temporal edge, admits only GT-beneficial available union edges, and is not a production inference method.

| Metric | Baseline | Protected oracle | Delta |
|---|---:|---:|---:|
| Adjusted edge Jaccard | 0.921920 | 0.941594 | +0.019674 |
| Division Jaccard | 0.061538 | 0.215385 | +0.153846 |
| Node recall | 0.985551 | 0.991613 | +0.006063 |
| Total score | 0.928074 | 0.963133 | +0.035059 |

This proves DeepCenter's complementary detections/candidates contain real graph-level value, including 10 additional division TPs (4 to 14). It does not prove a realizable 0.963 model because labels choose the beneficial edges.

## 9. Root Cause

Phase 5 passed `allowed_node_ids=None` so DeepCenter nodes could enter the optimizer. That also enabled latent TemporalUNet cache nodes that were excluded from the validated Temporal graph. The hard movie therefore expanded from 37,849 validated Temporal graph nodes to 103,025 union nodes; 14,700 were latent Temporal nodes and the rest included DeepCenter proposals. This implementation/data leak created much larger mixed-detector neighborhoods, changed linker competition, and caused excessive proposed rewrites. The unchanged overlap gate behaved correctly by restoring the baseline.

The detector is useful. The tested integration is invalid as a clean detector-union experiment and the frozen linker/optimizer does not reliably convert the extra coverage into better lineage graphs.

## 10. Decision

**DEEP CENTER HOLD — GOOD DETECTOR, BAD INTEGRATION**

## 11. Exact Next Experiment

Run one controlled integration correction, with no retraining and no sweep: construct the node allowlist as exactly `validated Temporal graph nodes + fixed-threshold DeepCenter proposals`, regenerate only their K=8 union candidates, reuse the frozen linker, reuse the unchanged optimizer and `0.995` overlap gate, and evaluate only these eight held-out `44b6` movies. This isolates the 45,132-node latent-cache leak while changing no learned model or promotion rule.

Only if that corrected run still shows useful DeepCenter candidates being lost primarily at ranking should a narrowly scoped linker adaptation be considered. Do not retrain the detector, tune threshold 0.20, weaken the gate, or submit to Kaggle from this forensic result.
