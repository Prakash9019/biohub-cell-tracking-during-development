# BioHub Final Clean DeepCenter Integration

Date: 2026-09-17

## A. Correct Allowlist Verification

The corrected builder filters the Temporal cache to authoritative graph IDs before merging proposals. For every movie it asserts:

`store nodes == validated Temporal graph nodes UNION current DeepCenter proposal nodes`

It also passes that explicit set to `optimize_graph_residual()` and asserts every candidate source and target belongs to it. All assertions passed.

| Count across eight 44b6 movies | Value |
|---|---:|
| Validated Temporal nodes | 164,722 |
| DeepCenter proposal nodes | 231,600 |
| Node-ID overlap | 0 |
| Clean union nodes | 396,322 |

The old contaminated union/score caches were not reused. Clean artifacts live in `validation/deepcenter_clean_union_cache/` and `validation/deepcenter_clean_score_cache/`.

## B. Latent-Node Count

The source Temporal cache contained 45,132 nodes excluded from the validated graphs. Exactly **0** of these latent nodes were enabled in any clean store, candidate, or selected edge.

## C. Candidate Counts

The candidate union was rebuilt from the filtered frozen Temporal K8 candidates, newly generated bidirectional spatial K8 pairs touching DeepCenter proposals, and required baseline-edge restoration. No stale contaminated union candidate cache was used.

| Candidate class | Count |
|---|---:|
| Filtered Temporal K8 | 1,236,227 |
| DeepCenter-added K8 | 2,970,511 |
| Baseline edges restored to scoring set | 5,642 |
| Total clean candidates | 4,212,380 |
| Candidates touching latent nodes | 0 |

Label-only coverage evaluation found:

| Coverage | Temporal | Clean union |
|---|---:|---:|
| GT edges found | 2,634/2,750 | 2,717/2,750 |
| Candidate recall | 0.957818 | 0.988000 |
| Complete daughters | 11/13 | 13/13 |

## D. Hard Movie Result

Movie: `44b6_c50204e0`

| Metric | Temporal graph | Clean union graph | Delta |
|---|---:|---:|---:|
| Score | 0.812850677 | 0.812727058 | -0.000123619 |
| Adjusted edge Jaccard | 0.812850677 | 0.812727058 | -0.000123619 |
| Division Jaccard | 0.000000 | 0.000000 | 0.000000 |
| Edge TP / FP / FN | 287 / 35 / 38 | 287 / 35 / 38 | unchanged |
| Division TP / FP / FN | 0 / 0 / 2 | 0 / 0 / 2 | unchanged |
| Node recall | 0.957958 | 0.957958 | 0.000000 |
| Localization mean / p95 | 2.262 / 6.573 um | 2.262 / 6.573 um | unchanged |
| Candidate recall | 0.898462 | 0.993846 | +0.095385 |
| Complete daughters | 1/2 | 2/2 | +1 |

The clean hard store contains 37,849 validated Temporal nodes, 50,476 DeepCenter proposals, 88,325 union nodes, and 919,953 candidates. It enabled 0 of 14,700 available latent Temporal nodes. The optimizer changed 154 edges: 77 added and 77 removed. It retained 36,291/36,368 baseline edges, giving overlap 0.997882754; the unchanged 0.995 gate passed. Final in-degree was at most 1, out-degree at most 2, and every edge connected consecutive frames.

Hard GT-relevant error categories:

| Category | Previous Temporal audit | Clean union trace |
|---|---:|---:|
| A missing node | 21 | 2 |
| B localization conflict | 0 | 0 |
| C candidate absent | 12 | 0 |
| D linker ranking | 14 | 14 |
| E graph occupancy/conflict | 0 | 20 |
| F division | 1 | 2 |
| OK | 277 | 287 |

The candidate representation improved substantially, but graph-level edge TP did not improve. The complete trace is `validation/deepcenter_clean_hard_forensic_edges.csv`.

## E. Eight-Movie Results

| Movie | Temporal score | Clean score | Delta | Candidate recall | Changed | Overlap | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| 44b6_341df25f | 1.086619 | 1.086606 | -0.000013 | 1.000000 | 6 | 0.999635 | pass |
| 44b6_996155de | 1.060188 | 1.059852 | -0.000336 | 0.984085 | 19 | 0.999543 | pass |
| 44b6_a21120c2 | 0.879753 | 0.879753 | 0.000000 | 0.996503 | 0 | 0.992271 | fallback |
| 44b6_c50204e0 | 0.812851 | 0.812727 | -0.000124 | 0.993846 | 154 | 0.997883 | pass |
| 44b6_d2f34f90 | 1.041423 | 1.041315 | -0.000107 | 1.000000 | 61 | 0.997903 | pass |
| 44b6_d5e7d891 | 0.850245 | 0.848212 | -0.002033 | 0.978723 | 151 | 0.998223 | pass |
| 44b6_d754aa59 | 0.899406 | 0.899336 | -0.000070 | 1.000000 | 34 | 0.996749 | pass |
| 44b6_e28840c6 | 0.958926 | 0.958863 | -0.000062 | 0.983819 | 108 | 0.997599 | pass |

Only `44b6_a21120c2` fell below the overlap floor; its output was restored exactly to the Temporal graph. All other movies passed structurally but were flat-to-negative under labels.

## F. Aggregate Graph Score Delta

| Metric | Baseline | Clean union | Delta |
|---|---:|---:|---:|
| Local score | 0.9280736583 | 0.9278755387 | -0.0001981195 |
| Adjusted edge Jaccard | 0.9219198121 | 0.9217216926 | -0.0001981195 |
| Node recall | 0.9855505067 | 0.9855505067 | 0.0000000000 |

The clean inference graph does not beat the 0.9280736583 fallback.

## G. Edge and Division Deltas

Across the eight changed 44b6 movies, edge TP/FP/FN changed from `2590/160/160` to `2589/161/161`. The dominant loss was `44b6_d5e7d891`, which lost one TP and added one FP/FN.

Division TP/FP/FN remained `3/8/10` on the eight 44b6 movies. Aggregate division Jaccard remained 0.0615384615 across all 16 local movies. One inferred division proposal was accepted on `44b6_d2f34f90`, but it produced no division-metric gain.

## H. Error Attribution

Diagnostic event counts can overlap:

| Failure mode | Count |
|---|---:|
| Deep-representable edge missing after filtering | 4 |
| Linker ranking error on a recovered edge | 18 |
| Correct Temporal edge displaced | 1 |
| Localization conflicts introduced | 0 |
| False competition around divisions | 4 |
| Useful DeepCenter edge rejected from final graph | 53 |
| Harmful DeepCenter-touching edge accepted | 239 |
| Division TP lost | 0 |
| Latent-node event | 0 |

The mutually exclusive final GT-edge categories were OK 2,590; A missing node 28; B localization 4; C candidate absent 1; D ranking 35; E graph occupancy/conflict 82; F division 10. Candidate generation is not the dominant remaining failure. Mixed-detector edge utility and graph occupancy are.

## I. Overlap-Gate Results

The 0.995 gate behaved correctly on every movie. Seven raw graphs retained at least 0.995 of baseline edges and were emitted. `44b6_a21120c2` reached only 0.992271 and fell back exactly. No gate was weakened.

## J. Promotion Decision

**FAIL**

Failed conditions:

- Aggregate score is below 0.9280736583.
- The hard movie regresses by 0.000123619.

Passed conditions:

- No division regression.
- No illegal temporal edges.
- No in-degree or out-degree violation.
- Zero latent Temporal nodes.
- Correct overlap fallback behavior.
- Inference-only result.
- Deterministic hard-movie reproduction.

The clean graph must not be promoted or submitted to Kaggle.

## K. Exact Root Cause

The Phase-5 allowlist bug is fixed. The remaining failure is a mixed-detector association/occupancy calibration problem: the frozen linker and residual optimizer were trained around the Temporal proposal distribution, then applied unchanged to a much larger DeepCenter candidate neighborhood. They accepted 239 harmful DeepCenter-touching edges while rejecting 53 useful ones. Candidate coverage and daughter completeness improved, but selected node recall and division TP did not move, and one baseline TP was lost.

This is not evidence for another detector, threshold, or K sweep. It is evidence that the residual event utility cannot reliably distinguish complementary DeepCenter edges from duplicate/competing candidates.

## L. Exact Next Experiment

If work continues, the next and only justified experiment is a narrowly scoped mixed-detector residual association adaptation, not detector retraining:

1. Build leakage-free `6bba` training events using this exact clean allowlist and fixed K8 pipeline.
2. Keep TemporalUNet, DeepCenter threshold 0.20, embeddings, division constraints, optimizer, and 0.995 gate frozen.
3. Adapt only the residual edge/division acceptance scorer with detector-source, baseline-edge protection, occupancy/duplicate-distance, and paired-daughter features.
4. Train against replacement-event utility, explicitly penalizing harmful displacement of validated Temporal edges and supervising complete daughter pairs.
5. Evaluate once on these same eight held-out `44b6` movies under the unchanged promotion gate.

Before training, record score-margin distributions for the 239 harmful accepted and 53 useful rejected clean events. If these distributions are not separable, stop rather than retrain broadly.

## Preserved Artifacts

- Local fallback SHA-256: `4957592E0F9796F330BD72F81C8E9AF092A37906AB77A1270FA5A3B39A15FB50`
- Clean output SHA-256: `3208E31D51B8ABA6D8001834C193611B812551D9D7AB50A30B82615A7F00281C`
- Clean report SHA-256: `0DE5580B66F0026048158948DFF5ED08F7B169542A58F349864D4874905E12A9`
- DeepCenter checkpoint SHA-256: `97F7AAE87B045CB81D150A08D662E17BA309EC815A2123B295DD8B23A9139258`
- DeepCenter split SHA-256: `119073DC9D37C060A76C82BEF5C18F406A365B820118DE228E35FEA9316AEE24`
- TemporalUNet weights SHA-256: `12F6881EE3620A831697CA098FF8F48E687A24225F4E048B538DEEC3562FE771`
- Frozen T=5 linker SHA-256: `E20CBB1D1839C2F47D67D68A90199B6E9FA68D3AB2DFCE6F33F351EEEC7AFBB2`

No Kaggle submission was made. The proven 0.947 Kaggle configuration and 0.9280736583 local fallback remain untouched.
