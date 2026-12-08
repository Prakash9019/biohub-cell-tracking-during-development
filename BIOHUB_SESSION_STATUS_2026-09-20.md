# BioHub Competition Session Status

**Status date:** 2026-09-20  
**Workspace:** `E:\biohub-cell-tracking-during-development`  
**Competition objective:** maximize the BioHub Cell Tracking score toward `0.98`  
**Intermediate milestone:** `0.95`  

## Executive Status

| Item | Verified status |
| --- | --- |
| Best verified public Kaggle score for this project | **0.947** |
| Public leader last checked during this session | **0.974** |
| Target score | **0.98** |
| Target reached | **No** |
| Variant B Kaggle result | **Same public score, 0.947** |
| Best new local candidate | **0.9299513794**, versus local baseline **0.9280736583** |
| Latest local candidate promoted | **No; no-movie-regression gate failed** |
| New submission from the latest research pass | **No** |
| Protected 0.947 artifact modified | **No** |
| Current experiment running locally | **No** |

The project has a valid and protected `0.947` Kaggle solution. Variant B was
successfully packaged, validated, and submitted, but it did not improve the
public score. Later detector and association work produced small local gains,
but no candidate passed all safety and cross-embryo promotion gates. There is
currently no validated `0.974` or `0.98` candidate.

## Score Interpretation

The public Kaggle score and the repository's local OOF score are different
measurements from different data/pipeline lineages. They must not be compared
as if they were the same scale.

| Measurement | Score | Meaning |
| --- | ---: | --- |
| Protected Kaggle public score | `0.947` | Actual leaderboard result |
| Current public leader, last checked | `0.974` | Another competitor's leaderboard result |
| Protected local graph baseline | `0.9280736583` | Sixteen labeled local movies |
| Best new local CellPoint candidate | `0.9299513794` | Local validation only; not a leaderboard score |
| Target | `0.98` | Competition objective; not achieved |

Any local values near `0.974` found inside individual JSON files are
per-movie component metrics, recalls, or sweep results. They are not proof of a
`0.974` Kaggle submission.

## Kaggle Submission Record

Three score-bearing submissions inspected through the Kaggle API returned the
same public result:

| Kaggle reference | Public score |
| --- | ---: |
| `56364511` | `0.947` |
| `56333930` | `0.947` |
| `56251620` | `0.947` |

The exact frozen Variant B file was later submitted after explicit
authorization. The score reported by the user was again the same `0.947`.
No later CellPoint, ranker, or tracklet candidate was submitted.

The email saying the H4 notebook finished only confirmed completion of the
training/cache notebook. It did not mean that a `0.98` candidate had been
submitted or scored.

## Protected Production Artifacts

| Artifact | Value |
| --- | --- |
| Protected public notebook | `kaggle_pkg/BASELINE_0947` |
| Protected notebook SHA-256 | `38bca69a477e9090717c59c54358c2434e168042ac29734b9b12922aa7d0f186` |
| Protected 0.947 submission SHA-256 | `d34533806b3153ddd4f33f3bbc1dea70af2d5406bb1ea48e42c135a97c213f60` |
| Frozen Variant B optimizer SHA-256 | `4f71288e53138b1a643e3bf8da7fe052dc59870a308537460b103661d846df2d` |
| Variant B submission SHA-256 | `ed9455dad000b708f9151ff2d12320f601ce5eabe8fc509ba41b5f588299c161` |
| Variant B submission path | `kaggle_pkg/kernel_variant_b_submission/run_v3/submission.csv` |
| Variant B datasets | `4` |
| Variant B nodes | `122,808` |
| Variant B edges | `118,458` |
| Variant B rows | `241,266` |
| Graph validation | `PASS` |
| Determinism | `PASS` |
| Division sources | Preserved, `124` |
| Actual run-v3 runtime | `7,551.78 seconds`, about `125.86 minutes` |
| Kaggle 12-hour runtime gate | `PASS` |

The earlier bridge measurement was `30.35 minutes`; the complete run-v3
receipt recorded `125.86 minutes`. Both are below the Kaggle limit, but the
run-v3 value is the correct full production runtime to quote.

## Production Pipeline Clarification

The exact public `0.947` source of truth uses:

- Detector threshold `0.965`, not `0.96875`.
- The established D8/feature-TTA detector path.
- The existing conservative DeepCenter postprocessing gate.
- The production K8 temporal candidate path.
- The production linker and final graph construction.

The `0.96875` threshold belongs to a different experimental lineage. Replacing
the protected threshold would break byte-identical reproduction of the
public-scoring pipeline.

## Variant B Work

Variant B replaced only the final graph optimizer while preserving the
protected production upstream pipeline. It passed:

- Baseline and full-baseline identity.
- Deterministic reproduction.
- Graph and submission validation.
- Four-dataset completeness.
- No-fallback gate.
- In-degree at most one and out-degree at most two.
- Division-source preservation.
- Runtime gate.

The local promotion evidence was positive:

| Validation family | Baseline | Variant B | Delta |
| --- | ---: | ---: | ---: |
| Eight `6bba` movies | `0.931566` | `0.944984` | `+0.013417` adjusted edge |
| Eight held-out `44b6` movies | `0.914391` | `0.918920` | `+0.004530` adjusted edge |

Despite this local evidence, the actual Kaggle public score remained `0.947`.
This is the strongest direct evidence that the local promotion distribution
did not predict a hidden-test gain for this change.

## H4 and Higher-Order Association

The repository already contains a higher-order T5 edge-event architecture:

- Five-frame edge tokens.
- Preserved node embeddings.
- Geometry-aware context.
- Continuation and no-parent heads.
- Atomic division-event heads.
- Top-K temporal candidates rather than only final thresholded edges.

This addressed the requested representation problem in code, but it did not
produce a usable graph improvement. The signal-v2 graph evaluation changed no
edges and scored exactly the same as its local baseline (`0.9230103030`). Its
promotion gate failed.

The learned T5 model also failed to improve top-1 continuation ranking:

- Held-out `44b6`: top-1 delta `0`.
- Held-out `6bba`: top-1 delta `0`.
- Division predictions existed, but graph-level safety rejected the proposed
  changes.

Conclusion: rebuilding another HOCT-like model without fixing the supervision,
calibration, and graph-decision interface would repeat an experiment already
performed.

## Detector Investigations

### DeepCenter

DeepCenter was investigated as a complementary detector. The work included
OOF proposals, clean integration, leakage forensics, graph gates, recursive
artifact recovery, and mixed-detector association.

Final result: DeepCenter did not produce a clean, consistently improving,
cross-embryo production candidate. It remains disabled for the new production
experiments. The protected `0.947` pipeline's existing conservative DeepCenter
logic was not removed.

### FOCUS-3D

FOCUS-3D was audited under a strict promotion gate. It was not promoted. Its
detector residuals did not produce sufficiently reliable graph-level gains to
justify production integration.

### Detector Distillation

The detector-distillation mission failed its promotion criteria. It did not
replace the protected detector and did not create a submission candidate.

### CellPoint

An exact CellPoint checkpoint was recovered and run across the labeled movies.
It provided genuinely complementary nodes and is the strongest new detector
result from the session.

The conservative R7/no-orphan graph candidate achieved:

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Local score | `0.9280736583` | `0.9299513794` | `+0.0018777212` |
| Edge Jaccard | `0.9171803108` | `0.9190575552` | `+0.0018772444` |
| Adjusted edge Jaccard | `0.9219198121` | `0.9237975333` | `+0.0018777212` |
| Division Jaccard | `0.0615384615` | `0.0615384615` | `0` |
| Node recall | `0.9855505067` | `0.9855505067` | `0` |

It was deterministic with SHA-256:
`39744c4e8c8a6eb3cca8b4d91209979cc801b511d5f46d00e55afef2b013c947`.

It was not promoted because five movies regressed slightly; the worst movie
delta was `-0.0000699369`. All graph legality gates passed. This candidate is
promising evidence, not a safe submission candidate.

## Association and Ranking Experiments

### Pairwise Linear Ranker

A leakage-free leave-one-embryo-out pairwise ranker used frozen detector-union
candidates and association, embedding, distance, motion, detector, rank, and
baseline features.

| Held-out family | Correct-link delta versus frozen utility |
| --- | ---: |
| `44b6` | `+2` |
| `6bba` | `-25` |

The ranker failed cross-embryo generalization and was not exported or promoted.

### Candidate-Path Consistency

The final research pass implemented a new inference-only scorer inspired by
HOCT, Trackastra, and CELLECT:

- Every edge is evaluated against all candidate predecessor/successor paths.
- Smooth two-step displacement receives support.
- Quiet/no-parent softmax retains birth probability mass.
- Source and parental competition penalize ambiguous occupancy.
- A residual-only mode preserves baseline-only source groups exactly.
- An optional post-optimizer Pareto veto cannot introduce new graph edits.

The residual-only ranking gate passed narrowly:

| Ranking | Correct links | Residual-cell correct links |
| --- | ---: | ---: |
| Frozen utility | `10,152 / 10,298` | `80 / 111` |
| Residual tracklet | `10,153 / 10,298` | `81 / 111` |

It was non-worse on both embryo families at the ranking level. Full graph
validation did not confirm sufficient value:

| Candidate | Local score | Decision |
| --- | ---: | --- |
| Frozen baseline | `0.9280736583` | Reference |
| Global tracklet replacement | `0.9293933413` | Reject; regressions and weaker than CellPoint candidate |
| CellPoint R7/no-orphan | `0.9299513794` | Reject; no-movie gate failed |
| Post-selection tracklet veto | `0.9299513794` | No gain; byte-identical to CellPoint candidate |

The post-selection veto rejected zero accepted production events. Its output
SHA-256 exactly matched the CellPoint R7/no-orphan candidate. Therefore the new
signal is implemented and tested, but it does not currently change a safe
graph decision.

## Division Status

Division performance remains a major unresolved weakness in the current local
graph lineage:

| Division metric | Value |
| --- | ---: |
| Division Jaccard | `0.0615384615` |
| True positives | `4` |
| False positives | `21` |
| False negatives | `40` |

Variant B deliberately preserved production division sources. The later
CellPoint and tracklet experiments improved adjusted edges but did not improve
division Jaccard. No unsupported division logic was added to a submission.

## What Was Successfully Completed

- Protected the exact public `0.947` notebook and submission identities.
- Built a production bridge that preserved byte-identical upstream output.
- Implemented and checksum-froze Variant B.
- Produced deterministic, valid four-dataset Variant B submissions.
- Submitted the exact authorized Variant B candidate.
- Confirmed that Variant B scored the same `0.947` publicly.
- Preserved top-K candidates and embeddings in the H4 experimental path.
- Implemented five-frame continuation/no-parent/division event modeling.
- Audited DeepCenter, FOCUS-3D, detector distillation, and CellPoint.
- Implemented a leakage-free detector-union ranker.
- Implemented candidate-path consistency and quiet-parent competition.
- Ran full graph legality, per-movie, score, and determinism gates.
- Passed the current automated test suite: `19 passed`.

## What Was Not Achieved

- No `0.98` Kaggle score was achieved.
- No `0.974` project submission was achieved.
- No latest experimental candidate passed every promotion gate.
- No private-leaderboard performance is known.
- H4 did not improve graph-level OOF performance.
- Division Jaccard was not improved by the promoted production path.
- CellPoint's local gain was not consistent across every movie.
- The pairwise learned ranker did not generalize across embryo families.
- Candidate-path consistency did not improve the best full graph candidate.
- No full-volume Cellpose pipeline was used.
- No protected artifact was overwritten.
- No latest experimental candidate was uploaded automatically.

Many long mission prompts were pasted during the session. A pasted mission is
not itself proof that the described experiment passed. Only the artifacts,
reports, hashes, tests, and Kaggle results listed in this document are treated
as completed evidence.

## Current Bottlenecks

1. **Local-to-hidden generalization:** Variant B improved both local embryo
   families but did not improve Kaggle.
2. **Association calibration:** Rich candidate information exists, but fixed
   graph utility and learned rankers disagree across embryo families.
3. **Division recall:** Forty annotated divisions remain missed in the current
   local evaluation.
4. **Detector complementarity:** CellPoint adds useful evidence, but selected
   graph edits are not uniformly safe.
5. **Pipeline lineage:** The public `0.947` production path and some H4/local
   validation caches are different lineages. Mixing them invalidates claims of
   an optimizer-only change.
6. **Leaderboard uncertainty:** A public score does not reveal the leading
   team's detector, association method, data usage, or private-set robustness.

## Current Recommendation

Do not submit the rejected tracklet or pairwise-ranker outputs. Keep the exact
`0.947` submission as fallback.

Another graph-weight tweak is unlikely to close the gap. The remaining
high-upside route is a properly supervised, cross-embryo event model trained
against graph decisions, with explicit no-parent mass and atomic divisions,
using artifacts from the exact production lineage. It must pass leave-one-
embryo-out ranking, full graph metrics, no-movie-regression, legality,
determinism, runtime, and a final production identity gate before submission.

If there is not enough competition time for that complete gate, the honest
decision is to retain `0.947` rather than submit an unvalidated candidate.

## Important Files

| Purpose | Path |
| --- | --- |
| This status report | `BIOHUB_SESSION_STATUS_2026-09-20.md` |
| Protected baseline manifest | `kaggle_pkg/BASELINE_0947/manifest.json` |
| Variant B run-v3 receipt | `kaggle_pkg/kernel_variant_b_submission/run_v3/variant_b_submission_receipt.json` |
| Variant B submission | `kaggle_pkg/kernel_variant_b_submission/run_v3/submission.csv` |
| Gold-plan promotion report | `validation/gold_plan/PROMOTION_REPORT.md` |
| Production bridge report | `validation/variant_b_bridge/FINAL_REPORT.md` |
| CellPoint best local report | `validation/cell_point_union_r7_no_orphan_rerun_report.json` |
| Pairwise/ranking report | `validation/union_edge_ranker_report.json` |
| Tracklet full graph report | `validation/cell_point_union_r7_tracklet_reference_report.json` |
| Tracklet veto report | `validation/cell_point_union_r7_tracklet_postveto_reference_report.json` |
| Candidate-path implementation | `src/tracklet_consistency.py` |
| Graph optimizer | `src/graph_residual_optimizer.py` |
| Full graph evaluator | `validation/evaluate_deepcenter_union_oof.py` |
| H4 edge-event graph report | `validation/edge_event_signal_v2_graph_report.json` |
| Long technical history | `TECHNICAL_RECORD.md` |
| Experiment chronology | `EXPERIMENT_LOG.md` |

## Research References Used

- HOCT: <https://arxiv.org/abs/2607.11754>
- Trackastra: <https://arxiv.org/abs/2405.15700>
- Trackastra official repository: <https://github.com/weigertlab/trackastra>
- CELLECT: <https://www.nature.com/articles/s41592-025-02886-x>
- CELLECT official repository: <https://github.com/zzz333za/CELLECT>

## Security and Repository Notes

The Kaggle API token was pasted into the conversation. It is intentionally not
recorded in this file. The token should be revoked and replaced in Kaggle
account settings because chat history is not an appropriate secret store.

This workspace currently has no Git repository metadata available to normal
Git commands, so the latest code/report changes were not committed. They exist
as local workspace files.

## Final Truth

**Current verified Kaggle score: `0.947`.**  
**Current target: `0.98`.**  
**Target status: not achieved.**  
**Latest safe action: preserve the protected `0.947` fallback.**
