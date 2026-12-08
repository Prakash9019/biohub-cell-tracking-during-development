# DeepCenter Residual Association Preflight

## Decision

**STOP - VALID LEAKAGE-FREE REPLACEMENT EVENTS UNAVAILABLE FOR THE EXACT SPLIT**

The mandatory first-step gate failed before model fitting. The split is valid, but the repository does not contain the frozen upstream graph artifacts needed to construct clean replacement-utility labels for all 128 training movies. Training on the available eight `6bba` movies would violate the required exact training split. Using any of the eight `44b6` movies would leak held-out labels.

No residual scorer was trained. No held-out evaluation was run. No Kaggle submission was created. The `0.9280736583` local fallback and proven `0.947` Kaggle configuration remain untouched.

## Split And Artifact Audit

| Check | Result |
|---|---:|
| Required training movies | 128 x `6bba` |
| Manifest training movies | 128 x `6bba` |
| Required validation movies | 8 x `44b6` |
| Manifest validation movies | 8 x `44b6` |
| Movie overlap | 0 |
| Temporal baseline graphs available for training | 8 / 128 |
| Temporal K8 candidate files available for training | 8 / 128 |
| Temporal embedding files available for training | 8 / 128 |
| DeepCenter 0.20 proposal files available for training | 8 / 128 |
| Source-complete training movies | 8 / 128 |
| Clean union candidate caches available for training | 0 / 128 |
| Clean frozen-linker score caches available for training | 0 / 128 |
| Fully event-audit-ready training movies | 0 / 128 |

The exact per-movie available and missing lists are in `validation/deepcenter_residual_adapt/preflight_report.json`.

Replacement utility is defined relative to the current predicted Temporal graph and final graph optimization result. For 120 training movies, the current Temporal graph, K8 candidates/embeddings, and DeepCenter proposals are absent. For all 128 training movies, clean-union candidates and clean frozen-linker scores are absent. Consequently, the required fields such as baseline-edge protection, competing-edge margin, final selection, baseline displacement, and GT replacement utility cannot be produced for the exact split.

## Requested Experiment Report

1. **Feature separability audit:** Not run; no valid exact-split event table exists.
2. **Training event counts:** Unavailable; events were not fabricated from an incomplete split.
3. **Scorer architecture:** Not instantiated.
4. **Training objective:** Not executed.
5. **Exact features used:** None; feature selection did not use held-out labels.
6. **Split verification:** PASS, 128 training, 8 validation, zero overlap, correct embryo prefixes.
7. **Per-movie results:** Not run; the held-out set remained unopened by this experiment.
8. **Aggregate score:** Not measured.
9. **Delta vs `0.9280736583`:** Not measured.
10. **Division metrics:** Not measured.
11. **Harmful/useful attribution:** Not recomputed because valid training replacement events are unavailable.
12. **Overlap-gate behavior:** Not invoked; the frozen `0.995` threshold was not changed.
13. **Graph constraints:** Optimizer not invoked or modified.
14. **Latent-node verification:** No new candidate graph was constructed; clean allowlist code remains unchanged.
15. **Determinism:** The preflight was run twice and produced SHA256 `168ac93d1c26a864066328d8c249b6050c09313288e3dc027c4e9153c26ab0e0` both times.
16. **Promotion decision:** `FAIL_PRETRAINING_GATE`; do not promote and do not submit.

## Frozen State And Reproducibility

| Artifact | SHA256 |
|---|---|
| Split manifest | `119073dc9d37c060a76c82bef5c18f406a365b820118de228e35fea9316aee24` |
| Canonical training split | `d7cdb000cdaf856024498f90edc52096e1c7aeb62e6af7019c1a22766cf4676e` |
| Canonical validation split | `83abac7c44e8507ab0e7e6bd1dbffee13325404f7fb66f15b38809c79dd8ad04` |
| TemporalUNet checkpoint | `8294faafd646274e4f81e5a96d407a295d7ef2c7b47e2c50ac42931a543aec60` |
| DeepCenter checkpoint | `8040999a92f6b7bbd98fa8cf458141e045c0f9ad7c936bdb3b18e1f7edafe2a0` |
| Frozen linker checkpoint | `12f6881ee3620a831697ca098ff8f48e687a24225f4e048b538deec3562fe771` |
| `0.9280736583` fallback graph | `4957592e0f9796f330bd72f81c8e9af092a37906ab77a1270fa5a3b39a15fb50` |

The workspace is not an initialized Git worktree, so no Git commit SHA is available. DeepCenter threshold `0.20`, Temporal K `8`, DeepCenter K `8`, T `5`, overlap gate `0.995`, all model weights, and the optimizer remain frozen.

## Explicit Answer

**Did residual association adaptation solve the DeepCenter mixed-detector failure? No evidence supports that conclusion.** The controlled experiment correctly stopped before training because its required leakage-free replacement-event labels were unavailable for the exact 128-movie split. The fallback is preserved.
