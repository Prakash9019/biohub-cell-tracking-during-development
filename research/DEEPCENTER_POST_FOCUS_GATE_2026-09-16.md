# BioHub Post-FOCUS DeepCenter Promotion Gate

## 1. Second detector selected

DeepCenter UNet3D center-prior checkpoint, epoch 2, SHA256
`8040999a92f6b7bbd98fa8cf458141e045c0f9ad7c936bdb3b18e1f7edafe2a0`.
Inference uses the exact eight-view D4 logit TTA from the public-LB 0.947
notebook and the already-scored division threshold 0.20. No held-out threshold
sweep was performed.

## 2. Why it was selected

DeepCenter is already an offline dependency of the proven 0.947 pipeline, but
production only uses its heatmap to veto selected graph repairs. Its local
maxima had never been tested as additive nodes. It is architecturally
independent from the dual-seed TemporalUNet detector, small (3.15M parameters),
and available without an internet dependency in the Kaggle kernel.

## 3. Runtime

The resumable runner processed the eight out-of-sample 6bba movies in 1,280.1
recorded inference seconds. One movie contained two system stalls and consumed
921.9 seconds. After CUDA kernel optimization, the other seven movies completed
in 358.3 seconds total (median 49.0 seconds/movie, approximately 0.49
seconds/frame). Peak GPU memory remained within the GTX 1650 4 GB limit.

## 4. TemporalUNet metrics (out-of-sample 6bba)

- GT nodes: 8,602; matched: 8,511; unmatched: 91; node recall: 0.989421.
- Localization mean/median/p90/p95/max: 1.7702 / 1.6750 / 3.3004 / 3.6788 / 29.8532 um.
- Localization bins 0-1/1-2/2-3/3-5/5-7/>7 um: 2,763 / 3,588 / 1,101 / 931 / 133 / 86.
- Candidate recall K1/K2/K4/K8: 0.973459 / 0.979250 / 0.980818 / 0.981180.
- Complete two-daughter coverage K1/K2/K4/K8: 13 / 20 / 23 / 23 of 31.

## 5. DeepCenter metrics (out-of-sample 6bba)

- Proposals: 128,328; matched: 8,091; unmatched GT: 511; node recall: 0.940595.
- The 120,237 unmatched proposals are not called false positives because BioHub labels are sparse.
- Localization mean/median/p90/p95/max: 3.0153 / 2.0913 / 5.6071 / 7.8817 / 26.7709 um.
- Localization bins 0-1/1-2/2-3/3-5/5-7/>7 um: 1,137 / 2,824 / 1,306 / 2,153 / 672 / 510.
- Candidate recall K1/K2/K4/K8: 0.872844 / 0.914827 / 0.923996 / 0.924720.
- Complete two-daughter coverage K1/K2/K4/K8: 16 / 25 / 29 / 29 of 31.

## 6. Union metrics (out-of-sample 6bba)

- Matched nodes: 8,584; unmatched: 18; node recall: 0.997907; second-only GT nodes: 73.
- Localization mean/median/p90/p95/max: 1.4656 / 1.4648 / 2.6013 / 3.3746 / 8.6083 um.
- K8 union: 3,286,176 candidates (2.216x Temporal K8), edge recall 0.996501, 31/31 complete daughters.
- K12 union: 4,157,375 candidates (2.804x), edge recall 0.996743, 31/31 complete daughters.
- K16 union: 5,034,053 candidates (3.395x), edge recall 0.996743, 31/31 complete daughters.
- K12 adds only two labeled edges over K8; K16 adds none over K12. K8 is the only manageable promotion candidate.

## 7. A/C/D reduction

- Category A: 81 of 104 current errors become node-representable.
- Category C: 37 of 43 current errors are eliminated at K8; K12 reaches 39 and K16 adds nothing further.
- Additional labeled-correct K8 candidates: 127.
- Category D: 151 existing errors, not re-estimated because the detector failed the strict provenance gate before linker integration.
- Candidate precision is reported only as a sparse-label lower bound: 0.002514 at union K8.

## 8. 44b6 results

The required hard movie `44b6_c50204e0` improves in-sample: node recall
0.957958 to 0.969970, K8 candidate recall 0.898462 to 0.932308, six of 21 A
errors and five of 12 C errors become recoverable, and complete daughters rise
from 1/2 to 2/2. However, the DeepCenter split manifest places this movie and
all eight audited 44b6 movies in DeepCenter's training partition. These numbers
are diagnostic only and cannot satisfy a promotion gate.

## 9. 6bba results

All eight 6bba movies are in DeepCenter's validation partition. Seven of eight
show both A reduction and additional correct K8 candidates. Aggregate node
recall rises by 0.008486 and candidate recall rises by 0.015322. Localization
improves and no assignment conflicts are introduced.

## 10. Promotion gates

- PASS: meaningful A reduction, meaningful C reduction, edge-candidate recall, localization, K8 candidate-count cap, daughter coverage, and reproducibility.
- FAIL: positive out-of-sample evidence on both embryo types. Out-of-sample evidence exists only for 6bba.
- Overall promotion: FAIL. Production remains unchanged.

## 11. Validation score

No augmented linker or graph was promoted, so there is no defensible new graph
score. The strongest valid graph score remains 0.928074 versus the 0.923010
baseline. The public 0.947 submission remains the untouched fallback.

## 12. Exact next action

Create one leakage-free DeepCenter OOF checkpoint whose training split excludes
the eight 44b6 graph-validation movies. Re-run this fixed 0.20 audit only on
those eight movies. If and only if 44b6 passes, extract preserved TemporalUNet
features at DeepCenter-only coordinates, run the existing linker on K8 union,
and then score the complete graph. Do not submit to Kaggle before that score
exceeds 0.928074 without edge or division regression.

## Artifacts

- `validation/deepcenter_6bba_unseen_audit.json`
- `validation/deepcenter_44b6_hard_in_sample_audit.json`
- `validation/run_deepcenter_proposals.py`
- `validation/audit_detector_complementarity.py`
- `src/deepcenter_proposals.py`
