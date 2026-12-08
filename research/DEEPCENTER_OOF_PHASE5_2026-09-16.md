# DeepCenter OOF and Phase 5 Graph Gate

## Decision

DeepCenter passes the fixed-threshold, embryo-disjoint 44b6 detector gate, but
fails the downstream graph promotion gate. Production and the public 0.947
fallback remain unchanged. No Kaggle submission was made.

## Leakage-free training

- Train partition: 128 6bba movies, 12,800 frames.
- Validation partition: the eight predeclared 44b6 graph-validation movies,
  800 frames, with zero training overlap.
- Fixed architecture and two epochs; epoch 2 validation loss: 0.011050.
- Checkpoint: `validation/deepcenter_44b6_oof/best.pt`.
- Threshold: the predeclared 0.20 with exact D4 TTA; no threshold search.

## Honest 44b6 detector gate

- Temporal node recall: 0.980336; K8 union: 0.993207.
- Temporal K8 edge recall: 0.957818; union K8: 0.987273.
- Complete daughters: 11/13 to 13/13.
- Category A eliminated: 39/67.
- Category C eliminated: 39/42.
- Additional labeled-correct K8 candidates: 81.
- K8 candidate ratio: 2.437925 versus Temporal K8.
- Positive movies: 5/8, exceeding the predeclared reproducibility floor of 4.

On hard movie `44b6_c50204e0`, node recall rises from 0.957958 to
0.996997, K8 edge recall from 0.898462 to 0.990769, complete daughters from
1/2 to 2/2, with 19/21 A and 11/12 C errors becoming representable.

The generic audit's global `promote` field is false because it requires both
embryo types inside one audit file. The exact post-FOCUS instruction required
this second audit only on 44b6; all 44b6-specific gates pass. Combined with the
previous embryo-disjoint 6bba audit, detector evidence exists for both types.

## Phase 5 graph smoke

The one-shot hard-movie smoke preserved the original TemporalUNet K8 cache,
added DeepCenter spatial K8 candidates, extracted 128-D temporal embeddings at
the new coordinates, applied the existing held-out edge-event model, and ran
the frozen baseline-relative graph optimizer.

- Temporal nodes: 37,849.
- Union nodes: 103,025.
- Candidate edges: 1,216,545.
- Generated edit proposals: 526,344.
- Candidate baseline overlap: 0.992411.
- Required safety floor: 0.995.
- Result: fallback to the unchanged graph.
- Graph score: 0.928074 (no improvement).

The detector adds genuine representational ceiling, but the current learned
association model is not calibrated for the much larger DeepCenter node set.
Running all 16 movies cannot pass the release gate after the required hard
movie already falls back, so the full run was stopped without parameter
tuning.

## Artifacts

- `validation/deepcenter_44b6_oof_audit.json`
- `validation/deepcenter_union_hard_smoke_report.json`
- `validation/deepcenter_union_cache/44b6_c50204e0.npz`
- `src/deepcenter_temporal_union.py`
- `validation/evaluate_deepcenter_union_oof.py`
