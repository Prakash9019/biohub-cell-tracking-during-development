# BioHub Recursive Artifact Recovery Audit

## Result

**RECOVERY_NOT_FOUND**

The recursive, content-aware audit found additional artifacts outside the original H4 namespace, but no additional artifact satisfies the exact frozen provenance requirements. The source-complete count therefore remains **8/128**.

No artifacts were regenerated. No model was trained. No `44b6` evaluation was run. The `0.9280736583` fallback and `0.947` Kaggle pipeline were not modified.

## Artifact Matrix Summary

| Artifact | Compatible | Unknown | Physically missing | Compatible shortfall |
|---|---:|---:|---:|---:|
| Temporal baseline graph | 8 | 25 | 95 | 120 |
| Temporal K8 | 8 | 5 | 115 | 120 |
| Temporal embedding | 8 | 5 | 115 | 120 |
| DeepCenter proposal | 8 | 0 | 120 | 120 |
| Clean union | 0 | 0 | 128 | 128 |
| Frozen linker score | 0 | 8 | 120 | 128 |

`Compatible shortfall` counts every movie without a verified compatible artifact, including files whose provenance remains unknown.

Five additional movies have genuine bidirectional K8 and embedding files in H0/H1 namespaces:

- `6bba_05b6850b`
- `6bba_05db0fb1`
- `6bba_283bf9f1`
- `6bba_43fea39d`
- `6bba_f4ae811c`

Their producer logs verify K=8, embedding preservation, and linker SHA256 `12f6881ee3620a831697ca098ff8f48e687a24225f4e048b538deec3562fe771`. They remain `FOUND_UNKNOWN` because those logs do not record the required TemporalUNet checkpoint SHA256 `8294faafd646274e4f81e5a96d407a295d7ef2c7b47e2c50ac42931a543aec60`. None of these five has a compatible DeepCenter proposal, so accepting them would not increase the source-complete count anyway.

Twenty-five additional movies have alternate GEFF or monolithic CSV graphs. These remain `FOUND_UNKNOWN` because they come from H0/H1, A/SD/EXPB, public-pipeline, or local-smoke runs rather than the verified current H4 baseline namespace.

The eight `graph_residual_score_cache` files have the expected association/division array schema, but contain no checkpoint metadata. Their producer uses `edge_event_t5` checkpoints rather than recording the required production-linker SHA, so they are not counted as compatible frozen-linker scores.

## Producer Trace

| Artifact | Producer | Function/path | Naming |
|---|---|---|---|
| Temporal graph, K8, embeddings | `kaggle_pkg/kernel_h4_training_cache/biohub-target098-h4-fork-training-cache.ipynb` | patched `predict_unet_transformer` edge loop and submission writer | `<movie>_topk.csv`, `<movie>_node_embeddings.npz`, `submission.csv` |
| DeepCenter proposals | `validation/run_deepcenter_proposals.py` | `main`, `aggregate_dataset` | `<movie>.npz`, `frames/<movie>/<frame>.npz` |
| Clean union and score | `validation/evaluate_deepcenter_union_oof.py` | `merge_proposal_nodes`, `build_union_candidates`, `score_candidate_store` | separate `<movie>.npz` union/score caches |
| Current residual graph | `validation/evaluate_graph_residual_oof.py` | `load_topk_store`, `score_candidate_store`, `optimize_graph_residual` | `graph_residual_oof.csv`, `graph_residual_score_cache/<movie>.npz` |

The complete 128-row matrix is in `validation/deepcenter_residual_adapt/artifact_matrix.csv`. Every classified path, schema summary, identity source, compatibility state, and reason is in `artifact_paths.json`.

## Integrity

The recursive audit was run twice. The report, matrix, and path mapping reproduced byte-for-byte. The preserved original preflight remains SHA256 `168ac93d1c26a864066328d8c249b6050c09313288e3dc027c4e9153c26ab0e0`.

Fallback score: **0.9280736583**  
Fallback preserved: **TRUE**
