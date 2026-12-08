# FOCUS-3D upstream error-correction audit

## Decision

**PROMOTE: NO (checkpoint access blocked; no FOCUS predictions exist).**

The graph residual remains frozen at `0.9280736583` local OOF. No graph,
threshold, ILP, ranker, or Kaggle submission was modified.

## Fixed protocol

- Validation movies: all 16 cached `44b6` and `6bba` embryo-disjoint movies.
- FOCUS model: official nuclei checkpoint, used only as an offline teacher.
- Annotation-independent inference settings: confidence `0.7`, mask `0.5`,
  cell radius `15 px`, `z_ratio=4`, stride `(24,64,64)`, AMP, batch size `1`.
- Matching: competition physical scale `(1.625,0.40625,0.40625)` micrometres
  and `7 um` radius.
- FOCUS temporal candidates: union of source- and target-centric spatial top-8
  candidates between consecutive frames. This does not increase TemporalUNet K.
- Promotion requires complete inference for every frame of all 16 movies, the
  hard movie `44b6_c50204e0`, and a material decrease in category A or C. The
  predeclared material thresholds are at least 5% and at least 5 errors: `9`
  recovered A errors or `5` recovered C errors overall, plus at least one A/C
  recovery on the hard movie. An incomplete smoke audit cannot promote.

## Implemented

- `validation/run_focus3d_teacher.py`: resumable per-frame GPU inference,
  persistent model cache, compact centroid/confidence output, and no dense-mask
  retention before the promotion gate.
- `validation/audit_focus3d_complementarity.py`: TemporalUNet-only, FOCUS-only,
  both, neither, localization, complete division coverage, top-8 candidate
  recall, category A/C recovery, hard-movie reporting, and strict completeness
  checks.
- `test/test_focus3d_complementarity.py`: centroid, confidence, consecutive-edge,
  bidirectional top-K, and smoke-scope tests.

## Access blocker

The official package `focus-3d==0.1.21` is installed under `.tools/focus3d` and
its pure-PyTorch Windows backend imports successfully. The official
[FOCUS-3D model repository](https://huggingface.co/Qinghua-thu/FOCUS-3D)
requires a logged-in user to accept contact-sharing conditions. The machine's
existing Hugging Face token currently receives HTTP `403` for
`model_final_nuclei.pth`; therefore the checkpoint cannot be downloaded yet.

## Execution after access

First run a single hard-movie frame to measure 4 GB GPU memory and runtime. This
is a compatibility benchmark, not parameter tuning:

```powershell
python validation/run_focus3d_teacher.py `
  --checkpoint models/focus3d/model_final_nuclei.pth `
  --datasets 44b6_c50204e0 --frames 0
```

If it fits, run the frozen full protocol and audit:

```powershell
python validation/run_focus3d_teacher.py `
  --checkpoint models/focus3d/model_final_nuclei.pth
python validation/audit_focus3d_complementarity.py
```

Dense pseudo-label generation and T=5 training remain prohibited unless the
completed report reduces A or C.

## Current requested metrics

| Metric | Result |
|---|---:|
| FOCUS node recall | unavailable |
| TemporalUNet node recall | `0.9855505067` |
| FOCUS-only nodes | unavailable |
| TemporalUNet-only nodes | unavailable |
| Union node recall | unavailable |
| TemporalUNet K8 edge recall | pending paired audit |
| FOCUS edge recall | unavailable |
| Union edge recall | unavailable |
| Category A reduction | unavailable (`A=171` frozen reference) |
| Category C reduction | unavailable (`C=85` frozen reference) |
| Category D | `212` frozen; change `0` because no hybrid was applied |
| Hard movie | `A=21`, `C=12`, `D=14` frozen reference |
| Promotion | **NO** |
