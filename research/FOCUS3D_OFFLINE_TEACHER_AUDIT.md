# FOCUS-3D offline teacher audit

Date: 2026-09-15

## Verdict

FOCUS-3D is feasible as an offline pseudo-centroid teacher, but there is no local
evidence yet that it improves Biohub tracking. It is not included in Kaggle
inference and no FOCUS-generated labels were used in the single T=5 retrain.

The official [FOCUS-3D repository](https://github.com/yu-lab-vt/FOCUS-3D)
exposes Mask2Former patch inference with anisotropy (`z_ratio`), cell-radius,
percentile normalization, background, score and mask thresholds, top-K masks,
stride, batching and AMP controls. It emits an instance map and confidence map,
which are sufficient for a confidence-filtered offline centroid teacher. Its
Detectron2/Mask2Former dependency stack and checkpoint make it inappropriate to
add blindly to the final runtime before a measured teacher audit.

## Implemented interface

`validation/evaluate_focus3d_pseudolabels.py` consumes one
`{dataset}.npz` per movie with:

- `instances`: `(T, Z, Y, X)` integer instance labels.
- `confidence`: optional same-shaped confidence map.

It filters instances by mean confidence, extracts physical-space centroids,
performs one-to-one matching at 7 um, and reports recall, localization error,
annotation-unmatched candidate fraction, and complete two-daughter coverage.
Because Biohub annotations are sparse, the unmatched fraction is not called a
false-positive rate. Real Biohub labels remain authoritative and pseudo labels
must be masked wherever they conflict with real labels.

## Promotion requirement

Do not train on this teacher until its held-out audit demonstrates localization
and complete daughter coverage that improve on the current detector without
using validation-embryo pseudo labels. This is a data-generation follow-up, not
a reason to submit or to rebuild the detector.
