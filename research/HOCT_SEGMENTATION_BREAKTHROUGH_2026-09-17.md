# HOCT segmentation breakthrough gate

## Decision

**KEEP 0.947. Stop before inference.**

The official HOCT architecture is a valid higher-order, division-aware tracking
candidate, but the required segmentation input is unavailable. No genuine dense
integer instance masks were found, and the locally installed FOCUS-3D code has
neither its official nuclei checkpoint nor dense outputs. Running HOCT from
Temporal or DeepCenter centroids would not be equivalent: the official point
graph entry point is currently an unimplemented `TODO/pass`, while the working
path builds region and intensity features from segmentation labels.

## Evidence

- Official HOCT default checkpoint: `general_v1`, downloadable from the official
  GitHub release with published SHA256 verification.
- Required input: integer instance labels shaped `(T, Z, Y, X)`; raw intensity
  images are optional but segmentation is not.
- FOCUS-3D source code: available locally.
- FOCUS-3D nuclei checkpoint: absent; the prior official checkpoint request was
  blocked with HTTP 403.
- Existing FOCUS dense outputs: absent.
- Existing segmentation masks: absent.
- Existing TemporalUNet and DeepCenter artifacts: point detections/proposals,
  not instance segmentations.
- Representative movie selected for a future single run: `6bba_09961292`
  because it is a division-positive 6bba movie with 100 frames and complete
  existing detector artifacts.

The machine-readable evidence is in
`validation/hoct_breakthrough/availability_report.json` and is reproducible with:

```powershell
python validation/audit_hoct_segmentation_gate.py
```

## Phase outcome

| Phase | Status |
|---|---|
| HOCT source/model audit | Pass: official `general_v1` exists |
| Segmentation-source audit | Blocked: no genuine masks or usable FOCUS checkpoint |
| One-movie HOCT benchmark | Not run |
| Local 6bba validation | Not run |
| Hybrid construction | Not run |
| Runtime projection | Not run |
| Held-out 44b6 evaluation | Not run |
| Kaggle submission | Not run |

## Final result

| Required field | Result |
|---|---|
| Method | FOCUS-3D segmentation to pretrained HOCT `general_v1` |
| Checkpoint | HOCT available; FOCUS nuclei checkpoint absent |
| Segmentation source | None available |
| Node recall | Not measured |
| Adjusted edge Jaccard | Not measured |
| Division Jaccard | Not measured |
| Total local score | Not measured |
| Delta vs `0.9280736583` | Not measured |
| Runtime | Not measured; inference correctly blocked first |
| Graph violations | Not measured |
| Deterministic reproduction | Preflight reproduced; candidate inference not reached |
| Held-out 44b6 | Not reached |
| Submission readiness | Not ready |

No model was trained, no synthetic masks were fabricated, no 44b6 label was
used, and no protected submission was modified. Resume only if a genuine dense
segmentation source or the official pretrained FOCUS nuclei checkpoint becomes
available; then run exactly one representative movie before any broader work.
