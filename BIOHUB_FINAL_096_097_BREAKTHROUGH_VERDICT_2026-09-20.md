# BioHub Final 0.96-0.97 Production Breakthrough Verdict

## Decision

The requested baseline-relative event optimizer is the already frozen Variant B.
It passed the 6bba and one-time 44b6 local gates and was integrated without an
upstream change, but its exact production submission scored the same public
`0.947`. Rebuilding or resubmitting it would repeat a completed experiment and
would not address the demonstrated generalization gap.

The atomic-division extension was also already evaluated. It added false
divisions, reduced division Jaccard, and failed promotion. No new candidate from
this mission survives the evidence, so the protected `0.947` remains the best
verified submission.

## Required Diagnostic

The untouched 6bba forensic audit contained 8,289 GT edges:

- Endpoint unavailable: 40 (`0.483%`).
- Candidate absent given available endpoints: 0.
- Candidate present but ranked incorrectly: 146 (`1.761%`).
- Correct rank-1 candidate rejected by the final graph: 259 (`3.125%`).
- Correct edge selected: 7,844 (`94.631%`).

The `259 / 8,289 = 3.125%` graph-selection loss narrowly passed the required
`>3%` continuation gate. Frozen Variant B recovered 39 of those 259 edges
without newly losing a correct edge in the 6bba audit. Its public result still
did not improve, which is direct evidence that this local recovery did not
generalize into a measurable leaderboard gain.

## Final Report

```text
STATUS: KEEP 0.947; NO NEW CANDIDATE SURVIVED
BASELINE: protected public 0.947
CANDIDATE: frozen Variant B production candidate; rejected as a new breakthrough because its public score was 0.947
DELTA: public +0.000
6BBA: 0.9315663349 -> 0.9449835683; delta +0.0134172334; adjusted edge Jaccard 0.9292936076 -> 0.9427108410
44B6: 0.9143907478 -> 0.9189203558; delta +0.0045296080; evaluated exactly once
DIVISION: unchanged for Variant B (6bba 0.0227272727; 44b6 0.1428571429); atomic-division Variant C failed at 0.0208333333 on 6bba
MOVIES_REGRESSED: 0 across the frozen 6bba and 44b6 gates
RECOVERABLE_GT_EDGES: 259/8,289 (3.125%) optimizer-lost rank-1 edges; Variant B recovered 39; 40 endpoint-unavailable edges were irrecoverable by graph selection
GRAPH_VALID: PASS
DETERMINISTIC: PASS
UPSTREAM_IDENTITY: PASS in the final production bridge
RUNTIME: local Variant B 6bba optimizer 35.15 s; one-time 44b6 evaluation 65.64 s; production Kaggle run 125.86 min (<12 h)
OPTIMIZER_SHA256: 4f71288e53138b1a643e3bf8da7fe052dc59870a308537460b103661d846df2d
SUBMISSION_SHA256: ed9455dad000b708f9151ff2d12320f601ce5eabe8fc509ba41b5f588299c161
KAGGLE_SUBMITTED: YES historically; exact Variant B scored 0.947. NO new submission was made for this mission.
```

Protected fallback submission SHA-256:
`d34533806b3153ddd4f33f3bbc1dea70af2d5406bb1ea48e42c135a97c213f60`.

## Evidence Sources

- `validation/association_forensics/FINAL_REPORT.md`
- `validation/joint_event_optimizer/report.json`
- `validation/joint_event_optimizer/FINAL_REPORT.md`
- `validation/variant_b_bridge/FINAL_REPORT.md`
- `BIOHUB_SESSION_STATUS_2026-09-20.md`

No protected artifact was modified. No experiment, training, held-out recheck,
production regeneration, or Kaggle submission was performed in this audit.
