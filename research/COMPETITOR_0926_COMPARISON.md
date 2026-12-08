# Phase 0.5 — reverse-engineering kunaldesale2408/biohub-cell-tracking (~0.926)

Pulled directly via `kaggle kernels pull kunaldesale2408/biohub-cell-tracking`
(public kernel, no auth issues). 8 cells, same public lineage as our own fork
(same monkeypatch-the-vendored-script mechanism, same function names, same
DeepCenter/safe-div code paths exist in both — this is a shared ancestor
codebase, not an independent reimplementation). Full source saved at
`kaggle_pkg/competitor_0926/biohub-cell-tracking.ipynb`.

`kernel-metadata.json` dataset_sources: `pilkwang/biohub-deepcenter-unet3d-center-prior-v1`,
`pilkwang/biohub-temporal-unet3d-seed314159-v1`, `pilkwang/biohub-tracking-support-pack-50ep-v1`
(same primary weights we use), `pilkwang-public-dataset-for-notebooks-figures`.

## Comparison table

| Component | Our pipeline | 0.926 notebook | Difference | Test |
|---|---|---|---|---|
| Detection model | pilkwang 50ep checkpoint | **same** primary checkpoint | none | n/a |
| Detection threshold | 0.96875 | 0.96875 | **none** (identical) | n/a |
| Detection TTA | 8-way D4 (flips+rot90+transpose) | **same** 8-way D4, verbatim | none | n/a |
| NMS | legacy (1.625um radius, known-half-of-intended bug) | not modified from base — same bug present | none | n/a |
| Node features | UNet 32-dim + 32-dim positional | same | none | n/a |
| Temporal model (primary) | SimpleNodeTransformer, single seed | same primary + **second seed (314159) blended in** | **real** | see Exp 1 |
| Edge candidate generation | dense (n_src,n_tgt), threshold 0.5 | same base, but **BIOHUB_DUAL_SEED_EDGE_THRESHOLD=0.48** when blending | minor (0.02 threshold shift, only active with blend) | bundled into Exp 1 |
| Edge probability normalization | softmax(dim=0), per-target-column | same softmax; blended logits get z-score calibration (`calibrated`/`adaptive`/`low_margin_consensus` modes) before mixing | **real** — genuine ensembling, not naive averaging | see Exp 1 |
| ILP objective | appearance 0.0 / disappearance 1.5 / division 1.0 | **identical values** | none | n/a |
| Motion model | velocity-weighted predicted position, learned bonus 1.0 | same | none | n/a |
| Relinking | strict 1:1 Hungarian, same cost formula | same code, same formula | none | n/a |
| Gap closing | GAP_CLOSE_UM=5.8, density-adaptive off | GAP_CLOSE_UM=5.8, **density-adaptive ON** (ref 6.5um, gain 0.04, max step 0.125um) + **DeepCenter-gated** (see below) | **real** | see Exp 2 |
| Track filtering | MIN_TRACK_LEN=6, keep-division-components=1 | identical | none | n/a |
| Division handling | safe-div 4.7/7.2/7.8um (production defaults) | safe-div **8.0/11.0/10.0um** (matches our own independently-measured real GT geometry) **+ novel t+2 divergence test** (SAFE_DIV_DIVERGE_UM=2.25) | **real, large** | see Exp 3 |
| Image-based veto (DeepCenter) | code present, **fully disabled** (`USE_DEEPCENTER_VETO=0`) — confirmed dead in our own EXPERIMENT_LOG | **enabled**, real checkpoint, gates BOTH gap-closing AND safe-division candidates (`REQUIRE_DEEPCENTER_VETO=1`, `DEEPCENTER_GAP_VETO=1`, threshold 0.25) | **real, structural** | see Exp 2 |
| TTA / model ensemble | detection TTA only, single model throughout | detection TTA + **dual-seed detection blend AND dual-seed edge-logit blend**, with a retention-guard sanity check (candidate count can't drop >10%) | **real** | see Exp 1 |
| Runtime | ~15-20 min (4-32 datasets depending on tier) | not directly comparable (their published runtime unknown from source alone) | unknown | measure during Exp 1-3 |

## The three highest-impact differences

Ranked by how directly each explains non-zero division score and/or overall
score gap, not by code volume.

### Difference 1 — DeepCenter image-based veto (dead in ours, load-bearing in theirs)

Our own `EXPERIMENT_LOG.md` already documented this exact code path as
**"DeepCenter veto checked zero candidates by construction | disabled"** —
we independently found and shelved the same mechanism the competitor is
actively running. `deepcenter_accept_repair_point()` (identical function,
both notebooks) calls a real trained model (`biohub-deepcenter-unet3d-center-prior-v1`)
to score whether a candidate gap-closing or safe-division point is plausible
given the actual image intensity, and **rejects** the candidate below
threshold 0.25. This is a second, independent, image-grounded confirmation
signal our pipeline has zero access to right now.

**Hypothesis:** re-enabling DeepCenter (checkpoint already available as a
public Kaggle dataset, zero training required) reduces false gap-closes and
false safe-divisions without needing any new code — only enabling code we
already have and never exercised.

### Difference 2 — Widened safe-division geometry + a genuinely new divergence check

Their `SAFE_DIV_MAX_UM=8.0` / `SISTER_MAX_UM=11.0` closely match what **we
ourselves measured independently** this session from real GT geometry across
all 199 datasets (median max-daughter-distance 7.13um, p90 10.05um) — but we
never shipped that calibration into the production safe-div parameters
(we built a separate second-daughter ranker experiment instead, which
underperformed). This is a direct, cheap, already-validated-by-our-own-data
fix we haven't applied to the parameter that actually ships.

On top of that, their `# C3: DIVERGENCE` check — reject a division candidate
unless the two daughters' separation at t+2 exceeds their separation at t+1
by at least 2.25um — is a **genuinely new signal we do not have anywhere in
our pipeline**. It directly targets what kevin park (63rd place, same 1:1+
bolted-on-divisions architecture as ours) independently found: real division
failures fail 2-3 checks simultaneously, so a single wider threshold alone
just adds false positives. A third, temporally-orthogonal check is exactly
the kind of fix that finding calls for.

### Difference 3 — Calibrated dual-seed logit blending (detection AND edges)

Attributed in their own code comments to a separate public author
(`pilkwang/biohub-cell-tracking-two-seeds-logit-blend`) — not naive
50/50 averaging. Before blending, the secondary model's logits are
**z-score calibrated** to the primary's per-column mean/std, and the blend
weight itself is **adaptive**: it increases when the two models disagree
(margin-based uncertainty) and is capped/gated in "low_margin_consensus"
mode to only intervene where the primary is genuinely unsure. A retention
guard checks the second model doesn't suppress >10% of candidate detections
before trusting the blend. This is real, careful ensembling — the earlier
"two-seed blend, +0.002" figure from Kaggle discussion (mige551) that we
had filed as low-priority was almost certainly the naive version; this is
a materially more sophisticated implementation of the same idea.

## What this notebook does NOT appear to address

No trace of frame-freeze/global-shift handling (our own A1 finding, 9.8%
GLOBAL_SHIFT + 4.8% FROZEN_REPEATED of all frame pairs) anywhere in this
source. Cell 6's "frozen frame-retention probe" is a **naming coincidence** —
it audits whether the dual-seed *detection candidate* blend retained enough
candidates, nothing to do with duplicate/frozen video frames. (Moot now: A1
registration was tested end-to-end on real Kaggle runs and **rejected** --
see TECHNICAL_RECORD.md 15.3/15.4. It actively hurt every frame-pair category,
including GLOBAL_SHIFT itself, by -0.32 edge Jaccard.)

## Second-lineage verification (2026-08-30)

A claim surfaced that a *second* public ~0.926 notebook exists with a distinct
"lineage-repair / biological-constraint" post-processing stage, separate from
kunaldesale2408's. Independently checked via the competition's Code tab
(sorted by public score) rather than trusted at face value.

**The literal claim is not substantiated** -- no notebook near 0.926 names or
implements a "lineage-repair" or "biological-constraint" stage as a distinct
mechanism. **But a genuine, independently-evolved second 0.926 lineage does
exist**: forks of Pilkwang Kim's own base notebook, "Two Seeds Logit Blend"
(`pilkwang/biohub-cell-tracking-two-seeds-logit-blend`, 0.912, 193 upvotes) --
e.g. `rockerritesh/0-926-biohub-divsub` (74 upvotes, public score exactly
0.926, same three dataset_sources as kunaldesale2408's). Its own stated
components: the dual-seed logit blend, a frame-retention/detector-collapse
guard, a ported safe-division heuristic, a DeepCenter gap veto, and a
schema/degree-constraint sanity audit (indegree<=1, outdegree<=2,
non-negative coordinates) -- a validity checker, not a biological-repair
engine.

**This is useful corroboration, not a dead end.** Two independently-evolved
notebook lineages (kunaldesale2408's and the Pilkwang-Kim-fork lineage) both
converge on the same handful of techniques -- DeepCenter veto, a widened
safe-div heuristic, and calibrated dual-seed blending -- to reach the same
~0.926 ceiling. That convergence raises confidence that these three
differences, not some undiscovered fourth mechanism, are what actually
explains most of the 0.8873 -> 0.926 gap.
