# Phase H1 — component audit: our A0 vs the three public references

Scores independently verified via browser (kernel-metadata does not expose
competition public score; the CLI's `scoreDescending` sort is Kaggle's
internal notebook-quality score, unrelated to leaderboard score — checked
and discarded as a method). Corrections found:

- **Reference B (given as "Evgeny, 0.928, biohub-0-923-lb")**: the real
  kernel is `evgendvorkin/biohub-0-931-lb`, Public Score **0.931** (see
  `COMPETITOR_0931_TEAMFUSION_AUDIT.md`).
- **Reference C (given as "Igor, 0.932-0.933, biohub-harmonic-fusion")**:
  actual Public Score **0.940** (Best Score 0.940, version 27/27, 40m54s on
  2xT4). A second, more recent sibling by the same author —
  `flexonafft/biohub-agreement-gated-dual-seed-fusion`, not mentioned to
  us at all — is **also 0.940** (best at v17/20). Both share identical
  dataset_sources with every other notebook in this lineage. 0.940 is very
  close to the previously-recorded post-rescore leaderboard top (0.942) —
  this is very likely at or near the current public frontier.
- Reference A (Kunal, 0.926) and Reference D (Pilkwang, two-seed logit
  blend, 0.912) were not re-verified this pass; both were already
  cross-checked earlier this session (Kunal via direct pull in Phase 0.5).

All four references share one codebase lineage: identical function names
(`add_safe_divisions_postlink`, `motion_relink_edges`,
`filter_short_track_components`), identical env var names, identical
dataset_sources (DeepCenter center-prior-v1, TemporalUNet seed314159,
tracking-support-pack-50ep). This is not independent reimplementation —
every reference is a fork/tune of one shared base pipeline.

`flexonafft/biohub-harmonic-fusion`'s harmonic-fusion code (cell 4) was
read directly and confirmed **byte-identical** to
`evgendvorkin/biohub-0-931-lb`'s (same variable names, same "Biohub 145"
comment, same calibration math) — so evgendvorkin's audit findings carry
over to this notebook verbatim for that component. The C4 symmetry gate
(new in this notebook) was read directly from its own source.

## Comparison table

| Component | Our A0 | Kunal 0.926 | Evgeny 0.931 | Igor 0.940 | Difference |
|---|---|---|---|---|---|
| Detector checkpoint | pilkwang 50ep | same | same | same | none |
| Detection threshold | 0.96875 | 0.96875 | 0.965 | 0.965 | Evgeny/Igor slightly lower (more recall-leaning) |
| NMS | legacy (half-radius bug, unfixed) | not modified from base | UNVERIFIED (not in audited cells; must be inside the patched vendored script) | UNVERIFIED (same) | none confirmed |
| Node extraction | UNet peak-finding | same base | UNVERIFIED (upstream of audited cells) | UNVERIFIED (same) | none confirmed |
| Temporal model / primary seed | SimpleNodeTransformer, single seed | same + second seed (314159) blended | same architecture, checksummed 2nd checkpoint (`biohub-temporal-unet3d-seed314159-v1`) | same lineage (dual-seed infra present in code, not itself varied by this preset) | **real** (dual-seed) |
| Second seed identity | none | seed314159, same arch | confirmed: SAME arch/method (`unet_transformer/split_0/edge_predictor_best.pth`), different random seed only — not a different model | same (shared codebase) | second seed = same architecture, different training seed, discovered by checksum not path |
| Seed fusion (detection) | n/a | UNVERIFIED | confirmed: mean/std-calibrated blend, weight=0.80(!), gated by a 90%-candidate-retention guard (falls back to primary-only per-frame if blend would drop detections too much) | same infra (not shown varied here) | **real** |
| Seed fusion (edges) | n/a | "calibrated/adaptive/low_margin_consensus" modes (Phase 0.5 finding) | confirmed: `secondary_link_mode=low_margin_consensus`, weight=0.15, `low_margin_max=0.35`, `DUAL_SEED_EDGE_THRESHOLD=0.48` — only consults 2nd model on ambiguous (low-margin) primary edges, not blanket averaging | same infra | **real**, same technique both notebooks |
| Forward association | dense transformer logits, softmax(dim=0) | same | same (`model.predict_edges(src,tgt,...)`) | same (byte-identical) | none |
| Reverse association | **none** | not present (audited: zero "backward"/"harmonic" hits) | **confirmed real**: same primary model queried again with source/target swapped, logits transposed back | same (byte-identical code) | **real, this is genuinely new** |
| Bidirectional/harmonic fusion | **none** | none | confirmed exact formula (see below) | same formula, confirmed byte-identical | **real** |
| Harmonic formula | n/a | n/a | `harmonic_prob = 1/((1-w)/fwd_prob + w/rev_prob)`, softmax-probability space, w=0.30 hard-pinned (`math.isclose` guard), then renormalized + recalibrated to forward logit scale | identical formula, identical w=0.30 guard | weighted harmonic mean of forward/reverse edge probabilities, NOT logit averaging |
| Mutual support / retention guards | none | none | confirmed: candidate-retention guard (detection blend), naming ("frame-retention guard") independently confirmed to be an ensembling sanity check, NOT related to frozen video frames | same infra | real, but a safety valve not a scoring mechanism |
| DeepCenter veto | **off** (dead code, present) | on, gates both gap+safe-div (Phase 0.5 finding) | on: gap-veto ON, **safe-div-veto ALSO ON**, threshold 0.25, checkpoint=`checkpoint_last.pt` (epoch 500) | on: gap-veto ON, safe-div-veto ON, threshold 0.25, checkpoint=**`best.pt` (epoch 2)**, not checkpoint_last | **real** — we ported this (v21, ACCEPTED, +0.0002) |
| DeepCenter threshold | n/a | 0.25 (Phase 0.5) | 0.25 | 0.25 | all three references agree on 0.25; we matched it |
| Safe-div base formula | `parent_dist + 0.15*sister_dist`, no structural gates | same formula + C1/C2/C3 gates (Phase 0.5) | same formula + C1/C2/C3 (ported explicitly FROM Kunal, comment cites "6 div TP vs our 0") | same formula + **C1/C2/C3/C4** (adds sister-symmetry gate) | we ported C1/C2/C3 (v22, ACCEPTED, +0.0003); C4 not yet ported |
| Safe-div geometry (parent/sister/existing-child, um) | 4.7 / 7.2 / 7.8 | 8.0 / 11.0 / 10.0 | 7.0 / 12.0 / 10.0 | **9.0 / 14.0 / 10.0**, explicitly GT-calibrated (own comment: "GT parent-daughter links reach 10.4um... GT sister separations up to 13.7um, median 10.4, p90 13.0") | Igor's is the widest and the only one with an explicit GT-measurement justification quoted in-source; we have NOT widened ours at all yet |
| Divergence threshold (SAFE_DIV_DIVERGE_UM) | n/a (gate absent) | ~2.25 (implied) | 2.0 (tuned down from 2.25) | 2.25, with an in-source note: **"kimi-v18 LB sweep peaked ~4.0-4.5"** (a fourth, uncredited source's own sweep, unused in this config) | value itself isn't hyper-sensitive across 2.0-2.25 per two teams; a *third* team's sweep suggests stricter (4.0-4.5) may be better still, untested by us |
| Sister-symmetry gate (C4) | absent | absent | absent | **new**: `abs(child_dist-parent_dist)/mean(child_dist,parent_dist) > 0.6` rejects; verified exact from source | genuinely new beyond what we already ported |
| ILP_DIVISION_WEIGHT | UNVERIFIED default (not overridden in our cell4) | UNVERIFIED | 1.2 (set, but never referenced in the audited post-processing cell — must be consumed upstream, in the ILP/graph-building stage none of our audits have read) | 1.2 (same) | both references explicitly set 1.2; unclear if/where it's consumed — **UNVERIFIED**, flagged not assumed |
| Adaptive short-track rescue | off (dormant, dry-coded) | UNVERIFIED | on: MIN_LEN=4, MIN_MEAN_EDGE_PROB=0.88, MAX_MEAN_EDGE_DIST_UM=3.0, budget min(150, 1.2%) | on: same params except budget cap 120 (not 150) | dormant in our code, zero porting cost, untested by us this session |
| Gap closing | GAP_CLOSE_UM=5.8, density-adaptive OFF | density-adaptive ON (ref 6.5um) | density-adaptive ON, same params | density-adaptive ON, same params | all three references agree; we have not enabled it |
| Track pruning / MIN_TRACK_LEN | 6, keep-division-components=1 | same | same | same | none |
| Node-count calibration | n/a (adj_edge_jaccard formula itself) | n/a | verified exact match to official formula (their own internal validator) | not independently re-verified (shared code) | none — formula itself confirmed correct in both our code and theirs |
| ILP / global linker | strict-ish 1:1 Hungarian relink (motion-cost, two-pass tight/relaxed) + separate safe-div bolt-on | UNVERIFIED (same base pipeline presumably) | confirmed: NOT a joint division-aware ILP — division is bolted on post-hoc via `add_safe_divisions_postlink` + a separate `OUTPUT_DIVISION_GEOMETRY_FILTER` sanity pass (keeps top-2 edges/source, validates or collapses to 1) | same architecture (shared code) | **important**: none of the three references use a smarter global/joint linker than we do for the core 1:1 assignment — the "0.94" gain is NOT from a better ILP, it's from better edge probabilities feeding the same relink + a better-gated division bolt-on |
| Division handling | independent bolt-on, 0 TP across all our variants (A0/v21/v22) | independent bolt-on + C1/C2/C3, "6 div TP vs our 0" per their own comment | same + wider geometry | same + C4 + widest geometry, explicit note that widening safe-div geometry ALONE scored **LB 0.939** | division handling method is structurally the same everywhere; Kunal's/Evgeny's/Igor's edge is BETTER CANDIDATES (wider, GT-calibrated geometry + more gates), not a different algorithm |

## The single most important finding

Igor's own in-source comment: widening safe-div geometry (`parent<=9.0,
sister<=14.0`) **alone scored LB 0.939**, just 0.001 below the full stacked
config (0.940, which adds the C4 symmetry gate on top). Since this
ablation was almost certainly measured against Igor's OWN baseline — which
already includes dual-seed, harmonic bidirectional fusion, and DeepCenter,
none of which this specific preset varies — **this means dual-seed +
harmonic fusion + DeepCenter together are responsible for the overwhelming
majority of the 0.887 -> ~0.938 jump, and division-specific geometry/gate
tuning contributes only the last ~0.001-0.002 on top.** This is exactly
consistent with the score formula's own math (division_jaccard can
contribute at most 0.1 to the combined score, so no amount of division
tuning alone can explain a 0.05+ point gain) and validates prioritizing
Phase H3-H5 (association-quality reproduction) over further division-rule
engineering, per the standing plan.

## What remains genuinely UNVERIFIED (not assumed)

- The exact dual-seed edge-blend math (`secondary_link_mode` modes'
  arithmetic) — lives inside the patched vendored `predict_unet_transformer.py`,
  which none of our three audits (Kunal, Evgeny, Igor) have read directly;
  only the patch's before/after replacement strings and env var names are
  confirmed.
- NMS implementation in any of the three references.
- Where/whether `ILP_DIVISION_WEIGHT` is actually consumed — set by two of
  three references but never read in any post-processing cell we've audited;
  must be inside the same unaudited predict script.
- Node extraction from raw detection output — upstream of every cell
  audited so far in all three notebooks.

## Recommended next step

Per Phase H3: run the offline association-only audit (forward/reverse/
harmonic/geometric/min rank comparison on our own 32 GT-labelled movies)
BEFORE porting any new code, to empirically confirm — on our own data, not
by inference from someone else's ablation comment — that harmonic
bidirectional fusion actually improves GT edge ranking here. This requires
re-running our OWN primary model in the reverse temporal direction on a
sample of frame pairs, which needs GPU access to the primary checkpoint
(local machine has a GTX 1650, CUDA torch already confirmed working per
`reference-local-env` memory) — feasible offline, no Kaggle run needed.
