# Reverse-engineering the 0.94→0.97 gap

9-agent research pass: verified real scores (browser) for 15 candidate public
notebooks, deep-audited their code, and mined the discussion forum against
the requested keyword list. All scores below are the Kaggle page's own
"Public Score" field, not titles/slugs (which have now been wrong or
unverifiable in ~40% of cases checked this session).

## The central finding

**Every single public notebook in the shared "DeepCenter + dual-seed +
harmonic-bidirectional-fusion + geometric-safe-div" lineage caps out at
0.940-0.941, across at least 6 independent authors and dozens of tuning
variants, several explicitly *designed* to push past it.** Two notebooks
titled with "0.948" in the name scored 0.935 (real) and never actually ran
(0 saved versions) respectively. This is not one team hitting a plateau —
it's the same ceiling independently rediscovered by everyone forking this
architecture. Reaching 0.95-0.97 requires something this entire family
structurally cannot do, not more tuning of it.

All of these notebooks share one traceable lineage, confirmed by an
identical attribution string baked into their own audit cells:
*"fixed-90 dual-seed baseline with harmonic mutual-support association
fusion (rule from public CC0 notebook yusuketogashi/no-hack-biohub-cell-another-approch-3rd
v18)"*, propagated via `raykkretzschmar/biohub-bidirectional-primary-union13-diagnostic-v1`.

## Verified notebook scores (this pass)

| slug | real public score | notes |
|---|---|---|
| `nusrati/0-940` | **0.940** | SEC_DET=0.80 + BIDIR=0.15 + sismax14/sdm9(9.0/14.0) — the cleanest verified ceiling instance |
| `rishabhr0y/941-biohub-fresh-adaptive-assoc` | **0.941** | same base + `SECONDARY_LINK_MODE=adaptive` (new 4th blend mode) — current verified max in this lineage |
| `analyticaobscura/biohub-lb-941` | **0.941** | same base + sister-symmetry gate (tau=0.6) added on top of sismax14/sdm9 |
| `qrz1201/biohub-v19c-sister14-repro` | 0.939 | sister-cap 14um + symmetry gate only (not the full combo) |
| `yunusgmsoy/kimi-notebook-v19` | 0.938 | DIVERGE_UM swept to 4.5 (real-LB-verified optimum, see below) |
| `rishabhr0y/936-dc-ours` | 0.936 | DeepCenter safe-div-veto ON + BIDIR halved to 0.15 |
| `rishabhr0y/biohub-div45-stack` | 0.938 | stacked 3 division levers — scored *below* any single lever alone (0.939) |
| `cloudssdut/biohub-0-948-reproduction...` | 0.935 | **fails its own pre-registered promotion bar** (`ACCEPT iff LB>0.936 else REVERT`) |
| `rishabhr0y/933-biohub-bidir30` | 0.933 | single change: SEC_DET 0.475→0.80 |
| `tangai1/biohub-c33-public0933-v19-fallback` | 0.933 | BIDIR raised to 0.30 — this exact change, isolated, cost -0.007 vs nusrati's 0.940 |
| `yunusgmsoy/kimi-notebook-v18` | 0.933 (last successful run; latest version currently errors) | |
| `rishabhr0y/biohub-937-sdw80` | 0.930 | adds sub-voxel `refine_centroids()` + ported C1/C2/C3 gates — most machinery, lowest score of the family (confounded) |
| `evgendvorkin/biohub-0-934-lb-proxy-score-0-9384` | 0.934 | |
| `rishabhr0y/biohub-948-sew20` | UNVERIFIABLE (never run) | byte-identical source to the 0.935 notebook |
| `hengck23/cell-point-detector` | not a submission (detection-only demo) | custom `StrongUNet3D3Level`, own checkpoint, not the shared pilkwang lineage |

## Real-LB-verified tuning facts (not proxy, not speculation — usable directly)

- **`SAFE_DIV_DIVERGE_UM`**: clean unimodal real-LB sweep (kimi v18/v19):
  1.5→0.919, 2.25(default)→0.923, 3→0.928, 3.7→0.933, **4.5→0.936 (peak)**,
  5→0.931, 6→0.924, 7→0.915, 8→0.910. We currently use no such gate; when we
  port it, use 4.5, not 2.0-2.25.
- **`BIOHUB_BIDIRECTIONAL_EDGE_WEIGHT`**: 0.15 beats 0.30 in this exact
  configuration — nusrati (0.15) = 0.940 real LB vs. tangai1 (identical
  config, only BIDIR raised to 0.30) = 0.933 real LB. Igor's/evgendvorkin's
  own notebooks use 0.30, which this data suggests is *not* optimal once
  `SECONDARY_DETECTION_WEIGHT=0.80` is also active.
- **`BIOHUB_ILP_DIVISION_WEIGHT`**: 0.3/1.0/2.0/3.0 **all scored identically
  0.915 on real LB** (kimi/rishabh) despite moving the local proxy — a
  total no-op, confirming our own session-long finding independently.
- **Sister-symmetry gate** (`SAFE_DIV_SISTER_SYMMETRY_TAU=0.6`): the one
  division-geometry change with a reported real division-TP increase
  (offline 23-movie proxy: fp_forks 35→15, **tp_forks 2→3**, adjJ +0.0011).
- **Stacking division levers doesn't add**: `biohub-div45-stack` combined
  three levers each independently claimed at LB 0.939 and got 0.938 —
  *worse* than any single lever. Division-geometry gains do not compound.

## Discussion-forum findings, ranked by credibility

1. **Soheil Ayati, #2 place (highest-credibility single finding, 19
   upvotes):** *"Break missed edges into missing endpoint nodes vs. incorrect
   associations — many 'linking' issues actually originate earlier during
   node selection... Always validate complete movies using the official
   scorer and movie-level OOF splits. Edge-level random CV can be highly
   misleading."*
2. **Tang, #5 place:** productive order is detection→linking→division;
   *"most of my gains come from model improvements"*, not post-processing —
   directly consistent with our own audit finding that dual-seed+harmonic
   (model-level) dominates over safe-div tuning (post-processing).
3. **kevin park & Lime1123 (both rank ~35, independently converging):**
   division matching needs ~3µm effective precision, not the nominal 7µm —
   kevin park found 39% of his division nodes localize >3µm off-center
   despite passing the 7µm gate. Lime1123: divJ≈0.28 with adjJ≈0.89 after
   acting on this.
4. **hengck23's "Affinity Field" thread — highest engagement found (24
   upvotes, 19 comments), independently extended by a rank-8 competitor
   ("Tom"):** proposes (a) per-voxel affinity/flow prediction instead of
   point-detection+Hungarian, (b) reformulating linking as image
   segmentation (points-across-time as an x,t image, U-Net labels
   Start/Intermediate/End), (c) forwarding the TemporalUNet's learned
   feature channels into the linker instead of discarding them — directly
   consistent with our own "learned information gets destroyed downstream"
   audit finding, (d) ensembling open-source trackers on real instance
   segmentation to generate dense pseudo-labels for retraining, since <1%
   of links are natively labeled.
5. **Luka Duvanov's metric analysis (self-verifying, built on the host's
   own eval code):** a strict 1:1 Hungarian linker gets *exactly* 0.000
   division_jaccard by construction (40/40 FN in a synthetic test) — 0.1 of
   the 1.1 max score is structurally unclaimable by any bolt-on-division
   architecture, which is what every 0.94-capped notebook uses.
6. **Host (Jordão Bragantini) points to HOCT**, their own higher-order
   (joint, non-pairwise) tracker, explicitly untested by them on this
   dataset. The one attempt (Arul Prasad S P) failed only because synthetic
   3D-ball masks (a workaround for lacking real instance segmentation) were
   out-of-distribution for a model trained on real morphology, plus a
   45min/movie runtime — not necessarily a fundamental HOCT weakness against
   this data with proper input.
7. **CV/LB instability, 3 independent reports (Pavel, mikelou1, sghwr):**
   local CV does not reliably predict LB direction or even magnitude here
   (Pavel: +0.02-0.04 CV, +0.000 LB) — reinforces #1's warning.
8. **GNN thread:** weak engagement; the one concrete fact (Shrey Gandhi):
   GT is 4,435 disjoint trees, ≤151 branch (≥96.6% pure linear chains) — a
   general graph-learning overhaul has limited surface area since divisions
   are rare; most leverage is in the edge term, not graph topology.
9. Metric-exploit history confirmed independently in two threads: the 17
   July patch (commit aa65e90) closed exactly the weak-connectivity division
   exploit, host-confirmed in-thread — already correctly excluded from our
   plan.

## Ranked top 5 hypotheses for closing the 0.94→0.97 gap

1. **The 0.94 ceiling is real and architectural, not a tuning gap.**
   Confirms the plan should target a structural change, not another
   parameter sweep of the shared lineage.
2. **(Highest specific credibility) Our apparent tracking bottleneck may be
   a detection/localization bottleneck in disguise**, per the #2-ranked
   competitor directly. Division matching specifically needs ~3µm precision
   vs. the nominal 7µm gate (two independent rank-35 reports). Cheap to test
   offline against our own GT.
3. **We already have free, real-LB-verified tuning corrections available**
   (BIDIR=0.15 not 0.30, DIVERGE_UM=4.5 not 2.0-2.25, symmetry_tau=0.6) that
   the community discovered at real submission cost we don't have to pay
   again.
4. **HOCT (host's own joint/higher-order tracker) remains untested with
   proper input** — the only failure so far is attributable to bad input
   masks, not the architecture; it's the only approach in this whole search
   that could claim the division term's structurally-unclaimable 0.1 points
   that no bolt-on architecture (all of the 0.94-capped notebooks) can ever
   reach.
5. **Wider temporal context + preserved learned embeddings** (hengck23's
   affinity-field / segmentation-reformulation ideas, corroborated by a
   rank-8 competitor) — the biggest architectural lift of the five, but
   addresses the same "learned information discarded downstream" problem
   our own Phase H1 audit already flagged independently.

## Recommended next 3 experiments (NOT yet run — research only, per instruction)

1. **Reproduce the harmonic_v3 family using the community's real-LB-optimal
   config**, not Igor's specific (suboptimal) values: `BIOHUB_SECONDARY_DETECTION_WEIGHT=0.80`,
   `BIOHUB_BIDIRECTIONAL_EDGE_WEIGHT=0.15`, `SAFE_DIV_MAX_UM=9.0` /
   `SISTER_MAX_UM=14.0`, `SAFE_DIV_DIVERGE_UM=4.5`,
   `SAFE_DIV_SISTER_SYMMETRY_TAU=0.6`, DeepCenter safe-div-veto ON with
   `best.pt`/epoch=2. This de-risks reaching the verified ~0.94 ceiling
   before spending any effort on novel architecture.
2. **Measure our own division-node localization error at 3µm vs. 7µm
   granularity** against real GT on the 32-movie diagnostic set — cheap,
   offline, answers whether the "3µm effective tolerance" finding applies to
   us before assuming division precision work is even the right lever.
3. **Decompose our own 32-movie diagnostic errors using Soheil Ayati's
   node-vs-edge framing** (missing endpoint nodes vs. incorrect
   associations, not just aggregate edge_jaccard) — foundational for
   correctly diagnosing whether our own remaining gap (beyond the 0.94
   ceiling) is detection-driven or association-driven, before committing to
   either fix.
