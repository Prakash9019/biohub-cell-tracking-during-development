# Kaggle public evidence audit (2026-09-13)

This audit uses the authenticated Kaggle API for current notebook sources and
competition discussion messages. Notebook titles and author-written score
claims are not treated as verified leaderboard measurements.

## What is genuinely new

### 1. Candidate generation is strong for continuations, weak for divisions

Our smoke-8 cache was matched to ground truth with the official 7 um matcher:

| quantity | measured |
|---|---:|
| matched GT nodes | 6,011 / 6,075 (0.9895) |
| GT edges represented | 5,763 / 5,876 (0.9808) |
| GT edges represented, conditional on both nodes | 5,763 / 5,798 (0.9940) |
| complete two-daughter events represented | 2 / 3 (0.6667) |
| cached candidates | 1,853,144 |

The result is saved in `research/topk_candidate_recall_smoke8.json`. This is a
small division sample, but it is enough to reject the hypothesis that ordinary
continuation candidate recall is the main immediate bottleneck. The missing
mass is concentrated in division hypotheses and downstream selection.

Action: keep target-centric top-K at 8 and widen source-centric top-K from 4 to
8 for the next diagnostic run. Do not change the production graph until the
new cache and optimizer are validated.

### 2. Dense detector labels help only if representation compatibility is kept

Discussion 738217 contains a controlled five-film experiment. Updating only a
33-parameter detection head improved held-out detection loss but reduced total
score by 0.0033. Moving 1.50M encoder parameters reduced score by 0.0377 even
though detection loss improved greatly. The frozen edge transformer consumes
that encoder, so detector-only optimization changed the representation under
the linker.

This supports the current fallback policy. External dense labels may be useful
for an auxiliary head, distillation, or joint end-to-end training, but not for
blindly replacing the shared encoder. Full-volume Focus3D inference is also a
runtime risk and has not produced consistent end-to-end gains publicly.

### 3. Global hypothesis scoring is the largest realistic structural lever

The same thread reports that the model already ranks the correct child first
in only 44/290 contested cases. About one sixth are selection failures worth an
estimated +0.005 edge Jaccard on that validation set; the remainder require the
representation or link model to move. The proposed remedy is a third stage
that scores whole T=5..10 trajectory hypotheses rather than one frame pair.

This matches our intended parent-event optimizer:

```text
detector/linker = proposal generators
top-K candidate union + frozen embeddings
multi-frame continuation/division hypothesis features
global event optimization over the movie
```

The differentiable-ILP suggestion is training research, not a prerequisite for
the first competition-safe implementation. A learned sparse event scorer plus
a deterministic MILP gives the same representational structure with much less
implementation risk.

### 4. Division appearance is useful; displacement alone is not

Discussion 740573 and the public morphology notebook report:

- labelled parent-to-daughter steps are consecutive-frame edges, not hidden
  multi-frame jumps;
- measured median parent-to-daughter displacement is about 4.57 um;
- peak intensity has modest separation (reported AUC 0.68-0.73 around the
  split), while a simple elongation statistic is near chance;
- nucleus volume contracts before and for several frames after division, while
  peak brightness does not consistently fall after the split.

Therefore distance should remain a gate/feature, not a division classifier.
Useful division features are multi-frame crop volume, peak/contrast trajectory,
parent/daughter embedding compatibility, sister symmetry, and divergence.

### 5. Validation must be embryo-disjoint and division-aware

The label audit finds only two training embryos; test belongs to neither. The
median labelled fractions differ by roughly an order of magnitude, and only a
minority of films contain labelled divisions. Random film splits can therefore
look stable while measuring within-embryo memorization or zero division recall.

Promotion gates must report both embryos separately and include enough labelled
division events to make one-event changes visible.

## Public notebook source audit

Downloaded sources live under `research/public_notebooks/`.

| notebook family | source-level finding | decision |
|---|---|---|
| two claimed 0.948 notebooks | byte-identical; single knob changes secondary edge weight 0.15 -> 0.20 | low priority; not architectural evidence |
| exact-public 0.947 and LF-DCTTA | byte-identical core; DeepCenter TTA and threshold variants | retain as optional features, not a roadmap |
| champion-v4 | same harmonic dual-seed pipeline plus a small held-out post-process sweep | no promotion without reproducible output |
| HOCT veto division | runs HOCT after the graph and deletes unsupported edges; comments report fewer false forks but an edge-union loss | use HOCT agreement as a feature, never as a hard overwrite |
| DivNet completion | scores parent crops, then globally adds at most three forks and may rewire daughters | use `P(division)` in event scoring; do not use the uncalibrated direct rewire |
| 4D spatiotemporal GNN | illustrative edge-classifier skeleton, not an executed competition solution | no actionable evidence |
| learned CPU gap recovery | existing pairwise model plus stricter geometry repair | subsumed by multi-frame event candidates |

## Priority order toward 0.98

1. Re-export a self-contained top-K8/8 cache with node frames, coordinates,
   physical distances, and 128-D embeddings.
2. Measure continuation and complete-division candidate recall on an
   embryo-balanced, division-rich validation tier.
3. Train one frozen-embedding event scorer for continuation and two-child
   hypotheses. Add multi-frame morphology and HOCT/DivNet agreement as optional
   features, not hard decisions.
4. Run the global lineage optimizer with baseline fallback and compare adjusted
   edge Jaccard and division Jaccard together.
5. Only if the candidate ceiling remains below target, add a representation
   branch trained with dense external labels while freezing or jointly adapting
   the linker. Do not replace the detector encoder in isolation.

## Discussion references

- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/738217
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/740573
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739685
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/737543
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/739516
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/732103
- https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/724283
