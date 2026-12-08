# Target 0.98 architecture

`0.95` is an intermediate milestone. The competition objective is to maximize
the leaderboard score toward **0.98**; no component may treat `0.95` as a stop
condition.

## Evidence-based bottleneck decision

- The frozen screen-32 baseline has adjusted edge Jaccard `0.8873` and node
  recall about `0.9814`. Detection is strong enough to preserve as the default,
  while association has substantially more measured headroom.
- Bypassing the final Hungarian relink without better selection regressed
  `0.8873 -> 0.8589` and produced `8 TP / 981 FP` divisions. Topology
  preservation alone is not sufficient; candidate quality, scoring, and global
  selection must change together.
- Geometric division rules produced zero true divisions in the frozen baseline.
  The public `0.940` lineage obtains most of its gain from dual-seed and
  bidirectional association, with division tuning contributing only the final
  small increment. Association is therefore the first implementation priority,
  with division represented jointly rather than bolted on afterward.
- The existing local association ranker reaches validation top-1 `0.9609`, but
  it uses local/geometric features, discards full learned embeddings, and is not
  a graph objective. It is useful evidence and a possible feature branch, not
  the final architecture.
- The first rich-cache smoke run now measures continuation candidate recall at
  `0.9940` conditional on matched endpoints (`5763/5798`), but complete
  two-daughter recall at only `2/3`. Ordinary continuation generation is near
  saturation at top-K8; division-hypothesis coverage is the immediate candidate
  bottleneck. Source-centric K is widened from 4 to 8 for the next diagnostic.
- Current Kaggle discussion evidence warns against detector-only encoder
  fine-tuning: dense-label detection loss improved while the frozen linker lost
  up to `0.0377` total score because its input representation moved. Preserve
  the shared encoder unless detector and linker are adapted jointly.

## Target data flow

```text
TemporalUNet3D detector (frozen fallback)
  -> nodes + detector confidence + full learned node embeddings
  -> bidirectional transformer probabilities
  -> union(top-K per target, top-K per source), before thresholding
  -> learned continuation score + learned division-hypothesis score
  -> global event optimization over the full movie
       parent event: disappear | one child | two-child division
       child constraint: at most one parent
  -> in-degree <= 1, out-degree <= 2 by construction
  -> guarded graph post-processing
  -> submission, with automatic fallback to the frozen best graph
```

The top-K union is important. Per-target candidates preserve continuation
recall; per-source candidates preserve plausible second daughters. A fixed
probability threshold is not allowed to erase either set before graph scoring.

## Runtime and validation gates

- Store candidates as compressed numeric arrays, with float16 embeddings. Do
  not emit dense frame-pair matrices or CSV embedding vectors.
- Run one forward and one reverse association pass. Avoid full-volume Cellpose
  and parameter sweeps.
- Solve sparse binary event selection with a time-limited MILP; retain a
  deterministic fallback backend for smoke tests. The expected inference plus
  solve budget is substantially below two hours and must remain below 12 hours.
- Promote the new path only after paired validation reports adjusted edge
  Jaccard, division Jaccard, node recall, candidate top-K recall, degree checks,
  edge-retention ratio, division count, and wall time.
- Any exception, degree violation, implausible edge-count collapse, or division
  explosion returns the frozen baseline graph for that movie.

## Implementation status

- `src/temporal_candidates.py`: full-embedding candidate store and bidirectional
  top-K union.
- `src/lineage_optimizer.py`: joint continuation/division event optimizer with
  degree constraints and baseline safety guards.
- `src/lineage_pipeline.py`: requires explicit learned association scores,
  reports edge/division candidate-recall ceilings, and adapts the preserved
  store to the optimizer without raw-probability score assumptions.
- `test/test_lineage_architecture.py`: topology, information-preservation, and
  fallback tests.
- `kaggle_pkg/kernel_v2/patch_target_098_cache.py`: live notebook exporter for
  reverse association, child- and parent-centric top-K, and complete float16
  128-D cross-attended transformer node embeddings. The staged
  `TARGET098_H0_RICH_CACHE_SMOKE8` preset keeps the
  frozen Hungarian graph active and changes only the diagnostic side-channel.

The next promotion experiment is not a threshold sweep. It is a single paired
ablation on an embryo-balanced, division-rich validation tier: frozen baseline
versus bidirectional top-K8/8 + frozen-embedding multi-frame event scoring +
joint event optimization. Division morphology and HOCT/DivNet consensus are
features for the event scorer, never post-hoc overwrite rules.

## Deployment-equivalent promotion result (2026-09-15)

The first private-robust implementation is intentionally narrower than the
full target architecture: the verified detector and continuation graph remain
frozen, while a learned model may add only an atomic second daughter. Edge
replacement thresholds are impossible (`edge_threshold=2.0`,
`existing_edge_max=-1.0`). One global OOF-derived division threshold
(`0.955665203205422`) is used for both held-out embryos.

Leave-one-embryo-out validation covers 16 movies, eight from `44b6` and eight
from `6bba`. The fixed-threshold graph score improves `0.923010 -> 0.927739`
(`+0.004729`), adjusted edge Jaccard improves `0.921397 -> 0.921585`, and
division Jaccard improves `0.016129 -> 0.061538`. Node recall is unchanged at
`0.985551`; division TP/FP/FN changes from `1/18/43` to `4/21/40`. Mean movie
delta is `+0.016261`, median `0`, worst `-0.000719`, and both embryo-family
means are nonnegative (`44b6 +0.032523`, `6bba 0`). All 16 outputs satisfy
in-degree <= 1 and out-degree <= 2.

The ship artifact is `kaggle_pkg/kernel_target098_final`. It attaches this
division-only residual to the exact SHA-pinned public-`0.947` notebook behind
the single `BIOHUB_FINAL_CANDIDATE` switch, with per-movie exception fallback.
This is a realistic low-surface-area improvement candidate, not a measured
route from `0.947` to `0.98`. The remaining gap is dominated by association
calibration and mitotic candidate/localization coverage across embryo domains.

## Full edge-event implementation result (2026-09-15)

The richer architecture is now implemented as a separate, gated path:

- `src/edge_event_records.py`: five-frame tracklet context, scalar edge
  features, atomic division-pair features, and source-preserving GPU tiles.
- `src/edge_event_model.py`: geometry-biased edge-to-edge attention with
  continuation, no-parent, and atomic division heads.
- `src/edge_event_inference.py`: fold ensembling over all preserved top-K
  candidates and division pairs.
- `src/lineage_optimizer.py`: two-pass optimization that locks only
  unambiguous continuations and jointly solves the remaining continuation and
  division events.
- `validation/train_edge_event_transformer.py`: fixed mixed-precision GPU
  training over the existing 16 rich-cache movies, with embryo-held-out gates.

The first fixed T=5 run did not pass promotion. Held-out top-1 association
delta was `0` for `44b6` and `-0.000247` for `6bba`, so
`both_embryos_nonnegative=false`. Division precision/recall was `0.409/0.818`
for `44b6` and `0.310/0.391` for `6bba`. The resulting checkpoints are retained
under `kaggle_pkg/models` for diagnosis but are excluded from the submission
notebook. This gate prevents an attractive division gain from silently
degrading adjusted edge Jaccard or private-domain robustness.
