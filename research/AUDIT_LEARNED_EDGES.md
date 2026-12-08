# Audit: where learned edge/division signal is generated and where it is lost

Read-only audit. No code was changed to produce this document. All line numbers
refer to `src/eval/ref/predict_unet_transformer.py` (our local mirror of the
vendored `scripts/predict_unet_transformer.py`, confirmed byte-identical to a
real pulled kernel copy except three renamed imports and cell 9's own TTA/NMS
monkey-patches — diffed directly, see section 8) and
`kaggle_pkg/kernel_out_A2/tracking_repo/scripts/train_unet_transformer.py` (the
class definitions), plus the flattened kernel notebook source (cell numbers as
extracted from the live `.ipynb`).

**Headline finding: there are TWO separate discard points, not one, and they are
in different codebases.** Discard A happens inside the vendored
`predict_unet_transformer.py` script, on Kaggle GPU, before the ILP ever runs.
Discard B happens inside our own notebook (cell 11), after the ILP, when the
motion relink rebuilds the edge set from scratch. Fixing B alone (bypass the
relink) requires no GPU re-inference and no change to the vendored script — but
it can only recover what discard A left behind, which is already a per-target,
threshold>0.5, single-best-parent selection. Recovering the full dense signal
requires reaching back past discard A, which does need GPU re-inference.

---

## 1. Where the transformer produces raw logits

**File:** `train_unet_transformer.py:506-520`, class `UNetNodeTransformer.predict_edges`.

```python
def predict_edges(self, unet_feat_src, unet_feat_tgt, coords_src, coords_tgt,
                   pos_feat_src, pos_feat_tgt, mask_src, mask_tgt) -> torch.Tensor:
    feat_src = torch.cat([unet_feat_src, pos_feat_src], dim=-1)
    feat_tgt = torch.cat([unet_feat_tgt, pos_feat_tgt], dim=-1)
    return self.transformer(feat_src, feat_tgt, coords_src, coords_tgt, mask_src, mask_tgt)
```

`self.transformer` is a `SimpleNodeTransformer` (cross-attention, 4 heads, 4
blocks, hidden_dim=128 — constructed at `train_unet_transformer.py:439-445`).
Call site: `predict_unet_transformer.py:447-452`, inside `predict_video`, once
per consecutive frame pair per sliding window:

```python
edge_logits_pair = model.predict_edges(
    unet_feat_src, unet_feat_tgt,
    p_coords_src * ds_arr_t, p_coords_tgt * ds_arr_t,
    p_pos_src, p_pos_tgt, p_mask_src, p_mask_tgt,
)  # (1, n_src, n_tgt)
```

**Input:** per-node feature vectors, NOT raw pixels — `unet_feat_src`/`tgt` are
UNet features already indexed at each detected node's integer coordinate
(`UNetNodeTransformer._index_features`, `train_unet_transformer.py:447-471`),
concatenated with a 32-dim sinusoidal positional embedding (`_POS_EMBED_DIM=8`
per axis x 4 axes, `train_unet_transformer.py:117`). Feature dim per node =
`unet_out_channels (32) + pos_feat_dim (32) = 64`.

**Candidate pairs scored: ALL of them.** This is dense, not k-NN or
distance-gated — every detected node at frame t is scored against every
detected node at frame t+1 within the sliding window. No geometric or
confidence pre-filter is applied before this matrix is computed.

## 2. Tensor shapes

| tensor | shape | where |
|---|---|---|
| `unet_out` | `(1, W, 32, *spatial_down)` | `predict_video:372` |
| `det_logits[f]` | `(1, 1, *spatial_down)` per frame | `predict_video:372` |
| `unet_feat_src` / `_tgt` | `(1, n_src, 32)` / `(1, n_tgt, 32)` | `predict_video:441-446` |
| `pos_feat_src` / `_tgt` | `(1, n_src, 32)` / `(1, n_tgt, 32)` | `predict_video:436-437` |
| `edge_logits_pair` (raw transformer output) | **`(1, n_src, n_tgt)`** | `predict_video:452` |
| `probs` (post-softmax) | `(n_src, n_tgt)` dense numpy array | `predict_video:456` |

`n_src`/`n_tgt` vary per frame pair — typically hundreds to a few thousand for
the densest movies (`6bba_05db0fb1` peaks near 69k nodes total across ~100
frames).

## 3. Where candidate pairs are generated, and the activation

**File:** `predict_unet_transformer.py:454-456`.

```python
raw = edge_logits_pair[0]
if cfg.edge_activation == "softmax":
    probs = torch.softmax(raw, dim=0).cpu().numpy()
```

`cfg.edge_activation` defaults to `"softmax"` (`PredictConfig.edge_activation`,
line 72) and is **never overridden by a CLI flag** — `main()`'s argparse (lines
594-635) exposes no `--edge-activation` option, so this is always softmax in
production. **`dim=0` normalises over the SOURCE axis for each fixed TARGET
column** — i.e. for a fixed target (child) j, `sum_i probs[i,j] == 1`. This is
the "per-target-column softmax" previously inferred from downstream behaviour;
here it is confirmed directly at the source line.

**Consequence, confirmed structurally, not inferred:** two different targets
(two candidate daughters) can each independently place their own highest
probability on the *same* source (parent) — there is no competition between
targets for a shared parent. One-to-many (division) is representable at the
scoring stage. There is **no equivalent per-source-row normalisation**, so nothing
stops one parent's outgoing probability mass from concentrating on multiple
children. What removes this possibility happens downstream (sections 4-5).

## 4. Where probabilities are discarded — DISCARD POINT A (upstream, GPU-side, inside the vendored script)

**File:** `predict_unet_transformer.py:460-488`, still inside `predict_video`.

```python
candidates = sorted(
    [(probs[i, j], i, j) for i in range(n_src) for j in range(n_tgt)
     if probs[i, j] > cfg.threshold],                      # threshold = 0.5, never overridden
    reverse=True,
)
children_count, parents_count = {}, {}
for prob, i, j in candidates:
    n_ch = children_count.get(i, 0)
    n_pa = parents_count.get(j, 0)
    if cfg.max_children_per_node is not None and n_ch >= cfg.max_children_per_node:
        continue
    if cfg.max_parents_per_node is not None and n_pa >= cfg.max_parents_per_node:
        continue
    ...
    all_edges.append((gi, gj, float(prob), dist))   # <-- only survivors reach here
    children_count[i] = n_ch + 1
    parents_count[j] = n_pa + 1
```

Two things happen here, and their interaction matters:

1. **Threshold cut at 0.5.** Any candidate pair with `probs[i,j] <= 0.5` is
   dropped before anything else runs. Combined with the per-target-column
   softmax (section 3), this threshold means **at most one parent per target
   can ever survive** (a column summing to 1 can have at most one entry > 0.5).
   This is the exact mechanism behind the previously-verified "in dense volumes
   the column softmax splits across ~2.6 competitors and the target gets zero
   candidates -> guaranteed FN."
2. **Degree-capped greedy pass — but it is a no-op when ILP is enabled.**
   `PredictConfig.__post_init__` (lines 85-93): `max_children_per_node` /
   `max_parents_per_node` default to `2`/`1` **only when `use_ilp=False`**; when
   `use_ilp=True` (our production config — confirmed, section 8) they stay
   `None`, and `None is not None` is `False`, so the `continue` checks above
   never fire. **With ILP on, every above-threshold candidate reaches
   `all_edges` uncapped by degree** — the real fork-supply bottleneck is
   entirely the >0.5 threshold interacting with the column-softmax, not this
   greedy loop.

**The full dense `(n_src, n_tgt)` `probs` matrix is never written to disk.** It
exists only inside this GPU-side loop and is discarded the moment `candidates`
is built. Nothing downstream — not the ILP, not our notebook — can ever recover
a below-threshold or non-winning candidate's probability. This is the point that
would need to change for a 199-dataset dense/top-k edge cache (the user's Phase
2 ask): it requires re-running this exact loop with an added dump statement,
i.e. GPU re-inference, not a notebook-only change.

## 5. What reaches the ILP, and where it converts to the final edge set for that stage

`all_edges` (list of `(source_idx, target_idx, prob, distance)`, one entry per
surviving candidate) is handed to `build_graph` (`predict_unet_transformer.py:
114-147`), which stores `edge_prob` and `edge_dist` as attributes on an
`InMemoryGraph`. Then, **only if `cfg.use_ilp`** (`predict_unet_transformer.py:
555-563`):

```python
solver = td.solvers.ILPSolver(
    edge_weight=cfg.ilp_edge_weight * td.EdgeAttr("edge_prob"),   # -1.0 * prob
    appearance_weight=cfg.ilp_appearance_weight,
    disappearance_weight=cfg.ilp_disappearance_weight,
    division_weight=cfg.ilp_division_weight,
)
graph = solver.solve(graph)
save_graph(graph, output_dir / f"{name}.geff")
```

The ILP directly consumes the transformer's probability as (negative) edge
cost. Its own fork-emission threshold was independently verified by executing
the real solver (`TECHNICAL_RECORD.md` section 8.3): at our production weights
(`appearance=0.0, disappearance=1.5, division=1.0`) the bar for a fork is
`p2 >= 1.51`, mathematically unsatisfiable — **the ILP itself currently cannot
emit a division no matter what the transformer scored.** Whatever the ILP does
select is written to the `.geff` with `edge_prob` preserved per edge — this
`.geff` is what our own notebook (cell 11) loads.

## 6. Where our notebook's motion relink starts — DISCARD POINT B

**File:** notebook cell 11. Config constants read at cell 5 (`SAFE_DIV_*`,
`MOTION_RELINK_*`), the function itself in cell 11.

Raw edges are loaded from the `.geff` at (flattened source) line ~2442:
```python
edge_prob = row.get("edge_prob") if hasattr(row, "get") else None
```
— this is the ONLY place `edge_prob` re-enters our own code; it is exactly the
sparse, already-ILP-filtered value from section 5, nothing denser.

The relink is invoked at (flattened source) line ~2306:
```python
learned_edge_probs: dict[tuple[int, int], float] = {}
for edge in edges:
    prob = edge.get("edge_prob")
    ...
    learned_edge_probs[key] = max(learned_edge_probs.get(key, float("-inf")), prob)
motion_edges = motion_relink_edges(nodes_by_id, stats, learned_edge_probs)
if motion_edges:
    edges = motion_edges          # <-- THE ILP's edge set is REPLACED HERE
```

Inside `motion_relink_edges` (flattened source lines ~1465-1528):
```python
value = learned_edge_probs.get((source_id, target_id), 0.0)   # 0.0 for ANY pair not already an ILP edge
...
cost[i, j] = motion + 0.05 * raw - MOTION_RELINK_LEARNED_BONUS * prob
row_ind, col_ind = linear_sum_assignment(cost)                 # scipy Hungarian, STRICT 1:1
```

This is a fresh geometric optimal-assignment problem, built independently of
the ILP's topology. It uses `learned_edge_probs` only as a lookup for pairs
that happen to already coincide with an ILP-selected edge (defaulting to 0.0
otherwise, i.e. no bonus for any pair the ILP did not already pick) — it is not
using the transformer's signal to decide new links, only to nudge the cost of
links geometry already suggested. Because `linear_sum_assignment` enforces
strict one-to-one matching, **any fork structure the ILP happened to produce
cannot survive this step even in principle** — moot today only because section
5 already showed the ILP cannot produce forks at current weights, but this
would remain a hard blocker even after that weight is fixed.

Cascade: two passes, tight gate (`BIOHUB_MOTION_RELINK_TIGHT_UM`, default 6.0)
then relaxed gate (`BIOHUB_MOTION_RELINK_RELAXED_UM`, default 10.0) over
still-unassigned nodes — both still strict 1:1 Hungarian, just at two radii.

## 7. Where the final edge set is constructed

After the relink, cell 11 runs (in order, flattened source ~2290-2400):
single-parent repair -> single-child repair (off by default) -> 1-frame gap
closing -> strict gap-2 recovery -> `add_safe_divisions_postlink` (the
shipped geometric division mechanism — kept, see `TECHNICAL_RECORD.md` section
13.1 for why it must stay on) -> (our 2026-08-23 patch:
`add_second_daughter_ranker_postlink`, off by default) -> division geometry
filter (off by default) -> prune isolated nodes -> `filter_short_track_components`
(MIN_TRACK_LEN, with the `OUTPUT_KEEP_DIVISION_COMPONENTS` exemption) ->
`linefit_smooth_output_graph`. The resulting `nodes_by_id`/`edges` are written
row-by-row to `submission.csv` by a `csv.DictWriter` (flattened source
~2421-2495); divisions are represented as two edge rows sharing one
`source_id`, not a special row type.

## 8. Confirmation that this is the live production code path

Diffed `src/eval/ref/predict_unet_transformer.py` against the actual pulled
kernel artifact `kaggle_pkg/kernel_out_A2/tracking_repo/scripts/
predict_unet_transformer.py`: identical except three renamed imports
(`tracking_cellmot` -> `biohub_tracking`, a packaging difference only) and cell
9's own TTA/NMS monkey-patches, applied by text-replacement at kernel runtime
(cell 9, flattened source ~838-950) before the script is invoked as a
subprocess (flattened source ~985-1027):
```python
predict_cmd = [sys.executable, "scripts/predict_unet_transformer.py",
    "--det-threshold", str(DET_THRESHOLD),
    "--ilp-edge-weight", str(ILP_EDGE_WEIGHT),
    "--ilp-appearance-weight", str(ILP_APPEARANCE_WEIGHT),
    "--ilp-disappearance-weight", str(ILP_DISAPPEARANCE_WEIGHT),
    "--ilp-division-weight", str(ILP_DIVISION_WEIGHT), ...]
if USE_ILP:
    predict_cmd.append("--use-ilp")
subprocess.run(predict_cmd, cwd=REPO_DIR, ...)
```
`USE_ILP` is true in our production config (confirmed by `ILP_APPEARANCE_WEIGHT`
/`ILP_DISAPPEARANCE_WEIGHT` being live, actively-tuned levers in every
experiment log entry back to A1) — so the ILP code path (sections 5, and the
`__post_init__` degree-cap bypass in section 4) is the one actually running,
not the simpler non-ILP greedy fallback.

## 9. Proposed interception points (two, different cost/ambition)

**Point 1 — cheap, notebook-only, no GPU re-inference needed.**
Insert immediately before the existing call at (flattened source) line ~2306:
```python
motion_edges = motion_relink_edges(nodes_by_id, stats, learned_edge_probs)
```
Replace this call (in an experimental branch, gated by a new flag, production
path untouched) with a degree-constrained assembly that consumes the ILP's
already-sparse `edges` (with real `edge_prob`) directly — `out-degree <= 2`,
`in-degree <= 1`, no `linear_sum_assignment`. **This alone is necessary but not
sufficient**: section 5 already showed the ILP mathematically cannot emit a
fork at current weights, so this experiment is a no-op for divisions unless
`BIOHUB_ILP_DIVISION_WEIGHT` is also lowered (previously-verified fix,
`TECHNICAL_RECORD.md` 8.3, restores fork supply at `division_weight -> 0.0`).
Recovers only what discard A already left behind — i.e. the per-target,
>0.5-threshold, single-winning-parent selection. Does not recover the dense
matrix or any below-threshold signal.

**Point 2 — the real Phase-2 cache, needs GPU re-inference.**
Insert immediately after line 456 in `predict_unet_transformer.py`
(`probs = torch.softmax(raw, dim=0)...`), before the threshold cut at line 460.
This is the only place the full dense `(n_src, n_tgt)` matrix exists at all;
capturing top-k per column (or per row) here — before discard A — is what
would let a downstream ranker see genuine below-threshold and losing-candidate
probabilities (e.g. `min(p_d1, p_d2)` for two daughters of one parent, which
section 3 shows is a legitimate, already-computed signal that discard A
currently throws away for any pair that isn't each daughter's own single best
match). Requires monkey-patching this script the same way cell 9 already does
for TTA/NMS, then a real GPU pass per dataset (~2.3 min/dataset per the
existing Phase-0 estimate) — this is genuinely the Phase 2 cache-building job,
not a notebook edit.

**Recommendation for what to try first:** Point 1, with `ILP_DIVISION_WEIGHT`
lowered alongside it, since it costs zero GPU re-inference and directly tests
the audit's central question — does the transformer + ILP already contain
usable division signal once nothing downstream destroys it — before spending a
199-dataset GPU caching job on Point 2.
