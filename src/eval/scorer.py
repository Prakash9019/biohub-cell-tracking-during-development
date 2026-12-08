"""Local copy of the official competition scorer.

Wraps the vendored host metric (`tracking_cellmot.metrics`) so we can A/B any
change on an embryo-disjoint holdout exactly as the leaderboard does.

Runs under the C: venv python (needs `tracksdata`, `polars`, `geff`). It does NOT
import the host `io.py` (which pulls dask+torch); the voxel scale is supplied
directly and `estimated_number_of_nodes` is read from geff metadata.

CLI:
    python src/eval/scorer.py --pred-dir <geffs> --gt-dir <train>
API:
    from scorer import score_dirs, score_pair
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make tracking_cellmot importable

import tracksdata as td
from geff import GeffMetadata

from tracking_cellmot.metrics import (
    evaluate as _evaluate_pair,
    node_recall as _node_recall,
    per_sample_metrics,
    summarise,
)

# host DEFAULT_SCALE (z, y, x) µm/voxel
SCALE = (1.625, 0.40625, 0.40625)
MAX_DISTANCE = 7.0


def load_graph(geff_path: str | Path):
    """Load a .geff into a tracksdata graph (matches host `_load_graph`)."""
    result = td.graph.IndexedRXGraph.from_geff(str(geff_path))
    return result[0] if isinstance(result, tuple) else result


def estimated_n_total(geff_path: str | Path) -> float:
    """`estimated_number_of_nodes` from a GEFF's metadata (NaN if absent)."""
    try:
        meta = GeffMetadata.read(Path(geff_path))
    except Exception:
        return float("nan")
    val = (meta.extra or {}).get("estimated_number_of_nodes")
    return float(val) if val is not None else float("nan")


def score_pair(
    pred_geff: str | Path,
    gt_geff: str | Path,
    scale: tuple[float, ...] = SCALE,
    max_distance: float = MAX_DISTANCE,
) -> dict:
    """Per-sample metric row for one (pred, gt) geff pair."""
    pred = load_graph(pred_geff)
    gt = load_graph(gt_geff)
    er = _evaluate_pair(pred, gt, scale=scale, max_distance=max_distance)
    recall = (
        _node_recall(pred, gt)
        if pred.num_edges() > 0 and pred.num_nodes() > 0
        else 0.0
    )
    n_total = estimated_n_total(gt_geff)
    row = per_sample_metrics(er, n_total, recall)
    row["name"] = Path(gt_geff).stem
    return row


def score_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    names: list[str] | None = None,
    scale: tuple[float, ...] = SCALE,
    max_distance: float = MAX_DISTANCE,
    verbose: bool = True,
) -> tuple[dict, list[dict]]:
    """Score every dataset present in both dirs (optionally restricted to `names`).

    Returns (summary, per_sample_rows). `summary` is `summarise(rows)`:
    score, edge_jaccard, adj_edge_jaccard, division_jaccard, node_recall, ...
    """
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    pred_names = {p.stem for p in pred_dir.glob("*.geff")}
    gt_names = {p.stem for p in gt_dir.glob("*.geff")}
    use = sorted(pred_names & gt_names)
    if names is not None:
        use = [n for n in use if n in set(names)]
    if verbose:
        print(f"{len(use)} datasets scored (of {len(pred_names)} pred / {len(gt_names)} GT)")

    rows: list[dict] = []
    for name in use:
        try:
            row = score_pair(
                pred_dir / f"{name}.geff", gt_dir / f"{name}.geff",
                scale=scale, max_distance=max_distance,
            )
        except Exception as exc:
            if verbose:
                print(f"  SKIP {name}: {type(exc).__name__}: {exc}")
            continue
        rows.append(row)
        if verbose:
            print(f"  {name}: edge TP/FP/FN={row['edge_tp']}/{row['edge_fp']}/{row['edge_fn']} "
                  f"div={row['division_tp']}/{row['division_fp']}/{row['division_fn']} "
                  f"n_pred={row['num_pred_nodes']} adjJ={row['adj_edge_jaccard']:.4f}")
    return summarise(rows), rows


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Local competition scorer (vendored host metric).")
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--max-distance", type=float, default=MAX_DISTANCE)
    args = ap.parse_args()
    s, _ = score_dirs(args.pred_dir, args.gt_dir, max_distance=args.max_distance)
    print("\n=== Summary ===")
    print(f"n={s['n']}  score={s['score']:.4f}  edge_jaccard={s['edge_jaccard']:.4f}  "
          f"adj_edge_jaccard={s['adj_edge_jaccard']:.4f}  "
          f"division_jaccard={s['division_jaccard']:.4f} "
          f"(TP={s['division_tp']} FP={s['division_fp']} FN={s['division_fn']})  "
          f"node_recall={s['node_recall']:.4f}")


if __name__ == "__main__":
    _main()
