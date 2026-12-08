"""Score a flat competition `submission.csv` offline against `train/*.geff`.

Rebuilt 2026-08-22 (the original lived in a scratchpad that was cleaned).

Why this exists instead of `src/eval/ref/csv_to_geffs.py`: that module imports
`tracking_cellmot.io`, which ships only in the Kaggle support pack and is absent
from the local vendored `src/eval/` layout. So `build_graph_from_rows` is inlined
here and the graphs are kept in memory — no geff round-trip.

IMPORTANT — this is a biased proxy, not an oracle. Calibrated on two paired
points (baseline LB 0.901 = local 0.8696; A1 LB 0.908 = local 0.8923), it
**inflates deltas by ~3.2x** and reads ~0.03 low in absolute terms. Trust it for
direction and ranking; divide a local delta by ~3 to estimate the LB move.

Usage:
    C:\\Users\\plspr\\biohub-venv\\Scripts\\python.exe score_csv.py <submission.csv> [--gt-dir train]
    python score_csv.py a.csv --compare b.csv     # A/B two submissions
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src" / "eval"))

import polars as pl
import tracksdata as td

from scorer import SCALE, MAX_DISTANCE, estimated_n_total
from tracking_cellmot.metrics import (
    evaluate as _evaluate_pair,
    node_recall as _node_recall,
    per_sample_metrics,
    summarise,
)


def build_graph_from_rows(node_rows: pl.DataFrame, edge_rows: pl.DataFrame):
    """Inlined from src/eval/ref/csv_to_geffs.py (see module docstring for why).

    tracksdata assigns fresh node ids, so CSV `node_id`s are remapped when adding
    edges. Matching downstream is spatial, not by id.
    """
    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)

    assigned = graph.bulk_add_nodes(
        node_rows.select(
            pl.col("t").cast(pl.Int64),
            pl.col("z").cast(pl.Float64),
            pl.col("y").cast(pl.Float64),
            pl.col("x").cast(pl.Float64),
        ).to_dicts()
    )
    id_map = dict(zip(node_rows["node_id"].to_list(), assigned, strict=True))

    if edge_rows.height:
        graph.bulk_add_edges(
            [
                {"source_id": id_map[s], "target_id": id_map[t]}
                for s, t in zip(
                    edge_rows["source_id"].to_list(),
                    edge_rows["target_id"].to_list(),
                    strict=True,
                )
            ]
        )
    return graph


def score_csv(csv_path, gt_dir, max_distance: float = MAX_DISTANCE, verbose: bool = True):
    """Return (summary, per_sample_rows) for one submission.csv."""
    csv_path, gt_dir = Path(csv_path), Path(gt_dir)
    df = pl.read_csv(csv_path)
    gt_names = {p.stem for p in gt_dir.glob("*.geff")}
    names = sorted(set(df["dataset"].unique().to_list()) & gt_names)
    if verbose:
        print(f"{csv_path}\n{len(names)} datasets scorable against GT in {gt_dir}")

    rows = []
    for name in names:
        sub = df.filter(pl.col("dataset") == name)
        nodes = sub.filter(pl.col("row_type") == "node")
        edges = sub.filter(pl.col("row_type") == "edge")
        try:
            pred = build_graph_from_rows(nodes, edges)
            gt = td.graph.IndexedRXGraph.from_geff(str(gt_dir / f"{name}.geff"))
            gt = gt[0] if isinstance(gt, tuple) else gt
            er = _evaluate_pair(pred, gt, scale=SCALE, max_distance=max_distance)
            recall = _node_recall(pred, gt) if pred.num_edges() > 0 else 0.0
            row = per_sample_metrics(er, estimated_n_total(gt_dir / f"{name}.geff"), recall)
        except Exception as exc:
            if verbose:
                print(f"  SKIP {name}: {type(exc).__name__}: {exc}")
            continue
        row["name"] = name
        rows.append(row)
        if verbose:
            print(
                f"  {name}: edge TP/FP/FN={row['edge_tp']}/{row['edge_fp']}/{row['edge_fn']} "
                f"div={row['division_tp']}/{row['division_fp']}/{row['division_fn']} "
                f"n_pred={row['num_pred_nodes']} recall={row['node_recall']:.4f} "
                f"adjJ={row['adj_edge_jaccard']:.4f}"
            )
    return summarise(rows), rows


def _fmt(s: dict) -> str:
    return (
        f"  score            {s['score']:.4f}\n"
        f"  edge_jaccard     {s['edge_jaccard']:.4f}\n"
        f"  adj_edge_jaccard {s['adj_edge_jaccard']:.4f}\n"
        f"  division_jaccard {s['division_jaccard']:.4f}\n"
        f"  node_recall      {s['node_recall']:.4f}"
    )


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--gt-dir", default=str(REPO / "train"))
    ap.add_argument("--compare", help="second submission.csv to A/B against")
    ap.add_argument("--max-distance", type=float, default=MAX_DISTANCE)
    a = ap.parse_args()

    summary, rows = score_csv(a.csv, a.gt_dir, a.max_distance)
    print(f"\n=== {Path(a.csv).name} ===\n{_fmt(summary)}")

    if a.compare:
        s2, r2 = score_csv(a.compare, a.gt_dir, a.max_distance)
        print(f"\n=== {Path(a.compare).name} ===\n{_fmt(s2)}")
        d = s2["score"] - summary["score"]
        print(
            f"\n=== delta (compare - base) ===\n"
            f"  local  {d:+.4f}\n"
            f"  LB est {d / 3.2:+.4f}   (proxy inflates ~3.2x)"
        )
        by = {r["name"]: r for r in rows}
        print("\n  per-dataset adjJ:")
        for r in r2:
            b = by.get(r["name"])
            if b:
                print(
                    f"    {r['name']}: {b['adj_edge_jaccard']:.4f} -> {r['adj_edge_jaccard']:.4f} "
                    f"({r['adj_edge_jaccard'] - b['adj_edge_jaccard']:+.4f})  "
                    f"eFP {b['edge_fp']}->{r['edge_fp']}  eFN {b['edge_fn']}->{r['edge_fn']}  "
                    f"n {b['num_pred_nodes']}->{r['num_pred_nodes']}"
                )


if __name__ == "__main__":
    _main()
