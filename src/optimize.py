"""Apply the post-processing levers to an existing submission / predicted graphs.

Two entry points:
  optimize_graph(nodes, edges, ...)      - chain levers on one graph
  optimize_submission(in_csv, out_csv)   - read a submission CSV, optimize every
                                           dataset, write an improved CSV

Order matters: close gaps (recover edges/divisions structure) -> repair divisions
-> optional node calibration (only prunes if over the target count). Runs under
the C: venv python (polars). Portable to Kaggle (polars or swap to pandas).

Tune the params on a train holdout with the local scorer BEFORE applying to a
test submission (see scripts/tune_levers.py). Blindly over-aggressive gap-closing
can add spurious edges; measure, don't guess.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import polars as pl

import postprocess as post

COLUMNS = ("dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id")


def graph_from_group(group: pl.DataFrame) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """One dataset's rows -> (nodes (N,4) t,z,y,x, edges as index pairs)."""
    nrows = group.filter(pl.col("row_type") == "node")
    erows = group.filter(pl.col("row_type") == "edge")
    node_ids = nrows["node_id"].to_list()
    idx = {nid: i for i, nid in enumerate(node_ids)}
    nodes = np.stack([
        nrows["t"].to_list(), nrows["z"].to_list(),
        nrows["y"].to_list(), nrows["x"].to_list()], axis=1).astype(float)
    edges = [(idx[s], idx[t]) for s, t in zip(erows["source_id"].to_list(), erows["target_id"].to_list())
             if s in idx and t in idx]
    return nodes, edges


def rows_from_graph(nodes: np.ndarray, edges, name: str) -> pl.DataFrame:
    """(nodes, edges) -> submission rows for one dataset (node_id = row index)."""
    n = len(nodes)
    node_df = pl.DataFrame({
        "dataset": [name] * n, "row_type": ["node"] * n,
        "node_id": list(range(n)),
        "t": nodes[:, 0].round().astype(np.int64),
        "z": nodes[:, 1].round().astype(np.int64),
        "y": nodes[:, 2].round().astype(np.int64),
        "x": nodes[:, 3].round().astype(np.int64),
        "source_id": [-1] * n, "target_id": [-1] * n,
    })
    m = len(edges)
    edge_df = pl.DataFrame({
        "dataset": [name] * m, "row_type": ["edge"] * m,
        "node_id": [-1] * m, "t": [-1] * m, "z": [-1] * m, "y": [-1] * m, "x": [-1] * m,
        "source_id": [int(s) for s, _ in edges],
        "target_id": [int(t) for _, t in edges],
    })
    return pl.concat([node_df.select(COLUMNS), edge_df.select(COLUMNS)])


def optimize_graph(
    nodes: np.ndarray,
    edges: list[tuple[int, int]],
    *,
    do_gap_closing: bool = True,
    max_gap: int = 2,
    gate_per_frame_um: float = 7.0,
    do_divisions: bool = True,
    division_gate_um: float = 7.0,
    target_nodes: float | None = None,
    scale=post.SCALE,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Chain the levers on one graph. Returns (nodes, edges)."""
    if do_gap_closing and len(nodes):
        nodes, edges = post.close_gaps(nodes, edges, max_gap=max_gap,
                                       gate_per_frame_um=gate_per_frame_um, scale=scale)
    if do_divisions and len(nodes):
        nodes, edges = post.repair_divisions(nodes, edges, gate_um=division_gate_um, scale=scale)
    if target_nodes is not None:
        nodes, edges = post.calibrate_nodes(nodes, edges, target=target_nodes)
    return nodes, edges


def optimize_submission(
    in_csv: str | Path,
    out_csv: str | Path,
    *,
    targets: dict[str, float] | None = None,
    verbose: bool = True,
    **params,
) -> Path:
    """Read a submission CSV, optimize each dataset, write improved CSV.

    `targets` optionally maps dataset name -> target node count for calibration
    (e.g. a per-volume self-estimate); if omitted, calibration is skipped.
    Extra `params` pass through to `optimize_graph`.
    """
    in_csv, out_csv = Path(in_csv), Path(out_csv)
    df = pl.read_csv(in_csv, columns=list(COLUMNS))
    out_frames = []
    for (name,), group in df.group_by("dataset"):
        nodes, edges = graph_from_group(group)
        n0, e0 = len(nodes), len(edges)
        tgt = (targets or {}).get(name)
        nodes, edges = optimize_graph(nodes, edges, target_nodes=tgt, **params)
        out_frames.append(rows_from_graph(nodes, edges, name))
        if verbose:
            print(f"{name}: nodes {n0}->{len(nodes)}  edges {e0}->{len(edges)}")
    table = pl.concat(out_frames).with_row_index("id")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out_csv)
    if verbose:
        print(f"\nWrote {table.height} rows -> {out_csv}")
    return out_csv


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Post-process a submission CSV with the tracking levers.")
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--gate", type=float, default=7.0)
    ap.add_argument("--no-gaps", action="store_true")
    ap.add_argument("--no-divisions", action="store_true")
    args = ap.parse_args()
    optimize_submission(
        args.in_csv, args.out_csv,
        do_gap_closing=not args.no_gaps, max_gap=args.max_gap,
        gate_per_frame_um=args.gate, do_divisions=not args.no_divisions,
    )


if __name__ == "__main__":
    _main()
