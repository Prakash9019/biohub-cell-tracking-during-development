"""Build tracksdata graphs from detections/links and export to GEFF / submission CSV.

Runs under the C: venv python (needs tracksdata + polars). Mirrors the official
host converters (`csv_to_geffs.build_graph_from_rows`, `geffs_to_csv.graph_to_rows`)
so our graphs round-trip and score identically to the leaderboard.

A "graph" here is a tracksdata InMemoryGraph with node attrs t,z,y,x and directed
edges (source at t -> target at t+1; a dividing cell has two outgoing edges).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import polars as pl
import tracksdata as td

# submission column order (id index prepended at write time)
COLUMNS = ("dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id")


def build_graph(nodes_tzyx, edges=None) -> tuple[td.graph.InMemoryGraph, list[int]]:
    """Build a graph from detections.

    Parameters
    ----------
    nodes_tzyx : (N,4) array-like of (t, z, y, x) in voxel coords.
    edges : iterable of (src_index, tgt_index) into `nodes_tzyx` rows, or None.

    Returns
    -------
    (graph, assigned_ids) where assigned_ids[i] is the tracksdata node id for row i.
    """
    nodes = np.asarray(nodes_tzyx, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 4:
        raise ValueError(f"nodes_tzyx must be (N,4), got {nodes.shape}")

    g = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, -999999.0)

    assigned = g.bulk_add_nodes(
        [{"t": int(t), "z": float(z), "y": float(y), "x": float(x)}
         for t, z, y, x in nodes]
    )
    if edges is not None:
        edges = list(edges)
        if edges:
            g.bulk_add_edges(
                [{"source_id": assigned[int(s)], "target_id": assigned[int(t)]}
                 for s, t in edges]
            )
    return g, assigned


def graph_to_rows(graph: td.graph.BaseGraph, name: str) -> pl.DataFrame:
    """Flatten a graph into submission node+edge rows (official schema)."""
    nodes = graph.node_attrs().select(
        pl.lit(name).alias("dataset"),
        pl.lit("node").alias("row_type"),
        pl.col("node_id").cast(pl.Int64),
        pl.col("t").cast(pl.Int64),
        pl.col("z").cast(pl.Float64).round(0).cast(pl.Int64),
        pl.col("y").cast(pl.Float64).round(0).cast(pl.Int64),
        pl.col("x").cast(pl.Float64).round(0).cast(pl.Int64),
        pl.lit(-1, dtype=pl.Int64).alias("source_id"),
        pl.lit(-1, dtype=pl.Int64).alias("target_id"),
    )
    if graph.num_edges() > 0:
        edges = graph.edge_attrs().select(
            pl.lit(name).alias("dataset"),
            pl.lit("edge").alias("row_type"),
            pl.lit(-1, dtype=pl.Int64).alias("node_id"),
            pl.lit(-1, dtype=pl.Int64).alias("t"),
            pl.lit(-1, dtype=pl.Int64).alias("z"),
            pl.lit(-1, dtype=pl.Int64).alias("y"),
            pl.lit(-1, dtype=pl.Int64).alias("x"),
            pl.col("source_id").cast(pl.Int64),
            pl.col("target_id").cast(pl.Int64),
        )
        return pl.concat([nodes, edges])
    return nodes


def write_submission(graphs_by_name: dict[str, td.graph.BaseGraph], csv_path: str | Path) -> Path:
    """Write one submission CSV from {dataset_name: graph}."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [graph_to_rows(g, name) for name, g in graphs_by_name.items()]
    table = (pl.concat(frames) if frames
             else pl.DataFrame(schema={c: (pl.String if c in ("dataset", "row_type") else pl.Int64)
                                       for c in COLUMNS}))
    table = table.with_row_index("id")
    table.write_csv(csv_path)
    return csv_path


def write_geff(graph: td.graph.BaseGraph, path: str | Path) -> Path:
    """Write a graph to a .geff (for local scoring against GT geffs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph.to_geff(str(path))
    return path
