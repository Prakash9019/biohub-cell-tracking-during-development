"""Submission building — graphs to the Kaggle flat CSV (and GEFF for local scoring).

Reuses the validated graph-IO in ``src/pipeline_io.py`` (mirrors the host's
official converters, so rows round-trip and score identically). A graph is
(nodes (N,4) t,z,y,x, edges list[(i,j)]).
"""
from __future__ import annotations
import sys
import pathlib
from pathlib import Path

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pipeline_io as _pio  # noqa: E402

build_graph = _pio.build_graph
graph_to_rows = _pio.graph_to_rows
write_geff = _pio.write_geff


def write_submission(results: dict, csv_path) -> Path:
    """results: {dataset_name: (nodes, edges)} -> one submission CSV. Returns path."""
    graphs = {}
    for name, (nodes, edges) in results.items():
        g, _ = build_graph(nodes, edges)
        graphs[name] = g
    return _pio.write_submission(graphs, csv_path)


def write_geffs(results: dict, out_dir) -> list[Path]:
    """Write one {name}.geff per dataset (for local scoring vs GT)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (nodes, edges) in results.items():
        g, _ = build_graph(nodes, edges)
        paths.append(write_geff(g, out_dir / f"{name}.geff"))
    return paths


if __name__ == "__main__":
    import numpy as np
    import tempfile
    # a tiny 2-dataset result -> submission CSV
    res = {
        "44b6_x": (np.array([[0, 32, 100, 100], [1, 32, 101, 101]], float), [(0, 1)]),
        "6bba_y": (np.array([[0, 30, 50, 50]], float), []),
    }
    out = Path(tempfile.gettempdir()) / "biohub_sub_smoke.csv"
    p = write_submission(res, out)
    import polars as pl
    df = pl.read_csv(p)
    print(f"wrote {df.height} rows -> {p}")
    print("row_type counts:", df["row_type"].value_counts().to_dict(as_series=False))
    print("columns:", df.columns)
    assert df.columns == ["id", "dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]
    print("submission schema OK")
