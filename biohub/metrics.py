"""Local scoring — thin wrapper over the vendored OFFICIAL competition scorer.

Reuses ``src/eval/scorer.py`` (the host metric copied verbatim: edge Jaccard,
over-prediction penalty, division Jaccard, ±1 tolerance). Score predicted graphs
in memory or from GEFF dirs, exactly as the leaderboard does. Needs tracksdata.
"""
from __future__ import annotations
import sys
import pathlib

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_EVAL = _SRC / "eval"
for _p in (str(_SRC), str(_EVAL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scorer as _scorer  # noqa: E402
import pipeline_io as _pio  # noqa: E402

SCALE = _scorer.SCALE
MAX_DISTANCE = _scorer.MAX_DISTANCE
score_dirs = _scorer.score_dirs
score_pair = _scorer.score_pair


def score_result(name: str, nodes, edges, gt_geff=None) -> dict:
    """Score one predicted (nodes, edges) graph against its GT geff (train)."""
    from tracking_cellmot.metrics import evaluate, node_recall, per_sample_metrics
    from . import config as C
    gt_path = str(gt_geff) if gt_geff else str(C.geff_path(name))
    pred, _ = _pio.build_graph(nodes, edges)
    gt = _scorer.load_graph(gt_path)
    er = evaluate(pred, gt, scale=SCALE, max_distance=MAX_DISTANCE)
    rec = node_recall(pred, gt) if pred.num_edges() and pred.num_nodes() else 0.0
    row = per_sample_metrics(er, _scorer.estimated_n_total(gt_path), rec)
    row["name"] = name
    return row


def summarize(rows: list[dict]) -> dict:
    from tracking_cellmot.metrics import summarise
    return summarise(rows)


if __name__ == "__main__":
    import numpy as np
    from . import config as C
    # score GT-reconstructed-from-itself -> edge_jaccard should be 1.0
    name = C.list_train_ids()[0]
    g = _scorer.load_graph(str(C.geff_path(name)))
    na = g.node_attrs(); ids = na["node_id"].to_list()
    tzyx = np.stack([na["t"].to_list(), na["z"].to_list(), na["y"].to_list(), na["x"].to_list()], 1).astype(float)
    idx = {n: i for i, n in enumerate(ids)}
    ea = g.edge_attrs()
    edges = [(idx[s], idx[t]) for s, t in zip(ea["source_id"].to_list(), ea["target_id"].to_list())]
    row = score_result(name, tzyx, edges)
    print(f"{name}: edge_jaccard={row['edge_jaccard']:.4f} adj={row['adj_edge_jaccard']:.4f} "
          f"recall={row['node_recall']:.3f}")
    assert abs(row["edge_jaccard"] - 1.0) < 1e-6, "self-score edge_jaccard should be 1.0"
    print("metrics wrapper OK")
