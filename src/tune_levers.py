"""Tune the post-processing levers on train predictions against the exact scorer.

Given YOUR pipeline's predictions on train datasets (as a submission CSV whose
`dataset` names match train .geff files) and the train GT dir, this sweeps lever
params, scores each config with the vendored official scorer, and reports the
best. Run this to choose params BEFORE applying optimize_submission to a real
(GT-less) test submission.

Usage (venv python):
    python src/tune_levers.py --pred-csv train_pred.csv --gt-dir train \
        [--names 6bba_09961292 44b6_12dfb391 ...]

The holdout should be embryo-disjoint from whatever you tuned detection on, to
mirror the hidden (new-embryo) test set.
"""
from __future__ import annotations
import sys
from pathlib import Path
import itertools
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))

import scorer
import pipeline_io as pio
import optimize as opt
from tracking_cellmot.metrics import evaluate, node_recall, per_sample_metrics, summarise


def _score_config(pred_by_name, gt_dir, params):
    rows = []
    for name, (nodes, edges) in pred_by_name.items():
        gt_path = Path(gt_dir) / f"{name}.geff"
        if not gt_path.exists():
            continue
        n, e = opt.optimize_graph(nodes.copy(), list(edges), **params)
        pred, _ = pio.build_graph(n, e) if len(n) else (pio.build_graph(np.zeros((1, 4)), [])[0], None)
        gt = scorer.load_graph(str(gt_path))
        er = evaluate(pred, gt, scale=scorer.SCALE, max_distance=scorer.MAX_DISTANCE)
        rec = node_recall(pred, gt) if pred.num_edges() and pred.num_nodes() else 0.0
        rows.append(per_sample_metrics(er, scorer.estimated_n_total(str(gt_path)), rec))
    return summarise(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", required=True, help="Your pipeline's predictions on train datasets.")
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--names", nargs="*", default=None, help="Restrict to these dataset names.")
    args = ap.parse_args()

    df = pl.read_csv(args.pred_csv, columns=list(opt.COLUMNS))
    pred_by_name = {}
    for (name,), group in df.group_by("dataset"):
        if args.names and name not in set(args.names):
            continue
        pred_by_name[name] = opt.graph_from_group(group)
    print(f"Loaded {len(pred_by_name)} predicted datasets\n")

    # baseline (no levers)
    base = _score_config(pred_by_name, args.gt_dir,
                         dict(do_gap_closing=False, do_divisions=False))
    print(f"BASELINE (no levers): score={base['score']:.4f} "
          f"adjJ={base['adj_edge_jaccard']:.4f} divJ={base['division_jaccard']:.4f}\n")

    grid = {
        "max_gap": [1, 2, 3],
        "gate_per_frame_um": [5.0, 7.0, 10.0],
        "do_divisions": [False, True],
    }
    keys = list(grid)
    best = (base["score"], "baseline")
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo)) | {"do_gap_closing": True}
        s = _score_config(pred_by_name, args.gt_dir, params)
        tag = ", ".join(f"{k}={v}" for k, v in params.items() if k != "do_gap_closing")
        print(f"  gaps on, {tag:45s} score={s['score']:.4f} "
              f"adjJ={s['adj_edge_jaccard']:.4f} divJ={s['division_jaccard']:.4f}")
        if s["score"] == s["score"] and s["score"] > best[0]:
            best = (s["score"], tag)

    print(f"\nBEST: {best[1]}  ->  score={best[0]:.4f}  (baseline {base['score']:.4f})")


if __name__ == "__main__":
    main()
