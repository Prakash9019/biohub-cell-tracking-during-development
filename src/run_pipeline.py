"""End-to-end pipeline: image -> Cellpose detect -> Trackastra link -> (optimize) -> submission.

Reproduces the full stack and emits a competition submission.csv. Also optionally
writes per-dataset GEFFs so results can be scored locally with src/eval/scorer.py.

Examples (venv python):
  # full test set -> submission.csv
  python src/run_pipeline.py --split test --out submission.csv
  # a couple of train datasets, few frames, also write geffs to score locally
  python src/run_pipeline.py --split train --names 6bba_09961292 --nt 5 \
      --geff-dir out_geffs --out train_pred.csv
Offline (Kaggle): pass --trackastra-weights <dir> and --gpu.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))

import config as C
import detect
import track
import pipeline_io as pio
import optimize as opt


def run(names, split="test", *, t_range=None, gpu=False, trackastra_weights=None,
        mode="greedy", do_optimize=False, optimize_params=None, geff_dir=None,
        verbose=True):
    """Run the stack over `names`; return {name: (nodes, edges)}."""
    det_model = detect.get_model(gpu=gpu)
    trk_model = track.load_model(weights_dir=trackastra_weights,
                                 device="cuda" if gpu else "cpu")
    results = {}
    for name in names:
        if verbose:
            print(f"[{name}] detecting…")
        nodes, edges = track.run_dataset(
            name, split, t_range=t_range, mode=mode,
            weights_dir=trackastra_weights, device="cuda" if gpu else "cpu",
        )
        if do_optimize:
            nodes, edges = opt.optimize_graph(nodes, edges, **(optimize_params or {}))
        results[name] = (nodes, edges)
        if verbose:
            print(f"[{name}] {len(nodes)} nodes, {len(edges)} edges")
        if geff_dir:
            g, _ = pio.build_graph(nodes, edges)
            pio.write_geff(g, Path(geff_dir) / f"{name}.geff")
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--names", nargs="*", default=None, help="dataset ids (default: all in split)")
    ap.add_argument("--nt", type=int, default=None, help="limit to first N timepoints")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--geff-dir", default=None, help="also write per-dataset .geff here")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--trackastra-weights", default=None, help="offline ctc weights folder")
    ap.add_argument("--mode", default="greedy", choices=["greedy", "ilp", "greedy_nodiv"])
    ap.add_argument("--optimize", action="store_true", help="apply post-processing levers")
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--gate", type=float, default=7.0)
    args = ap.parse_args()

    names = args.names or (C.list_train_ids() if args.split == "train" else C.list_test_ids())
    t_range = (0, args.nt) if args.nt else None
    results = run(
        names, args.split, t_range=t_range, gpu=args.gpu,
        trackastra_weights=args.trackastra_weights, mode=args.mode,
        do_optimize=args.optimize,
        optimize_params=dict(max_gap=args.max_gap, gate_per_frame_um=args.gate),
        geff_dir=args.geff_dir,
    )
    graphs = {name: pio.build_graph(n, e)[0] for name, (n, e) in results.items()}
    pio.write_submission(graphs, args.out)
    print(f"\nWrote submission with {len(graphs)} datasets -> {args.out}")


if __name__ == "__main__":
    main()
