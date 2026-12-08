"""End-to-end pipeline: trained detector -> per-frame detections -> Trackastra
linking (+ levers) -> submission.csv (and optional GEFFs for local scoring).

    python -m biohub.pipeline --ckpt biohub/checkpoints/run/best.pt --split test \
        --out biohub/submissions/submission.csv
For local validation on train, add --split train --geff-dir out_geffs and score
with `python -m biohub.metrics`-style tooling / src/eval/scorer.py.
"""
from __future__ import annotations
import numpy as np

from . import config as C
from . import utils
from . import inference
from . import tracker
from . import submission
from .cache import MetadataCache, FrameCache


def _load_imgs(name, split, T, fc: FrameCache) -> np.ndarray:
    return np.stack([fc.get_frame(name, t, split) for t in range(T)], axis=0)


def run(cfg: C.Config, ckpt_path, names, split: str = "test", device=None,
        t_range=None, apply_levers: bool = True, out_csv=None, geff_dir=None,
        verbose: bool = True) -> dict:
    device = device or utils.get_device()
    model = inference.load_trained_model(cfg, ckpt_path, device)
    mc, fc = MetadataCache(), FrameCache(capacity_frames=max(8, cfg.data.max_cached_volumes * 4))
    results = {}
    for name in names:
        nodes = inference.infer_volume(model, name, cfg, device, split=split,
                                       t_range=t_range, meta_cache=mc, frame_cache=fc)
        imgs = None
        if cfg.track.backend == "trackastra" and len(nodes):
            meta = mc.get(name, split)
            T = (t_range[1] if t_range else meta["shape"][0])
            imgs = _load_imgs(name, split, T, fc)
        n, e = (tracker.link(nodes, cfg, imgs=imgs,
                             device=("cuda" if device.type == "cuda" else "cpu"),
                             apply_levers=apply_levers)
                if len(nodes) else (nodes, []))
        results[name] = (n, e)
        if verbose:
            print(f"[{name}] detections={len(nodes)} -> nodes={len(n)} edges={len(e)}")
    if out_csv:
        submission.write_submission(results, out_csv)
        if verbose:
            print(f"wrote submission -> {out_csv}")
    if geff_dir:
        submission.write_geffs(results, geff_dir)
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--nt", type=int, default=None)
    ap.add_argument("--out", default=str(C.SUB_DIR / "submission.csv"))
    ap.add_argument("--geff-dir", default=None)
    ap.add_argument("--backend", default=None, help="trackastra | nn")
    ap.add_argument("--no-levers", action="store_true")
    ap.add_argument("--trackastra-weights", default=None)
    args = ap.parse_args()

    over = {}
    if args.backend:
        over["track.backend"] = args.backend
    if args.trackastra_weights:
        over["track.weights_dir"] = args.trackastra_weights
    cfg = C.get_config(**over)
    names = args.names or (C.list_test_ids() if args.split == "test" else C.list_train_ids())
    t_range = (0, args.nt) if args.nt else None
    run(cfg, args.ckpt, names, split=args.split, t_range=t_range,
        apply_levers=not args.no_levers, out_csv=args.out, geff_dir=args.geff_dir)


if __name__ == "__main__":
    main()
