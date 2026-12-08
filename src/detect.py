"""Cellpose 2.5D detection — reproduces the detection half of the stack.

Input : a movie (T,Z,Y,X) uint16 (zarr array or ndarray)
Output: instance masks (T,Z,Y,X) int32, and helpers to get centroids.

Cellpose v4 (cpsam / Cellpose-SAM). "2.5D" = per-z 2D segmentation stitched across
z (`do_3D=False, stitch_threshold>0`); anisotropy only applies to `do_3D=True`.

NOTE: local torch is CPU-only and cpsam is a heavy ViT/SAM backbone — full volumes
are impractically slow locally. Use `t_range`/crops for correctness smoke tests;
run full inference on Kaggle GPU. Weights download on first use (needs internet);
bundle them for the offline Kaggle notebook.
"""
from __future__ import annotations
import numpy as np
from cellpose import models

try:
    from . import config as C, io_utils
except ImportError:
    import config as C
    import io_utils

_MODEL = None


def get_model(gpu: bool = False, pretrained_model: str = "cpsam"):
    """Cache and return a CellposeModel (loads/downloads weights once)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = models.CellposeModel(gpu=gpu, pretrained_model=pretrained_model)
    return _MODEL


def segment_frame(vol3d: np.ndarray, model=None, *, do_3D=None, stitch_threshold=None,
                  anisotropy=None, diameter=None, cellprob_threshold=None,
                  flow_threshold=None, min_size=None, batch_size=None,
                  normalize=True) -> np.ndarray:
    """Segment one (Z,Y,X) volume -> int32 instance masks (Z,Y,X)."""
    model = model or get_model()
    p = C.CELLPOSE
    masks, _flows, _styles = model.eval(
        vol3d,
        z_axis=0, channel_axis=None,
        do_3D=p["do_3D"] if do_3D is None else do_3D,
        stitch_threshold=p["stitch_threshold"] if stitch_threshold is None else stitch_threshold,
        anisotropy=p["anisotropy"] if anisotropy is None else anisotropy,
        diameter=p["diameter"] if diameter is None else diameter,
        cellprob_threshold=p["cellprob_threshold"] if cellprob_threshold is None else cellprob_threshold,
        flow_threshold=p["flow_threshold"] if flow_threshold is None else flow_threshold,
        min_size=p["min_size"] if min_size is None else min_size,
        batch_size=p["batch_size"] if batch_size is None else batch_size,
        normalize=normalize,
    )
    return np.asarray(masks, dtype=np.int32)


def segment_volume(movie, model=None, t_range: tuple[int, int] | None = None,
                   verbose: bool = True, **kw) -> np.ndarray:
    """Segment a movie (T,Z,Y,X) frame-by-frame -> masks (T,Z,Y,X) int32.

    `t_range=(start,stop)` restricts timepoints (use for local smoke tests).
    """
    model = model or get_model()
    T = movie.shape[0]
    ts = range(*t_range) if t_range else range(T)
    out = []
    for i, t in enumerate(ts):
        frame = np.asarray(movie[t])
        m = segment_frame(frame, model=model, **kw)
        out.append(m)
        if verbose:
            print(f"  t={t}: {int(m.max())} cells")
    return np.stack(out, axis=0)


def masks_to_centroids(masks: np.ndarray) -> np.ndarray:
    """(T,Z,Y,X) instance masks -> node array (N,4) of (t,z,y,x) centroids."""
    from scipy import ndimage as ndi
    nodes = []
    for t in range(masks.shape[0]):
        m = masks[t]
        labs = np.unique(m)
        labs = labs[labs != 0]
        if labs.size == 0:
            continue
        cents = ndi.center_of_mass(np.ones_like(m, dtype=np.uint8), m, labs)
        for (z, y, x) in cents:
            nodes.append([t, z, y, x])
    return np.asarray(nodes, dtype=float) if nodes else np.zeros((0, 4), float)


if __name__ == "__main__":
    # tiny smoke test on a cropped train volume (CPU-safe-ish; still slow)
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="train dataset id (default: first train)")
    ap.add_argument("--nt", type=int, default=2, help="number of timepoints")
    ap.add_argument("--zc", type=int, default=16, help="z crop size")
    ap.add_argument("--yx", type=int, default=128, help="y,x crop size")
    ap.add_argument("--gpu", action="store_true", help="use CUDA (needs a CUDA torch build)")
    args = ap.parse_args()

    name = args.name or C.list_train_ids()[0]
    model = get_model(gpu=args.gpu)
    import torch
    print(f"cuda available: {torch.cuda.is_available()}  using gpu={args.gpu}")
    mov = io_utils.open_image(name, "train")
    zc = min(args.zc, mov.shape[1]); yx = min(args.yx, mov.shape[2])
    crop = np.asarray(mov[0:args.nt, :zc, :yx, :yx])
    print(f"{name}: smoke crop {crop.shape}")
    t0 = time.time()
    masks = segment_volume(crop, model=model)
    cents = masks_to_centroids(masks)
    print(f"masks {masks.shape}, {len(cents)} centroids, {time.time()-t0:.1f}s")
