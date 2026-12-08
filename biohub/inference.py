"""Full-volume inference: sliding-window heatmap prediction -> cell centers.

For each timepoint of a movie: normalize -> MONAI sliding_window_inference (ROI =
training patch, Gaussian blending, overlap) -> sigmoid probability -> anisotropic
local-maxima peaks -> (t,z,y,x) integer nodes. Optionally caps total nodes toward
`estimated_number_of_nodes` (test-time via a self-estimate, or a passed target).
"""
from __future__ import annotations
import numpy as np

from . import config as C
from . import utils
from .cache import MetadataCache, FrameCache
from .model import build_model


def load_trained_model(cfg: C.Config, ckpt_path, device):
    import torch
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def infer_frame(model, frame_u16: np.ndarray, cfg: C.Config, device,
                norm_bounds=None) -> np.ndarray:
    """One (Z,Y,X) frame -> probability map (Z,Y,X) float32 via sliding window."""
    import torch
    from monai.inferers import sliding_window_inference
    lo, hi = norm_bounds or utils.percentile_bounds(
        frame_u16, cfg.data.norm_low_pct, cfg.data.norm_high_pct)
    img = utils.normalize(frame_u16, lo, hi)
    x = torch.from_numpy(img[None, None]).float().to(device)
    with torch.no_grad(), utils.autocast_ctx(cfg.train.amp, device.type):
        logits = sliding_window_inference(
            x, roi_size=tuple(cfg.infer.roi_size), sw_batch_size=cfg.infer.sw_batch_size,
            predictor=model, overlap=cfg.infer.overlap, mode=cfg.infer.mode,
        )
    return torch.sigmoid(logits.float())[0, 0].cpu().numpy()


def infer_volume(model, name: str, cfg: C.Config, device, split: str = "train",
                 t_range=None, target_nodes: float | None = None,
                 meta_cache: MetadataCache | None = None,
                 frame_cache: FrameCache | None = None, verbose: bool = False) -> np.ndarray:
    """Whole movie -> node array (N,4) of (t,z,y,x)."""
    mc = meta_cache or MetadataCache()
    fc = frame_cache or FrameCache(capacity_frames=4)
    meta = mc.get(name, split)
    T = meta["shape"][0]
    ts = range(*t_range) if t_range else range(T)
    bounds = meta["norm_bounds"]

    per_t_nodes = []
    for t in ts:
        frame = fc.get_frame(name, t, split)
        prob = infer_frame(model, frame, cfg, device, norm_bounds=bounds)
        peaks = utils.detect_peaks(
            prob, threshold=cfg.infer.prob_threshold,
            min_distance_um=cfg.infer.nms_min_distance_um,
            max_peaks=cfg.infer.max_nodes_per_volume)
        # keep peak strength for optional global capping
        strengths = prob[tuple(peaks.T)] if len(peaks) else np.array([])
        for (z, y, x), s in zip(peaks, strengths):
            per_t_nodes.append((t, z, y, x, float(s)))
        if verbose:
            print(f"  {name} t={t}: {len(peaks)} peaks")

    if not per_t_nodes:
        return np.zeros((0, 4), float)
    arr = np.array(per_t_nodes, float)  # (N,5) t,z,y,x,strength

    # optional global node-count calibration toward the true population
    cap = target_nodes if target_nodes is not None else cfg.infer.max_nodes_per_volume
    if cap is not None and len(arr) > cap:
        keep = np.argsort(arr[:, 4])[::-1][:int(cap)]
        arr = arr[keep]
    return arr[:, :4]


def run_inference(cfg: C.Config, ckpt_path, names, split: str = "test",
                  device=None, t_range=None) -> dict:
    """Return {name: nodes (N,4)} for each dataset."""
    device = device or utils.get_device()
    model = load_trained_model(cfg, ckpt_path, device)
    mc, fc = MetadataCache(), FrameCache(capacity_frames=4)
    out = {}
    for name in names:
        nodes = infer_volume(model, name, cfg, device, split=split, t_range=t_range,
                             meta_cache=mc, frame_cache=fc, verbose=True)
        out[name] = nodes
        print(f"[{name}] {len(nodes)} detections")
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.CKPT_DIR / "smoke" / "last.pt"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--nt", type=int, default=3)
    args = ap.parse_args()
    cfg = C.get_config()
    dev = utils.get_device()
    name = args.name or C.list_train_ids()[0]
    model = load_trained_model(cfg, args.ckpt, dev)
    nodes = infer_volume(model, name, cfg, dev, split=args.split,
                         t_range=(0, args.nt), verbose=True)
    print(f"{name}: {len(nodes)} detections over {args.nt} frames; sample:\n{nodes[:5]}")
