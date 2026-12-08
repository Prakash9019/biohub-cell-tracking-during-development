"""Validation metrics for the detector: loss + peak precision/recall/F1 + localization.

GT cell centers for a patch are recovered from the target heatmap (peaks at 1.0);
predicted centers from sigmoid(logits) via anisotropic local-maxima. Matching is an
optimal bipartite assignment on physically-scaled distance capped at max_dist_um.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config as C
from . import utils


def match_points(pred_zyx: np.ndarray, gt_zyx: np.ndarray,
                 scale=C.SCALE, max_dist_um: float = C.MAX_DISTANCE_UM):
    """Optimal matching on scaled distance. Returns (tp, fp, fn, matched_dists_um)."""
    n_pred, n_gt = len(pred_zyx), len(gt_zyx)
    if n_pred == 0 or n_gt == 0:
        return 0, n_pred, n_gt, []
    s = np.asarray(scale, float)
    P = np.asarray(pred_zyx, float) * s
    G = np.asarray(gt_zyx, float) * s
    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)  # (n_pred, n_gt) µm
    cost = D.copy()
    cost[D > max_dist_um] = 1e6
    ri, ci = linear_sum_assignment(cost)
    dists = [float(D[r, c]) for r, c in zip(ri, ci) if D[r, c] <= max_dist_um]
    tp = len(dists)
    return tp, n_pred - tp, n_gt - tp, dists


def evaluate_detection(model, loader, cfg: C.Config, device, loss_fn=None,
                       max_batches: int | None = None) -> dict:
    """Run the detector over a loader and aggregate detection metrics."""
    import torch
    model.eval()
    tp = fp = fn = 0
    loss_m = utils.AverageMeter()
    loc_errs: list[float] = []
    thr = cfg.infer.prob_threshold
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            img = batch["image"].to(device, non_blocking=True)
            target = batch["heatmap"].to(device, non_blocking=True)
            with utils.autocast_ctx(cfg.train.amp, device.type):
                logits = model(img)
                if loss_fn is not None:
                    loss_m.update(float(loss_fn(logits, target).item()), img.shape[0])
            prob = torch.sigmoid(logits.float()).cpu().numpy()
            tgt = target.cpu().numpy()
            for b in range(prob.shape[0]):
                pred_pk = utils.detect_peaks(prob[b, 0], threshold=thr,
                                             min_distance_um=cfg.infer.nms_min_distance_um)
                gt_pk = utils.detect_peaks(tgt[b, 0], threshold=0.5,
                                           min_distance_um=cfg.infer.nms_min_distance_um)
                t, f, n, dists = match_points(pred_pk, gt_pk)
                tp += t; fp += f; fn += n; loc_errs.extend(dists)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "loss": loss_m.avg,
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "loc_err_um": float(np.mean(loc_errs)) if loc_errs else float("nan"),
    }


if __name__ == "__main__":
    import torch
    from .model import build_model
    from .dataset import build_loaders
    from .losses import build_loss
    utils.set_seed(0)
    cfg = C.get_config()
    cfg.data.patches_per_volume = 2
    dev = utils.get_device()
    model = build_model(cfg).to(dev)
    _, val_loader, _ = build_loaders(cfg)
    metrics = evaluate_detection(model, val_loader, cfg, dev,
                                 loss_fn=build_loss(cfg), max_batches=3)
    print("untrained-model val metrics (sanity, expect poor):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    # unit-test the matcher directly
    gt = np.array([[10, 20, 20], [10, 60, 60]], float)
    pred = np.array([[10, 21, 20], [30, 10, 10]], float)  # 1 close, 1 far
    print("matcher tp/fp/fn:", match_points(pred, gt)[:3])
