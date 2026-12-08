"""Configurable loss factory for heatmap regression (targets are soft [0,1]).

Supported (cfg.loss.name): bce | mse | dice | dicece | focal.
All losses take (logits, target) with logits UN-normalized (sigmoid applied inside
where relevant). BCE uses a positive weight because cell heatmaps are sparse.
"""
from __future__ import annotations
from . import config as C


def build_loss(cfg: C.Config):
    import torch
    import torch.nn as nn
    name = cfg.loss.name.lower()

    if name == "bce":
        pw = torch.tensor([cfg.loss.pos_weight], dtype=torch.float32)
        base = nn.BCEWithLogitsLoss(pos_weight=pw)

        def loss_fn(logits, target):
            return base.to(logits.device)(logits, target)
        return loss_fn

    if name == "mse":
        def loss_fn(logits, target):
            return nn.functional.mse_loss(torch.sigmoid(logits), target)
        return loss_fn

    if name == "dice":
        from monai.losses import DiceLoss
        base = DiceLoss(sigmoid=True)
        return lambda logits, target: base(logits, target)

    if name == "dicece":
        from monai.losses import DiceCELoss
        base = DiceCELoss(sigmoid=True)
        return lambda logits, target: base(logits, target)

    if name == "focal":
        from monai.losses import FocalLoss
        base = FocalLoss(gamma=cfg.loss.focal_gamma, use_softmax=False)
        return lambda logits, target: base(logits, target)

    raise ValueError(f"unknown loss.name: {cfg.loss.name}")


if __name__ == "__main__":
    import torch
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 8, 16, 16)
    target = torch.zeros(1, 1, 8, 16, 16)
    target[0, 0, 4, 8, 8] = 1.0  # one soft peak-ish
    for lname in ["bce", "mse", "dice", "dicece", "focal"]:
        cfg = C.get_config(**{"loss.name": lname})
        fn = build_loss(cfg)
        val = fn(logits, target)
        # confirm it is a scalar with a gradient path
        lg = logits.clone().requires_grad_(True)
        fn(lg, target).backward()
        print(f"{lname:7s} loss={val.item():.4f}  grad_ok={lg.grad is not None}")
