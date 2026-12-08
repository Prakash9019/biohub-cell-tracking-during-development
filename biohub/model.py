"""Model factory — MONAI 3D nets, swappable via config without touching training.

Default: BasicUNet. Alternatives: DynUNet, UNETR, SwinUNETR (the latter two need
the input ROI size, taken from cfg.data.patch_size). All output a single-channel
logit heatmap the same spatial size as the input.
"""
from __future__ import annotations

from . import config as C


def build_model(cfg: C.Config):
    """Instantiate the configured network (on CPU; caller moves to device)."""
    name = cfg.model.name.lower()
    in_ch, out_ch = cfg.model.in_channels, cfg.model.out_channels

    if name == "basic_unet":
        from monai.networks.nets import BasicUNet
        return BasicUNet(
            spatial_dims=3, in_channels=in_ch, out_channels=out_ch,
            features=tuple(cfg.model.features), dropout=cfg.model.dropout,
        )
    if name == "dynunet":
        from monai.networks.nets import DynUNet
        # a 4-stage 3D DynUNet with standard strides/kernels
        kernels = [[3, 3, 3]] * 4
        strides = [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
        return DynUNet(
            spatial_dims=3, in_channels=in_ch, out_channels=out_ch,
            kernel_size=kernels, strides=strides,
            upsample_kernel_size=strides[1:], res_block=True,
        )
    if name == "unetr":
        from monai.networks.nets import UNETR
        return UNETR(
            in_channels=in_ch, out_channels=out_ch,
            img_size=tuple(cfg.data.patch_size), spatial_dims=3,
        )
    if name == "swin_unetr":
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(
            img_size=tuple(cfg.data.patch_size), in_channels=in_ch,
            out_channels=out_ch, spatial_dims=3,
        )
    raise ValueError(f"unknown model.name: {cfg.model.name}")


if __name__ == "__main__":
    import torch
    from . import utils
    cfg = C.get_config()
    dev = utils.get_device()
    model = build_model(cfg).to(dev)
    print(f"model={cfg.model.name}  params={utils.count_params(model):,}  device={dev}")

    # forward + backward on ONE small-batch patch to confirm it fits in VRAM
    x = torch.randn(1, 1, *cfg.data.patch_size, device=dev)
    y = torch.rand(1, 1, *cfg.data.patch_size, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with utils.autocast_ctx(cfg.train.amp, dev.type):
        out = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()
    opt.step()
    print(f"forward out shape={tuple(out.shape)}  loss={loss.item():.4f}  OK (fwd+bwd fit)")
    if dev.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB / {cfg.gpu_mem_gb} GB")
