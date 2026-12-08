"""Training loop: AMP (+FP32 fallback), grad-accum, AdamW, warmup+cosine, clipping,
TensorBoard, tqdm, per-epoch validation, and resumable checkpointing.

Checkpoints (biohub/checkpoints): `last.pt` every epoch, `best.pt` on best F1.
Resume is automatic — if last.pt exists, training continues from the saved epoch
(never restarts at 1).
"""
from __future__ import annotations
import math
from pathlib import Path

from . import config as C
from . import utils
from .model import build_model
from .losses import build_loss
from .validate import evaluate_detection
from .dataset import build_loaders


def build_optimizer(cfg, model):
    import torch
    return torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                             weight_decay=cfg.train.weight_decay)


def build_scheduler(cfg, optimizer):
    import torch
    total, warmup = cfg.train.epochs, cfg.train.warmup_epochs

    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        prog = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    if cfg.train.scheduler == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0)


def save_checkpoint(path, model, opt, sched, scaler, epoch, best, cfg):
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_metric": best,
        "config": cfg.to_dict(),
    }, path)


def load_checkpoint(path, model, opt=None, sched=None, scaler=None):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if opt is not None and ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])
    if sched is not None and ckpt.get("scheduler"):
        sched.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("epoch", -1)) + 1, float(ckpt.get("best_metric", -1e9))


def train(cfg: C.Config, run_name: str = "run", resume: bool = True,
          limit_names: int | None = None, max_steps_per_epoch: int | None = None):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from tqdm import tqdm

    utils.set_seed(cfg.train.seed)
    dev = utils.get_device()
    names = C.list_train_ids()[:limit_names] if limit_names else None
    train_loader, val_loader, (tr_names, va_names) = build_loaders(cfg, names)

    model = build_model(cfg).to(dev)
    loss_fn = build_loss(cfg)
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt)
    amp_enabled = cfg.train.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    ckpt_dir = C.CKPT_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    writer = SummaryWriter(str(C.LOG_DIR / run_name))
    cfg.save(ckpt_dir / "config.json")

    start_epoch, best = 0, -1e9
    if resume and last_path.exists():
        start_epoch, best = load_checkpoint(last_path, model, opt, sched, scaler)
        print(f"RESUMED from {last_path} at epoch {start_epoch} (best F1={best:.4f})")
    else:
        print(f"fresh start ({len(tr_names)} train / {len(va_names)} val volumes)")

    nan_hits = 0
    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        run_loss = utils.AverageMeter()
        opt.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}", leave=False)
        for step, batch in enumerate(pbar):
            if max_steps_per_epoch and step >= max_steps_per_epoch:
                break
            img = batch["image"].to(dev, non_blocking=True)
            target = batch["heatmap"].to(dev, non_blocking=True)
            with utils.autocast_ctx(amp_enabled, dev.type):
                logits = model(img)
                loss = loss_fn(logits, target) / cfg.train.grad_accum

            if not torch.isfinite(loss):
                nan_hits += 1
                opt.zero_grad(set_to_none=True)
                if amp_enabled and nan_hits >= 5:   # automatic FP32 fallback
                    amp_enabled = False
                    scaler = torch.amp.GradScaler("cuda", enabled=False)
                    print("Non-finite losses under AMP -> falling back to FP32.")
                continue

            scaler.scale(loss).backward()
            if (step + 1) % cfg.train.grad_accum == 0:
                if cfg.train.grad_clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            run_loss.update(loss.item() * cfg.train.grad_accum, img.shape[0])
            pbar.set_postfix(loss=f"{run_loss.avg:.4f}")

        sched.step()
        lr_now = opt.param_groups[0]["lr"]
        writer.add_scalar("train/loss", run_loss.avg, epoch)
        writer.add_scalar("train/lr", lr_now, epoch)

        line = f"epoch {epoch}: train_loss={run_loss.avg:.4f} lr={lr_now:.2e}"
        if (epoch + 1) % cfg.train.val_interval == 0:
            vm = evaluate_detection(model, val_loader, cfg, dev, loss_fn=loss_fn,
                                    max_batches=max_steps_per_epoch)
            for k, v in vm.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            line += (f" | val_loss={vm['loss']:.4f} P={vm['precision']:.3f} "
                     f"R={vm['recall']:.3f} F1={vm['f1']:.3f} loc={vm['loc_err_um']:.2f}um")
            if vm["f1"] > best:
                best = vm["f1"]
                save_checkpoint(best_path, model, opt, sched, scaler, epoch, best, cfg)
                line += "  *best*"
        print(line)
        save_checkpoint(last_path, model, opt, sched, scaler, epoch, best, cfg)

    writer.close()
    return best


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--holdout-embryo", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--loss", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--limit-names", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    args = ap.parse_args()
    over = {}
    if args.epochs: over["train.epochs"] = args.epochs
    if args.holdout_embryo: over["data.holdout_embryo"] = args.holdout_embryo
    if args.model: over["model.name"] = args.model
    if args.loss: over["loss.name"] = args.loss
    cfg = C.get_config(**over)
    train(cfg, run_name=args.run_name, resume=not args.no_resume,
          limit_names=args.limit_names, max_steps_per_epoch=args.max_steps_per_epoch)


if __name__ == "__main__":
    main()
