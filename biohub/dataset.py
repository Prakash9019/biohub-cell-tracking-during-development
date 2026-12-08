"""Dataset & DataLoaders: cell-centered 3D patches with Gaussian-heatmap targets.

A training sample is a (Z,Y,X) patch cropped from one timepoint's volume, with a
1-channel Gaussian heatmap marking every annotated cell centroid inside the patch
(sparse GT -> unlabeled cells are absent; a known, accepted label-noise source).
Patches are centered on annotated cells with probability `pos_center_fraction`,
else placed randomly; centers are jittered and boundary-safe (zero-padded).

Augmentation (train only): flips, 90° in-plane rotations, intensity scale/shift,
Gaussian noise. Geometric aug is applied to image AND heatmap together.
"""
from __future__ import annotations
import numpy as np

from . import config as C
from . import utils
from .cache import MetadataCache, FrameCache


# --------------------------------------------------------------- heatmap target
def paint_gaussians(shape, centers_zyx, sigma_vox, trunc: float = 3.0) -> np.ndarray:
    """Max-composited anisotropic Gaussians (peak=1) at each center."""
    hm = np.zeros(shape, np.float32)
    sz, sy, sx = (max(1e-3, float(s)) for s in sigma_vox)
    rz, ry, rx = int(trunc * sz) + 1, int(trunc * sy) + 1, int(trunc * sx) + 1
    Z, Y, X = shape
    for cz, cy, cx in centers_zyx:
        cz, cy, cx = float(cz), float(cy), float(cx)
        z0, z1 = max(0, int(cz - rz)), min(Z, int(cz + rz) + 1)
        y0, y1 = max(0, int(cy - ry)), min(Y, int(cy + ry) + 1)
        x0, x1 = max(0, int(cx - rx)), min(X, int(cx + rx) + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        zz, yy, xx = np.meshgrid(
            np.arange(z0, z1), np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
        g = np.exp(-0.5 * (((zz - cz) / sz) ** 2 + ((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
        hm[z0:z1, y0:y1, x0:x1] = np.maximum(hm[z0:z1, y0:y1, x0:x1], g.astype(np.float32))
    return hm


def crop_with_pad(frame: np.ndarray, center_zyx, patch) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Boundary-safe crop of `patch` (z,y,x) around center; zero-pads if needed.

    Returns (crop, offset) where a global coord g maps to patch coord g - offset.
    """
    out = np.zeros(patch, dtype=frame.dtype)
    offs = []
    src_slices, dst_slices = [], []
    for dim in range(3):
        c = int(round(center_zyx[dim]))
        p = patch[dim]
        start = c - p // 2
        off = start
        s0 = max(0, start)
        s1 = min(frame.shape[dim], start + p)
        d0 = s0 - start
        d1 = d0 + (s1 - s0)
        offs.append(off)
        src_slices.append(slice(s0, s1))
        dst_slices.append(slice(d0, d1))
    out[tuple(dst_slices)] = frame[tuple(src_slices)]
    return out, tuple(offs)


# ------------------------------------------------------------------- split
def make_split(cfg: C.Config, names: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return (train_names, val_names). Embryo-disjoint if holdout_embryo is set."""
    names = names or C.list_train_ids()
    if cfg.data.holdout_embryo:
        val = [n for n in names if C.embryo_of(n) == cfg.data.holdout_embryo]
        train = [n for n in names if C.embryo_of(n) != cfg.data.holdout_embryo]
        return train, val
    rng = np.random.default_rng(cfg.train.seed)
    perm = rng.permutation(len(names))
    n_val = max(1, int(round(cfg.data.val_fraction * len(names))))
    val_idx = set(perm[:n_val].tolist())
    train = [n for i, n in enumerate(names) if i not in val_idx]
    val = [n for i, n in enumerate(names) if i in val_idx]
    return train, val


# ------------------------------------------------------------------- dataset
class CellPatchDataset:
    """torch.utils.data.Dataset of (image, heatmap) patches. Import torch lazily."""

    def __init__(self, cfg: C.Config, names: list[str], train: bool = True,
                 meta_cache: MetadataCache | None = None,
                 frame_cache: FrameCache | None = None):
        self.cfg = cfg
        self.names = list(names)
        self.train = train
        self.patch = tuple(cfg.data.patch_size)
        self.sigma_vox = cfg.data.sigma_voxels()
        self.mc = meta_cache or MetadataCache()
        self.fc = frame_cache or FrameCache(capacity_frames=max(8, cfg.data.max_cached_volumes * 4))
        self.ppv = cfg.data.patches_per_volume
        # pre-load metadata (cheap) and keep only datasets with >=1 annotated cell
        self.metas = {}
        for n in self.names:
            m = self.mc.get(n, "train")
            if len(m["nodes"]) > 0:
                self.metas[n] = m
        self.names = [n for n in self.names if n in self.metas]

    def __len__(self) -> int:
        return len(self.names) * self.ppv

    def _rng(self, idx: int):
        # deterministic per-item RNG in val; fresh randomness in train
        seed = None if self.train else (self.cfg.train.seed * 1_000_003 + idx)
        return np.random.default_rng(seed)

    def _choose_center(self, meta, rng):
        nodes = meta["nodes"]  # (N,4) t,z,y,x
        Z, Y, X = meta["shape"][1:]
        pos_frac = self.cfg.data.pos_center_fraction if self.train else 1.0
        if len(nodes) and rng.random() < pos_frac:
            node = nodes[rng.integers(len(nodes))]
            t = int(node[0]); cz, cy, cx = node[1], node[2], node[3]
            if self.train:
                j = self.cfg.aug.crop_jitter_vox
                cz += rng.integers(-j, j + 1); cy += rng.integers(-j, j + 1); cx += rng.integers(-j, j + 1)
        else:
            t = int(rng.integers(meta["shape"][0]))
            cz = rng.integers(Z); cy = rng.integers(Y); cx = rng.integers(X)
        return t, (float(cz), float(cy), float(cx))

    def _augment(self, img, hm, rng):
        a = self.cfg.aug
        if not (self.train and a.enabled):
            return img, hm
        # geometric: flips (all axes) + 90° rotations in yx
        for ax in range(3):
            if a.flip and rng.random() < 0.5:
                img = np.flip(img, ax); hm = np.flip(hm, ax)
        if a.rotate90:
            k = int(rng.integers(4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)); hm = np.rot90(hm, k, axes=(1, 2))
        img = np.ascontiguousarray(img); hm = np.ascontiguousarray(hm)
        # intensity (image only)
        lo, hi = a.intensity_scale
        img = img * float(rng.uniform(lo, hi)) + float(rng.uniform(-a.intensity_shift, a.intensity_shift))
        if a.gauss_noise_std > 0:
            img = img + rng.normal(0, a.gauss_noise_std, img.shape).astype(np.float32)
        return np.clip(img, 0.0, 1.0).astype(np.float32), hm.astype(np.float32)

    def __getitem__(self, idx: int):
        import torch
        name = self.names[idx % len(self.names)]
        meta = self.metas[name]
        rng = self._rng(idx)
        t, center = self._choose_center(meta, rng)

        frame = self.fc.get_frame(name, t, "train")           # (Z,Y,X) uint16
        crop, offset = crop_with_pad(frame, center, self.patch)

        lo, hi = meta["norm_bounds"] or utils.percentile_bounds(
            crop, self.cfg.data.norm_low_pct, self.cfg.data.norm_high_pct)
        img = utils.normalize(crop, lo, hi)

        # heatmap from all annotated cells at this timepoint that fall in the patch
        nodes = meta["nodes"]
        same_t = nodes[nodes[:, 0] == t]
        centers = []
        for _, z, y, x in same_t:
            pz, py, px = z - offset[0], y - offset[1], x - offset[2]
            if 0 <= pz < self.patch[0] and 0 <= py < self.patch[1] and 0 <= px < self.patch[2]:
                centers.append((pz, py, px))
        hm = paint_gaussians(self.patch, centers, self.sigma_vox)

        img, hm = self._augment(img, hm, rng)
        return {
            "image": torch.from_numpy(img[None]).float(),   # (1,Z,Y,X)
            "heatmap": torch.from_numpy(hm[None]).float(),   # (1,Z,Y,X)
            "name": name, "t": t, "n_cells": len(centers),
        }


def build_loaders(cfg: C.Config, names: list[str] | None = None):
    """Return (train_loader, val_loader, split) with embryo-disjoint or random split."""
    import torch
    from torch.utils.data import DataLoader
    train_names, val_names = make_split(cfg, names)
    mc = MetadataCache()
    train_ds = CellPatchDataset(cfg, train_names, train=True, meta_cache=mc)
    val_ds = CellPatchDataset(cfg, val_names, train=False, meta_cache=mc)
    g = torch.Generator(); g.manual_seed(cfg.train.seed)
    common = dict(num_workers=cfg.train.num_workers, pin_memory=cfg.train.pin_memory)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                              drop_last=True, worker_init_fn=utils.seed_worker, generator=g,
                              **common)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, **common)
    return train_loader, val_loader, (train_names, val_names)


if __name__ == "__main__":
    utils.set_seed(0)
    cfg = C.get_config()
    tr, va = make_split(cfg, C.list_train_ids())
    print(f"split: {len(tr)} train / {len(va)} val (val_fraction={cfg.data.val_fraction})")
    ds = CellPatchDataset(cfg, tr, train=True)
    print(f"dataset len={len(ds)} over {len(ds.names)} annotated volumes")
    s = ds[0]
    img, hm = s["image"], s["heatmap"]
    print(f"sample: image {tuple(img.shape)} [{img.min():.3f},{img.max():.3f}]  "
          f"heatmap {tuple(hm.shape)} max={hm.max():.3f} sum={hm.sum():.1f}  "
          f"cells_in_patch={s['n_cells']} (name={s['name']} t={s['t']})")
    # a batch through the loader
    tl, vl, _ = build_loaders(cfg)
    batch = next(iter(tl))
    print(f"batch: image {tuple(batch['image'].shape)} heatmap {tuple(batch['heatmap'].shape)}")
