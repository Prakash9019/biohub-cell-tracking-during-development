"""Caching layer: per-dataset metadata (disk) + an LRU frame cache (RAM).

MetadataCache reads a .geff's node arrays DIRECTLY via zarr (fast — no networkx)
and persists (centroids, shape, norm bounds, estimated_number_of_nodes) to an
.npz in CACHE_DIR so repeated epochs don't re-parse the graph.

FrameCache is a bounded LRU over decoded (Z,Y,X) timepoints; zarr stores one
chunk per timepoint, so a miss is a single cheap chunk read.
"""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import json
import numpy as np
import zarr

from . import config as C


# --------------------------------------------------------------- metadata cache
class MetadataCache:
    """Per-dataset detection metadata, memoized in RAM and on disk."""

    def __init__(self, cache_dir: Path = C.CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict] = {}

    # ---- low-level readers ----
    @staticmethod
    def _read_geff_nodes(name: str) -> np.ndarray:
        """(N,4) float array of (t,z,y,x) from geff node prop arrays."""
        root = C.geff_path(name)
        g = zarr.open(str(root), mode="r")
        t = np.asarray(g["nodes/props/t/values"][:])
        z = np.asarray(g["nodes/props/z/values"][:])
        y = np.asarray(g["nodes/props/y/values"][:])
        x = np.asarray(g["nodes/props/x/values"][:])
        return np.stack([t, z, y, x], axis=1).astype(np.float32)

    @staticmethod
    def _read_image_meta(name: str, split: str) -> tuple[tuple[int, ...], tuple[float, float] | None]:
        zp = C.zarr_path(name, split)
        with open(zp / "zarr.json") as f:
            attrs = json.load(f).get("attributes", {})
        # array shape
        with open(zp / "0" / "zarr.json") as f:
            shape = tuple(json.load(f)["shape"])
        q = attrs.get("image_statistics", {}).get("quantiles")
        bounds = None
        if q:
            qd = {float(k): float(v) for k, v in q.items()}
            lo = qd.get(0.001, qd.get(0.01, min(qd)))
            hi = qd.get(0.999, qd.get(0.99, max(qd)))
            bounds = (lo, hi)
        return shape, bounds

    @staticmethod
    def _read_est_n_total(name: str) -> float:
        with open(C.geff_path(name) / "zarr.json") as f:
            attrs = json.load(f).get("attributes", {})
        extra = attrs.get("geff", {}).get("extra", {}) or {}
        v = extra.get("estimated_number_of_nodes")
        return float(v) if v is not None else float("nan")

    # ---- public API ----
    def get(self, name: str, split: str = "train") -> dict:
        if name in self._mem:
            return self._mem[name]
        npz = self.cache_dir / f"{split}_{name}_meta.npz"
        if npz.exists():
            d = np.load(npz, allow_pickle=True)
            meta = {
                "name": name, "split": split,
                "shape": tuple(d["shape"].tolist()),
                "nodes": d["nodes"] if split == "train" else np.zeros((0, 4), np.float32),
                "norm_bounds": tuple(d["norm_bounds"].tolist()) if d["norm_bounds"].size else None,
                "est_n_total": float(d["est_n_total"]),
            }
            self._mem[name] = meta
            return meta

        shape, bounds = self._read_image_meta(name, split)
        if split == "train":
            nodes = self._read_geff_nodes(name)
            est = self._read_est_n_total(name)
        else:
            nodes = np.zeros((0, 4), np.float32)
            est = float("nan")
        meta = {"name": name, "split": split, "shape": shape,
                "nodes": nodes, "norm_bounds": bounds, "est_n_total": est}
        np.savez(
            npz,
            shape=np.array(shape),
            nodes=nodes,
            norm_bounds=np.array(bounds if bounds else []),
            est_n_total=np.array(est),
        )
        self._mem[name] = meta
        return meta


# ------------------------------------------------------------------ frame cache
class FrameCache:
    """Bounded LRU cache of decoded (Z,Y,X) timepoints across datasets."""

    def __init__(self, capacity_frames: int = 32):
        self.capacity = int(capacity_frames)
        self._store: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._arrays: dict[tuple, object] = {}  # lazy zarr array handles
        self.hits = 0
        self.misses = 0

    def _array(self, name: str, split: str):
        key = (split, name)
        if key not in self._arrays:
            self._arrays[key] = zarr.open(str(C.zarr_path(name, split)), mode="r")["0"]
        return self._arrays[key]

    def get_frame(self, name: str, t: int, split: str = "train") -> np.ndarray:
        key = (split, name, int(t))
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        self.misses += 1
        frame = np.asarray(self._array(name, split)[int(t)])
        self._store[key] = frame
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)
        return frame

    def clear(self):
        self._store.clear()


if __name__ == "__main__":
    import time
    mc = MetadataCache()
    name = C.list_train_ids()[0]
    t0 = time.time()
    m = mc.get(name, "train")
    t1 = time.time()
    m2 = mc.get(name, "train")  # cached
    print(f"{name}: shape={m['shape']} nodes={m['nodes'].shape} "
          f"est_n_total={m['est_n_total']:.0f} bounds={m['norm_bounds']}")
    print(f"first read {t1-t0:.3f}s, cached read {time.time()-t1:.4f}s")

    fc = FrameCache(capacity_frames=4)
    f0 = fc.get_frame(name, 0)            # miss
    f0b = fc.get_frame(name, 0)           # hit
    for t in range(1, 6):
        fc.get_frame(name, t)             # fills + evicts
    print(f"frame shape={f0.shape} dtype={f0.dtype}  hits={fc.hits} misses={fc.misses} "
          f"resident={len(fc._store)}/{fc.capacity}")
