"""Reading zarr image volumes and geff ground-truth graphs."""
from __future__ import annotations
import json
import numpy as np
import zarr

try:
    from . import config as C
except ImportError:  # run as a top-level module (src/ on sys.path)
    import config as C


# ------------------------------------------------------------------ images
def open_image(name: str, split: str = "train"):
    """Return the lazy zarr array at path '0', shape (T,Z,Y,X)."""
    z = zarr.open(str(C.zarr_path(name, split)), mode="r")
    return z["0"]


def image_meta(name: str, split: str = "train") -> dict:
    """Root zarr.json attributes (multiscales + image_statistics)."""
    p = C.zarr_path(name, split) / "zarr.json"
    with open(p) as f:
        return json.load(f).get("attributes", {})


def image_quantiles(name: str, split: str = "train") -> dict | None:
    q = image_meta(name, split).get("image_statistics", {}).get("quantiles")
    return {float(k): float(v) for k, v in q.items()} if q else None


def normalize(vol: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip to [lo,hi] and scale to [0,1] float32."""
    vol = vol.astype(np.float32)
    if hi <= lo:
        hi = lo + 1.0
    vol = np.clip((vol - lo) / (hi - lo), 0.0, 1.0)
    return vol


def norm_bounds(name: str, split: str = "train") -> tuple[float, float]:
    """Percentile-clip bounds from stored quantiles, else NORM_PCT fallback."""
    q = image_quantiles(name, split)
    if q is not None:
        lo = q.get(0.001, q.get(0.01, min(q)))
        hi = q.get(0.999, q.get(0.99, max(q)))
        return float(lo), float(hi)
    return C.NORM_PCT  # caller must interpret as percentiles if no quantiles


# ------------------------------------------------------------------ graphs
def load_gt_graph(name: str):
    """Read a geff ground-truth graph -> networkx DiGraph with t,z,y,x on nodes."""
    import geff
    G, meta = geff.read(str(C.geff_path(name)), backend="networkx")
    return G, meta


def gt_nodes_array(G) -> np.ndarray:
    """(N,5) float array of [node_id, t, z, y, x] from a geff DiGraph."""
    rows = [[k, G.nodes[k]["t"], G.nodes[k]["z"], G.nodes[k]["y"], G.nodes[k]["x"]]
            for k in G.nodes]
    return np.asarray(rows, dtype=float)


def estimated_n_total(name: str) -> float:
    """`estimated_number_of_nodes` from geff metadata (NaN if absent)."""
    _, meta = load_gt_graph(name)
    extra = getattr(meta, "extra", None) or {}
    val = extra.get("estimated_number_of_nodes")
    return float(val) if val is not None else float("nan")


def scaled_coords(zyx: np.ndarray) -> np.ndarray:
    """Multiply (...,3) voxel (z,y,x) by physical SCALE -> micrometres."""
    return zyx * np.asarray(C.SCALE, dtype=float)
