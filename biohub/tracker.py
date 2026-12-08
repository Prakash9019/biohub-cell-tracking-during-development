"""Tracking: link per-frame detections into a lineage graph (with divisions).

Our detector outputs centroids, but Trackastra links *instance masks*. So we paint
small labeled spheres at each centroid to synthesize per-frame masks, run Trackastra
(`ctc` model, division-aware), convert its graph to (nodes, edges), and apply the
post-processing levers. A pure-centroid nearest-neighbour linker is also provided
as a dependency-free fallback.
"""
from __future__ import annotations
import numpy as np

from . import config as C
from . import utils
from . import postprocess as post


# ------------------------------------------------------ detections -> masks
def centroids_to_masks(nodes_tzyx: np.ndarray, shape_tzyx, radius_vox=(1, 3, 3)) -> np.ndarray:
    """Paint labeled spheres (one label per detection) -> masks (T,Z,Y,X) int32."""
    T, Z, Y, X = shape_tzyx
    masks = np.zeros((T, Z, Y, X), np.int32)
    rz, ry, rx = radius_vox
    zz, yy, xx = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    ball = (zz / max(rz, 1)) ** 2 + (yy / max(ry, 1)) ** 2 + (xx / max(rx, 1)) ** 2 <= 1.0
    label_per_t = {}
    for (t, z, y, x) in nodes_tzyx:
        t, z, y, x = int(t), int(round(z)), int(round(y)), int(round(x))
        lab = label_per_t.get(t, 0) + 1
        label_per_t[t] = lab
        z0, z1 = max(0, z - rz), min(Z, z + rz + 1)
        y0, y1 = max(0, y - ry), min(Y, y + ry + 1)
        x0, x1 = max(0, x - rx), min(X, x + rx + 1)
        sub = ball[(z0 - (z - rz)):(z1 - (z - rz)),
                   (y0 - (y - ry)):(y1 - (y - ry)),
                   (x0 - (x - rx)):(x1 - (x - rx))]
        region = masks[t, z0:z1, y0:y1, x0:x1]
        region[sub] = lab
    return masks


# ------------------------------------------------------ trackastra backend
_TRK_MODEL = None


def load_trackastra(cfg: C.Config, device: str = "cpu"):
    global _TRK_MODEL
    if _TRK_MODEL is None:
        from trackastra.model import Trackastra
        if cfg.track.weights_dir:
            _TRK_MODEL = Trackastra.from_folder(cfg.track.weights_dir, device=device)
        else:
            _TRK_MODEL = Trackastra.from_pretrained(cfg.track.model_name, device=device)
    return _TRK_MODEL


def _graph_to_nodes_edges(G):
    node_ids = list(G.nodes)
    idx = {n: i for i, n in enumerate(node_ids)}
    nodes = []
    for n in node_ids:
        t = int(G.nodes[n]["time"])
        c = np.asarray(G.nodes[n]["coords"], float).ravel()
        if c.size == 3:
            z, y, x = c
        elif c.size == 2:
            z, (y, x) = 0.0, c
        else:
            raise ValueError(f"bad coords size {c.size}")
        nodes.append([t, z, y, x])
    edges = [(idx[u], idx[v]) for u, v in G.edges]
    return (np.asarray(nodes, float) if nodes else np.zeros((0, 4), float)), edges


def track_trackastra(imgs: np.ndarray, nodes_tzyx: np.ndarray, cfg: C.Config,
                     device: str = "cpu"):
    """Link centroids via Trackastra (through synthesized masks) -> (nodes, edges)."""
    model = load_trackastra(cfg, device=device)
    masks = centroids_to_masks(nodes_tzyx, imgs.shape)
    G, _ = model.track(np.asarray(imgs), masks, mode=cfg.track.mode)
    return _graph_to_nodes_edges(G)


# ------------------------------------------------------ NN fallback linker
def track_nearest_neighbour(nodes_tzyx: np.ndarray, gate_um: float = 7.0,
                            scale=C.SCALE):
    """Dependency-free greedy NN linker across consecutive frames (no divisions)."""
    from scipy.optimize import linear_sum_assignment
    nodes = np.asarray(nodes_tzyx, float)
    edges = []
    if len(nodes) == 0:
        return nodes, edges
    ts = nodes[:, 0].astype(int)
    s = np.asarray(scale)
    for t in range(int(ts.min()), int(ts.max())):
        a = np.where(ts == t)[0]
        b = np.where(ts == t + 1)[0]
        if not len(a) or not len(b):
            continue
        D = np.linalg.norm(nodes[a, 1:4][:, None] * s - nodes[b, 1:4][None] * s, axis=2)
        cost = D.copy(); cost[D > gate_um] = 1e6
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if D[r, c] <= gate_um:
                edges.append((int(a[r]), int(b[c])))
    return nodes, edges


# ------------------------------------------------------ top-level
def link(nodes_tzyx: np.ndarray, cfg: C.Config, imgs: np.ndarray | None = None,
         device: str = "cpu", apply_levers: bool = True):
    """Link detections with the configured backend, then apply post-processing levers."""
    if cfg.track.backend == "trackastra":
        if imgs is None:
            raise ValueError("trackastra backend needs `imgs` (T,Z,Y,X)")
        nodes, edges = track_trackastra(imgs, nodes_tzyx, cfg, device=device)
    else:
        nodes, edges = track_nearest_neighbour(nodes_tzyx, gate_um=cfg.track.gate_per_frame_um)
    if apply_levers:
        nodes, edges = post.apply_levers(nodes, edges, cfg)
    return nodes, edges


if __name__ == "__main__":
    # smoke: 2 moving cells over 3 frames, one gap -> NN linker + levers connect them
    nodes = np.array([
        [0, 32, 60, 60], [1, 32, 62, 61], [2, 32, 64, 62],   # track A
        [0, 30, 100, 100], [2, 30, 104, 103],                # track B (missing t=1)
    ], float)
    cfg = C.get_config(**{"track.backend": "nn"})
    n, e = link(nodes, cfg, apply_levers=True)
    print(f"NN+levers: {len(nodes)}->{len(n)} nodes, {len(e)} edges")
    # masks synthesis sanity
    m = centroids_to_masks(nodes, (3, 64, 128, 128))
    print(f"masks shape={m.shape} labels_t0={sorted(set(m[0].ravel().tolist()))[-3:]} "
          f"max_label={m.max()}")
    print("tracker OK")
