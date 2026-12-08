"""Trackastra linking — reproduces the linking half of the stack.

Input : raw imgs (T,(Z,)Y,X) + instance masks (T,(Z,)Y,X) from detect.py
Output: (nodes_tzyx (N,4), edges list[(i,j)]) with divisions — ready for
        pipeline_io.build_graph / postprocess / optimize.

Uses Trackastra's `ctc` model (2D+3D, division-aware). Offline: pre-download the
release zip and load with `from_folder(<dir>)`; online, `from_pretrained('ctc')`.
Trackastra's track graph nodes carry `time` and `coords` ((z,)y,x).
"""
from __future__ import annotations
import numpy as np
from trackastra.model import Trackastra

try:
    from . import config as C  # noqa: F401 (kept for symmetry / future use)
except ImportError:
    import config as C  # noqa: F401

_MODEL = None


def load_model(weights_dir: str | None = None, name: str = "ctc", device: str = "cpu"):
    """Load Trackastra from a bundled folder (offline) or by name (downloads)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = (Trackastra.from_folder(weights_dir, device=device)
                  if weights_dir else Trackastra.from_pretrained(name, device=device))
    return _MODEL


def graph_to_nodes_edges(G):
    """Trackastra DiGraph -> (nodes (N,4) t,z,y,x, edges list[(i,j)])."""
    node_ids = list(G.nodes)
    idx = {n: i for i, n in enumerate(node_ids)}
    nodes = []
    for n in node_ids:
        t = int(G.nodes[n]["time"])
        c = np.asarray(G.nodes[n]["coords"], dtype=float).ravel()
        if c.size == 3:
            z, y, x = c
        elif c.size == 2:
            z, (y, x) = 0.0, c
        else:
            raise ValueError(f"unexpected coords size {c.size} on node {n}")
        nodes.append([t, z, y, x])
    edges = [(idx[u], idx[v]) for u, v in G.edges]
    return (np.asarray(nodes, dtype=float) if nodes else np.zeros((0, 4), float)), edges


def track(imgs, masks, model=None, mode: str = "greedy",
          weights_dir: str | None = None, device: str = "cpu", **kw):
    """Link detections. `mode`: 'greedy' (fast, w/ divisions) | 'ilp' | 'greedy_nodiv'.

    Returns (nodes_tzyx, edges).
    """
    model = model or load_model(weights_dir=weights_dir, device=device)
    G, _masks_tracked = model.track(np.asarray(imgs), np.asarray(masks), mode=mode, **kw)
    return graph_to_nodes_edges(G)


def run_dataset(name: str, split: str = "train", *, t_range=None, mode="greedy",
                weights_dir=None, device="cpu", detect_kw=None):
    """End-to-end for one dataset: image -> Cellpose masks -> Trackastra -> graph.

    Returns (nodes_tzyx, edges). Convert with pipeline_io.build_graph to score/submit.
    """
    import detect  # local import so track.py is usable without cellpose installed
    try:
        import io_utils
    except ImportError:
        from . import io_utils
    mov = io_utils.open_image(name, split)
    ts = range(*t_range) if t_range else range(mov.shape[0])
    imgs = np.stack([np.asarray(mov[t]) for t in ts], axis=0)
    masks = detect.segment_volume(mov, t_range=t_range, **(detect_kw or {}))
    return track(imgs, masks, mode=mode, weights_dir=weights_dir, device=device)


if __name__ == "__main__":
    # smoke test the graph converter on a synthetic 3D trackastra-like graph
    import networkx as nx
    G = nx.DiGraph()
    G.add_node(1, time=0, coords=(10.0, 20.0, 30.0))
    G.add_node(2, time=1, coords=(11.0, 21.0, 31.0))
    G.add_node(3, time=2, coords=(12.0, 22.0, 32.0))
    G.add_node(4, time=2, coords=(12.0, 25.0, 35.0))
    G.add_edges_from([(1, 2), (2, 3), (2, 4)])  # a division at node 2
    nodes, edges = graph_to_nodes_edges(G)
    print("nodes:\n", nodes)
    print("edges:", edges)
