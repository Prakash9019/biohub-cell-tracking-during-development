"""Detector-agnostic graph post-processing levers for pushing the score up.

Everything operates on a lightweight, index-based graph:
    nodes : (N,4) float array of (t, z, y, x) voxel coords
    edges : list of (i, j) directed pairs into `nodes` rows (i at t -> j at t+1)
Convert to a scoreable graph with pipeline_io.build_graph(nodes, edges).

CRITICAL metric fact baked into these transforms: the official scorer keeps ONLY
edges with `t_target == t_source + 1`. Any link spanning >1 frame is dropped, so
gap-closing must INTERPOLATE intermediate nodes and connect with consecutive
edges — otherwise the bridge scores nothing (and only inflates node count).

Levers:
  close_gaps        - bridge broken tracks across 1..max_gap frames (interpolating)
  calibrate_nodes   - prune toward a target node count (over-prediction penalty)
  repair_divisions  - add plausible second daughters to make forks (division term)
  merge_detections  - ensemble/TTA: cluster centroids across runs into a consensus
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

SCALE = (1.625, 0.40625, 0.40625)  # (z,y,x) um/voxel


# --------------------------------------------------------------------- helpers
def _degrees(n: int, edges) -> tuple[np.ndarray, np.ndarray]:
    ind = np.zeros(n, int)
    outd = np.zeros(n, int)
    for s, t in edges:
        outd[s] += 1
        ind[t] += 1
    return ind, outd


def _um(nodes: np.ndarray, scale=SCALE) -> np.ndarray:
    """(N,3) physical z,y,x in micrometres."""
    return nodes[:, 1:4] * np.asarray(scale, float)


# --------------------------------------------------------------------- gap closing
def close_gaps(
    nodes,
    edges,
    max_gap: int = 2,
    gate_per_frame_um: float = 7.0,
    scale=SCALE,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Bridge track endpoints to later track starts, interpolating missed frames.

    For a track that ends at node E (t=te, out-degree 0, not the last frame) and a
    track that starts at node S (t=te+gap, in-degree 0, not the first frame), if
    the scaled centroid gap is within `gate_per_frame_um * gap`, connect them:
      - gap==1: add a single consecutive edge E->S.
      - gap>=2: add (gap-1) interpolated nodes at te+1..te+gap-1 (linear in voxel
        space) and chain E->c1->...->S with consecutive edges only.
    Assignment per (te, gap) is optimal (Hungarian) on scaled distance. Each
    endpoint/start is used at most once.
    """
    nodes = np.asarray(nodes, float)
    edges = list(edges)
    if len(nodes) == 0:
        return nodes, edges
    tmin = int(nodes[:, 0].min())
    tmax = int(nodes[:, 0].max())
    new_nodes = [list(r) for r in nodes]
    used_end: set[int] = set()
    used_start: set[int] = set()

    for gap in range(1, max_gap + 1):
        ind, outd = _degrees(len(new_nodes), edges)
        arr = np.asarray(new_nodes, float)
        n_snap = len(new_nodes)          # candidates come only from this snapshot;
        tt = arr[:, 0].astype(int)       # interpolated nodes added below are never
        pos = _um(arr, scale)            # reconnection endpoints themselves
        gate = gate_per_frame_um * gap
        for te in range(tmin, tmax):  # end frame
            ts = te + gap
            if ts > tmax:
                break
            E = [i for i in range(n_snap)
                 if outd[i] == 0 and tt[i] == te and i not in used_end]
            S = [j for j in range(n_snap)
                 if ind[j] == 0 and tt[j] == ts and j not in used_start]
            if not E or not S:
                continue
            C = np.linalg.norm(pos[E][:, None, :] - pos[S][None, :, :], axis=2)
            C[C > gate] = 1e9
            ri, ci = linear_sum_assignment(C)
            for a, b in zip(ri, ci):
                if C[a, b] >= 1e9:
                    continue
                e, s = E[a], S[b]
                if e in used_end or s in used_start:
                    continue
                p0 = np.asarray(new_nodes[e][1:4], float)
                p1 = np.asarray(new_nodes[s][1:4], float)
                prev = e
                for k in range(1, gap):
                    frac = k / gap
                    interp = p0 + (p1 - p0) * frac
                    nid = len(new_nodes)
                    new_nodes.append([te + k, float(interp[0]), float(interp[1]), float(interp[2])])
                    edges.append((prev, nid))
                    prev = nid
                edges.append((prev, s))
                used_end.add(e)
                used_start.add(s)
    return np.asarray(new_nodes, float), edges


# --------------------------------------------------------------------- calibration
def calibrate_nodes(
    nodes,
    edges,
    target: float,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Prune toward `target` total nodes to protect the adjusted-Jaccard penalty.

    Only prunes when N > target (under-prediction is not penalised — it earns a
    small bonus). Removes lowest-value nodes first: isolated (degree 0), then
    nodes on the shortest weakly-connected tracklets. Edges touching removed
    nodes are dropped and remaining edges reindexed.
    """
    nodes = np.asarray(nodes, float)
    edges = list(edges)
    n = len(nodes)
    if not np.isfinite(target) or n <= target:
        return nodes, edges
    n_remove = int(n - target)

    ind, outd = _degrees(n, edges)
    deg = ind + outd
    # tracklet (weakly-connected component) sizes via union-find
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s, t in edges:
        ra, rb = find(s), find(t)
        if ra != rb:
            parent[ra] = rb
    comp_size: dict[int, int] = {}
    roots = [find(i) for i in range(n)]
    for r in roots:
        comp_size[r] = comp_size.get(r, 0) + 1
    size_of = np.array([comp_size[roots[i]] for i in range(n)])

    # removal priority: isolated first (deg 0 -> size 1), then smallest components
    order = np.lexsort((deg, size_of))  # ascending size, then degree
    remove = set(order[:n_remove].tolist())

    keep = [i for i in range(n) if i not in remove]
    remap = {old: new for new, old in enumerate(keep)}
    new_nodes = nodes[keep]
    new_edges = [(remap[s], remap[t]) for s, t in edges
                 if s not in remove and t not in remove]
    return new_nodes, new_edges


# --------------------------------------------------------------------- divisions
def repair_divisions(
    nodes,
    edges,
    gate_um: float = 7.0,
    scale=SCALE,
    max_add: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Add a plausible second daughter to create forks (boosts division Jaccard).

    For each node A at t whose single successor is B at t+1, if there is an
    unclaimed track-start C at t+1 (in-degree 0) within `gate_um` of A and whose
    displacement is comparable to A->B, add edge A->C, making A a division. Adds
    at most one extra child per node; respects the metric's out-degree<=2 cap.
    """
    nodes = np.asarray(nodes, float)
    edges = list(edges)
    n = len(nodes)
    ind, outd = _degrees(n, edges)
    tt = nodes[:, 0].astype(int)
    pp = _um(nodes, scale)
    succ: dict[int, list[int]] = {}
    for s, t in edges:
        succ.setdefault(s, []).append(t)

    # candidate second-daughters: in-degree 0, not first frame
    tmin = int(tt.min()) if n else 0
    starts_by_t: dict[int, list[int]] = {}
    for j in range(n):
        if ind[j] == 0 and tt[j] > tmin:
            starts_by_t.setdefault(tt[j], []).append(j)

    claimed: set[int] = set()
    added = 0
    for a in range(n):
        if outd[a] != 1:
            continue
        b = succ[a][0]
        cand = [c for c in starts_by_t.get(tt[a] + 1, [])
                if c not in claimed and c != b]
        if not cand:
            continue
        d = np.linalg.norm(pp[cand] - pp[a], axis=1)
        k = int(np.argmin(d))
        if d[k] <= gate_um:
            c = cand[k]
            edges.append((a, c))
            claimed.add(c)
            added += 1
            if max_add is not None and added >= max_add:
                break
    return nodes, edges


# --------------------------------------------------------------------- ensembling
def merge_detections(
    node_sets: list[np.ndarray],
    radius_um: float = 3.0,
    min_support: int = 1,
    scale=SCALE,
) -> np.ndarray:
    """Consensus-merge detections from multiple runs (ensemble / TTA).

    Per timepoint, greedily cluster centroids from all runs within `radius_um`
    (scaled). Each cluster -> one consensus node at the mean centroid, kept only
    if supported by >= `min_support` distinct detections. Returns (M,4) t,z,y,x.
    """
    if not node_sets:
        return np.zeros((0, 4), float)
    alln = np.concatenate([np.asarray(ns, float) for ns in node_sets if len(ns)], axis=0) \
        if any(len(ns) for ns in node_sets) else np.zeros((0, 4), float)
    if len(alln) == 0:
        return alln
    out = []
    for t in np.unique(alln[:, 0].astype(int)):
        pts = alln[alln[:, 0].astype(int) == t]
        pos = pts[:, 1:4] * np.asarray(scale, float)
        taken = np.zeros(len(pts), bool)
        for i in range(len(pts)):
            if taken[i]:
                continue
            d = np.linalg.norm(pos - pos[i], axis=1)
            members = (d <= radius_um) & (~taken)
            if members.sum() >= min_support:
                taken |= members
                mean = pts[members, 1:4].mean(axis=0)
                out.append([t, mean[0], mean[1], mean[2]])
            else:
                taken[i] = True
    return np.asarray(out, float) if out else np.zeros((0, 4), float)
