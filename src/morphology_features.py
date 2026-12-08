"""Local 3D image descriptors used by the division-parent prior."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage

from src.division_morphology import DivisionMorphologyModel


VOXEL_SCALE_UM = np.asarray([1.625, 0.40625, 0.40625], dtype=np.float32)
HALF_VOX = np.maximum(np.round(3.5 / VOXEL_SCALE_UM).astype(int), 1)


def patch_features(frame: np.ndarray, zyx: np.ndarray, norm: float) -> dict[str, float]:
    lo = np.maximum(np.rint(zyx).astype(int) - HALF_VOX, 0)
    hi = np.minimum(np.rint(zyx).astype(int) + HALF_VOX + 1, frame.shape)
    cube = frame[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    cube /= max(float(norm), 1e-6)
    if not cube.size:
        return {}
    flat = cube.ravel()
    bg = float(np.percentile(flat, 20))
    peak = float(flat.max())
    mean = float(flat.mean())
    mask = cube >= bg + 0.5 * (peak - bg)
    labels, count = ndimage.label(mask)
    if count > 1:
        centre = tuple(size // 2 for size in cube.shape)
        own = int(labels[centre])
        if own == 0:
            centres = ndimage.center_of_mass(mask, labels, range(1, count + 1))
            own = 1 + int(np.argmin([
                sum((a - b) ** 2 for a, b in zip(item, centre, strict=True))
                for item in centres
            ]))
        mask = labels == own
    n_fg = int(mask.sum())
    result = {
        "i_peak": peak,
        "i_mean": mean,
        "i_bg": bg,
        "contrast": peak - bg,
        "fg_vox": float(n_fg),
    }
    if n_fg < 4:
        return result
    indices = np.argwhere(mask).astype(np.float32)
    weights = cube[mask].astype(np.float32)
    weights = weights - weights.min() + 1e-6
    centre = (indices * weights[:, None]).sum(0) / weights.sum()
    offsets = (indices - centre) * VOXEL_SCALE_UM
    covariance = (offsets * weights[:, None]).T @ offsets / weights.sum()
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    extents = np.sqrt(np.clip(eigenvalues, 1e-6, None))
    projection = offsets @ eigenvectors[:, -1]
    profile = weights[np.argsort(projection)]
    bimodal = 0.0
    if profile.size >= 9:
        width = max(profile.size // 9, 1)
        smooth = np.convolve(profile, np.ones(width) / width, mode="valid")
        middle = smooth.size // 2
        low_peak = float(smooth[:max(middle - 1, 1)].max())
        high_peak = float(smooth[middle + 1:].max()) if smooth.size > middle + 1 else low_peak
        dip = float(smooth[max(middle - 1, 0):middle + 2].min())
        bimodal = (min(low_peak, high_peak) - dip) / (max(low_peak, high_peak) + 1e-6)
    result.update({
        "fg_um3": n_fg * float(np.prod(VOXEL_SCALE_UM)),
        "ext_major": float(extents[2]),
        "ext_minor": float(extents[0]),
        "elong": float(extents[2] / extents[0]),
        "aniso": float(extents[2] / (extents[1] + 1e-6)),
        "bimodal": float(bimodal),
        "fg_frac": n_fg / cube.size,
    })
    return result


def score_parent_nodes(
    nodes: Mapping[int, Mapping[str, object]],
    parent_ids: Sequence[int],
    frame_reader: Callable[[int], np.ndarray | None],
    norm: float,
    model: DivisionMorphologyModel,
) -> dict[int, float]:
    """Return model/rank blended evidence in [0, 1] for candidate parents."""
    features: list[dict[str, float]] = []
    valid_ids: list[int] = []
    frames: list[int] = []
    for node_id in parent_ids:
        node = nodes.get(int(node_id))
        if node is None:
            continue
        t = int(node["t"])
        current, previous, following = frame_reader(t), frame_reader(t - 1), frame_reader(t + 1)
        if current is None:
            continue
        zyx = np.asarray([node["z"], node["y"], node["x"]], dtype=np.float32)
        row = patch_features(current, zyx, norm)
        if not row:
            continue
        for tag, frame in (("prev", previous), ("next", following)):
            if frame is None:
                continue
            other = patch_features(frame, zyx, norm)
            row[f"d_peak_{tag}"] = row.get("i_peak", np.nan) - other.get("i_peak", np.nan)
            row[f"d_mean_{tag}"] = row.get("i_mean", np.nan) - other.get("i_mean", np.nan)
            if other.get("fg_vox", 0.0):
                row[f"r_fg_{tag}"] = row.get("fg_vox", np.nan) / other["fg_vox"]
            if "elong" in row and "elong" in other:
                row[f"d_elong_{tag}"] = row["elong"] - other["elong"]
        valid_ids.append(int(node_id))
        frames.append(t)
        features.append(row)
    if not features:
        return {}
    probabilities = model.predict_proba(features)
    rank_score = np.zeros(len(features), dtype=np.float64)
    by_frame: dict[int, list[int]] = {}
    for index, frame in enumerate(frames):
        by_frame.setdefault(frame, []).append(index)
    for indices in by_frame.values():
        ordered = sorted(indices, key=lambda index: probabilities[index])
        denominator = max(len(ordered) - 1, 1)
        for rank, index in enumerate(ordered):
            rank_score[index] = rank / denominator if len(ordered) > 1 else 0.5
    evidence = np.clip(0.6 * probabilities + 0.4 * rank_score, 0.0, 1.0)
    return {node_id: float(evidence[index]) for index, node_id in enumerate(valid_ids)}
