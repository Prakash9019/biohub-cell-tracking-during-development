"""Attach DeepCenter nodes to the preserved TemporalUNet candidate graph."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree
import torch
import zarr

from src.temporal_candidates import TemporalCandidateStore


VOXEL_SCALE_UM = np.asarray((1.625, 0.40625, 0.40625), dtype=np.float32)


@dataclass(frozen=True)
class UnionNodes:
    node_ids: np.ndarray
    frames: np.ndarray
    coords_zyx: np.ndarray
    coords_um: np.ndarray
    detector_score: np.ndarray
    second_ids: frozenset[int]
    original_count: int


def filter_temporal_store_nodes(
    temporal: TemporalCandidateStore,
    allowed_node_ids: set[int],
) -> TemporalCandidateStore:
    """Keep only authoritative graph nodes and candidates between them."""
    allowed = {int(value) for value in allowed_node_ids}
    available = {int(value) for value in temporal.node_ids}
    missing = allowed.difference(available)
    if missing:
        raise ValueError(f"temporal store is missing {len(missing)} validated graph nodes")
    node_mask = np.isin(temporal.node_ids, np.asarray(sorted(allowed), dtype=np.int64))
    edge_mask = np.isin(
        temporal.edge_source_ids, np.asarray(sorted(allowed), dtype=np.int64),
    ) & np.isin(
        temporal.edge_target_ids, np.asarray(sorted(allowed), dtype=np.int64),
    )
    filtered = TemporalCandidateStore(
        node_ids=temporal.node_ids[node_mask],
        frames=temporal.frames[node_mask],
        coords_um=temporal.coords_um[node_mask],
        detector_score=temporal.detector_score[node_mask],
        embeddings=temporal.embeddings[node_mask],
        edge_source_ids=temporal.edge_source_ids[edge_mask],
        edge_target_ids=temporal.edge_target_ids[edge_mask],
        forward_prob=temporal.forward_prob[edge_mask],
        reverse_prob=temporal.reverse_prob[edge_mask],
        fused_prob=temporal.fused_prob[edge_mask],
        target_rank=temporal.target_rank[edge_mask],
        source_rank=temporal.source_rank[edge_mask],
        distance_um=temporal.distance_um[edge_mask],
    )
    filtered.validate()
    actual = {int(value) for value in filtered.node_ids}
    if actual != allowed:
        raise AssertionError("filtered Temporal store does not equal the validated node allowlist")
    return filtered


def merge_proposal_nodes(
    temporal: TemporalCandidateStore,
    proposal_path: str | Path,
) -> UnionNodes:
    """Append all fixed-threshold proposals with collision-free node ids."""
    with np.load(Path(proposal_path), allow_pickle=False) as data:
        proposal_frames = np.asarray(data["frames"], dtype=np.int32)
        proposal_coords = np.asarray(data["coords_zyx"], dtype=np.float32)
        proposal_scores = np.asarray(data["confidence"], dtype=np.float32)
    first_id = int(np.max(temporal.node_ids, initial=-1)) + 1
    proposal_ids = np.arange(
        first_id, first_id + len(proposal_frames), dtype=np.int64,
    )
    temporal_coords_um = np.asarray(temporal.coords_um, dtype=np.float32)
    temporal_coords = temporal_coords_um / VOXEL_SCALE_UM
    node_ids = np.concatenate((temporal.node_ids.astype(np.int64), proposal_ids))
    frames = np.concatenate((temporal.frames.astype(np.int32), proposal_frames))
    coords_zyx = np.concatenate((temporal_coords, proposal_coords)).astype(np.float32)
    scores = np.concatenate((
        temporal.detector_score.astype(np.float32), proposal_scores,
    ))
    return UnionNodes(
        node_ids=node_ids,
        frames=frames,
        coords_zyx=coords_zyx,
        coords_um=(coords_zyx * VOXEL_SCALE_UM).astype(np.float32),
        detector_score=scores,
        second_ids=frozenset(map(int, proposal_ids)),
        original_count=len(temporal.node_ids),
    )


def spatial_topk_second_pairs(nodes: UnionNodes, k: int = 8) -> set[tuple[int, int]]:
    """Match the detector audit's bidirectional spatial K union."""
    pairs: set[tuple[int, int]] = set()
    for frame in range(int(nodes.frames.min(initial=0)), int(nodes.frames.max(initial=0))):
        source_mask = nodes.frames == frame
        target_mask = nodes.frames == frame + 1
        source_ids, target_ids = nodes.node_ids[source_mask], nodes.node_ids[target_mask]
        source_coords, target_coords = nodes.coords_um[source_mask], nodes.coords_um[target_mask]
        if not len(source_ids) or not len(target_ids):
            continue
        source_index = np.asarray(
            cKDTree(source_coords).query(target_coords, k=min(k, len(source_ids)))[1]
        ).reshape(len(target_ids), -1)
        target_index = np.asarray(
            cKDTree(target_coords).query(source_coords, k=min(k, len(target_ids)))[1]
        ).reshape(len(source_ids), -1)
        for target_pos, candidates in enumerate(source_index):
            target_id = int(target_ids[target_pos])
            for source_pos in candidates:
                source_id = int(source_ids[int(source_pos)])
                if source_id in nodes.second_ids or target_id in nodes.second_ids:
                    pairs.add((source_id, target_id))
        for source_pos, candidates in enumerate(target_index):
            source_id = int(source_ids[source_pos])
            for target_pos in candidates:
                target_id = int(target_ids[int(target_pos)])
                if source_id in nodes.second_ids or target_id in nodes.second_ids:
                    pairs.add((source_id, target_id))
    return pairs


def load_temporal_runtime(
    local_repo: str | Path,
    weights_path: str | Path,
    device: torch.device,
) -> tuple[Any, tuple[int, ...], Any, Any]:
    """Load the exact production TemporalUNet and its inference helpers."""
    repo = Path(local_repo).resolve()
    for path in (repo / "src", repo / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from biohub_tracking.io import open_dataset
    from predict_unet_transformer import _load_frame, load_model
    from train_unet_transformer import extract_pos_features

    model, _window_size, downsample = load_model(Path(weights_path), device)
    if not hasattr(model.transformer, "last_node_embeddings"):
        # The attribute is populated on the first forward pass.
        model.transformer.last_node_embeddings = None
    return model, tuple(downsample), open_dataset, (_load_frame, extract_pos_features)


@torch.inference_mode()
def build_temporal_union_store(
    temporal: TemporalCandidateStore,
    nodes: UnionNodes,
    requested_pairs: Sequence[tuple[int, int]],
    *,
    dataset_path: str | Path,
    model: Any,
    downsample: tuple[int, ...],
    open_dataset: Any,
    load_frame: Any,
    extract_pos_features: Any,
    device: torch.device,
    reverse_weight: float = 0.30,
) -> TemporalCandidateStore:
    """Score only new K8 pairs while retaining the frozen temporal cache."""
    requested = set((int(source), int(target)) for source, target in requested_pairs)
    existing_pairs = set(zip(
        map(int, temporal.edge_source_ids), map(int, temporal.edge_target_ids), strict=True,
    ))
    requested.difference_update(existing_pairs)
    frame_by_id = {
        int(node): int(frame)
        for node, frame in zip(nodes.node_ids, nodes.frames, strict=True)
    }
    requested_by_frame: dict[int, set[tuple[int, int]]] = {}
    for source, target in requested:
        source_frame = frame_by_id.get(source)
        if source_frame is None or frame_by_id.get(target) != source_frame + 1:
            continue
        requested_by_frame.setdefault(source_frame, set()).add((source, target))

    ds = open_dataset(
        Path(dataset_path), normalize=False, load_image=False, downsample=downsample,
    )
    raw = zarr.open_group(str(ds.zarr_path), mode="r")["0"]
    q_low, q_high = float(ds.quantiles["0.001"]), float(ds.quantiles["0.999"])
    target_shape = list(ds.image_shape[1:])
    ds_arr = np.asarray(downsample, dtype=np.float32)
    ds_tensor = torch.from_numpy(ds_arr).to(device)
    image_shape = (2,) + tuple(target_shape)

    embeddings = np.zeros((len(nodes.node_ids), temporal.embeddings.shape[1]), dtype=np.float16)
    embeddings[:nodes.original_count] = np.asarray(temporal.embeddings, dtype=np.float16)
    id_to_offset = {int(node): index for index, node in enumerate(nodes.node_ids)}
    embedded_new: set[int] = set()
    additions: list[tuple[int, int, float, float, float, int, int, float]] = []

    for frame in range(ds.image_shape[0] - 1):
        source_offsets = np.flatnonzero(nodes.frames == frame)
        target_offsets = np.flatnonzero(nodes.frames == frame + 1)
        if not len(source_offsets) or not len(target_offsets):
            continue
        imgs = torch.stack([
            load_frame(raw, frame, target_shape, downsample),
            load_frame(raw, frame + 1, target_shape, downsample),
        ])
        imgs = ((imgs - q_low) / (q_high - q_low + 1e-6)).clamp(0.0)
        unet_out, _detector_logits = model.encode(imgs.unsqueeze(0).to(device))

        source_coords = nodes.coords_zyx[source_offsets] / ds_arr
        target_coords = nodes.coords_zyx[target_offsets] / ds_arr
        source_tensor = torch.from_numpy(source_coords).to(device)[None]
        target_tensor = torch.from_numpy(target_coords).to(device)[None]
        source_mask = torch.ones((1, len(source_offsets)), dtype=torch.bool, device=device)
        target_mask = torch.ones((1, len(target_offsets)), dtype=torch.bool, device=device)
        source_relative = np.column_stack((
            np.zeros(len(source_offsets), dtype=np.float32), source_coords,
        ))
        target_relative = np.column_stack((
            np.ones(len(target_offsets), dtype=np.float32), target_coords,
        ))
        source_pos = torch.from_numpy(
            extract_pos_features(source_relative, image_shape),
        ).to(device)[None]
        target_pos = torch.from_numpy(
            extract_pos_features(target_relative, image_shape),
        ).to(device)[None]
        source_features = model._index_features(unet_out[:, 0], source_tensor, source_mask)
        target_features = model._index_features(unet_out[:, 1], target_tensor, target_mask)
        forward_logits = model.predict_edges(
            source_features, target_features,
            source_tensor * ds_tensor, target_tensor * ds_tensor,
            source_pos, target_pos, source_mask, target_mask,
        )[0]
        source_embedding, target_embedding = model.transformer.last_node_embeddings
        source_embedding = source_embedding[0].cpu().numpy().astype(np.float16)
        target_embedding = target_embedding[0].cpu().numpy().astype(np.float16)
        for local, offset in enumerate(source_offsets):
            node_id = int(nodes.node_ids[offset])
            if node_id in nodes.second_ids and node_id not in embedded_new:
                embeddings[offset] = source_embedding[local]
                embedded_new.add(node_id)
        for local, offset in enumerate(target_offsets):
            node_id = int(nodes.node_ids[offset])
            if node_id in nodes.second_ids and node_id not in embedded_new:
                embeddings[offset] = target_embedding[local]
                embedded_new.add(node_id)

        reverse_logits = model.predict_edges(
            target_features, source_features,
            target_tensor * ds_tensor, source_tensor * ds_tensor,
            target_pos, source_pos, target_mask, source_mask,
        )[0]
        forward = torch.softmax(forward_logits, dim=0).cpu().numpy().astype(np.float32)
        reverse = torch.softmax(reverse_logits, dim=0).T.cpu().numpy().astype(np.float32)
        fused = 1.0 / (
            (1.0 - reverse_weight) / np.clip(forward, 1e-8, 1.0)
            + reverse_weight / np.clip(reverse, 1e-8, 1.0)
        )
        target_order = np.argsort(-fused, axis=0, kind="stable")
        source_order = np.argsort(-fused, axis=1, kind="stable")
        target_rank = np.empty(fused.shape, dtype=np.int16)
        source_rank = np.empty(fused.shape, dtype=np.int16)
        target_rank[target_order, np.arange(fused.shape[1])] = np.arange(
            fused.shape[0], dtype=np.int16,
        )[:, None]
        source_rank[np.arange(fused.shape[0])[:, None], source_order] = np.arange(
            fused.shape[1], dtype=np.int16,
        )[None, :]
        source_local = {int(nodes.node_ids[offset]): local for local, offset in enumerate(source_offsets)}
        target_local = {int(nodes.node_ids[offset]): local for local, offset in enumerate(target_offsets)}
        for source, target in requested_by_frame.get(frame, ()):
            source_index, target_index = source_local[source], target_local[target]
            distance = float(np.linalg.norm(
                nodes.coords_um[id_to_offset[source]] - nodes.coords_um[id_to_offset[target]],
            ))
            additions.append((
                source, target,
                float(forward[source_index, target_index]),
                float(reverse[source_index, target_index]),
                float(fused[source_index, target_index]),
                int(target_rank[source_index, target_index]),
                int(source_rank[source_index, target_index]),
                distance,
            ))
        del unet_out, forward_logits, reverse_logits

    missing_embeddings = nodes.second_ids.difference(embedded_new)
    if missing_embeddings:
        raise RuntimeError(f"missing embeddings for {len(missing_embeddings)} DeepCenter nodes")
    if len(additions) != len(requested):
        raise RuntimeError(f"scored {len(additions)} of {len(requested)} requested union pairs")

    columns = list(zip(*additions, strict=True)) if additions else [()] * 8
    store = TemporalCandidateStore(
        node_ids=nodes.node_ids,
        frames=nodes.frames,
        coords_um=nodes.coords_um,
        detector_score=nodes.detector_score,
        embeddings=embeddings,
        edge_source_ids=np.concatenate((temporal.edge_source_ids, np.asarray(columns[0], np.int64))),
        edge_target_ids=np.concatenate((temporal.edge_target_ids, np.asarray(columns[1], np.int64))),
        forward_prob=np.concatenate((temporal.forward_prob, np.asarray(columns[2], np.float32))),
        reverse_prob=np.concatenate((temporal.reverse_prob, np.asarray(columns[3], np.float32))),
        fused_prob=np.concatenate((temporal.fused_prob, np.asarray(columns[4], np.float32))),
        target_rank=np.concatenate((temporal.target_rank, np.asarray(columns[5], np.int16))),
        source_rank=np.concatenate((temporal.source_rank, np.asarray(columns[6], np.int16))),
        distance_um=np.concatenate((temporal.distance_um, np.asarray(columns[7], np.float32))),
    )
    store.validate()
    return store
