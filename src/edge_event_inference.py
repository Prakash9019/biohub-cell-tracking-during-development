"""Inference adapter from rich candidate stores to learned graph utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.edge_event_model import EdgeEventTransformer
from src.edge_event_records import (
    build_edge_event_arrays,
    division_pair_features,
    source_preserving_chunks,
)
from src.temporal_candidates import TemporalCandidateStore


@torch.no_grad()
def score_candidate_store(
    store: TemporalCandidateStore,
    baseline_pairs: Sequence[tuple[int, int]],
    checkpoints: Sequence[str | Path],
    *,
    device: str | torch.device | None = None,
    max_tokens: int = 64,
    max_pair_children: int = 5,
) -> tuple[np.ndarray, dict[tuple[int, int, int], float]]:
    """Ensemble embryo-fold models and emit edge and atomic-division logits."""
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    store.validate()
    target_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    models: list[tuple[EdgeEventTransformer, np.ndarray, np.ndarray, float, float]] = []
    for checkpoint in checkpoints:
        model, metadata = EdgeEventTransformer.load_checkpoint(
            checkpoint, map_location=target_device,
        )
        model.to(target_device).eval()
        mean = np.asarray(metadata["scalar_mean"], dtype=np.float32)
        scale = np.asarray(metadata["scalar_scale"], dtype=np.float32)
        residual_scale = float(metadata.get("residual_scale", 0.25))
        temperature = float(metadata.get("temperature", 1.0))
        models.append((model, mean, scale, residual_scale, temperature))

    arrays = build_edge_event_arrays(
        node_ids=store.node_ids,
        frames=store.frames,
        coords_um=store.coords_um,
        embeddings=store.embeddings,
        edge_source_ids=store.edge_source_ids,
        edge_target_ids=store.edge_target_ids,
        fused_prob=store.fused_prob,
        forward_prob=store.forward_prob,
        reverse_prob=store.reverse_prob,
        target_rank=store.target_rank,
        source_rank=store.source_rank,
        distance_um=store.distance_um,
        baseline_pairs=baseline_pairs,
    )
    frame_by_id = {
        int(node_id): int(frame)
        for node_id, frame in zip(store.node_ids, store.frames, strict=True)
    }
    by_frame: dict[int, list[int]] = {}
    for index, source in enumerate(store.edge_source_ids):
        by_frame.setdefault(frame_by_id[int(source)], []).append(index)
    edge_scores = np.full(len(store.edge_source_ids), -np.inf, dtype=np.float32)
    division_sum: dict[tuple[int, int, int], float] = {}
    division_count: dict[tuple[int, int, int], int] = {}

    for indices in by_frame.values():
        indices.sort(key=lambda index: (
            float(arrays.starts_um[index, 2]),
            float(arrays.starts_um[index, 1]),
            int(store.edge_source_ids[index]),
            -float(store.fused_prob[index]),
        ))
        for take in source_preserving_chunks(indices, store.edge_source_ids, max_tokens):
            temporal = torch.from_numpy(arrays.temporal_embeddings[take]).to(target_device)[None]
            temporal_mask = torch.from_numpy(arrays.temporal_mask[take]).to(target_device)[None]
            starts = torch.from_numpy(arrays.starts_um[take]).to(target_device)[None]
            ends = torch.from_numpy(arrays.ends_um[take]).to(target_device)[None]
            edge_mask = torch.ones((1, len(take)), dtype=torch.bool, device=target_device)
            model_outputs: list[
                tuple[EdgeEventTransformer, torch.Tensor, torch.Tensor, float]
            ] = []
            for model, mean, scale, residual_scale, temperature in models:
                scalar = torch.from_numpy(
                    (arrays.scalar_features[take] - mean) / scale
                ).to(target_device)[None]
                with torch.autocast(
                    device_type=target_device.type, enabled=target_device.type == "cuda"
                ):
                    output = model(temporal, temporal_mask, scalar, starts, ends, edge_mask)
                model_outputs.append((
                    model,
                    output["encoded_edges"],
                    (
                        torch.from_numpy(arrays.scalar_features[take, 0]).to(target_device)
                        + residual_scale * torch.tanh(
                            output["continuation_logits"][0].float()
                        )
                    ) / temperature,
                    temperature,
                ))
            ensemble_edge = torch.stack([item[2] for item in model_outputs]).mean(0)
            edge_scores[take] = ensemble_edge.cpu().numpy()

            local_by_source: dict[int, list[int]] = {}
            for local, global_index in enumerate(take):
                local_by_source.setdefault(
                    int(store.edge_source_ids[global_index]), []
                ).append(local)
            pair_indices: list[tuple[int, int]] = []
            pair_features: list[np.ndarray] = []
            pair_keys: list[tuple[int, int, int]] = []
            for source, local_indices in local_by_source.items():
                ranked = sorted(
                    local_indices,
                    key=lambda local: float(ensemble_edge[local]),
                    reverse=True,
                )[:max_pair_children]
                for first_position, first in enumerate(ranked):
                    for second in ranked[first_position + 1 :]:
                        global_first, global_second = int(take[first]), int(take[second])
                        child_a, child_b = sorted((
                            int(store.edge_target_ids[global_first]),
                            int(store.edge_target_ids[global_second]),
                        ))
                        pair_indices.append((first, second))
                        pair_keys.append((source, child_a, child_b))
                        pair_features.append(division_pair_features(
                            arrays.starts_um[global_first],
                            arrays.ends_um[global_first],
                            arrays.ends_um[global_second],
                            float(arrays.scalar_features[global_first, 0]),
                            float(arrays.scalar_features[global_second, 0]),
                        ))
            if not pair_indices:
                continue
            pair_index_tensor = torch.tensor(
                pair_indices, dtype=torch.long, device=target_device,
            )[None]
            pair_feature_tensor = torch.from_numpy(
                np.asarray(pair_features, dtype=np.float32)
            ).to(target_device)[None]
            pair_model_scores = []
            for model, encoded, _edge_logits, _temperature in model_outputs:
                with torch.autocast(
                    device_type=target_device.type, enabled=target_device.type == "cuda"
                ):
                    score = model.score_divisions(
                        encoded, pair_index_tensor, pair_feature_tensor,
                    )[0].float()
                pair_model_scores.append(score)
            pair_scores = torch.stack(pair_model_scores).mean(0).cpu().numpy()
            for key, score in zip(pair_keys, pair_scores, strict=True):
                division_sum[key] = division_sum.get(key, 0.0) + float(score)
                division_count[key] = division_count.get(key, 0) + 1

    if not np.all(np.isfinite(edge_scores)):
        raise RuntimeError("not every candidate received a learned score")
    division_scores = {
        key: value / division_count[key] for key, value in division_sum.items()
    }
    return edge_scores, division_scores
