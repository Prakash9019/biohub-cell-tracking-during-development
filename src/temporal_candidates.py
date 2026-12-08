"""Lossless, compact interchange for temporal association candidates.

The production predictor currently throws away all but above-threshold edges.
This module keeps a sparse top-k union in memory while preserving the full
learned node embedding needed by downstream association models.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def harmonic_fusion(
    forward_prob: np.ndarray,
    reverse_prob: np.ndarray,
    reverse_weight: float = 0.30,
) -> np.ndarray:
    """Fuse aligned source-by-target probabilities conservatively.

    A candidate must receive support in both temporal directions to retain a
    high value. Inputs are clipped only for numerical stability.
    """
    if forward_prob.shape != reverse_prob.shape:
        raise ValueError("forward and reverse probability matrices must align")
    if not 0.0 <= reverse_weight <= 1.0:
        raise ValueError("reverse_weight must be in [0, 1]")
    fwd = np.clip(np.asarray(forward_prob, dtype=np.float64), 1e-8, 1.0)
    rev = np.clip(np.asarray(reverse_prob, dtype=np.float64), 1e-8, 1.0)
    return 1.0 / ((1.0 - reverse_weight) / fwd + reverse_weight / rev)


@dataclass(frozen=True)
class CandidateBatch:
    """Sparse candidates for one consecutive frame pair."""

    source_ids: np.ndarray
    target_ids: np.ndarray
    forward_prob: np.ndarray
    reverse_prob: np.ndarray
    fused_prob: np.ndarray
    target_rank: np.ndarray
    source_rank: np.ndarray
    distance_um: np.ndarray

    def __len__(self) -> int:
        return int(self.source_ids.size)


def select_topk_union(
    source_ids: np.ndarray,
    target_ids: np.ndarray,
    source_coords_um: np.ndarray,
    target_coords_um: np.ndarray,
    forward_prob: np.ndarray,
    reverse_prob: np.ndarray,
    *,
    top_k_target: int = 8,
    top_k_source: int = 4,
    max_distance_um: float = 15.0,
    reverse_weight: float = 0.30,
) -> CandidateBatch:
    """Keep the union of child-centric and parent-centric top-k candidates.

    Child-centric top-k protects ordinary continuation recall. Parent-centric
    top-k is equally important: it prevents a plausible second daughter from
    disappearing merely because several parents compete for that child.
    """
    source_ids = np.asarray(source_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    source_coords_um = np.asarray(source_coords_um, dtype=np.float32)
    target_coords_um = np.asarray(target_coords_um, dtype=np.float32)
    shape = (source_ids.size, target_ids.size)
    if forward_prob.shape != shape or reverse_prob.shape != shape:
        raise ValueError(f"probability matrices must have shape {shape}")
    if source_coords_um.shape != (shape[0], 3) or target_coords_um.shape != (shape[1], 3):
        raise ValueError("coordinates must be shaped (n, 3)")
    if top_k_target < 1 or top_k_source < 1:
        raise ValueError("top-k values must be positive")

    fused = harmonic_fusion(forward_prob, reverse_prob, reverse_weight)
    if not fused.size:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        empty_r = np.empty(0, dtype=np.int16)
        return CandidateBatch(empty_i, empty_i, empty_f, empty_f, empty_f, empty_r, empty_r, empty_f)

    target_order = np.argsort(-fused, axis=0, kind="stable")
    source_order = np.argsort(-fused, axis=1, kind="stable")
    target_ranks = np.empty(shape, dtype=np.int32)
    source_ranks = np.empty(shape, dtype=np.int32)
    target_ranks[target_order, np.arange(shape[1])] = np.arange(shape[0])[:, None]
    source_ranks[np.arange(shape[0])[:, None], source_order] = np.arange(shape[1])[None, :]

    keep = (target_ranks < min(top_k_target, shape[0])) | (
        source_ranks < min(top_k_source, shape[1])
    )
    src_idx, tgt_idx = np.nonzero(keep)
    distance = np.linalg.norm(source_coords_um[src_idx] - target_coords_um[tgt_idx], axis=1)
    within = distance <= float(max_distance_um)
    src_idx, tgt_idx, distance = src_idx[within], tgt_idx[within], distance[within]

    return CandidateBatch(
        source_ids=source_ids[src_idx],
        target_ids=target_ids[tgt_idx],
        forward_prob=np.asarray(forward_prob[src_idx, tgt_idx], dtype=np.float32),
        reverse_prob=np.asarray(reverse_prob[src_idx, tgt_idx], dtype=np.float32),
        fused_prob=np.asarray(fused[src_idx, tgt_idx], dtype=np.float32),
        target_rank=np.asarray(target_ranks[src_idx, tgt_idx], dtype=np.int16),
        source_rank=np.asarray(source_ranks[src_idx, tgt_idx], dtype=np.int16),
        distance_um=np.asarray(distance, dtype=np.float32),
    )


@dataclass
class TemporalCandidateStore:
    """Movie-level nodes, full embeddings, and sparse temporal candidates."""

    node_ids: np.ndarray
    frames: np.ndarray
    coords_um: np.ndarray
    detector_score: np.ndarray
    embeddings: np.ndarray
    edge_source_ids: np.ndarray
    edge_target_ids: np.ndarray
    forward_prob: np.ndarray
    reverse_prob: np.ndarray
    fused_prob: np.ndarray
    target_rank: np.ndarray
    source_rank: np.ndarray
    distance_um: np.ndarray

    def validate(self) -> None:
        n = len(self.node_ids)
        e = len(self.edge_source_ids)
        if len(np.unique(self.node_ids)) != n:
            raise ValueError("node_ids must be unique")
        if self.frames.shape != (n,) or self.coords_um.shape != (n, 3):
            raise ValueError("invalid node metadata shape")
        if self.detector_score.shape != (n,) or self.embeddings.ndim != 2 or self.embeddings.shape[0] != n:
            raise ValueError("invalid detector score or embedding shape")
        edge_arrays = (
            self.edge_target_ids, self.forward_prob, self.reverse_prob, self.fused_prob,
            self.target_rank, self.source_rank, self.distance_um,
        )
        if any(len(values) != e for values in edge_arrays):
            raise ValueError("all edge arrays must have equal length")
        frame_by_id = {int(node_id): int(frame) for node_id, frame in zip(self.node_ids, self.frames)}
        for source_id, target_id in zip(self.edge_source_ids, self.edge_target_ids):
            source_frame = frame_by_id.get(int(source_id))
            target_frame = frame_by_id.get(int(target_id))
            if source_frame is None or target_frame is None:
                raise ValueError("candidate edge references an unknown node")
            if target_frame != source_frame + 1:
                raise ValueError("candidate edges must connect consecutive frames")

    def save(self, path: str | Path) -> None:
        """Write a compressed NPZ; float16 embeddings halve Kaggle storage."""
        self.validate()
        np.savez_compressed(
            Path(path),
            node_ids=np.asarray(self.node_ids, dtype=np.int64),
            frames=np.asarray(self.frames, dtype=np.int32),
            coords_um=np.asarray(self.coords_um, dtype=np.float32),
            detector_score=np.asarray(self.detector_score, dtype=np.float32),
            embeddings=np.asarray(self.embeddings, dtype=np.float16),
            edge_source_ids=np.asarray(self.edge_source_ids, dtype=np.int64),
            edge_target_ids=np.asarray(self.edge_target_ids, dtype=np.int64),
            forward_prob=np.asarray(self.forward_prob, dtype=np.float32),
            reverse_prob=np.asarray(self.reverse_prob, dtype=np.float32),
            fused_prob=np.asarray(self.fused_prob, dtype=np.float32),
            target_rank=np.asarray(self.target_rank, dtype=np.int16),
            source_rank=np.asarray(self.source_rank, dtype=np.int16),
            distance_um=np.asarray(self.distance_um, dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "TemporalCandidateStore":
        with np.load(Path(path), allow_pickle=False) as data:
            store = cls(**{name: data[name] for name in cls.__dataclass_fields__})
        store.validate()
        return store

    @classmethod
    def load_exported(
        cls, candidate_csv: str | Path, embedding_npz: str | Path,
    ) -> "TemporalCandidateStore":
        """Load the split CSV/NPZ format written by the Kaggle side channel."""
        table = np.genfromtxt(
            Path(candidate_csv), delimiter=",", names=True, dtype=None, encoding=None,
        )
        if table.shape == ():
            table = table.reshape(1)
        with np.load(Path(embedding_npz), allow_pickle=False) as data:
            node_ids = data["node_ids"]
            coords_um = data["coords_um"] if "coords_um" in data else (
                data["coords_zyx"]
                * np.asarray([1.625, 0.40625, 0.40625], dtype=np.float32)
            )
            store = cls(
                node_ids=np.asarray(node_ids, dtype=np.int64),
                frames=np.asarray(data["frames"], dtype=np.int32),
                coords_um=np.asarray(coords_um, dtype=np.float32),
                detector_score=np.ones(len(node_ids), dtype=np.float32),
                embeddings=np.asarray(data["embeddings"], dtype=np.float16),
                edge_source_ids=np.asarray(table["source_id"], dtype=np.int64),
                edge_target_ids=np.asarray(table["target_id"], dtype=np.int64),
                forward_prob=np.asarray(table["forward_prob"], dtype=np.float32),
                reverse_prob=np.asarray(table["reverse_prob"], dtype=np.float32),
                fused_prob=np.asarray(table["prob"], dtype=np.float32),
                target_rank=np.asarray(table["rank"], dtype=np.int16),
                source_rank=np.asarray(table["source_rank"], dtype=np.int16),
                distance_um=np.asarray(table["distance_um"], dtype=np.float32),
            )
        store.validate()
        return store
