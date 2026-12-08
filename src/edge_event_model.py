"""GPU-efficient HOCT-style scorer for continuation and division events."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EdgeEventConfig:
    embedding_dim: int = 128
    scalar_dim: int = 15
    hidden_dim: int = 96
    heads: int = 4
    layers: int = 2
    dropout: float = 0.05
    temporal_slots: int = 5
    division_feature_dim: int = 8


def segment_distance(starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Approximate pairwise 3D segment distance for attention bias."""
    p1, q1 = starts[:, :, None, :], ends[:, :, None, :]
    p2, q2 = starts[:, None, :, :], ends[:, None, :, :]
    d1, d2, offset = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(1e-6)
    e = (d2 * d2).sum(-1).clamp_min(1e-6)
    b = (d1 * d2).sum(-1)
    c = (d1 * offset).sum(-1)
    f = (d2 * offset).sum(-1)
    denominator = (a * e - b.square()).clamp_min(1e-6)
    along_1 = ((b * f - c * e) / denominator).clamp(0.0, 1.0)
    along_2 = ((a * f - b * c) / denominator).clamp(0.0, 1.0)
    closest_1 = p1 + along_1[..., None] * d1
    closest_2 = p2 + along_2[..., None] * d2
    interior = torch.linalg.vector_norm(closest_1 - closest_2, dim=-1)

    endpoint_distances = torch.stack((
        torch.linalg.vector_norm(p1 - p2, dim=-1),
        torch.linalg.vector_norm(p1 - q2, dim=-1),
        torch.linalg.vector_norm(q1 - p2, dim=-1),
        torch.linalg.vector_norm(q1 - q2, dim=-1),
    ))
    return torch.minimum(interior, endpoint_distances.amin(dim=0))


class GeometryAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.distance_scale = nn.Parameter(torch.zeros(heads))
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        starts_um: torch.Tensor,
        ends_um: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, edges, hidden = tokens.shape
        normalized = self.norm1(tokens)
        qkv = self.qkv(normalized).view(batch, edges, 3, self.heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.head_dim**-0.5
        distance = segment_distance(starts_um.float(), ends_um.float())
        scale = F.softplus(self.distance_scale).view(1, self.heads, 1, 1)
        scores = scores - scale * distance[:, None] / 10.0
        valid_pair = edge_mask[:, None, :, None] & edge_mask[:, None, None, :]
        scores = scores.masked_fill(~valid_pair, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        attention = torch.where(valid_pair, attention, torch.zeros_like(attention))
        mixed = torch.matmul(self.dropout(attention), value)
        mixed = mixed.transpose(1, 2).reshape(batch, edges, hidden)
        tokens = tokens + self.dropout(self.out(mixed))
        tokens = tokens + self.dropout(self.ffn(self.norm2(tokens)))
        return tokens * edge_mask[..., None]


class EdgeEventTransformer(nn.Module):
    """Five-frame edge tokens with geometry attention and an atomic fork head."""

    def __init__(self, config: EdgeEventConfig = EdgeEventConfig()) -> None:
        super().__init__()
        self.config = config
        self.embedding_projection = nn.Linear(config.embedding_dim, config.hidden_dim)
        self.temporal_position = nn.Parameter(
            torch.empty(config.temporal_slots, config.hidden_dim)
        )
        nn.init.normal_(self.temporal_position, std=0.02)
        self.scalar_projection = nn.Sequential(
            nn.LayerNorm(config.scalar_dim),
            nn.Linear(config.scalar_dim, config.hidden_dim),
            nn.GELU(),
        )
        self.gather = nn.Sequential(
            nn.Linear(config.hidden_dim * 4, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
        )
        self.blocks = nn.ModuleList([
            GeometryAttentionBlock(config.hidden_dim, config.heads, config.dropout)
            for _ in range(config.layers)
        ])
        self.continuation_head = nn.Linear(config.hidden_dim, 1)
        self.no_parent_head = nn.Linear(config.hidden_dim, 1)
        self.division_head = nn.Sequential(
            nn.Linear(config.hidden_dim * 3 + config.division_feature_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def encode_edges(
        self,
        temporal_embeddings: torch.Tensor,
        temporal_mask: torch.Tensor,
        scalar_features: torch.Tensor,
        starts_um: torch.Tensor,
        ends_um: torch.Tensor,
        edge_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if temporal_embeddings.shape[-2] != self.config.temporal_slots:
            raise ValueError("model requires exactly five temporal slots")
        if edge_mask is None:
            edge_mask = temporal_mask.any(dim=-1)
        projected = self.embedding_projection(temporal_embeddings.float())
        projected = projected + self.temporal_position.view(1, 1, *self.temporal_position.shape)
        temporal_weight = temporal_mask[..., None].to(projected.dtype)
        pooled = (projected * temporal_weight).sum(dim=-2) / temporal_weight.sum(dim=-2).clamp_min(1.0)
        source = projected[:, :, 2]
        target = projected[:, :, 3]
        scalar = self.scalar_projection(scalar_features.float())
        tokens = self.gather(torch.cat((pooled, source, target, scalar), dim=-1))
        tokens = tokens * edge_mask[..., None]
        for block in self.blocks:
            tokens = block(tokens, starts_um, ends_um, edge_mask)
        return tokens

    def forward(
        self,
        temporal_embeddings: torch.Tensor,
        temporal_mask: torch.Tensor,
        scalar_features: torch.Tensor,
        starts_um: torch.Tensor,
        ends_um: torch.Tensor,
        edge_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode_edges(
            temporal_embeddings, temporal_mask, scalar_features,
            starts_um, ends_um, edge_mask,
        )
        return {
            "encoded_edges": encoded,
            "continuation_logits": self.continuation_head(encoded).squeeze(-1),
            "no_parent_logits": self.no_parent_head(encoded).squeeze(-1),
        }

    def score_divisions(
        self,
        encoded_edges: torch.Tensor,
        pair_indices: torch.Tensor,
        pair_features: torch.Tensor,
    ) -> torch.Tensor:
        """Score `(parent, daughter_a, daughter_b)` edge-token pairs."""
        batch_index = torch.arange(encoded_edges.shape[0], device=encoded_edges.device)[:, None]
        edge_a = encoded_edges[batch_index, pair_indices[..., 0]]
        edge_b = encoded_edges[batch_index, pair_indices[..., 1]]
        pair = torch.cat((edge_a, edge_b, torch.abs(edge_a - edge_b), pair_features), dim=-1)
        return self.division_head(pair).squeeze(-1)

    def save_checkpoint(self, path: str | Path, **metadata: Any) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
            "metadata": metadata,
        }, destination)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> tuple["EdgeEventTransformer", dict[str, Any]]:
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        model = cls(EdgeEventConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        return model, dict(payload.get("metadata", {}))


def focal_binary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    alpha: float = 0.5,
    gamma: float = 2.0,
) -> torch.Tensor:
    labels = labels.to(logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    probability = torch.sigmoid(logits)
    pt = torch.where(labels > 0.5, probability, 1.0 - probability)
    class_weight = torch.where(labels > 0.5, alpha, 1.0 - alpha)
    loss = class_weight * (1.0 - pt).pow(gamma) * loss
    weights = sample_weight.to(loss.dtype) if sample_weight is not None else None
    if weights is not None:
        loss = loss * weights
    if valid_mask is not None:
        loss = loss[valid_mask]
        if weights is not None:
            weights = weights[valid_mask]
    if not loss.numel():
        return logits.sum() * 0.0
    if weights is not None:
        return loss.sum() / weights.sum().clamp_min(1e-8)
    return loss.mean()


def parental_softmax(
    edge_logits: torch.Tensor,
    target_ids: torch.Tensor,
    no_parent_logits: torch.Tensor,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Normalize candidate parents per target while retaining no-parent mass."""
    probabilities = torch.zeros_like(edge_logits)
    orphan_probability: dict[int, torch.Tensor] = {}
    for target in torch.unique(target_ids).tolist():
        group = target_ids == int(target)
        logits = torch.cat((edge_logits[group], no_parent_logits[group].mean().view(1)))
        normalized = torch.softmax(logits, dim=0)
        probabilities[group] = normalized[:-1]
        orphan_probability[int(target)] = normalized[-1]
    return probabilities, orphan_probability
