"""Scene and field encoders.

The scene encoder is a relation-aware graph attention network over the observed
graph: each node carries a text embedding of its label together with its
geometry, and the relation on an edge modulates the attention logit between its
endpoints. The field encoder is a small convolutional stack over the two
posterior channels, producing a spatial feature map whose cells are augmented
with a sinusoidal positional encoding defined in the shared world frame.

Neither encoder sees the other's input. They are tied together only by the
cross-modal attention that forms a memory token, and by the alignment objective
that asks both to describe the same support region.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..scene_graph import RELATIONS

NODE_KINDS = ("room", "object", "source")
LABEL_DIM = 384          # width of the frozen sentence encoder
GEOMETRY_DIM = 8         # centroid, extent, area, observations, confidence, provisional


@dataclass
class EncoderConfig:
    width: int = 256
    graph_layers: int = 3
    graph_heads: int = 4
    dropout: float = 0.1
    field_channels: Tuple[int, ...] = (32, 64, 128, 256)
    field_input: int = 128


class LabelEmbedding(nn.Module):
    """Frozen text embedding of an open-vocabulary label.

    The released code does not ship encoder weights. When a sentence encoder is
    supplied, its embeddings are used and never updated; otherwise labels are
    embedded by a fixed random projection of their character trigrams, which is
    deterministic, requires no download, and preserves the only property the
    graph encoder relies on - that two spellings of the same category land close
    together.
    """

    def __init__(self, dim: int = LABEL_DIM, buckets: int = 4096, seed: int = 0):
        super().__init__()
        self.dim = dim
        self.buckets = buckets
        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(buckets, dim, generator=generator) / math.sqrt(dim)
        self.register_buffer("projection", projection, persistent=False)

    @torch.no_grad()
    def forward(self, labels: Sequence[str]) -> torch.Tensor:
        out = torch.zeros(len(labels), self.dim, device=self.projection.device)
        for i, label in enumerate(labels):
            text = f"  {label.lower().strip()}  "
            grams = [text[k:k + 3] for k in range(len(text) - 2)]
            if not grams:
                continue
            index = torch.tensor(
                [hash(g) % self.buckets for g in grams], device=self.projection.device
            )
            out[i] = self.projection[index].mean(dim=0)
        return F.normalize(out, dim=-1)


class RelationAwareGraphAttention(nn.Module):
    """One layer of relation-conditioned multi-head attention over the graph."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by the number of heads")
        self.heads = heads
        self.head_dim = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        # One scalar bias per relation and head: the relation on an edge shifts
        # the attention logit rather than replacing the content term.
        self.relation_bias = nn.Parameter(torch.zeros(len(RELATIONS) + 1, heads))
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width)
        )
        self.ffn_norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, relations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D]; relations: [B, N, N] (0 = no edge); mask: [B, N] valid nodes."""
        batch, nodes, width = x.shape
        q = self.query(x).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)

        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = self.relation_bias[relations]                       # [B, N, N, H]
        logits = logits + bias.permute(0, 3, 1, 2)

        # A node attends to its neighbours and to itself; unconnected pairs and
        # padding are masked out.
        adjacency = relations > 0
        eye = torch.eye(nodes, dtype=torch.bool, device=x.device).unsqueeze(0)
        allowed = (adjacency | eye) & mask.unsqueeze(1) & mask.unsqueeze(2)
        logits = logits.masked_fill(~allowed.unsqueeze(1), torch.finfo(logits.dtype).min)

        attention = torch.softmax(logits, dim=-1)
        attention = torch.nan_to_num(attention)
        pooled = (attention @ v).transpose(1, 2).reshape(batch, nodes, width)

        x = self.norm(x + self.dropout(self.out(pooled)))
        x = self.ffn_norm(x + self.dropout(self.ffn(x)))
        return x * mask.unsqueeze(-1)


class SceneEncoder(nn.Module):
    """Graph attention encoder over the observed scene graph."""

    def __init__(self, config: Optional[EncoderConfig] = None):
        super().__init__()
        self.config = config or EncoderConfig()
        width = self.config.width
        self.label_projection = nn.Linear(LABEL_DIM, width)
        self.geometry = nn.Sequential(
            nn.Linear(GEOMETRY_DIM, width), nn.GELU(), nn.Linear(width, width)
        )
        self.kind = nn.Embedding(len(NODE_KINDS), width)
        self.input_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList(
            RelationAwareGraphAttention(width, self.config.graph_heads, self.config.dropout)
            for _ in range(self.config.graph_layers)
        )

    def forward(
        self,
        labels: torch.Tensor,        # [B, N, LABEL_DIM]
        geometry: torch.Tensor,      # [B, N, GEOMETRY_DIM], normalised by the map bounds
        kinds: torch.Tensor,         # [B, N] long
        relations: torch.Tensor,     # [B, N, N] long
        mask: torch.Tensor,          # [B, N] bool
    ) -> torch.Tensor:
        x = self.label_projection(labels) + self.geometry(geometry) + self.kind(kinds)
        x = self.input_norm(x) * mask.unsqueeze(-1)
        for layer in self.layers:
            x = layer(x, relations, mask)
        return x


class PositionalEncoding2D(nn.Module):
    """Sinusoidal encoding of a world-frame coordinate.

    Positions are metric and shared with the graph, so a field feature and a
    graph node that sit at the same place receive the same positional signal.
    """

    def __init__(self, width: int):
        super().__init__()
        if width % 4:
            raise ValueError("positional width must be divisible by four")
        self.width = width
        frequencies = torch.exp(
            torch.arange(0, width // 4, dtype=torch.float32) * (-math.log(1e4) / (width // 4))
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """xy: [..., 2] in metres. Returns [..., width]."""
        x = xy[..., 0:1] * self.frequencies
        y = xy[..., 1:2] * self.frequencies
        return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=-1)


class FieldEncoder(nn.Module):
    """Convolutional encoder over the two posterior channels."""

    def __init__(self, config: Optional[EncoderConfig] = None):
        super().__init__()
        self.config = config or EncoderConfig()
        widths = self.config.field_channels
        blocks = []
        in_channels = 2
        for index, out_channels in enumerate(widths):
            stride = 1 if index == len(widths) - 1 else 2
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                    nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
                    nn.GELU(),
                )
            )
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.project = nn.Conv2d(in_channels, self.config.width, kernel_size=1)
        self.position = PositionalEncoding2D(self.config.width)

    def forward(self, channels: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """channels: [B, 2, H, W]; coordinates: [B, h, w, 2] of the feature cells.

        Returns [B, h*w, width] with the positional encoding already added.
        """
        features = self.project(self.blocks(channels))
        batch, width, h, w = features.shape
        features = features.flatten(2).transpose(1, 2)               # [B, h*w, D]
        position = self.position(coordinates.reshape(batch, h * w, 2))
        return features + position

    @staticmethod
    def feature_shape(input_size: int, config: Optional[EncoderConfig] = None) -> Tuple[int, int]:
        config = config or EncoderConfig()
        size = input_size
        for index in range(len(config.field_channels)):
            if index < len(config.field_channels) - 1:
                size = (size + 1) // 2
        return size, size
