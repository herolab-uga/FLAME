"""The hierarchical spatial memory M_t.

A memory token is formed by cross-modal attention: the structural feature of a
support, pooled from the graph nodes that overlap it, queries the field features
that lie inside it. The token is then offset by an embedding of its typed
descriptor, so a decoder can place it in the world frame and the language model
can tell which addressable region it refers to.

A lightweight decoder reconstructs the posterior mean and log variance from the
tokens alone: its queries are learned positional embeddings, never the input
raster, so the memory has to carry the belief rather than pass it through.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import EncoderConfig, FieldEncoder, PositionalEncoding2D, SceneEncoder
from .supports import TOKEN_TYPES

DESCRIPTOR_DIM = 12   # type one-hot is added separately; see MemoryBatch.descriptors


@dataclass
class MemoryConfig:
    width: int = 256
    cross_attention_layers: int = 2
    cross_attention_heads: int = 4
    decoder_layers: int = 2
    decoder_heads: int = 4
    dropout: float = 0.1
    encoder: EncoderConfig = None

    def __post_init__(self) -> None:
        if self.encoder is None:
            self.encoder = EncoderConfig(width=self.width, dropout=self.dropout)


@dataclass
class MemoryOutput:
    tokens: torch.Tensor            # [B, K, D] the memory M_t
    token_mask: torch.Tensor        # [B, K] bool
    structural: torch.Tensor        # [B, K, D] h_k, before fusion
    field_pooled: torch.Tensor      # [B, K, D] mean of F_k, for the alignment term
    reconstruction: torch.Tensor    # [B, 2, H, W] decoded [mu, log sigma^2]
    field_features: torch.Tensor    # [B, S, D] encoded field cells
    node_features: torch.Tensor     # [B, N, D] encoded graph nodes


class CrossModalLayer(nn.Module):
    """Cross-attention from a support's structural feature to its field cells."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm_attention = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width)
        )
        self.norm_ffn = nn.LayerNorm(width)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, key_padding: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(query, keys, keys, key_padding_mask=key_padding, need_weights=False)
        query = self.norm_attention(query + attended)
        return self.norm_ffn(query + self.ffn(query))


class HierarchicalSpatialMemory(nn.Module):
    def __init__(self, config: Optional[MemoryConfig] = None):
        super().__init__()
        self.config = config or MemoryConfig()
        width = self.config.width

        self.scene_encoder = SceneEncoder(self.config.encoder)
        self.field_encoder = FieldEncoder(self.config.encoder)

        self.type_embedding = nn.Embedding(len(TOKEN_TYPES), width)
        self.node_score = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.descriptor = nn.Sequential(
            nn.Linear(DESCRIPTOR_DIM, width), nn.GELU(), nn.Linear(width, width)
        )
        self.cross_layers = nn.ModuleList(
            CrossModalLayer(width, self.config.cross_attention_heads, self.config.dropout)
            for _ in range(self.config.cross_attention_layers)
        )

        # Projections used by the alignment objective.
        self.scene_projection = nn.Linear(width, width)
        self.field_projection = nn.Linear(width, width)
        # Shared across token types, so the hierarchy term compares like with like.
        self.hierarchy_projection = nn.Linear(width, width)

        self.decoder = FieldDecoder(width, self.config.decoder_layers,
                                    self.config.decoder_heads, self.config.dropout)

    def forward(self, batch: "MemoryBatch") -> MemoryOutput:
        nodes = self.scene_encoder(
            batch.node_labels, batch.node_geometry, batch.node_kinds,
            batch.node_relations, batch.node_mask,
        )
        field = self.field_encoder(batch.field, batch.field_coordinates)

        structural = self._pool_nodes(nodes, batch)
        tokens = self._fuse(structural, field, batch)
        tokens = tokens + self.descriptor(batch.descriptors)
        tokens = tokens * batch.token_mask.unsqueeze(-1)

        field_pooled = self._pool_field(field, batch)
        reconstruction = self.decoder(tokens, batch.token_mask, batch.query_coordinates)
        return MemoryOutput(
            tokens=tokens,
            token_mask=batch.token_mask,
            structural=structural,
            field_pooled=field_pooled,
            reconstruction=reconstruction,
            field_features=field,
            node_features=nodes,
        )

    def _pool_nodes(self, nodes: torch.Tensor, batch: "MemoryBatch") -> torch.Tensor:
        """Attention pooling of the graph nodes overlapping each support.

        A support with no overlapping node - an epistemic pocket in an unlabelled
        region, for instance - falls back to the mean over the observed graph, so
        it still carries scene context rather than nothing.
        """
        batch_size, n_tokens, _ = batch.descriptors.shape
        type_features = self.type_embedding(batch.token_types)               # [B, K, D]

        pair = torch.cat(
            [
                nodes.unsqueeze(1).expand(-1, n_tokens, -1, -1),
                type_features.unsqueeze(2).expand(-1, -1, nodes.shape[1], -1),
            ],
            dim=-1,
        )
        scores = self.node_score(pair).squeeze(-1)                            # [B, K, N]
        overlap = batch.support_nodes & batch.node_mask.unsqueeze(1)
        empty = ~overlap.any(dim=-1, keepdim=True)
        allowed = torch.where(empty, batch.node_mask.unsqueeze(1), overlap)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights)
        return weights @ nodes

    def _fuse(self, structural: torch.Tensor, field: torch.Tensor, batch: "MemoryBatch") -> torch.Tensor:
        batch_size, n_tokens, width = structural.shape
        cells = field.shape[1]

        query = structural.reshape(batch_size * n_tokens, 1, width)
        keys = field.unsqueeze(1).expand(-1, n_tokens, -1, -1).reshape(batch_size * n_tokens, cells, width)
        support = batch.support_cells.reshape(batch_size * n_tokens, cells)
        # A support that covers no field cell would produce an all-masked
        # softmax; those tokens attend over the whole map instead and are
        # discarded afterwards by the token mask.
        empty = ~support.any(dim=-1, keepdim=True)
        padding = ~torch.where(empty, torch.ones_like(support), support)

        for layer in self.cross_layers:
            query = layer(query, keys, padding)
        return query.reshape(batch_size, n_tokens, width)

    def _pool_field(self, field: torch.Tensor, batch: "MemoryBatch") -> torch.Tensor:
        weights = batch.support_cells.to(field.dtype)
        totals = weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (weights @ field) / totals

    # ------------------------------------------------------------ alignment --
    def alignment_features(self, output: MemoryOutput) -> Tuple[torch.Tensor, torch.Tensor]:
        scene = F.normalize(self.scene_projection(output.structural), dim=-1)
        field = F.normalize(self.field_projection(output.field_pooled), dim=-1)
        return scene, field

    def hierarchy_features(self, output: MemoryOutput) -> torch.Tensor:
        return self.hierarchy_projection(output.tokens)


class FieldDecoder(nn.Module):
    """Reconstructs the posterior from the memory tokens alone.

    Queries are positional embeddings of the target cells, so the decoder can
    only place values where the tokens tell it to.
    """

    def __init__(self, width: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.position = PositionalEncoding2D(width)
        self.query_projection = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.layers = nn.ModuleList(
            CrossModalLayer(width, heads, dropout) for _ in range(layers)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor,
                coordinates: torch.Tensor) -> torch.Tensor:
        """coordinates: [B, H, W, 2] in metres. Returns [B, 2, H, W]."""
        batch, height, width_cells, _ = coordinates.shape
        queries = self.query_projection(self.position(coordinates.reshape(batch, -1, 2)))
        padding = ~token_mask
        for layer in self.layers:
            queries = layer(queries, tokens, padding)
        out = self.head(queries)
        return out.transpose(1, 2).reshape(batch, 2, height, width_cells)


# --------------------------------------------------------------------------- #
# Batch container
# --------------------------------------------------------------------------- #


@dataclass
class MemoryBatch:
    """Everything one forward pass of the memory needs, already padded.

    Built by ``flame.train.datasets.collate_memory`` from a data plane and its
    supports; the shapes are documented next to each field so that a caller
    constructing a batch by hand can check them.
    """

    field: torch.Tensor                # [B, 2, H, W] standardised posterior channels
    field_coordinates: torch.Tensor    # [B, h, w, 2] world coordinates of the feature cells
    query_coordinates: torch.Tensor    # [B, Hq, Wq, 2] cells the decoder reconstructs
    node_labels: torch.Tensor          # [B, N, 384]
    node_geometry: torch.Tensor        # [B, N, 8]
    node_kinds: torch.Tensor           # [B, N] long
    node_relations: torch.Tensor       # [B, N, N] long, 0 = no edge
    node_mask: torch.Tensor            # [B, N] bool
    support_cells: torch.Tensor        # [B, K, h*w] bool
    support_nodes: torch.Tensor        # [B, K, N] bool
    descriptors: torch.Tensor          # [B, K, DESCRIPTOR_DIM]
    token_types: torch.Tensor          # [B, K] long
    parents: torch.Tensor              # [B, K] long, -1 for the global token
    token_mask: torch.Tensor           # [B, K] bool
    target: Optional[torch.Tensor] = None      # [B, 2, Hq, Wq] posterior to reconstruct
    target_mask: Optional[torch.Tensor] = None  # [B, Hq, Wq] valid cells

    def to(self, device: torch.device) -> "MemoryBatch":
        moved = {}
        for name, value in self.__dict__.items():
            moved[name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return MemoryBatch(**moved)

    @property
    def batch_size(self) -> int:
        return self.field.shape[0]
