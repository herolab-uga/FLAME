"""Intervention encoder E_edit.

Given a question Q and the factual memory M_t, the encoder produces a structured
edit e = (u, theta) and a continuous intervention representation z_cf. The
question representation queries the memory, so a reference such as "the router
in the hall" resolves against the current scene rather than against the wording
alone; removing that conditioning is what the ablation switches off.

The classification head covers the twenty classes including null. Parameters are
predicted by type-specific heads: identities as pointers over the graph nodes of
the matching kind, positions normalised by the map dimensions, and scalars
normalised by their valid simulator range. A question that requires no
intervention is assigned the null class and bypasses the transition network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Parameter groups the heads predict. The names match the intervention
# vocabulary of the simulator, which is what makes the supervision and the
# simulator behaviour the same thing.
SCALAR_PARAMETERS: Tuple[str, ...] = (
    "power_delta_db",
    "path_loss_exponent",
    "noise_offset_db",
    "scale",
    "thickness_m",
    "rotation_rad",
)
CATEGORICAL_PARAMETERS: Dict[str, int] = {"material": 8, "band": 2}
IDENTITY_KINDS: Tuple[str, ...] = ("source", "object", "room")

VOCABULARY_BUCKETS = 32768


@dataclass
class InterventionEncoderConfig:
    width: int = 256
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    n_classes: int = 20
    max_question_tokens: int = 64


class QuestionEncoder(nn.Module):
    """Small transformer over hashed word tokens.

    Hashing removes the need to ship a vocabulary file while keeping the
    tokenisation deterministic across runs and machines.
    """

    def __init__(self, config: InterventionEncoderConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(VOCABULARY_BUCKETS, config.width)
        self.position = nn.Embedding(config.max_question_tokens, config.width)
        layer = nn.TransformerEncoderLayer(
            d_model=config.width, nhead=config.heads, dim_feedforward=4 * config.width,
            dropout=config.dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.layers)
        self.norm = nn.LayerNorm(config.width)

    @staticmethod
    def tokenise(question: str, max_tokens: int) -> List[int]:
        words = question.lower().replace(",", " ").replace(".", " ").split()
        ids = [hash(w) % VOCABULARY_BUCKETS for w in words[:max_tokens]]
        return ids or [0]

    def encode_batch(self, questions: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        limit = self.config.max_question_tokens
        token_lists = [self.tokenise(q, limit) for q in questions]
        length = max(len(t) for t in token_lists)
        tokens = torch.zeros(len(questions), length, dtype=torch.long, device=device)
        mask = torch.zeros(len(questions), length, dtype=torch.bool, device=device)
        for i, ids in enumerate(token_lists):
            tokens[i, : len(ids)] = torch.tensor(ids, device=device)
            mask[i, : len(ids)] = True
        return tokens, mask

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(
            max=self.config.max_question_tokens - 1
        )
        x = self.embedding(tokens) + self.position(positions)[None]
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        return x, pooled


@dataclass
class InterventionPrediction:
    logits: torch.Tensor                       # [B, 20]
    latent: torch.Tensor                       # [B, D] z_cf
    scalars: Dict[str, torch.Tensor]           # each [B]
    categoricals: Dict[str, torch.Tensor]      # each [B, C]
    identities: Dict[str, torch.Tensor]        # each [B, N] logits over graph nodes
    position: torch.Tensor                     # [B, 2] normalised by the map

    @property
    def predicted_class(self) -> torch.Tensor:
        return self.logits.argmax(dim=-1)


class InterventionEncoder(nn.Module):
    def __init__(self, config: Optional[InterventionEncoderConfig] = None, memory_width: int = 256):
        super().__init__()
        self.config = config or InterventionEncoderConfig()
        width = self.config.width

        self.question_encoder = QuestionEncoder(self.config)
        self.memory_projection = nn.Linear(memory_width, width)
        self.cross_attention = nn.MultiheadAttention(
            width, self.config.heads, dropout=self.config.dropout, batch_first=True
        )
        self.norm_cross = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=self.config.heads, dim_feedforward=4 * width,
            dropout=self.config.dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=self.config.layers)

        self.classifier = nn.Linear(width, self.config.n_classes)
        self.position_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
        self.scalar_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for name in SCALAR_PARAMETERS
        })
        self.categorical_heads = nn.ModuleDict({
            name: nn.Linear(width, size) for name, size in CATEGORICAL_PARAMETERS.items()
        })
        # Identity heads score graph nodes rather than a fixed label set, so an
        # entity that appears only in this scene can still be referenced.
        self.identity_heads = nn.ModuleDict({
            kind: nn.Bilinear(width, memory_width, 1) for kind in IDENTITY_KINDS
        })

    def forward(
        self,
        questions: Sequence[str],
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        node_features: Optional[torch.Tensor] = None,
        node_kind_masks: Optional[Dict[str, torch.Tensor]] = None,
        use_memory: bool = True,
    ) -> InterventionPrediction:
        device = memory.device
        tokens, token_mask = self.question_encoder.encode_batch(questions, device)
        sequence, pooled = self.question_encoder(tokens, token_mask)

        if use_memory:
            keys = self.memory_projection(memory)
            attended, _ = self.cross_attention(
                pooled.unsqueeze(1), keys, keys, key_padding_mask=~memory_mask, need_weights=False
            )
            query = self.norm_cross(pooled.unsqueeze(1) + attended)
        else:
            # The ablation that removes memory conditioning: references such as
            # "the router in the hall" then have to be resolved from wording.
            query = self.norm_cross(pooled.unsqueeze(1))

        context = torch.cat([query, sequence], dim=1)
        context_mask = torch.cat(
            [torch.ones(len(questions), 1, dtype=torch.bool, device=device), token_mask], dim=1
        )
        encoded = self.transformer(context, src_key_padding_mask=~context_mask)
        latent = encoded[:, 0]

        identities: Dict[str, torch.Tensor] = {}
        if node_features is not None and node_kind_masks is not None:
            for kind, head in self.identity_heads.items():
                mask = node_kind_masks.get(kind)
                if mask is None:
                    continue
                # The bilinear form has no reduced-precision kernel, so autocast
                # leaves its inputs and its weights in different dtypes; the
                # scores are computed in the dtype of the head.
                dtype = head.weight.dtype
                expanded = latent.unsqueeze(1).expand(-1, node_features.shape[1], -1)
                scores = head(
                    expanded.contiguous().to(dtype), node_features.contiguous().to(dtype)
                ).squeeze(-1)
                identities[kind] = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        return InterventionPrediction(
            logits=self.classifier(latent),
            latent=latent,
            scalars={name: head(latent).squeeze(-1) for name, head in self.scalar_heads.items()},
            categoricals={name: head(latent) for name, head in self.categorical_heads.items()},
            identities=identities,
            position=torch.sigmoid(self.position_head(latent)),
        )
