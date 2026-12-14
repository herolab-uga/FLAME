"""Memory adapter and prediction heads.

The adapter is the only path by which memory reaches the language model: layer
normalisation followed by a two-layer projection from the memory width to the
embedding width of the backbone. Factual and counterfactual tokens pass through
the same adapter and are separated only by a learned state embedding, so the
model can tell an observed field from a predicted one while both remain in one
representation space.

Two small heads sit alongside the language head. The action head scores the
addressable regions from their room tokens, and the stopping head decides
whether the evidence in memory is sufficient to answer. Both are trained in full
while the backbone is adapted with low-rank updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

STATES = ("factual", "counterfactual")


@dataclass
class AdapterConfig:
    memory_width: int = 256
    model_width: int = 4096
    dropout: float = 0.0


class MemoryAdapter(nn.Module):
    def __init__(self, config: Optional[AdapterConfig] = None):
        super().__init__()
        self.config = config or AdapterConfig()
        width = self.config.memory_width
        self.norm = nn.LayerNorm(width)
        self.state = nn.Embedding(len(STATES), width)
        self.projection = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width, self.config.model_width),
        )

    def forward(self, tokens: torch.Tensor, state: str = "factual") -> torch.Tensor:
        """Project memory tokens into the embedding space of the backbone."""
        if state not in STATES:
            raise ValueError(f"unknown memory state {state!r}")
        index = torch.tensor(STATES.index(state), device=tokens.device)
        return self.projection(self.norm(tokens) + self.state(index))


class ActionHead(nn.Module):
    """Scores the addressable regions from their room tokens.

    Scoring the token rather than a fixed region vocabulary is what lets the
    action space change between steps as new regions are mapped.
    """

    def __init__(self, memory_width: int = 256, hidden: int = 256):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(memory_width),
            nn.Linear(memory_width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, room_tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(room_tokens).squeeze(-1)
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


class StoppingHead(nn.Module):
    """Predicts whether to answer now or gather more evidence."""

    def __init__(self, memory_width: int = 256, hidden: int = 256):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(memory_width),
            nn.Linear(memory_width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, pooled_memory: torch.Tensor) -> torch.Tensor:
        return self.score(pooled_memory)


def pool_memory(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
