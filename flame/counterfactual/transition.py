"""The counterfactual transition network Phi_theta.

The network operates on the patch tokens of the factual memory, because patch
supports give a common spatial basis before and after an edit: an intervention
may add or remove entities, so room, object and epistemic supports need not have
counterparts in the edited world, while the patch grid does.

A learned intervention token combines the discrete edit embedding, its
normalised parameters and the continuous latent z_cf. Four transformer blocks
condition the patch sequence on it and predict a residual,

    dM = Phi_theta(M_patch, z_cf, e),   M_cf = M_patch + dM.

The prediction is a field representation, not a probabilistic belief: the
transition carries no predictive uncertainty of its own, so its output is
reported as a predicted counterfactual field rather than a counterfactual
posterior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .intervention_encoder import CATEGORICAL_PARAMETERS, SCALAR_PARAMETERS


@dataclass
class TransitionConfig:
    width: int = 256
    heads: int = 8
    layers: int = 4
    feedforward: int = 1024
    dropout: float = 0.1
    n_classes: int = 20


class InterventionToken(nn.Module):
    """Embeds the structured edit and its parameters into one token."""

    def __init__(self, config: TransitionConfig):
        super().__init__()
        width = config.width
        self.class_embedding = nn.Embedding(config.n_classes, width)
        self.scalar_projection = nn.Linear(len(SCALAR_PARAMETERS), width)
        self.categorical_projection = nn.Linear(sum(CATEGORICAL_PARAMETERS.values()), width)
        self.position_projection = nn.Linear(2, width)
        self.latent_projection = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        class_index: torch.Tensor,
        scalars: torch.Tensor,
        categoricals: torch.Tensor,
        position: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        token = (
            self.class_embedding(class_index)
            + self.scalar_projection(scalars)
            + self.categorical_projection(categoricals)
            + self.position_projection(position)
            + self.latent_projection(latent)
        )
        return self.norm(token)


class TransitionNetwork(nn.Module):
    def __init__(self, config: Optional[TransitionConfig] = None):
        super().__init__()
        self.config = config or TransitionConfig()
        self.intervention_token = InterventionToken(self.config)
        layer = nn.TransformerEncoderLayer(
            d_model=self.config.width,
            nhead=self.config.heads,
            dim_feedforward=self.config.feedforward,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=self.config.layers)
        self.residual = nn.Sequential(
            nn.LayerNorm(self.config.width),
            nn.Linear(self.config.width, self.config.width),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,       # [B, P, D]
        patch_mask: torch.Tensor,         # [B, P]
        class_index: torch.Tensor,        # [B]
        scalars: torch.Tensor,            # [B, len(SCALAR_PARAMETERS)]
        categoricals: torch.Tensor,       # [B, sum(CATEGORICAL_PARAMETERS)]
        position: torch.Tensor,           # [B, 2]
        latent: torch.Tensor,             # [B, D]
    ) -> torch.Tensor:
        """Returns the counterfactual patch tokens M_cf."""
        token = self.intervention_token(class_index, scalars, categoricals, position, latent)
        sequence = torch.cat([token.unsqueeze(1), patch_tokens], dim=1)
        mask = torch.cat(
            [torch.ones(patch_mask.shape[0], 1, dtype=torch.bool, device=patch_mask.device), patch_mask],
            dim=1,
        )
        encoded = self.blocks(sequence, src_key_padding_mask=~mask)
        delta = self.residual(encoded[:, 1:])
        # Null interventions leave the memory untouched: the residual is
        # suppressed rather than merely learned to be small.
        null = (class_index == self.config.n_classes - 1).view(-1, 1, 1)
        delta = torch.where(null, torch.zeros_like(delta), delta)
        return patch_tokens + delta * patch_mask.unsqueeze(-1)


def pack_parameters(
    scalars: Dict[str, torch.Tensor],
    categoricals: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Order the predicted parameters into the fixed layout the token expects."""
    scalar_vector = torch.stack([scalars[name] for name in SCALAR_PARAMETERS], dim=-1)
    categorical_vector = torch.cat(
        [torch.softmax(categoricals[name], dim=-1) for name in CATEGORICAL_PARAMETERS], dim=-1
    )
    return scalar_vector, categorical_vector
