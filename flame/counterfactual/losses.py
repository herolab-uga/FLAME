"""Counterfactual training objective.

    L_cf = L_field + 0.5 * L_change + 0.25 * L_edit

``L_field`` matches the decoded counterfactual field to the re-rendered ground
truth. ``L_change`` matches the predicted change to the true change, which
prevents a model from scoring well by reproducing the factual field wherever the
edit has little effect. ``L_edit`` supervises the intervention encoder on the
edit class and on the parameters defined for that class, so the latent stays a
representation of a specific edit rather than of the question in general.

Parameter losses are masked by class: a power multiplier is only supervised on
the classes that define one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .intervention_encoder import (CATEGORICAL_PARAMETERS, IDENTITY_KINDS,
                                   SCALAR_PARAMETERS, InterventionPrediction)

LAMBDA_CHANGE = 0.5
LAMBDA_EDIT = 0.25


@dataclass
class CounterfactualLosses:
    total: torch.Tensor
    field: torch.Tensor
    change: torch.Tensor
    edit: torch.Tensor

    def detached(self) -> Dict[str, float]:
        return {
            "total": float(self.total.detach()),
            "field": float(self.field.detach()),
            "change": float(self.change.detach()),
            "edit": float(self.edit.detach()),
        }


def field_loss(prediction: torch.Tensor, target: torch.Tensor,
               mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return (prediction - target).abs().mean()
    weights = mask.to(prediction.dtype)
    return ((prediction - target).abs() * weights).sum() / weights.sum().clamp(min=1.0)


def change_loss(prediction: torch.Tensor, target: torch.Tensor, factual: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    return field_loss(prediction - factual, target - factual, mask)


def edit_loss(
    prediction: InterventionPrediction,
    class_target: torch.Tensor,
    scalar_targets: Dict[str, torch.Tensor],
    scalar_masks: Dict[str, torch.Tensor],
    categorical_targets: Dict[str, torch.Tensor],
    categorical_masks: Dict[str, torch.Tensor],
    identity_targets: Dict[str, torch.Tensor],
    identity_masks: Dict[str, torch.Tensor],
    position_target: Optional[torch.Tensor] = None,
    position_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Cross entropy on the class plus masked losses on the defined parameters."""
    total = F.cross_entropy(prediction.logits, class_target)

    for name in SCALAR_PARAMETERS:
        mask = scalar_masks.get(name)
        if mask is None or not bool(mask.any()):
            continue
        error = F.smooth_l1_loss(prediction.scalars[name][mask], scalar_targets[name][mask])
        total = total + error

    for name in CATEGORICAL_PARAMETERS:
        mask = categorical_masks.get(name)
        if mask is None or not bool(mask.any()):
            continue
        total = total + F.cross_entropy(
            prediction.categoricals[name][mask], categorical_targets[name][mask]
        )

    for kind in IDENTITY_KINDS:
        mask = identity_masks.get(kind)
        if mask is None or not bool(mask.any()) or kind not in prediction.identities:
            continue
        total = total + F.cross_entropy(
            prediction.identities[kind][mask], identity_targets[kind][mask]
        )

    if position_target is not None and position_mask is not None and bool(position_mask.any()):
        total = total + F.smooth_l1_loss(
            prediction.position[position_mask], position_target[position_mask]
        )
    return total


def counterfactual_objective(
    decoded_counterfactual: torch.Tensor,
    target_counterfactual: torch.Tensor,
    factual: torch.Tensor,
    edit_term: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    lambda_change: float = LAMBDA_CHANGE,
    lambda_edit: float = LAMBDA_EDIT,
) -> CounterfactualLosses:
    field = field_loss(decoded_counterfactual, target_counterfactual, mask)
    change = change_loss(decoded_counterfactual, target_counterfactual, factual, mask)
    total = field + lambda_change * change + lambda_edit * edit_term
    return CounterfactualLosses(total=total, field=field, change=change, edit=edit_term)
