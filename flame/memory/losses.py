"""Memory pretraining objective.

    L_mem = L_rec + lambda_align * L_align + lambda_hier * L_hier

The reconstruction term keeps the probabilistic content of the belief inside the
memory, the alignment term ties the structural and field descriptions of the
same support together, and the hierarchy term makes a coarse token agree with
the area-weighted summary of its children while still allowing the children to
hold detail the parent does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .memory import MemoryBatch, MemoryOutput

LAMBDA_ALIGN = 0.2
LAMBDA_HIER = 0.1
BETA_SIGMA = 0.5          # weight of the log-variance channel in L_rec
TEMPERATURE = 0.07        # contrastive temperature of L_align


@dataclass
class MemoryLosses:
    total: torch.Tensor
    reconstruction: torch.Tensor
    alignment: torch.Tensor
    hierarchy: torch.Tensor

    def detached(self) -> Dict[str, float]:
        return {
            "total": float(self.total.detach()),
            "reconstruction": float(self.reconstruction.detach()),
            "alignment": float(self.alignment.detach()),
            "hierarchy": float(self.hierarchy.detach()),
        }


def reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    beta: float = BETA_SIGMA,
) -> torch.Tensor:
    """L1 on the posterior mean plus a weighted L1 on the log variance.

    Cells outside the mapped area carry no belief and are excluded, rather than
    being regressed towards an arbitrary fill value.
    """
    if mask is None:
        mask = torch.ones_like(target[:, 0], dtype=torch.bool)
    weights = mask.unsqueeze(1).to(prediction.dtype)
    denominator = weights.sum().clamp(min=1.0)

    mean_error = ((prediction[:, 0:1] - target[:, 0:1]).abs() * weights).sum() / denominator
    logvar_error = ((prediction[:, 1:2] - target[:, 1:2]).abs() * weights).sum() / denominator
    return mean_error + beta * logvar_error


def alignment_loss(
    scene: torch.Tensor,
    field: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = TEMPERATURE,
) -> torch.Tensor:
    """Symmetric InfoNCE between the two views of a support.

    Positives are the scene and field features of the same support; negatives
    are the other supports in the batch. The objective asks the two encoders to
    agree on which region they are describing, not to make unrelated regions
    share a representation, which is why it is contrastive rather than a
    distance.
    """
    valid = mask.reshape(-1)
    if valid.sum() < 2:
        return scene.sum() * 0.0

    zs = scene.reshape(-1, scene.shape[-1])[valid]
    zf = field.reshape(-1, field.shape[-1])[valid]
    logits = (zs @ zf.t()) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def hierarchy_loss(
    features: torch.Tensor,
    parents: torch.Tensor,
    areas: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Area-weighted parent-child consistency.

    For every token with at least one child, the parent representation is pulled
    towards the area-weighted mean of its children. Tokens without children do
    not contribute.
    """
    batch, tokens, width = features.shape
    device = features.device
    total = features.new_zeros(())
    count = 0

    valid_parent = (parents >= 0) & mask
    for b in range(batch):
        child_index = torch.nonzero(valid_parent[b], as_tuple=False).flatten()
        if child_index.numel() == 0:
            continue
        parent_index = parents[b, child_index]
        # Areas are float32 while features may be reduced precision under
        # autocast; the accumulators follow the features.
        weights = areas[b, child_index].clamp(min=1e-6).to(features.dtype)

        weight_sum = torch.zeros(tokens, device=device, dtype=features.dtype)
        weight_sum.index_add_(0, parent_index, weights)
        weighted = torch.zeros(tokens, width, device=device, dtype=features.dtype)
        weighted.index_add_(0, parent_index, features[b, child_index] * weights.unsqueeze(-1))

        has_children = weight_sum > 0
        if not bool(has_children.any()):
            continue
        summary = weighted[has_children] / weight_sum[has_children].unsqueeze(-1)
        difference = features[b][has_children] - summary
        total = total + (difference ** 2).sum(dim=-1).mean()
        count += 1

    return total / max(count, 1)


def memory_objective(
    model,
    batch: MemoryBatch,
    output: MemoryOutput,
    areas: torch.Tensor,
    lambda_align: float = LAMBDA_ALIGN,
    lambda_hier: float = LAMBDA_HIER,
) -> MemoryLosses:
    reconstruction = reconstruction_loss(output.reconstruction, batch.target, batch.target_mask)
    scene, field = model.alignment_features(output)
    alignment = alignment_loss(scene, field, batch.token_mask)
    hierarchy = hierarchy_loss(
        model.hierarchy_features(output), batch.parents, areas, batch.token_mask
    )
    total = reconstruction + lambda_align * alignment + lambda_hier * hierarchy
    return MemoryLosses(total, reconstruction, alignment, hierarchy)


def field_rmse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """RMSE between a decoded field and its reference, over valid cells.

    Reported against the GP posterior when it measures memory reconstruction,
    and against the simulator or measured field when it measures field
    estimation; the two are different quantities and are never mixed.
    """
    if mask is None:
        mask = torch.ones_like(target, dtype=torch.bool)
    error = (prediction - target) ** 2
    return torch.sqrt((error * mask).sum() / mask.sum().clamp(min=1))
