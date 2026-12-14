"""The FLaME policy.

One object holds the pieces the method is made of: the hierarchical memory, the
intervention encoder and transition network, the adapter that projects memory
into the language model, and the two auxiliary heads. Its job at each
interaction step is to turn a data plane and a question into one constrained
action.

The order is fixed. Memory is rebuilt from the current data plane; the
intervention encoder decides whether the question carries an intervention and,
if so, the transition network produces the counterfactual patch tokens; both
memories are projected through the same adapter with different state
embeddings; the backbone emits one action, which the parser validates against
the regions that are actually addressable.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..counterfactual.intervention_encoder import (InterventionEncoder, InterventionEncoderConfig,
                                                   InterventionPrediction)
from ..counterfactual.transition import TransitionConfig, TransitionNetwork, pack_parameters
from ..data_plane import DataPlane, FieldBelief
from ..memory.batching import build_memory_sample, collate_memory
from ..memory.encoders import EncoderConfig, LabelEmbedding
from ..memory.memory import HierarchicalSpatialMemory, MemoryBatch, MemoryConfig, MemoryOutput
from ..memory.supports import Support, SupportConfig
from . import action as action_grammar
from .adapter import ActionHead, AdapterConfig, MemoryAdapter, StoppingHead, pool_memory
from .descriptors import describe_memory
from .prompt import DEFAULT_DEMONSTRATIONS, Demonstration, build_prompt

NULL_CLASS_INDEX = 19          # the twentieth class, counting from zero


@dataclass
class PolicyConfig:
    descriptor_format: str = "full"
    use_counterfactual: bool = True
    demonstrations: Sequence[Demonstration] = field(default_factory=lambda: list(DEFAULT_DEMONSTRATIONS))


@dataclass
class Step:
    """What one interaction step produced, for logging and for the metrics."""

    prompt: str
    response: str
    action: action_grammar.Action
    intervention_class: int
    reprompted: bool = False
    n_tokens: int = 0


class FLaME(nn.Module):
    def __init__(
        self,
        memory: Optional[HierarchicalSpatialMemory] = None,
        intervention_encoder: Optional[InterventionEncoder] = None,
        transition: Optional[TransitionNetwork] = None,
        adapter: Optional[MemoryAdapter] = None,
        backbone=None,
        config: Optional[PolicyConfig] = None,
        support_config: Optional[SupportConfig] = None,
        encoder_config: Optional[EncoderConfig] = None,
    ):
        super().__init__()
        self.config = config or PolicyConfig()
        self.memory = memory or HierarchicalSpatialMemory(MemoryConfig())
        width = self.memory.config.width
        self.intervention_encoder = intervention_encoder or InterventionEncoder(
            InterventionEncoderConfig(width=width), memory_width=width
        )
        self.transition = transition or TransitionNetwork(TransitionConfig(width=width))
        self.adapter = adapter or MemoryAdapter(
            AdapterConfig(memory_width=width,
                          model_width=getattr(backbone, "embedding_width", width))
        )
        self.action_head = ActionHead(width)
        self.stopping_head = StoppingHead(width)
        self.backbone = backbone
        self.label_embedder = LabelEmbedding()
        self.support_config = support_config or SupportConfig()
        self.encoder_config = encoder_config or EncoderConfig(width=width)

    # ------------------------------------------------------------- memory --
    def build_memory(self, plane: DataPlane) -> Tuple[MemoryOutput, MemoryBatch, List[Support]]:
        """Rebuild M_t from the current data plane.

        Memory is not carried forward between steps: rebuilding keeps token
        geometry consistent with a scene graph that grows as the robot explores.
        """
        sample = build_memory_sample(
            plane, self.label_embedder, self.encoder_config, self.support_config
        )
        batch, _ = collate_memory([sample])
        device = next(self.parameters()).device
        batch = batch.to(device)
        output = self.memory(batch)
        return output, batch, sample.supports

    def counterfactual_memory(
        self,
        question: str,
        output: MemoryOutput,
        batch: MemoryBatch,
        supports: Sequence[Support],
        plane: DataPlane,
    ) -> Tuple[Optional[torch.Tensor], List[Support], InterventionPrediction]:
        """Infer the intervention and, when there is one, predict its effect.

        Returns the counterfactual patch tokens and the supports they belong to.
        A null intervention returns no tokens, which is how a factual question
        bypasses the transition network entirely.
        """
        node_kind_masks = {
            kind: (batch.node_kinds == index) & batch.node_mask
            for kind, index in (("room", 0), ("object", 1), ("source", 2))
        }
        prediction = self.intervention_encoder(
            [question], output.tokens, output.token_mask,
            node_features=output.node_features, node_kind_masks=node_kind_masks,
        )
        class_index = prediction.logits.argmax(dim=-1)
        if not self.config.use_counterfactual or int(class_index) == NULL_CLASS_INDEX:
            return None, [], prediction

        patch_mask = (batch.token_types == 2) & batch.token_mask     # patch supports
        if not bool(patch_mask.any()):
            return None, [], prediction

        indices = torch.nonzero(patch_mask[0], as_tuple=False).flatten()
        patch_tokens = output.tokens[:, indices]
        scalars, categoricals = pack_parameters(prediction.scalars, prediction.categoricals)
        edited = self.transition(
            patch_tokens,
            torch.ones(1, len(indices), dtype=torch.bool, device=patch_tokens.device),
            class_index, scalars, categoricals, prediction.position, prediction.latent,
        )
        patch_supports = [supports[int(i)] for i in indices]
        return edited, patch_supports, prediction

    def counterfactual_field(
        self,
        edited_tokens: torch.Tensor,
        batch: MemoryBatch,
    ) -> torch.Tensor:
        """Decode the counterfactual patch tokens with the shared field decoder."""
        mask = torch.ones(edited_tokens.shape[:2], dtype=torch.bool, device=edited_tokens.device)
        return self.memory.decoder(edited_tokens, mask, batch.query_coordinates)

    # -------------------------------------------------------------- acting --
    def act(
        self,
        question: str,
        plane: DataPlane,
        interventions_allowed: bool = True,
        force_answer: bool = False,
    ) -> Step:
        """Produce one action for the current data plane.

        With ``force_answer`` the interaction budget is exhausted: the prompt
        says so and a navigation decision is no longer available, which is what
        keeps an episode from ending without an answer.
        """
        if self.backbone is None:
            raise RuntimeError("acting requires a language-model backbone")

        output, batch, supports = self.build_memory(plane)
        factual_descriptors = describe_memory(supports, "factual", self.config.descriptor_format)

        counterfactual_descriptors: List[str] = []
        projected = [self.adapter(output.tokens, "factual")[0]]
        intervention_class = NULL_CLASS_INDEX

        if interventions_allowed:
            edited, patch_supports, prediction = self.counterfactual_memory(
                question, output, batch, supports, plane
            )
            intervention_class = int(prediction.logits.argmax(dim=-1))
            if edited is not None:
                decoded = self.counterfactual_field(edited, batch)
                edited_supports = _restate(patch_supports, decoded[0], plane.belief)
                counterfactual_descriptors = describe_memory(
                    edited_supports, "counterfactual", self.config.descriptor_format,
                    offset=len(supports),
                )
                projected.append(self.adapter(edited, "counterfactual")[0])

        parts = build_prompt(
            question, plane, factual_descriptors, counterfactual_descriptors,
            self.config.demonstrations,
        )
        prompt = parts.render()
        if force_answer:
            prompt = f"{prompt.rsplit('ACTION:', 1)[0]}{action_grammar.forced_answer_message()}\nACTION:"
        memory_embeddings = torch.cat(projected, dim=0)

        response = self.backbone.generate(prompt, memory_embeddings)
        valid = [] if force_answer else plane.valid_regions()
        reprompted = False
        try:
            action = action_grammar.parse(response, valid)
        except action_grammar.ParseError as exc:
            reprompted = True
            correction = f"{prompt}\n{action_grammar.reprompt_message(valid, str(exc))}\nACTION:"
            response = self.backbone.generate(correction, memory_embeddings)
            try:
                action = action_grammar.parse(response, valid)
            except action_grammar.ParseError:
                # Terminal step with an unparseable response: the text is kept
                # as the answer rather than the episode being dropped, and the
                # same rule is applied to every method.
                try:
                    action = action_grammar.salvage_answer(response)
                except action_grammar.ParseError:
                    action = action_grammar.Action(kind="answer", answer="no answer")

        return Step(
            prompt=prompt,
            response=response,
            action=action,
            intervention_class=intervention_class,
            reprompted=reprompted,
            n_tokens=memory_embeddings.shape[0],
        )

    # --------------------------------------------------------- auxiliaries --
    def region_logits(self, output: MemoryOutput, batch: MemoryBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scores over the addressable regions, used by the sensing objective."""
        room_mask = (batch.token_types == 1) & batch.token_mask
        return self.action_head(output.tokens, room_mask), room_mask

    def stopping_logits(self, output: MemoryOutput) -> torch.Tensor:
        return self.stopping_head(pool_memory(output.tokens, output.token_mask))


def _restate(
    supports: Sequence[Support],
    decoded: torch.Tensor,
    belief: FieldBelief,
) -> List[Support]:
    """Recompute support statistics from a decoded counterfactual field.

    The descriptors of the counterfactual memory then quote predicted values
    rather than the factual ones, which is what the model is asked to compare
    against.
    """
    from ..memory.batching import FIELD_MEAN_DBM, FIELD_SCALE_DB

    from ..raster import area_average_pool, bilinear_upsample

    mean = decoded[0].detach().cpu().float().numpy() * FIELD_SCALE_DB + FIELD_MEAN_DBM
    log_variance = decoded[1].detach().cpu().float().numpy()
    height, width = mean.shape
    xs = np.linspace(belief.bounds[0], belief.bounds[2], width)
    ys = np.linspace(belief.bounds[1], belief.bounds[3], height)

    # The decoded raster need not match the belief it came from, so the validity
    # mask is carried across rather than dropped: statistics quoted in a
    # descriptor must not include cells outside the mapped floor.
    valid = belief.valid.astype(np.float64)
    if valid.shape != mean.shape:
        valid = (area_average_pool(valid, height) if valid.shape[0] > height
                 else bilinear_upsample(valid, height))
    edited_belief = FieldBelief(xs=xs, ys=ys, mean=mean, variance=np.exp(log_variance),
                                valid=valid > 0.5)

    out: List[Support] = []
    for support in supports:
        clone = copy.copy(support)
        clone.statistics = dict(edited_belief.region_statistics(support.rect))
        out.append(clone)
    return out
