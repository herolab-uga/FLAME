"""Baseline policies.

The baselines differ from FLaME in one thing: how the field belief reaches the
language model. Everything else - the prompt, the demonstrations, the serialised
scene graph, the action grammar, the parser, the planner, the interaction budget
and the evaluation protocol - is shared, so a difference in score cannot come
from the interface.

    flattened posterior (FP)   the mean and variance rasters serialised as
                               numerical arrays
    patch tokens (PT)          the same raster divided into uniform cells, each
                               with its position and regional statistics

Neither receives hierarchical supports or a counterfactual memory. Proprietary
models are evaluated with the flattened posterior because their interfaces do
not accept projected memory tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ..data_plane import DataPlane
from ..llm import action as action_grammar
from ..llm.policy import Step
from ..llm.prompt import (DEFAULT_DEMONSTRATIONS, Demonstration, build_prompt,
                          flattened_posterior, uniform_patch_descriptors)

REPRESENTATIONS = ("flattened_posterior", "patch_tokens")


@dataclass
class BaselineConfig:
    representation: str = "patch_tokens"
    patch_tokens: int = 54
    flattened_resolution: int = 48
    demonstrations: Sequence[Demonstration] = field(
        default_factory=lambda: list(DEFAULT_DEMONSTRATIONS)
    )

    def __post_init__(self) -> None:
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"unknown representation {self.representation!r}")


class PromptBaseline:
    """A language model reading the belief as text, with no learned memory."""

    def __init__(self, backbone, config: Optional[BaselineConfig] = None):
        self.backbone = backbone
        self.config = config or BaselineConfig()

    def field_lines(self, plane: DataPlane) -> List[str]:
        if self.config.representation == "flattened_posterior":
            return ["POSTERIOR: " + flattened_posterior(plane, self.config.flattened_resolution)]
        return uniform_patch_descriptors(plane, self.config.patch_tokens)

    def act(self, question: str, plane: DataPlane, interventions_allowed: bool = True) -> Step:
        parts = build_prompt(
            question, plane, self.field_lines(plane), (), self.config.demonstrations,
            with_placeholders=False,
        )
        prompt = parts.render()
        response = self.backbone.generate(prompt)
        valid = plane.valid_regions()

        reprompted = False
        try:
            parsed = action_grammar.parse(response, valid)
        except action_grammar.ParseError as exc:
            reprompted = True
            correction = f"{prompt}\n{action_grammar.reprompt_message(valid, str(exc))}\nACTION:"
            response = self.backbone.generate(correction)
            try:
                parsed = action_grammar.parse(response, valid)
            except action_grammar.ParseError:
                parsed = action_grammar.Action(kind="answer", answer=response.strip() or "no answer")

        return Step(
            prompt=prompt,
            response=response,
            action=parsed,
            intervention_class=-1,
            reprompted=reprompted,
            n_tokens=0,
        )
