"""Closed-loop embodied reasoning.

    for t = 0 .. L-1:
        construct the factual memory M_t
        if the question carries an intervention, infer e, z_cf and build M_cf
        obtain one constrained action from the language model
        if it is an answer, return it
        otherwise plan to the selected region, collect observations, update the
        data plane and rebuild memory
    return the budget-limited answer

The environment is anything that offers ``navigate`` and ``data_plane``: the
simulator and the physical system both do, and the loop cannot tell them apart.
Geometry stays with the planner; the model only ever decides which region needs
evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol

from ..data_plane import DataPlane
from ..llm.policy import FLaME, Step


class Environment(Protocol):
    def navigate(self, region_id: str) -> Any: ...
    def data_plane(self) -> DataPlane: ...


@dataclass
class Episode:
    """The record of one question answered in one environment."""

    question: str
    answer: str
    steps: List[Step] = field(default_factory=list)
    visited: List[str] = field(default_factory=list)
    measurements: int = 0
    distance_m: float = 0.0
    budget_exhausted: bool = False
    invalid_actions: int = 0

    @property
    def interaction_steps(self) -> int:
        """Completed navigation actions before the final answer, the l_i of the
        embodied score."""
        return len(self.visited)

    def summary(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "steps": self.interaction_steps,
            "visited": list(self.visited),
            "measurements": self.measurements,
            "distance_m": round(self.distance_m, 2),
            "budget_exhausted": self.budget_exhausted,
            "invalid_actions": self.invalid_actions,
        }


def run_episode(
    policy: FLaME,
    environment: Environment,
    question: str,
    interaction_limit: int = 10,
    interventions_allowed: bool = True,
) -> Episode:
    """Answer one question, sensing when the current evidence is insufficient."""
    episode = Episode(question=question, answer="")

    for step_index in range(interaction_limit):
        plane = environment.data_plane()
        last_step = step_index == interaction_limit - 1

        step = policy.act(question, plane, interventions_allowed=interventions_allowed)
        episode.steps.append(step)
        episode.invalid_actions += int(step.reprompted)

        if step.action.is_answer:
            episode.answer = step.action.answer or ""
            return episode

        if last_step:
            # At the limit the model must answer from the evidence it has; a
            # navigation decision here would leave the episode unanswered.
            episode.budget_exhausted = True
            break

        result = environment.navigate(step.action.region_id)
        episode.visited.append(step.action.region_id)
        episode.measurements += getattr(result, "measurements", 0)
        episode.distance_m += getattr(result, "distance_m", 0.0)

    plane = environment.data_plane()
    final = policy.act(question, plane, interventions_allowed=interventions_allowed,
                       force_answer=True)
    episode.steps.append(final)
    episode.answer = final.action.answer or final.response.strip()
    episode.budget_exhausted = True
    return episode


def run_fixed_evidence(
    policy: FLaME,
    environment: Environment,
    question: str,
    interventions_allowed: bool = True,
) -> Episode:
    """Answer without gathering further evidence.

    The fixed-evidence condition reports how far the current data plane alone
    carries a method; no embodied score is computed for it, because no
    interaction takes place.
    """
    plane = environment.data_plane()
    step = policy.act(question, plane, interventions_allowed=interventions_allowed)
    answer = step.action.answer if step.action.is_answer else step.response.strip()
    return Episode(question=question, answer=answer or "", steps=[step])
