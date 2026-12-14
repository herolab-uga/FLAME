"""End-to-end checks of the policy and the closed loop.

The backbone is replaced by a scripted stub so the loop can be exercised without
a language model: it records the prompts it is given and returns a fixed
sequence of actions. That is enough to check the parts the harness owns - what
the prompt contains, how memory is projected, how an action is parsed, when
sensing happens and how an episode terminates.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import pytest

torch = pytest.importorskip("torch")

from flame.agent.loop import run_episode, run_fixed_evidence
from flame.llm.policy import FLaME, PolicyConfig
from flame.llm.prompt import MEMORY_PLACEHOLDER, SYSTEM_PROMPT
from flame.memory.memory import HierarchicalSpatialMemory, MemoryConfig
from flame.memory.supports import SupportConfig

from conftest import make_plane


class StubBackbone:
    """A backbone that replays a fixed script and records what it was asked."""

    embedding_width = 64

    def __init__(self, script: Sequence[str]):
        self.script = list(script)
        self.prompts: List[str] = []
        self.memory_sizes: List[int] = []

    def generate(self, prompt: str, memory_embeddings: Optional[torch.Tensor] = None) -> str:
        self.prompts.append(prompt)
        self.memory_sizes.append(0 if memory_embeddings is None else int(memory_embeddings.shape[0]))
        return self.script[min(len(self.prompts) - 1, len(self.script) - 1)]


class StubEnvironment:
    """A two-step environment: navigating adds measurements to the same plane."""

    def __init__(self, plane):
        self.plane = plane
        self.visited: List[str] = []

    def data_plane(self):
        return self.plane

    def navigate(self, region_id: str):
        self.visited.append(region_id)

        class Result:
            measurements = 12
            distance_m = 3.5
            success = True

        return Result()


def make_policy(backbone, use_counterfactual: bool = True) -> FLaME:
    policy = FLaME(
        memory=HierarchicalSpatialMemory(MemoryConfig(width=64)),
        backbone=backbone,
        config=PolicyConfig(use_counterfactual=use_counterfactual),
        support_config=SupportConfig(max_tokens=40),
    )
    return policy.eval()


ANSWER = '{"action":"answer","answer":"Room_1 averages -46.20 dBm."}'
NAVIGATE = '{"action":"navigate","region_id":"Room_2"}'


def test_prompt_carries_the_documented_blocks():
    backbone = StubBackbone([ANSWER])
    policy = make_policy(backbone)
    with torch.no_grad():
        policy.act("What is the average signal in Room_1?", make_plane())

    prompt = backbone.prompts[0]
    assert SYSTEM_PROMPT.splitlines()[0] in prompt
    for block in ("QUESTION:", "ROBOT_STATE:", "VALID_REGIONS:", "SCENE_GRAPH_JSON:",
                  "FACTUAL_MEMORY:", "ACTION:"):
        assert block in prompt


def test_one_placeholder_is_emitted_per_projected_token():
    backbone = StubBackbone([ANSWER])
    policy = make_policy(backbone)
    with torch.no_grad():
        policy.act("What is the average signal in Room_1?", make_plane())
    assert backbone.prompts[0].count(MEMORY_PLACEHOLDER) == backbone.memory_sizes[0]


def test_scene_graph_serialisation_hides_privileged_fields():
    backbone = StubBackbone([ANSWER])
    policy = make_policy(backbone)
    with torch.no_grad():
        policy.act("Which room is strongest?", make_plane())
    prompt = backbone.prompts[0]
    for leaked in ("material", "path_loss", "power_dbm", "noise_std"):
        assert leaked not in prompt


def test_answer_terminates_the_episode_without_sensing():
    backbone = StubBackbone([ANSWER])
    policy = make_policy(backbone)
    environment = StubEnvironment(make_plane())
    with torch.no_grad():
        episode = run_episode(policy, environment, "What is the average signal in Room_1?")
    assert episode.interaction_steps == 0
    assert environment.visited == []
    assert "-46.20" in episode.answer


def test_navigation_updates_the_episode_then_answers():
    backbone = StubBackbone([NAVIGATE, ANSWER])
    policy = make_policy(backbone)
    environment = StubEnvironment(make_plane())
    with torch.no_grad():
        episode = run_episode(policy, environment, "Is Room_2 usable?")
    assert environment.visited == ["Room_2"]
    assert episode.interaction_steps == 1
    assert episode.measurements == 12
    assert episode.distance_m == pytest.approx(3.5)


def test_budget_limit_forces_an_answer():
    backbone = StubBackbone([NAVIGATE])
    policy = make_policy(backbone)
    environment = StubEnvironment(make_plane())
    with torch.no_grad():
        episode = run_episode(policy, environment, "Is Room_2 usable?", interaction_limit=3)
    assert episode.budget_exhausted
    assert episode.interaction_steps <= 3
    assert episode.answer


def test_invalid_region_triggers_exactly_one_reprompt():
    backbone = StubBackbone(['{"action":"navigate","region_id":"Room_99"}', ANSWER])
    policy = make_policy(backbone)
    with torch.no_grad():
        step = policy.act("Is Room_2 usable?", make_plane())
    assert step.reprompted
    assert len(backbone.prompts) == 2
    assert "rejected" in backbone.prompts[1]
    assert step.action.is_answer


def test_fixed_evidence_never_senses():
    backbone = StubBackbone([NAVIGATE])
    policy = make_policy(backbone)
    environment = StubEnvironment(make_plane())
    with torch.no_grad():
        episode = run_fixed_evidence(policy, environment, "Is Room_2 usable?")
    assert environment.visited == []
    assert episode.interaction_steps == 0


def test_disabling_the_counterfactual_model_removes_the_edited_memory():
    """The block is absent, though the action grammar still mentions the name."""
    question = "What happens if we move the access point to Room_3?"
    plane = make_plane()

    backbone = StubBackbone([ANSWER])
    policy = make_policy(backbone, use_counterfactual=False)
    with torch.no_grad():
        policy.act(question, plane)
    assert "\nCOUNTERFACTUAL_MEMORY:" not in backbone.prompts[0]

    with torch.no_grad():
        output, batch, supports = policy.build_memory(plane)
        edited, patch_supports, _ = policy.counterfactual_memory(
            question, output, batch, supports, plane
        )
    assert edited is None and patch_supports == []


def test_the_transition_runs_on_patch_tokens_when_an_edit_is_inferred():
    """With the model enabled, a non-null class produces one counterfactual
    token per factual patch token, and the shared decoder maps them to a
    field of the same shape as the reconstruction."""
    plane = make_plane()
    policy = make_policy(StubBackbone([ANSWER]))
    with torch.no_grad():
        output, batch, supports = policy.build_memory(plane)
        patch_mask = (batch.token_types == 2) & batch.token_mask
        n_patches = int(patch_mask.sum())

        # Bypass the class prediction so the check does not depend on an
        # untrained head choosing a non-null class.
        indices = torch.nonzero(patch_mask[0], as_tuple=False).flatten()
        prediction = policy.intervention_encoder(
            [question_for_edit()], output.tokens, output.token_mask,
            node_features=output.node_features,
            node_kind_masks={"room": (batch.node_kinds == 0) & batch.node_mask},
        )
        from flame.counterfactual.transition import pack_parameters
        scalars, categoricals = pack_parameters(prediction.scalars, prediction.categoricals)
        edited = policy.transition(
            output.tokens[:, indices],
            torch.ones(1, n_patches, dtype=torch.bool),
            torch.tensor([5]),                       # move_source, a non-null class
            scalars, categoricals, prediction.position, prediction.latent,
        )
        decoded = policy.counterfactual_field(edited, batch)

    assert edited.shape[1] == n_patches
    assert decoded.shape == output.reconstruction.shape


def question_for_edit() -> str:
    return "What happens if we move the access point to Room_3?"


def test_baseline_shares_the_prompt_and_the_parser():
    from flame.eval.baselines import BaselineConfig, PromptBaseline

    backbone = StubBackbone([ANSWER])
    baseline = PromptBaseline(backbone, BaselineConfig(representation="patch_tokens"))
    step = baseline.act("Which room is strongest?", make_plane())

    prompt = backbone.prompts[0]
    assert SYSTEM_PROMPT.splitlines()[0] in prompt
    assert MEMORY_PLACEHOLDER not in prompt          # no projected memory
    assert "[patch=" in prompt
    assert step.action.is_answer


def test_flattened_posterior_baseline_serialises_the_raster():
    from flame.eval.baselines import BaselineConfig, PromptBaseline

    backbone = StubBackbone([ANSWER])
    baseline = PromptBaseline(backbone, BaselineConfig(representation="flattened_posterior"))
    baseline.act("Which room is strongest?", make_plane())
    assert "POSTERIOR:" in backbone.prompts[0]
    assert "mean_dbm" in backbone.prompts[0]


def test_the_forced_answer_removes_navigation_from_the_last_step():
    """At the budget limit the prompt says so and no region is offered, so a
    navigation decision cannot leave the episode unanswered."""
    backbone = StubBackbone([NAVIGATE, NAVIGATE, "the strongest region is Room_1"])
    policy = make_policy(backbone)
    environment = StubEnvironment(make_plane())
    with torch.no_grad():
        episode = run_episode(policy, environment, "Which region is strongest?",
                              interaction_limit=2)
    assert episode.budget_exhausted
    assert "budget is exhausted" in backbone.prompts[-1]
    assert episode.answer


def test_the_budget_limit_removes_navigation_from_the_action_space():
    """At the limit the model is told to answer, and a navigation decision is
    no longer parseable, so an episode cannot end without an answer."""
    backbone = StubBackbone([NAVIGATE, ANSWER])
    policy = make_policy(backbone)
    with torch.no_grad():
        step = policy.act("Is Room_2 usable?", make_plane(), force_answer=True)
    assert "budget is exhausted" in backbone.prompts[0]
    assert step.action.is_answer


def test_an_unparseable_terminal_response_is_kept_as_the_answer():
    """After the one permitted reprompt the last response is salvaged, so a
    formatting failure costs the rubric rather than dropping the episode."""
    backbone = StubBackbone(["no json here", "Room_1 is the strongest at -46 dBm."])
    policy = make_policy(backbone)
    with torch.no_grad():
        step = policy.act("Which room is strongest?", make_plane(), force_answer=True)
    assert step.reprompted
    assert step.action.is_answer
    assert "Room_1" in step.action.answer
