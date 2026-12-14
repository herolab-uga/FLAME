"""End-to-end generation: an episode, a data plane and the questions built on it.

These run the simulator, so they are slower than the rest of the suite. What
they guard is the property that makes the corpus usable at all: a question may
only refer to what the agent could actually resolve.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from scipy.spatial import cKDTree

from flame_sim.environment import SimulatedEnvironment
from flame_sim.layout import generate_scene
from flame_sim.qa.generate import generate_for_scene
from flame_sim.qa.programs import registry
from flame_sim.qa.schema import CATEGORIES, load_templates
from flame_sim.qa.tolerances import check

TEMPLATE_PACK = "flame_sim/templates/example_pack.json"
REGION = re.compile(r"\bRoom_\d+\b")


@pytest.fixture(scope="module")
def generated():
    scene = generate_scene(5000, "simple", "test")
    environment = SimulatedEnvironment(scene, seed=1)
    plane = environment.reset(initial_budget=60)
    questions = generate_for_scene(
        scene, plane, load_templates(TEMPLATE_PACK),
        environment.perception.observed_room_supports(),
        np.random.default_rng(0), "test",
    )
    return scene, environment, plane, questions


def test_the_episode_produces_a_usable_plane(generated):
    scene, environment, plane, _ = generated
    assert environment.n_measurements > 0
    assert plane.belief.mean.shape == plane.belief.variance.shape
    assert plane.belief.valid.any()
    assert plane.valid_regions()
    assert plane.robot.remaining_steps == 10


def test_the_belief_is_finite_and_bounded(generated):
    _, environment, plane, _ = generated
    mask = plane.belief.valid
    assert np.isfinite(plane.belief.mean[mask]).all()
    assert (plane.belief.variance[mask] > 0).all()
    assert plane.belief.mean[mask].min() > -160.0


def test_uncertainty_falls_where_the_robot_measured(generated):
    _, environment, plane, _ = generated
    measured = environment.gp.X
    if len(measured) < 5:
        pytest.skip("too few retained measurements")
    xs, ys = plane.belief.xs, plane.belief.ys
    gx, gy = np.meshgrid(xs, ys)
    points = np.stack([gx.ravel(), gy.ravel()], axis=1)
    distance = cKDTree(measured).query(points)[0].reshape(plane.belief.shape)

    near = plane.belief.valid & (distance < 0.5)
    far = plane.belief.valid & (distance > 2.0)
    if not (near.any() and far.any()):
        pytest.skip("no contrast in sampling density")
    assert plane.belief.variance[near].mean() < plane.belief.variance[far].mean()


def test_questions_only_name_mapped_regions(generated):
    _, _, _, questions = generated
    mapped = set(questions.alias.values())
    assert questions.questions
    for record in questions.questions:
        for name in REGION.findall(record.question + " " + record.answer):
            assert name in mapped, f"{record.template_id} names the unmapped {name}"


def test_generated_answers_pass_their_own_deterministic_check(generated):
    """The reference answer must satisfy the rule its target is graded by.

    A template whose wording drops the value its program computed would still
    read well; this is what catches it.
    """
    _, _, _, questions = generated
    for record in questions.questions:
        if record.target.fields.get("deterministic") is False:
            continue
        result = check(record.target.target_type, record.target.value,
                       record.answer, record.target.fields)
        assert result.passed, f"{record.template_id}: {result.rule} - {result.detail}"


def test_every_question_carries_a_relevance_set(generated):
    _, _, _, questions = generated
    mapped = set(questions.alias.values())
    for record in questions.questions:
        assert record.target.regions_required
        assert set(record.target.regions_required) <= mapped


def test_counterfactual_questions_record_their_intervention(generated):
    _, _, _, questions = generated
    counterfactual = [q for q in questions.questions if q.category == "counterfactual"]
    if not counterfactual:
        pytest.skip("no counterfactual question in this scene")
    for record in counterfactual:
        assert record.is_counterfactual
        assert all(i["class"] != "null" for i in record.interventions)


def test_factual_questions_carry_no_intervention(generated):
    _, _, _, questions = generated
    for record in questions.questions:
        if record.category != "counterfactual":
            assert not record.interventions


def test_every_registered_program_declares_a_known_category():
    for name, spec in registry().items():
        assert spec.category in CATEGORIES, name
        if spec.needs_intervention:
            assert spec.category == "counterfactual", name
