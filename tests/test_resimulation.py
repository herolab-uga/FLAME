"""Checks on the analytic re-simulation control."""

from __future__ import annotations

import numpy as np
import pytest

from flame.eval import resimulation
from flame_sim.environment import SimulatedEnvironment
from flame_sim.interventions import Intervention
from flame_sim.layout import generate_scene
from flame_sim.propagation import RadioField


@pytest.fixture(scope="module")
def setting():
    scene = generate_scene(5001, "simple", "test")
    environment = SimulatedEnvironment(scene, seed=2)
    plane = environment.reset(initial_budget=120)
    return scene, plane


def test_the_oracle_level_renders_the_true_scene(setting):
    scene, plane = setting
    result = resimulation.resimulate(plane, scene, [Intervention("null", {})], "oracle", 64)
    _, _, truth = RadioField(scene).raster(64)
    assert np.allclose(result.field, truth)


def test_the_estimated_scene_is_built_from_the_observed_graph_only(setting):
    scene, plane = setting
    estimated = resimulation.scene_from_graph(plane, scene, "estimated")

    assert set(estimated.rooms) <= set(plane.graph.region_ids())
    assert all(w.material == resimulation.INFERRED_MATERIAL for w in estimated.walls)
    assert estimated.noise_std_db == 0.0
    # Source hypotheses are read off the posterior, not copied from the scene.
    assert all(s.source_id.startswith("hypothesis_") for s in estimated.sources)


def test_oracle_materials_recover_the_true_classes(setting):
    scene, plane = setting
    estimated = resimulation.scene_from_graph(plane, scene, "estimated_materials")
    if not estimated.walls:
        pytest.skip("no inferred partition on this scene")
    assert {w.material for w in estimated.walls} <= {w.material for w in scene.walls}


def test_an_intervention_moves_the_re_simulated_field(setting):
    scene, plane = setting
    away = (scene.bounds.x1 - 1.0, scene.bounds.y1 - 1.0)

    before = resimulation.resimulate(plane, scene, [Intervention("null", {})], "estimated", 64)
    after = resimulation.resimulate(
        plane, scene,
        [Intervention("move_source", {"source_id": "hypothesis_1", "position": away})],
        "estimated", 64,
    )
    assert not np.allclose(before.field, after.field)


def test_comparing_levels_reports_one_error_per_level(setting):
    scene, plane = setting
    _, _, target = RadioField(scene).raster(64)
    errors = resimulation.compare_levels(plane, scene, [Intervention("null", {})], target, 64)

    assert set(errors) == set(resimulation.LEVELS)
    assert errors["oracle"] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(errors["estimated"])
