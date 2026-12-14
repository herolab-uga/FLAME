"""Checks on the baseline representations, the re-simulation control and the
reporting the evaluation driver produces."""

from __future__ import annotations

import numpy as np
import pytest

from flame.eval.run import deterministic_summary, summarise_calibration
from flame.llm.prompt import patch_grid, uniform_patch_descriptors
from flame_sim.interventions import Intervention, apply_all
from flame_sim.layout import generate_scene
from flame_sim.propagation import RadioField

from conftest import make_plane


def test_patch_baseline_spends_its_token_budget():
    """A square grid would waste part of a budget that is not a perfect square."""
    plane = make_plane()
    for budget in (54, 118, 236):
        assert len(uniform_patch_descriptors(plane, budget)) == budget


def test_patch_grid_follows_the_shape_of_the_map():
    wide = patch_grid(54, aspect=3.0)
    tall = patch_grid(54, aspect=1 / 3.0)
    assert wide[0] * wide[1] == 54 and tall[0] * tall[1] == 54
    assert wide[1] > wide[0] and tall[0] > tall[1]


def test_patch_descriptors_tile_the_map_without_gaps():
    plane = make_plane()
    descriptors = uniform_patch_descriptors(plane, 12)
    assert len(descriptors) == 12
    assert all(line.startswith("[patch=") for line in descriptors)


@pytest.fixture(scope="module")
def resimulation_case():
    from flame_sim.environment import SimulatedEnvironment

    scene = generate_scene(21, "medium", "train")
    environment = SimulatedEnvironment(scene, seed=2)
    plane = environment.reset(initial_budget=150)
    edit = [Intervention("move_source", {"source_id": scene.sources[0].source_id,
                                         "position": scene.rooms["Room_3"].centroid})]
    _, _, target = RadioField(apply_all(scene, edit)).raster(128)
    return plane, scene, edit, target


def test_oracle_resimulation_reproduces_the_target(resimulation_case):
    from flame.eval.resimulation import compare_levels

    plane, scene, edit, target = resimulation_case
    errors = compare_levels(plane, scene, edit, target)
    assert errors["oracle"] == pytest.approx(0.0, abs=1e-6)


def test_estimated_resimulation_is_worse_than_the_oracle(resimulation_case):
    """The estimated graph carries every mapping error into the prediction,
    which is what makes it the realisable control rather than an upper bound."""
    from flame.eval.resimulation import compare_levels

    plane, scene, edit, target = resimulation_case
    errors = compare_levels(plane, scene, edit, target)
    assert np.isfinite(errors["estimated"])
    assert errors["estimated"] > errors["oracle"]


def test_resimulation_rebinds_identities_to_the_estimated_scene(resimulation_case):
    from flame.eval.resimulation import rebind, scene_from_graph

    plane, scene, edit, _ = resimulation_case
    estimated = scene_from_graph(plane, scene, "estimated")
    rebound = rebind(edit[0], scene, estimated)
    assert rebound is not None
    assert rebound.parameters["source_id"] != edit[0].parameters["source_id"]
    assert estimated.source_by_id(rebound.parameters["source_id"]) is not None


def test_resimulation_reports_an_edit_it_cannot_express(resimulation_case):
    """The estimated scene has no door entities, so a door edit cannot be
    re-simulated; that is reported rather than silently applied elsewhere."""
    from flame.eval.resimulation import rebind, scene_from_graph

    plane, scene, _, _ = resimulation_case
    estimated = scene_from_graph(plane, scene, "estimated")
    door = Intervention("close_door", {"door_id": scene.doors[0].door_id})
    assert rebind(door, scene, estimated) is None


def test_deterministic_summary_excludes_explanatory():
    entries = [
        {"category": "spatial", "deterministic": {"passed": True}},
        {"category": "spatial", "deterministic": {"passed": False}},
        {"category": "explanatory", "deterministic": {"passed": False}},
    ]
    summary = deterministic_summary(entries)
    assert "explanatory" not in summary
    assert summary["spatial"] == pytest.approx(50.0)
    assert summary["subset"] == pytest.approx(50.0)


def test_calibration_is_grouped_by_sampling_density():
    records = [
        {"budget": 30.0, "coverage_90": 0.8, "nlpd": 2.4, "field_rmse_db": 9.0},
        {"budget": 250.0, "coverage_90": 0.9, "nlpd": 1.7, "field_rmse_db": 4.0},
    ]
    grouped = summarise_calibration(records)
    assert set(grouped) == {"t_20_50", "t_201_300"}
    assert grouped["t_201_300"]["coverage_90"] == pytest.approx(0.9)
