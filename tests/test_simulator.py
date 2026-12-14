"""Checks on the simulator: generation constraints, physics and interventions."""

from __future__ import annotations

import numpy as np
import pytest

from flame_sim import interventions as iv
from flame_sim import materials as mat
from flame_sim.config import COMPLEXITY_LEVELS, SPLITS
from flame_sim.layout import generate_scene
from flame_sim.occupancy import rooms_reachable
from flame_sim.propagation import RadioField
from flame_sim.scene import Scene

LEVELS = ("simple", "medium", "complex")


@pytest.mark.parametrize("complexity", LEVELS)
def test_generated_scene_meets_its_level(complexity):
    level = COMPLEXITY_LEVELS[complexity]
    for seed in range(4):
        scene = generate_scene(seed, complexity, "train")
        assert len(scene.rooms) == level.n_rooms
        assert len(scene.sources) == level.n_sources
        assert abs(scene.area - level.target_area_m2) / level.target_area_m2 < 0.25
        assert level.doors[0] <= len(scene.doors) <= level.doors[1]
        assert len(scene.objects) >= min(level.objects[0], SPLITS["train"].objects[0])


@pytest.mark.parametrize("complexity", LEVELS)
def test_every_room_is_reachable(complexity):
    scene = generate_scene(3, complexity, "train")
    assert all(rooms_reachable(scene).values())


def test_rooms_do_not_overlap():
    scene = generate_scene(9, "complex", "train")
    rects = [room.rect for room in scene.rooms.values()]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
            overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
            assert overlap_x <= 1e-6 or overlap_y <= 1e-6


def test_split_parameter_ranges_are_respected():
    for split in ("train", "test"):
        spec = SPLITS[split]
        scene = generate_scene(spec.seeds[0] + 5, "medium", split)
        for source in scene.sources:
            assert spec.source_power_dbm[0] <= source.power_dbm <= spec.source_power_dbm[1]
            assert spec.path_loss_exponent[0] <= source.path_loss_exponent <= spec.path_loss_exponent[1]
        assert spec.noise_std_db[0] <= scene.noise_std_db <= spec.noise_std_db[1]


def test_training_split_holds_out_two_material_classes():
    scene = generate_scene(11, "complex", "train")
    used = {w.material for w in scene.walls} | {o.material for o in scene.objects}
    assert not used & set(mat.HELD_OUT_MATERIALS)


def test_field_decays_with_distance():
    scene = generate_scene(2, "simple", "train")
    field = RadioField(scene)
    source = scene.sources[0]
    near = np.array([[source.position[0] + 1.0, source.position[1]]])
    far = np.array([[source.position[0] + 3.0, source.position[1]]])
    assert float(field.at(near)[0]) > float(field.at(far)[0])


def test_attenuation_is_additive_over_crossed_structures():
    scene = generate_scene(4, "medium", "train")
    field = RadioField(scene)
    for room in scene.rooms:
        breakdown = field.breakdown(*scene.rooms[room].centroid)
        for entry in breakdown["per_source"]:
            expected = sum(c["attenuation_db"] for c in entry["crossed"])
            assert abs(entry["structure_loss_db"] - expected) < 1e-9


def test_closing_a_door_only_lowers_the_field():
    scene = generate_scene(6, "medium", "train")
    open_doors = [d for d in scene.doors if d.is_open]
    if not open_doors:
        pytest.skip("scene has no open door")
    field = RadioField(scene)
    _, _, before = field.raster(64)

    edited = iv.apply(scene, iv.Intervention("close_door", {"door_id": open_doors[0].door_id,
                                                            "material": "wood"}))
    _, _, after = RadioField(edited).raster(64)
    assert after.max() <= before.max() + 1e-6


def test_null_intervention_changes_nothing():
    scene = generate_scene(8, "simple", "train")
    _, _, before = RadioField(scene).raster(64)
    _, _, after = RadioField(iv.apply(scene, iv.Intervention("null", {}))).raster(64)
    assert np.allclose(before, after)


def test_every_intervention_class_applies():
    scene = generate_scene(31, "complex", "test")
    rng = np.random.default_rng(0)
    for entry in iv.INTERVENTION_CLASSES:
        if not iv._applicable(scene, entry.name):
            continue
        intervention = iv.sample(scene, rng, "test", name=entry.name)
        edited = iv.apply(scene, intervention)
        assert isinstance(edited, Scene)
        assert edited is not scene


def test_held_out_compositions_appear_only_in_the_test_split():
    scene = generate_scene(31, "complex", "test")
    rng = np.random.default_rng(1)
    held_out = {tuple(sorted(pair)) for pair in iv.HELD_OUT_COMPOSITIONS}

    for _ in range(20):
        pair = iv.sample_composition(scene, rng, "train")
        if len(pair) == 2:
            assert tuple(sorted(p.name for p in pair)) not in held_out


def test_scene_round_trips_through_json(tmp_path):
    scene = generate_scene(5, "medium", "train")
    path = tmp_path / "scene.json"
    scene.save(str(path))
    restored = Scene.load(str(path))
    assert restored.scene_id == scene.scene_id
    assert len(restored.rooms) == len(scene.rooms)
    _, _, a = RadioField(scene).raster(48)
    _, _, b = RadioField(restored).raster(48)
    assert np.allclose(a, b)


def test_field_clipping_bounds_the_model_input():
    scene = generate_scene(7, "medium", "train")
    field = RadioField(scene)
    _, _, raster = field.raster(64)
    clipped = field.clipped(raster)
    lo, hi = field.config.field_clip_dbm
    assert clipped.min() >= lo and clipped.max() <= hi
