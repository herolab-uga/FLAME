"""The incremental scene graph the simulator builds from what the camera sees."""

from __future__ import annotations

import pytest

from flame.perception.incremental_graph import _overlap_fraction
from flame_sim.environment import SimulatedEnvironment
from flame_sim.layout import generate_scene
from flame_sim.qa.tolerances import check


@pytest.fixture(scope="module")
def explored():
    scene = generate_scene(2, "simple", "train")
    environment = SimulatedEnvironment(scene, seed=0)
    plane = environment.reset(initial_budget=60)
    return scene, environment, plane


def test_objects_in_view_are_observed(explored):
    """An object's position is its centre, which lies inside its own occupied
    footprint; the sight line must not be blocked by the object itself."""
    scene, _, plane = explored
    objects = plane.graph.of_kind("object")
    assert len(objects) >= len(scene.objects) // 2, (
        f"only {len(objects)} of {len(scene.objects)} objects observed after 60 measurements"
    )
    regions = {r.node_id for r in plane.graph.regions}
    for node in objects:
        hosts = [n for n in plane.graph.neighbours(node.node_id, "containment") if n in regions]
        assert hosts, f"{node.node_id} ({node.label}) is not contained in any region"


@pytest.mark.parametrize("complexity,seed", [("medium", 4), ("complex", 9)])
def test_provisional_regions_stay_inside_one_room(complexity, seed):
    """Observed free space is cut at doorways, so a provisional region is part of
    one room and never the bounding box of the whole explored building."""
    scene = generate_scene(seed, complexity, "train")
    environment = SimulatedEnvironment(scene, seed=0)
    plane = environment.reset(initial_budget=30)
    provisional = [n for n in plane.graph.regions if n.provisional]
    assert provisional
    for node in provisional:
        best = max(_overlap_fraction(node.support, room.rect.as_tuple()) for room in scene.rooms.values())
        assert best >= 0.5, f"{node.node_id} {node.support} spans several rooms"


def test_mapped_rooms_retire_their_provisional_regions(explored):
    scene, _, plane = explored
    rooms = [n for n in plane.graph.regions if not n.provisional]
    provisional = [n for n in plane.graph.regions if n.provisional]
    if len(rooms) == len(scene.rooms):
        assert not provisional


@pytest.mark.parametrize("answer,feasible", [
    ("The evidence in Room_2 is insufficient: the posterior standard deviation there is 4.1 dB "
     "against a 3.0 dB requirement.", False),
    ("The evidence in Room_2 is sufficient: the posterior standard deviation there is 1.2 dB "
     "against a 3.0 dB requirement.", True),
    ("no path loss exponent in [1.6, 4] reaches 90% coverage above -70 dBm; the best attainable "
     "coverage is 71.0%.", False),
    ("even 3 additional sources reach only 81.0% coverage above -67 dBm, short of the 95% target.", False),
    ("adding 1 more source reaches 96.0% coverage above -67 dBm.", True),
])
def test_feasibility_rule_reads_the_reference_wording(answer, feasible):
    assert check("feasibility", feasible, answer, {}).passed
    assert not check("feasibility", not feasible, answer, {}).passed
