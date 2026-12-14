"""Shared fixtures.

``make_plane`` builds a small synthetic data plane - a row of rooms with a
signal peak in the first and uncertainty growing to the right - so that the
memory, the policy and the loop can be exercised without running the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest

from flame.data_plane import DataPlane, FieldBelief, RobotState
from flame.scene_graph import GraphNode, SceneGraph


def make_plane(rooms: int = 3, resolution: int = 64) -> DataPlane:
    """A small synthetic data plane: a row of rooms with a peak in the first."""
    graph = SceneGraph()
    width = 4.0
    for index in range(rooms):
        graph.add_node(
            GraphNode(
                node_id=f"Room_{index + 1}",
                kind="room",
                label="room",
                centroid=(width * index + width / 2, 2.0),
                extent=(width, 4.0),
                observations=5,
            )
        )
    graph.add_node(
        GraphNode(node_id="object_001", kind="object", label="desk",
                  centroid=(1.5, 1.5), extent=(1.0, 0.6), observations=4)
    )
    graph.add_edge("object_001", "Room_1", "containment")
    for index in range(rooms - 1):
        graph.add_edge(f"Room_{index + 1}", f"Room_{index + 2}", "adjacency")

    xs = np.linspace(0.0, width * rooms, resolution)
    ys = np.linspace(0.0, 4.0, resolution)
    gx, gy = np.meshgrid(xs, ys)
    mean = -40.0 - 2.0 * np.hypot(gx - 1.0, gy - 1.0)
    variance = 1.0 + 6.0 * (gx / max(gx.max(), 1e-6))
    belief = FieldBelief(xs=xs, ys=ys, mean=mean, variance=variance)

    return DataPlane(
        graph=graph,
        belief=belief,
        robot=RobotState(x=1.0, y=1.0, theta=0.0, remaining_steps=10),
    )



@pytest.fixture
def plane() -> DataPlane:
    return make_plane()
