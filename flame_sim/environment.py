"""The embodied interface of FLaME-Sim.

``SimulatedEnvironment`` is what an agent acts in: it owns the privileged scene,
exposes only what the robot has observed, and implements the two things a policy
can ask for - a region to navigate to, and the resulting data plane.

Sensing follows the physical platform. While driving, RSSI is recorded at 2 Hz,
which at the maximum translational speed gives a measurement roughly every
0.11 m along the route; the GP then thins to 0.15 m. Entities enter the scene
graph only when they fall inside the 87 degree field of view within the 5 m
sensor range, and become persistent nodes only after repeated sightings from
different poses.

The initial data plane is produced by greedy information gathering under a
randomised budget, which spans the under-sampled, efficiently sampled and
well-sampled regimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import DataPlane, FieldBelief, RobotState, SourceHypothesis
from flame.perception.incremental_graph import IncrementalSceneGraph, Observation
from flame.scene_graph import SceneGraph

from .config import SensingConfig, SimulatorConfig
from .geometry import Rect
from .gp import GaussianProcessField
from .occupancy import OccupancyGrid, build_occupancy, reachable_mask
from .planner import (path_length, plan_path,
                      sample_along, select_measurement_point)
from .propagation import RadioField, valid_mask
from .scene import Scene

Point = Tuple[float, float]


@dataclass
class NavigationResult:
    """What one high-level action produced."""

    region_id: str
    success: bool
    measurements: int
    distance_m: float
    waypoints: List[Point] = field(default_factory=list)
    reason: str = ""


class SimulatedEnvironment:
    def __init__(
        self,
        scene: Scene,
        config: Optional[SimulatorConfig] = None,
        seed: int = 0,
        interaction_limit: int = 10,
    ):
        self.scene = scene
        self.config = config or SimulatorConfig()
        self.rng = np.random.default_rng(seed)
        self.field = RadioField(scene, self.config.propagation)
        self.occupancy = build_occupancy(scene, self.config.sensing)
        self.reachable = reachable_mask(self.occupancy, scene.robot_start)
        self.gp = GaussianProcessField(scene.bounds, self.config.gp)
        self.perception = IncrementalSceneGraph()
        self.visibility = _VisibilityMap(self.occupancy, self.config.sensing)

        self.pose: Tuple[float, float, float] = (scene.robot_start[0], scene.robot_start[1], 0.0)
        self.interaction_limit = interaction_limit
        self.steps_taken = 0
        self.travelled_m = 0.0
        self.n_measurements = 0        # observations retained by the GP
        self.n_samples = 0             # raw RSSI readings recorded at 2 Hz
        self._pose_counter = 0
        self._last_observation_pose: Optional[Tuple[float, float, float]] = None
        self._visited: List[Point] = []
        self._candidates: Optional[np.ndarray] = None
        self._graph_cache: Optional[SceneGraph] = None

    # ---------------------------------------------------------------- setup --
    def reset(self, initial_budget: Optional[int] = None) -> DataPlane:
        """Collect the initial data plane by greedy information gathering.

        ``initial_budget`` of zero produces the cold-start condition: no
        measurements and an empty scene graph, in which the policy has to act on
        provisional frontier regions.
        """
        if initial_budget is None:
            lo, hi = self.config.sensing.initial_budget
            initial_budget = int(self.rng.integers(lo, hi + 1))

        self._observe_here()
        stalled = 0
        while self.n_measurements < initial_budget and stalled < 5:
            target = self._greedy_target()
            if target is None:
                break
            before = self.n_measurements
            self._drive_to(target, budget=initial_budget - self.n_measurements)
            # A drive that adds nothing means the target sat inside already
            # sampled space; a few of those in a row means the field is covered.
            stalled = stalled + 1 if self.n_measurements == before else 0
        return self.data_plane()

    # -------------------------------------------------------------- actions --
    def navigate(self, region_id: str, samples_in_region: int = 6) -> NavigationResult:
        """Execute one high-level sensing action.

        The region is turned into a feasible measurement location, the robot
        drives the planned route collecting measurements and observations along
        the way, and then samples greedily inside the region.
        """
        self.steps_taken += 1
        supports = self._region_supports()
        if region_id not in supports:
            return NavigationResult(region_id, False, 0, 0.0, reason="unknown region")

        goal = select_measurement_point(
            self.occupancy, supports[region_id], self._variance_at, self.reachable, self.config.sensing
        )
        if goal is None:
            return NavigationResult(region_id, False, 0, 0.0, reason="no reachable point in region")

        before_measurements, before_distance = self.n_measurements, self.travelled_m
        waypoints = self._drive_to(goal)
        if waypoints is None:
            return NavigationResult(region_id, False, 0, 0.0, reason="planner failure")

        # Greedy uncertainty sampling inside the region after arrival.
        for _ in range(samples_in_region):
            point = select_measurement_point(
                self.occupancy, supports[region_id], self._variance_at, self.reachable,
                self.config.sensing, exclude=self._visited,
            )
            if point is None:
                break
            self._drive_to(point)

        return NavigationResult(
            region_id=region_id,
            success=True,
            measurements=self.n_measurements - before_measurements,
            distance_m=self.travelled_m - before_distance,
            waypoints=waypoints,
        )

    # ----------------------------------------------------------- data plane --
    def belief(self, res: Optional[int] = None) -> FieldBelief:
        res = res or self.config.gp.eval_raster
        posterior = self.gp.raster(res)
        posterior.valid = valid_mask(self.scene, posterior.xs, posterior.ys)
        return posterior

    def data_plane(self, res: Optional[int] = None) -> DataPlane:
        belief = self.belief(res)
        graph = self.graph(belief)
        hypotheses = [
            SourceHypothesis(position=(x, y), strength_dbm=value, region=self._region_of(x, y, graph))
            for x, y, value in self.gp.source_hypotheses(self.belief(self.config.gp.encoder_raster))
        ]
        robot = RobotState(
            x=self.pose[0],
            y=self.pose[1],
            theta=self.pose[2],
            remaining_steps=max(0, self.interaction_limit - self.steps_taken),
            travelled_m=self.travelled_m,
            measurements=self.n_measurements,
        )
        return DataPlane(
            graph=graph,
            belief=belief,
            robot=robot,
            sources=hypotheses,
            occupancy=self._structure_on(belief),
            metadata={"scene_id": self.scene.scene_id, "complexity": self.scene.complexity},
        )

    def _structure_on(self, belief: FieldBelief) -> np.ndarray:
        """The mapped structure resampled onto the raster of the belief."""
        rows, cols = belief.shape
        i = np.clip(((belief.ys[:, None] - self.occupancy.origin[1]) / self.occupancy.resolution)
                    .astype(int), 0, self.occupancy.shape[0] - 1)
        j = np.clip(((belief.xs[None, :] - self.occupancy.origin[0]) / self.occupancy.resolution)
                    .astype(int), 0, self.occupancy.shape[1] - 1)
        return self.occupancy.occupied[i, j]

    def graph(self, belief: Optional[FieldBelief] = None) -> SceneGraph:
        belief = belief or self.belief(self.config.gp.encoder_raster)
        hypotheses = [((x, y), value) for x, y, value in self.gp.source_hypotheses(belief)]
        # Doorways are the structural boundaries the observed free space is cut
        # at. Without the cut, the robot's continuous path keeps everything it
        # has seen in one component, so the only provisional region would be the
        # bounding box of the whole explored building, which no room covers and
        # which therefore is never retired.
        self.perception.update_regions(
            self.visibility.observed, self.visibility.origin, self.visibility.resolution,
            boundaries=self.visibility.doorway_cells(self.scene),
        )
        graph = self.perception.graph(hypotheses)
        self._graph_cache = graph
        return graph

    # -------------------------------------------------------------- driving --
    def _greedy_target(self) -> Optional[Point]:
        """Global greedy information gain over the whole traversable set.

        Candidates are not restricted to the regions observed so far: unsampled
        space carries the prior variance, so the same acquisition function that
        refines a partially measured room also drives the agent through the
        building. This is the sensing baseline the learned region selection is
        compared against.
        """
        candidates = self._candidate_cells()
        if len(candidates) == 0:
            return None
        _, variance = self.gp.predict(candidates)
        if self._visited:
            visited = np.asarray(self._visited)
            distance = np.linalg.norm(candidates[:, None, :] - visited[None, :, :], axis=2).min(axis=1)
            variance = np.where(distance > self.config.gp.thinning_m, variance, -np.inf)
        best = int(np.argmax(variance))
        if not np.isfinite(variance[best]):
            return self._frontier_point()
        return tuple(candidates[best])

    def _variance_at(self, points: np.ndarray) -> np.ndarray:
        return self.gp.predict(np.asarray(points))[1]

    def _candidate_cells(self, stride: int = 8) -> np.ndarray:
        """Sub-sampled reachable free cells used as sensing candidates."""
        if self._candidates is None:
            idx = np.argwhere(self.reachable)[::stride]
            self._candidates = np.array([self.occupancy.to_world(int(i), int(j)) for i, j in idx])
        return self._candidates

    def _frontier_point(self) -> Optional[Point]:
        """The nearest reachable cell that has not been observed yet."""
        unexplored = self.reachable & ~self.visibility.on_occupancy_grid()
        idx = np.argwhere(unexplored)
        if idx.size == 0:
            return None
        here = np.array(self.occupancy.to_cell(self.pose[0], self.pose[1]))
        distance = np.linalg.norm(idx - here[None, :], axis=1)
        i, j = idx[int(np.argmin(distance))]
        return self.occupancy.to_world(int(i), int(j))

    def _drive_to(self, goal: Point, budget: Optional[int] = None) -> Optional[List[Point]]:
        waypoints = plan_path(self.occupancy, (self.pose[0], self.pose[1]), goal)
        if waypoints is None:
            return None

        spacing = self.config.sensing.max_translation_mps / self.config.sensing.rssi_rate_hz
        points = sample_along(waypoints, spacing)
        if budget is not None and len(points) > budget:
            points = points[:budget]
            waypoints = [waypoints[0], points[-1]]

        values = self.field.at(np.asarray(points), noise_rng=self.rng)
        # A reading closer than the thinning distance to an existing support
        # point carries no new information about the field, so the budget is
        # spent on retained observations rather than on raw packets: driving
        # back through an already-sampled corridor is free.
        kept = self.gp.add(np.asarray(points), values)
        self.n_samples += len(points)
        self.n_measurements += kept
        self._visited.extend(points)
        self.travelled_m += path_length(waypoints)

        previous = (self.pose[0], self.pose[1])
        for point in points:
            heading = math.atan2(point[1] - previous[1], point[0] - previous[0]) if point != previous else self.pose[2]
            self.pose = (point[0], point[1], heading)
            previous = point
            self._observe_here()
        return waypoints

    # -------------------------------------------------------------- sensing --
    def _observe_here(self) -> None:
        """Expose the entities inside the current field of view and update the
        observed free space.

        Semantic integration runs at the update rate of the mapping front end
        rather than at every RSSI reading, so the cost of a long drive scales
        with distance travelled instead of with the sampling rate.
        """
        x, y, theta = self.pose
        previous = self._last_observation_pose
        if previous is not None:
            moved = math.hypot(x - previous[0], y - previous[1])
            turned = abs((theta - previous[2] + math.pi) % (2 * math.pi) - math.pi)
            if moved < self.config.sensing.visibility_update_m and turned < math.radians(30):
                return
        self._last_observation_pose = (x, y, theta)
        self._pose_counter += 1
        self.visibility.mark(x, y, theta)

        observations: List[Observation] = []
        for name, room in self.scene.rooms.items():
            if self._visible(x, y, theta, room.centroid) or room.rect.contains(x, y):
                observations.append(
                    Observation(
                        label=room.room_type,
                        kind="room",
                        centroid=self._jitter(room.centroid, 0.05),
                        extent=(room.rect.width, room.rect.height),
                        confidence=0.9,
                        pose_id=self._pose_counter,
                    )
                )
        for obj in self.scene.objects:
            if self._visible(x, y, theta, obj.position):
                observations.append(
                    Observation(
                        label=obj.category,
                        kind="object",
                        centroid=self._jitter(obj.position, 0.04),
                        extent=(obj.size[0], obj.size[1]),
                        confidence=float(np.clip(self.rng.normal(0.85, 0.08), 0.4, 1.0)),
                        pose_id=self._pose_counter,
                    )
                )
        self.perception.integrate(observations)

    def _jitter(self, point: Point, sigma: float) -> Point:
        return (float(point[0] + self.rng.normal(0, sigma)), float(point[1] + self.rng.normal(0, sigma)))

    def _visible(self, x: float, y: float, theta: float, target: Point) -> bool:
        cfg = self.config.sensing
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        if distance > cfg.camera_range_m:
            return False
        if distance > 1e-6:
            bearing = math.atan2(dy, dx) - theta
            bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
            if abs(bearing) > math.radians(cfg.camera_fov_deg) / 2:
                return False
        # The sight line ends at a point inside the target's own footprint (an
        # object's position is its centre, and a room centroid can fall inside
        # furniture). Those cells are stamped as occupied, so without this the
        # target would block its own line of sight and never be observed.
        own = [obj.rect for obj in self.scene.objects if obj.rect.contains(*target)]
        return self._clear_line((x, y), target, ignore=own)

    def _clear_line(self, a: Point, b: Point, ignore: Sequence[Rect] = ()) -> bool:
        """Occupancy-based line of sight. Cells whose centre lies inside one of
        the ``ignore`` footprints do not block it."""
        ai, aj = self.occupancy.to_cell(*a)
        bi, bj = self.occupancy.to_cell(*b)
        steps = int(max(abs(bi - ai), abs(bj - aj))) + 1
        for k in range(steps + 1):
            t = k / steps
            i = int(round(ai + t * (bi - ai)))
            j = int(round(aj + t * (bj - aj)))
            if self.occupancy.in_bounds(i, j) and self.occupancy.occupied[i, j]:
                if ignore:
                    cx, cy = self.occupancy.to_world(i, j)
                    if any(r.contains(cx, cy) for r in ignore):
                        continue
                return False
        return True

    # --------------------------------------------------------------- helpers --
    def _region_supports(self) -> Dict[str, Rect]:
        graph = self._graph_cache or self.graph()
        return {node.node_id: Rect(*node.support) for node in graph.regions}

    def _region_of(self, x: float, y: float, graph: SceneGraph) -> Optional[str]:
        for node in graph.regions:
            x0, y0, x1, y1 = node.support
            if x0 <= x <= x1 and y0 <= y <= y1:
                return node.node_id
        return None


class _VisibilityMap:
    """Observed free space, accumulated by range- and field-of-view-limited
    flood fill from each observation pose.

    The fill is bounded by structure, so observed space never leaks through a
    wall. It is kept on a coarser grid than the occupancy map because it is only
    ever used to cut provisional region supports.
    """

    def __init__(self, occupancy: OccupancyGrid, config: SensingConfig):
        self.config = config
        self.resolution = config.visibility_resolution_m
        self.origin = occupancy.origin
        factor = max(1, int(round(self.resolution / occupancy.resolution)))
        rows, cols = occupancy.shape
        trimmed = occupancy.free[: rows - rows % factor, : cols - cols % factor]
        blocks = trimmed.reshape(trimmed.shape[0] // factor, factor, trimmed.shape[1] // factor, factor)
        self.free = blocks.any(axis=(1, 3))
        self.observed = np.zeros_like(self.free)
        self._occupancy = occupancy
        self._factor = factor

    def to_cell(self, x: float, y: float) -> Tuple[int, int]:
        return (
            int((y - self.origin[1]) / self.resolution),
            int((x - self.origin[0]) / self.resolution),
        )

    def to_world(self, i: int, j: int) -> Point:
        return (
            self.origin[0] + (j + 0.5) * self.resolution,
            self.origin[1] + (i + 0.5) * self.resolution,
        )

    def mark(self, x: float, y: float, theta: float) -> None:
        rows, cols = self.free.shape
        start = self.to_cell(x, y)
        if not (0 <= start[0] < rows and 0 <= start[1] < cols) or not self.free[start]:
            start = self._nearest_free(start)
            if start is None:
                return
        half_fov = math.radians(self.config.camera_fov_deg) / 2
        stack = [start]
        seen = {start}
        while stack:
            i, j = stack.pop()
            wx, wy = self.to_world(i, j)
            distance = math.hypot(wx - x, wy - y)
            if distance > self.config.camera_range_m:
                continue
            if distance > self.resolution:
                bearing = math.atan2(wy - y, wx - x) - theta
                bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
                if abs(bearing) > half_fov:
                    continue
            self.observed[i, j] = True
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < rows and 0 <= b < cols and self.free[a, b] and (a, b) not in seen:
                    seen.add((a, b))
                    stack.append((a, b))

    def _nearest_free(self, cell: Tuple[int, int], radius: int = 6) -> Optional[Tuple[int, int]]:
        rows, cols = self.free.shape
        for r in range(radius):
            for di in range(-r, r + 1):
                for dj in (-r, r):
                    for a, b in ((cell[0] + di, cell[1] + dj), (cell[0] + dj, cell[1] + di)):
                        if 0 <= a < rows and 0 <= b < cols and self.free[a, b]:
                            return a, b
        return None

    def doorway_cells(self, scene: Scene) -> np.ndarray:
        """Cells on the door segments, one cell either side across the opening.

        Open doors are free space; closed ones are already walls. Either way the
        doorway is where one room's free space meets the next.
        """
        key = tuple((d.door_id, d.segment) for d in scene.doors)
        if getattr(self, "_doorway_key", None) == key:
            return self._doorway
        rows, cols = self.free.shape
        cut = np.zeros((rows, cols), dtype=bool)
        step = self.resolution / 4
        for door in scene.doors:
            (x0, y0), (x1, y1) = door.segment
            n = int(math.hypot(x1 - x0, y1 - y0) / step) + 2
            for t in np.linspace(0.0, 1.0, n):
                i, j = self.to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                for a, b in ((i, j), (i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < rows and 0 <= b < cols:
                        cut[a, b] = True
        self._doorway_key, self._doorway = key, cut
        return cut

    def on_occupancy_grid(self) -> np.ndarray:
        """The observed set expanded back onto the occupancy grid."""
        expanded = np.repeat(np.repeat(self.observed, self._factor, axis=0), self._factor, axis=1)
        rows, cols = self._occupancy.shape
        out = np.zeros((rows, cols), dtype=bool)
        out[: expanded.shape[0], : expanded.shape[1]] = expanded[:rows, :cols]
        return out
