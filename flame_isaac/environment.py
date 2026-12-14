"""FLaME's embodied interface on a physical body and a ray-traced field.

``IsaacEnvironment`` subclasses ``flame_sim.environment.SimulatedEnvironment`` and keeps
its whole contract (``reset``, ``navigate``, ``belief``, ``data_plane``, the GP, the
incremental scene graph, the planner and the greedy in-region sampling). Three things
change:

* ``field`` is a ``RayTracedField`` (Sionna RT on the 3-D scene) instead of the
  analytic ``RadioField``;
* ``_drive_to`` hands FLaME's planned waypoints to a ``Body`` and records RSSI at
  ``rssi_rate_hz`` at the poses the body actually reaches. In Isaac Sim the body is
  the PhysX TurtleBot2e, driven by pure pursuit ->
  differential drive -> wheel joints, so wheel slip, contacts, door leaves and
  recovery manoeuvres all show up in where the measurements are taken;
* object observations can come from the robot's RTX camera: when the body reports
  which objects its camera saw at a pose, only those enter the scene graph (rooms
  keep the geometric test of the 2-D environment).

Open door leaves are physical obstacles in Isaac Sim but holes in FLaME's occupancy
map, so the leaves, at their current angle, are stamped into the map and dilated by
the robot radius before planning.

This module does not import Isaac Sim. ``KinematicBody`` reproduces the 2-D motion
model, so the same code runs on a CPU for tests and for the analytic comparison.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from flame.agent.sensing_targets import information_gain_per_region
from flame.perception.incremental_graph import Observation
from flame_sim.environment import SimulatedEnvironment
from flame_sim.geometry import segment_grid_cells
from flame_sim.occupancy import dilate, reachable_mask
from flame_sim.planner import path_length, plan_path, sample_along

Point = Tuple[float, float]
Pose = Tuple[float, float, float]


@dataclass
class Drive:
    """What one call to ``Body.follow`` produced."""

    samples: List[Pose]                         # poses at which RSSI was read
    odometry_m: float
    sim_s: float
    reached: bool
    recoveries: int = 0
    detections: Optional[List[Optional[Set[str]]]] = None   # per sample: object ids the camera saw


class Body(Protocol):
    clock: float

    def pose(self) -> Pose: ...

    def follow(self, waypoints: Sequence[Point], rate_hz: float,
               max_samples: Optional[int]) -> Drive: ...


class KinematicBody:
    """The 2-D simulator's motion model: exactly along the waypoints, one reading
    every ``speed / rate`` metres, no dynamics."""

    def __init__(self, start: Point, speed_mps: float = 0.22):
        self._pose: Pose = (float(start[0]), float(start[1]), 0.0)
        self.speed = speed_mps
        self.clock = 0.0

    def pose(self) -> Pose:
        return self._pose

    def follow(self, waypoints, rate_hz=2.0, max_samples=None) -> Drive:
        pts = sample_along(list(waypoints), self.speed / rate_hz)
        if max_samples is not None:
            pts = pts[:max_samples]
        out: List[Pose] = []
        prev, odo = self._pose, 0.0
        for p in pts:
            heading = math.atan2(p[1] - prev[1], p[0] - prev[0]) if (p[0], p[1]) != prev[:2] else prev[2]
            odo += math.dist(prev[:2], p)
            prev = (float(p[0]), float(p[1]), heading)
            out.append(prev)
        self._pose = prev
        dt = len(out) / rate_hz
        self.clock += dt
        return Drive(samples=out, odometry_m=odo, sim_s=dt, reached=True)


class IsaacEnvironment(SimulatedEnvironment):
    def __init__(self, scene, body: Body, field, config=None, seed: int = 0,
                 interaction_limit: int = 10, door_leaves: Sequence[Tuple[Point, Point]] = (),
                 discs: Sequence[Tuple[float, float, float]] = (), clearance_m: float = 0.0):
        super().__init__(scene, config, seed, interaction_limit)
        self.field = field
        self.body = body
        self.drives: List[Dict] = []
        self.camera_observations = 0
        self._detections: Optional[Set[str]] = None
        if door_leaves:
            self._block_leaves(door_leaves)
        if discs:
            self._block_discs(discs)
        if clearance_m > 0:
            self._add_clearance(clearance_m)
        self.pose = tuple(body.pose())

    def _add_clearance(self, clearance_m: float) -> None:
        """Keep planned paths `clearance_m` further from obstacles than FLaME's robot radius.
        A physical body following the path with pure pursuit cuts corners; in Isaac run 4
        the TurtleBot repeatedly caught the corners of two storage racks in the start room.
        Cells that would cut the robot off from its start keep FLaME's original radius."""
        g = self.occupancy
        k = int(round((self.config.sensing.robot_radius_m + clearance_m) / g.resolution))
        free0 = g.free.copy()
        g.free &= ~dilate(g.occupied, k)
        reach = reachable_mask(g, self.scene.robot_start)
        if not reach.any():                                    # start boxed in: undo
            g.free = free0
            reach = reachable_mask(g, self.scene.robot_start)
        self.reachable = reach
        self._candidates = None

    # ----------------------------------------------------------- structure --
    def _block_leaves(self, leaves, margin_m: float = 0.04) -> None:
        g = self.occupancy
        leaf = np.zeros_like(g.occupied)
        for a, b in leaves:
            for i, j in segment_grid_cells((tuple(a), tuple(b)), g.origin, g.resolution, g.shape):
                leaf[i, j] = True
        g.occupied |= leaf
        g.free &= ~dilate(leaf, int(round((self.config.sensing.robot_radius_m + margin_m) / g.resolution)))
        self.reachable = reachable_mask(g, self.scene.robot_start)
        self._candidates = None

    def _block_discs(self, discs) -> None:
        """Round obstacles (x, y, r) that are not in FLaME's scene, e.g. visual-only floor
        decor in the 3-D stage: kept out of the traversable set."""
        g = self.occupancy
        rows, cols = g.shape
        ys = g.origin[1] + (np.arange(rows) + 0.5) * g.resolution
        xs = g.origin[0] + (np.arange(cols) + 0.5) * g.resolution
        X, Y = np.meshgrid(xs, ys)
        rr = self.config.sensing.robot_radius_m
        for x, y, r in discs:
            d = np.hypot(X - x, Y - y)
            g.occupied |= d <= r
            g.free &= d > r + rr
        self.reachable = reachable_mask(g, self.scene.robot_start)
        self._candidates = None

    # -------------------------------------------------------------- driving --
    def _drive_to(self, goal: Point, budget: Optional[int] = None) -> Optional[List[Point]]:
        x0, y0, _ = self.body.pose()
        waypoints = plan_path(self.occupancy, (x0, y0), goal)
        if waypoints is None:
            return None
        drive = self.body.follow(waypoints, self.config.sensing.rssi_rate_hz, budget)
        pts = [(p[0], p[1]) for p in drive.samples]
        if pts:
            values = self.field.at(np.asarray(pts), noise_rng=self.rng)
            kept = self.gp.add(np.asarray(pts), values)
            self.n_samples += len(pts)
            self.n_measurements += kept
            self._visited.extend(pts)
        self.travelled_m += drive.odometry_m
        dets = drive.detections or [None] * len(drive.samples)
        for pose, det in zip(drive.samples, dets):
            self.pose = tuple(pose)
            self._detections = det
            self._observe_here()
        self._detections = None
        self.pose = tuple(self.body.pose())
        self.drives.append({"goal": [float(goal[0]), float(goal[1])],
                            "planned_m": round(path_length(waypoints), 3),
                            "odometry_m": round(drive.odometry_m, 3), "sim_s": round(drive.sim_s, 2),
                            "samples": len(pts), "reached": bool(drive.reached),
                            "recoveries": int(drive.recoveries)})
        return waypoints

    # -------------------------------------------------------------- sensing --
    def _observe_here(self) -> None:
        dets = self._detections
        if dets is None:
            return super()._observe_here()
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
        for room in self.scene.rooms.values():          # rooms: the 2-D geometric test
            if self._visible(x, y, theta, room.centroid) or room.rect.contains(x, y):
                observations.append(Observation(
                    label=room.room_type, kind="room", centroid=self._jitter(room.centroid, 0.05),
                    extent=(room.rect.width, room.rect.height), confidence=0.9,
                    pose_id=self._pose_counter))
        reach = self.config.sensing.camera_range_m
        for obj in self.scene.objects:                  # objects: what the RTX camera saw
            if obj.object_id in dets and math.dist(obj.position, (x, y)) <= reach:
                observations.append(Observation(
                    label=obj.category, kind="object", centroid=self._jitter(obj.position, 0.04),
                    extent=(obj.size[0], obj.size[1]),
                    confidence=float(np.clip(self.rng.normal(0.85, 0.08), 0.4, 1.0)),
                    pose_id=self._pose_counter))
        self.perception.integrate(observations)
        self.camera_observations += 1


# ------------------------------------------------------------------ policy --
def information_gain_policy(plane, noise_std_db: float = 2.0):
    """Pick the observed region with the largest mean single-observation information
    gain (``flame.agent.sensing_targets``): the target FLaME's region choice is trained
    toward, used here as the policy when no trained checkpoint is loaded."""
    b = plane.belief
    X, Y = np.meshgrid(b.xs, b.ys)
    valid = b.valid if b.valid is not None else np.ones(b.variance.shape, bool)
    masks = {}
    for node in plane.graph.regions:
        x0, y0, x1, y1 = node.support
        masks[node.node_id] = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & valid
    gains = information_gain_per_region(b.variance, masks, noise_std_db)
    gains = {k: v for k, v in gains.items() if v > 0}
    if not gains:
        return None, {}
    return max(gains, key=gains.get), gains


def run_sensing_episode(env: SimulatedEnvironment, steps: int = 6, res: int = 128,
                        initial_budget: int = 0, log: Callable[[str], None] = print,
                        wall_limit_s: Optional[float] = None, samples_in_region: int = 6) -> Dict:
    """Reset, then ``steps`` navigate actions chosen by ``information_gain_policy``.

    After every action: the GP field error against the environment's own ground truth
    (RMSE in dB over the floor plan), the distance from each true source to the nearest
    source hypothesis, measurements, distance driven, body clock and wall time.
    """
    t0 = time.time()
    _, _, truth = env.field.raster(res)
    rec: Dict = {"steps": [], "initial_budget": initial_budget, "samples_in_region": samples_in_region,
                 "policy": "information_gain_policy",
                 "field": type(env.field).__name__, "body": type(getattr(env, "body", None)).__name__}

    def snapshot(tag, region=None, gains=None, result=None):
        belief = env.belief(res)
        ok = belief.valid & np.isfinite(truth)
        rmse = float(np.sqrt(np.mean((belief.mean - truth)[ok] ** 2)))
        hyps = env.gp.source_hypotheses(env.belief(env.config.gp.encoder_raster))
        err = {}
        for s in env.scene.sources:
            d = [math.dist(s.position, (hx, hy)) for hx, hy, _ in hyps]
            err[s.source_id] = round(min(d), 3) if d else None
        body = getattr(env, "body", None)
        row = {"tag": tag, "region": region,
               "gains": {k: round(v, 4) for k, v in (gains or {}).items()},
               "nav_success": None if result is None else bool(result.success),
               "nav_reason": None if result is None else result.reason,
               "measurements": int(env.n_measurements), "samples": int(env.n_samples),
               "travelled_m": round(float(env.travelled_m), 2),
               "pose": [round(float(v), 3) for v in env.pose],
               "field_rmse_db": round(rmse, 3), "source_error_m": err,
               "hypotheses": [[round(float(a), 2), round(float(b_), 2), round(float(c), 1)] for a, b_, c in hyps],
               "body_clock_s": None if body is None else round(float(body.clock), 1),
               "wall_s": round(time.time() - t0, 1)}
        rec["steps"].append(row)
        log(f"[flame] {tag:8s} region={region} meas={row['measurements']} dist={row['travelled_m']} m "
            f"rmse={row['field_rmse_db']} dB src_err={err} clock={row['body_clock_s']} s wall={row['wall_s']} s")

    env.reset(initial_budget=initial_budget)
    snapshot("reset")
    for k in range(steps):
        if wall_limit_s is not None and time.time() - t0 > wall_limit_s:
            rec["stopped"] = f"wall limit {wall_limit_s} s"
            break
        plane = env.data_plane(res)
        region, gains = information_gain_policy(plane, max(float(env.scene.noise_std_db), 1e-3))
        if region is None:
            rec["stopped"] = "no region with positive information gain"
            break
        result = env.navigate(region, samples_in_region=samples_in_region)
        snapshot(f"step_{k + 1}", region, gains, result)
    belief = env.belief(res)
    rec["final"] = {"xs": belief.xs.tolist(), "ys": belief.ys.tolist()}
    rec["_arrays"] = {"belief_mean": belief.mean, "belief_variance": belief.variance,
                      "valid": belief.valid, "truth": truth}
    rec["visited_xy"] = [[round(float(a), 3), round(float(b_), 3)] for a, b_ in env._visited]
    rec["drives"] = list(getattr(env, "drives", []))
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec
