"""Physical sensing and navigation configuration.

These are the values the deployed system runs at. They mirror the simulated
sensing configuration, which is what allows a policy pretrained only in
simulation to be evaluated on the robot without a change of interface.

RSSI is timestamped in the same clock as the camera poses and transformed into
the world frame using the interpolated pose at the reading's timestamp, so a
measurement is attached to where the robot actually was rather than to where the
last pose update said it was.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class PlatformConfig:
    robot: str = "differential drive, 0.35 m footprint"
    map_resolution_m: float = 0.05
    max_translation_mps: float = 0.22
    max_rotation_radps: float = 0.8
    rgbd_resolution: Tuple[int, int] = (640, 480)
    rgbd_rate_hz: float = 30.0
    semantic_update_hz: float = 1.0
    rssi_rate_hz: float = 2.0
    obstacle_clearance_m: float = 0.30
    goal_tolerance_m: float = 0.35
    dense_reference_spacing_m: float = 0.25
    # A dense reference pass is repeated when packet loss opens a gap wider than
    # this; the value assigned to a reference cell is the median of the readings
    # within the aggregation radius, which suppresses short transients without
    # removing stable spatial variation.
    max_reference_gap_m: float = 0.5
    reference_aggregation_radius_m: float = 0.20
    receiver_height_m: float = 0.42
    fixed_channel: bool = True


DEFAULT = PlatformConfig()
