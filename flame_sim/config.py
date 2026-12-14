"""Simulator configuration.

Every constant that governs environment generation, propagation, Gaussian
Process estimation and sensing is collected here so that a single file can be
checked against the configuration tables in the paper. Modules read these
dataclasses rather than hard-coding values; ``configs/simulator.yaml`` overrides
them for a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ComplexityLevel:
    """Structural envelope of one complexity level."""

    name: str
    n_rooms: int
    target_area_m2: float
    footprint: Tuple[float, float]     # exterior dimensions (m)
    n_sources: int
    objects: Tuple[int, int]
    doors: Tuple[int, int]


COMPLEXITY_LEVELS: Dict[str, ComplexityLevel] = {
    "simple": ComplexityLevel(
        name="simple",
        n_rooms=4,
        target_area_m2=64.0,
        footprint=(8.0, 8.0),
        n_sources=1,
        objects=(8, 15),
        doors=(3, 5),
    ),
    "medium": ComplexityLevel(
        name="medium",
        n_rooms=6,
        target_area_m2=120.0,
        footprint=(12.0, 10.0),
        n_sources=2,
        objects=(15, 30),
        doors=(5, 8),
    ),
    "complex": ComplexityLevel(
        name="complex",
        n_rooms=9,
        target_area_m2=215.0,
        footprint=(16.0, 13.4),
        n_sources=3,
        objects=(25, 50),
        doors=(8, 12),
    ),
}


@dataclass(frozen=True)
class SplitSpec:
    """Per-split generation ranges.

    Test scenes extend beyond the training support on every continuous
    parameter, draw from all eight material classes, and hold out intervention
    compositions (see ``interventions.HELD_OUT_COMPOSITIONS``).
    """

    name: str
    seeds: Tuple[int, int]                 # inclusive floorplan seed range
    source_power_dbm: Tuple[float, float]
    path_loss_exponent: Tuple[float, float]
    noise_std_db: Tuple[float, float]
    objects: Tuple[int, int]
    power_multiplier: Tuple[float, float]  # range of the change_power parameter
    all_materials: bool


SPLITS: Dict[str, SplitSpec] = {
    "train": SplitSpec(
        name="train",
        seeds=(0, 3999),
        source_power_dbm=(-33.0, -27.0),
        path_loss_exponent=(2.2, 3.8),
        noise_std_db=(1.0, 3.0),
        objects=(8, 40),
        power_multiplier=(0.5, 2.0),
        all_materials=False,
    ),
    "val": SplitSpec(
        name="val",
        seeds=(4000, 4399),
        source_power_dbm=(-33.0, -27.0),
        path_loss_exponent=(2.2, 3.8),
        noise_std_db=(1.0, 3.0),
        objects=(8, 40),
        power_multiplier=(0.5, 2.0),
        all_materials=False,
    ),
    "test": SplitSpec(
        name="test",
        seeds=(5000, 6499),
        source_power_dbm=(-35.0, -25.0),
        path_loss_exponent=(2.0, 4.2),
        noise_std_db=(1.0, 4.0),
        objects=(8, 50),
        power_multiplier=(0.25, 3.0),
        all_materials=True,
    ),
}

# Number of scenes generated per split for the released dataset.
SPLIT_SIZES = {"train": 4000, "val": 400, "test": 1500}


@dataclass(frozen=True)
class PropagationConfig:
    """Radio propagation model."""

    reference_distance_m: float = 1.0
    field_clip_dbm: Tuple[float, float] = (-100.0, -20.0)
    dense_spacing_m: float = 0.1       # spacing of the dense field before rasterisation
    eval_raster: int = 512             # ground-truth and evaluation grid


@dataclass(frozen=True)
class GPConfig:
    """Gaussian Process field estimation.

    Hyperparameters are optimised by marginal likelihood after the first
    ``optimise_after`` observations and then every ``optimise_every`` additional
    observations, within the stated bounds.
    """

    length_scale_m: float = 1.0
    signal_std_db: float = 10.0
    noise_std_db: float = 2.0
    length_scale_bounds: Tuple[float, float] = (0.25, 8.0)
    signal_std_bounds: Tuple[float, float] = (1.0, 30.0)
    noise_std_bounds: Tuple[float, float] = (0.5, 8.0)
    optimise_after: int = 20
    optimise_every: int = 25
    jitter: float = 1e-5
    max_support_points: int = 300
    thinning_m: float = 0.15
    eval_raster: int = 512
    encoder_raster: int = 128
    source_peak_radius_m: float = 0.75
    source_merge_radius_m: float = 1.0
    log_variance_epsilon: float = 1e-6


@dataclass(frozen=True)
class SensingConfig:
    """Robot sensing and navigation.

    The simulated values mirror the physical platform so that a policy trained
    in simulation transfers without a change of interface.
    """

    map_resolution_m: float = 0.05
    max_translation_mps: float = 0.22
    max_rotation_radps: float = 0.8
    rssi_rate_hz: float = 2.0
    semantic_update_hz: float = 1.0
    obstacle_clearance_m: float = 0.30
    goal_tolerance_m: float = 0.35
    camera_fov_deg: float = 87.0
    camera_range_m: float = 5.0
    dense_reference_spacing_m: float = 0.25
    robot_radius_m: float = 0.20
    # Resolution of the observed-free-space map from which provisional regions
    # are cut. Coarser than the occupancy map because regions are only ever used
    # as supports, never for collision checking.
    visibility_resolution_m: float = 0.20
    visibility_update_m: float = 0.50
    # Randomised initial exploration budget, spanning under-sampled through
    # well-sampled regimes.
    initial_budget: Tuple[int, int] = (20, 300)


@dataclass(frozen=True)
class SimulatorConfig:
    propagation: PropagationConfig = field(default_factory=PropagationConfig)
    gp: GPConfig = field(default_factory=GPConfig)
    sensing: SensingConfig = field(default_factory=SensingConfig)


DEFAULT = SimulatorConfig()
