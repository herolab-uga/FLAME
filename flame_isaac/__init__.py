"""FLaME's embodied environment on NVIDIA Isaac Sim.

``IsaacEnvironment`` offers the same ``reset`` / ``navigate`` / ``data_plane`` contract
as ``flame_sim.environment.SimulatedEnvironment``, so ``flame.agent.loop`` runs on it
unchanged. The field is ray-traced (``RayTracedField``, Sionna RT on the 3-D scene),
motion is physical (a ``Body``: in Isaac Sim the PhysX TurtleBot2e), and object
observations can come from the robot's RTX camera. This package does not import Isaac Sim;
the script that drives the simulator is not part of this repository.
"""

from .environment import (Drive, IsaacEnvironment, KinematicBody, information_gain_policy,
                          run_sensing_episode)
from .raytraced_field import RayTracedField

__all__ = ["Drive", "IsaacEnvironment", "KinematicBody", "RayTracedField",
           "information_gain_policy", "run_sensing_episode"]
