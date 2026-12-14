"""Material vocabulary and per-crossing attenuation.

Attenuation is the loss added to a source-to-receiver ray each time it crosses a
structure made of that material. The values are the eight-class vocabulary used
throughout the simulator, the intervention space (``change_material``) and the
manual annotation of the physical environment.

Materials are simulator state only: the data plane exposed to the model carries
no material labels, so an intervention that acts on a material has to name the
entity it applies to.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

# dB lost per crossing.
ATTENUATION_DB: Dict[str, float] = {
    "drywall": 3.0,
    "brick": 8.0,
    "tile": 5.0,
    "wood": 4.0,
    "glass": 2.0,
    "metal": 10.0,
    "plastic": 2.0,
    "fabric": 1.0,
}

MATERIALS: Tuple[str, ...] = tuple(ATTENUATION_DB)

# Where each material may be assigned. A wall, a door leaf and an object
# footprint draw from different subsets, so a scene never contains a fabric wall.
WALL_MATERIALS: Tuple[str, ...] = ("drywall", "brick", "tile", "glass", "metal")
DOOR_MATERIALS: Tuple[str, ...] = ("wood", "glass", "metal")
OBJECT_MATERIALS: Tuple[str, ...] = ("wood", "metal", "plastic", "fabric", "glass")

# Held out from the training and validation splits; test scenes draw from all
# eight classes (see docs/DATA.md for the full split table).
HELD_OUT_MATERIALS: Tuple[str, ...] = ("glass", "tile")
TRAIN_MATERIALS: Tuple[str, ...] = tuple(m for m in MATERIALS if m not in HELD_OUT_MATERIALS)

# Used by analytic re-simulation when the material of an estimated structure is
# unknown: the most common wall class.
DEFAULT_MATERIAL = "drywall"

# An open door adds no loss; a closed door adds the loss of its leaf material.
OPEN_DOOR_ATTENUATION_DB = 0.0


def attenuation(material: str | None) -> float:
    """Loss per crossing, falling back to the default class for unlabelled
    structures (the case an embodied agent faces)."""
    if material is None:
        return ATTENUATION_DB[DEFAULT_MATERIAL]
    return ATTENUATION_DB.get(material, ATTENUATION_DB[DEFAULT_MATERIAL])


def allowed(role: str, split: str = "test") -> Tuple[str, ...]:
    """Material classes admissible for a structural role in a given split."""
    pool = {
        "wall": WALL_MATERIALS,
        "door": DOOR_MATERIALS,
        "object": OBJECT_MATERIALS,
    }[role]
    if split in ("train", "val"):
        pool = tuple(m for m in pool if m in TRAIN_MATERIALS)
    return pool


def index(material: str) -> int:
    return MATERIALS.index(material)


def one_hot(material: str | None) -> Sequence[float]:
    vec = [0.0] * len(MATERIALS)
    if material in ATTENUATION_DB:
        vec[MATERIALS.index(material)] = 1.0
    return vec
