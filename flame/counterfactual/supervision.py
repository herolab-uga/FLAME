"""Turning stored interventions into supervision tensors.

The simulator writes each intervention as a class name and a parameter
dictionary. Training the encoder needs those as a class index, normalised
scalars, categorical indices and pointers into the graph, together with a mask
saying which parameters that class actually defines - a power change carries no
material, and supervising one would push the head towards an arbitrary value.

Normalisation matches the simulator ranges exactly, so a predicted parameter can
be handed straight back to the editor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch

from flame_sim.interventions import CLASS_NAMES, PARAMETER_RANGES
from flame_sim.materials import MATERIALS

from ..scene_graph import SceneGraph
from .intervention_encoder import CATEGORICAL_PARAMETERS, IDENTITY_KINDS, SCALAR_PARAMETERS

BANDS = ("2.4GHz", "5GHz")

# Which stored parameter feeds which scalar head.
SCALAR_SOURCES: Dict[str, str] = {
    "power_delta_db": "power_delta_db",
    "path_loss_exponent": "path_loss_exponent",
    "noise_offset_db": "noise_offset_db",
    "scale": "scale",
    "thickness_m": "thickness_m",
    "rotation_rad": "rotation_rad",
}


@dataclass
class EditTargets:
    class_index: torch.Tensor                       # [B]
    scalars: Dict[str, torch.Tensor]                # each [B]
    scalar_masks: Dict[str, torch.Tensor]           # each [B] bool
    categoricals: Dict[str, torch.Tensor]           # each [B] long
    categorical_masks: Dict[str, torch.Tensor]
    identities: Dict[str, torch.Tensor]             # each [B] long, index into the graph nodes
    identity_masks: Dict[str, torch.Tensor]
    position: torch.Tensor                          # [B, 2] normalised to [0, 1]
    position_mask: torch.Tensor                     # [B] bool

    def to(self, device: torch.device) -> "EditTargets":
        move = lambda d: {k: v.to(device) for k, v in d.items()}
        return EditTargets(
            class_index=self.class_index.to(device),
            scalars=move(self.scalars),
            scalar_masks=move(self.scalar_masks),
            categoricals=move(self.categoricals),
            categorical_masks=move(self.categorical_masks),
            identities=move(self.identities),
            identity_masks=move(self.identity_masks),
            position=self.position.to(device),
            position_mask=self.position_mask.to(device),
        )


def normalise(name: str, value: float) -> float:
    lo, hi = PARAMETER_RANGES[name]
    return float((value - lo) / max(hi - lo, 1e-9))


def denormalise(name: str, value: float) -> float:
    lo, hi = PARAMETER_RANGES[name]
    return float(lo + value * (hi - lo))


def build_targets(
    edits: Sequence[Sequence[Dict[str, Any]]],
    graphs: Sequence[SceneGraph],
    bounds: Sequence[Tuple[float, float, float, float]],
) -> EditTargets:
    """Assemble a batch of edit targets.

    A composition is supervised on its first edit: the class head predicts one
    class, and the second edit of a pair is expressed through the field targets
    rather than through a second set of parameters.
    """
    batch = len(edits)
    class_index = torch.zeros(batch, dtype=torch.long)
    scalars = {name: torch.zeros(batch) for name in SCALAR_PARAMETERS}
    scalar_masks = {name: torch.zeros(batch, dtype=torch.bool) for name in SCALAR_PARAMETERS}
    categoricals = {name: torch.zeros(batch, dtype=torch.long) for name in CATEGORICAL_PARAMETERS}
    categorical_masks = {name: torch.zeros(batch, dtype=torch.bool) for name in CATEGORICAL_PARAMETERS}
    identities = {kind: torch.zeros(batch, dtype=torch.long) for kind in IDENTITY_KINDS}
    identity_masks = {kind: torch.zeros(batch, dtype=torch.bool) for kind in IDENTITY_KINDS}
    position = torch.zeros(batch, 2)
    position_mask = torch.zeros(batch, dtype=torch.bool)

    for b, group in enumerate(edits):
        if not group:
            class_index[b] = CLASS_NAMES.index("null")
            continue
        record = group[0]
        name = record.get("class", "null")
        class_index[b] = CLASS_NAMES.index(name) if name in CLASS_NAMES else CLASS_NAMES.index("null")
        parameters = record.get("parameters", {}) or {}

        for head, source in SCALAR_SOURCES.items():
            if source in parameters:
                scalars[head][b] = normalise(head, float(parameters[source]))
                scalar_masks[head][b] = True

        if "material" in parameters and parameters["material"] in MATERIALS:
            categoricals["material"][b] = MATERIALS.index(parameters["material"])
            categorical_masks["material"][b] = True
        if "band" in parameters and parameters["band"] in BANDS:
            categoricals["band"][b] = BANDS.index(parameters["band"])
            categorical_masks["band"][b] = True

        if "position" in parameters and isinstance(parameters["position"], (list, tuple)) \
                and len(parameters["position"]) == 2:
            x0, y0, x1, y1 = bounds[b]
            position[b, 0] = float(np.clip((parameters["position"][0] - x0) / max(x1 - x0, 1e-9), 0, 1))
            position[b, 1] = float(np.clip((parameters["position"][1] - y0) / max(y1 - y0, 1e-9), 0, 1))
            position_mask[b] = True

        _bind_identity(parameters, graphs[b], b, identities, identity_masks)

    return EditTargets(
        class_index=class_index,
        scalars=scalars,
        scalar_masks=scalar_masks,
        categoricals=categoricals,
        categorical_masks=categorical_masks,
        identities=identities,
        identity_masks=identity_masks,
        position=position,
        position_mask=position_mask,
    )


def _bind_identity(
    parameters: Dict[str, Any],
    graph: SceneGraph,
    index: int,
    identities: Dict[str, torch.Tensor],
    masks: Dict[str, torch.Tensor],
) -> None:
    """Point an identity parameter at the graph node the agent can see.

    Simulator identifiers are not observable, so an identity is resolved to the
    nearest node of the right kind. An entity with no counterpart in the
    observed graph leaves the head unsupervised for that sample.
    """
    nodes = sorted(graph.nodes.values(), key=lambda n: n.node_id)
    if not nodes:
        return
    order = {node.node_id: i for i, node in enumerate(nodes)}

    for key, kind in (("source_id", "source"), ("object_id", "object"),
                      ("entity_id", "object"), ("room_id", "room")):
        if key not in parameters:
            continue
        candidates = [n for n in nodes if n.kind == kind]
        if not candidates:
            continue
        wanted = str(parameters[key])
        match = next((n for n in candidates if n.node_id == wanted), None)
        if match is None and "position" in parameters:
            target = parameters["position"]
            match = min(
                candidates,
                key=lambda n: (n.centroid[0] - target[0]) ** 2 + (n.centroid[1] - target[1]) ** 2,
            )
        if match is None:
            continue
        identities[kind][index] = order[match.node_id]
        masks[kind][index] = True
        return


def decode_prediction(
    prediction,
    graph: SceneGraph,
    bounds: Tuple[float, float, float, float],
) -> Dict[str, Any]:
    """Turn a predicted edit back into a simulator-ready intervention record.

    This is what makes the encoder usable as more than a classifier: the
    parameters it emits are in the units the editor expects.
    """
    class_index = int(prediction.logits.argmax(dim=-1)[0])
    name = CLASS_NAMES[class_index]
    parameters: Dict[str, Any] = {}

    for head in SCALAR_PARAMETERS:
        parameters[head] = denormalise(head, float(prediction.scalars[head][0]))
    parameters["material"] = MATERIALS[int(prediction.categoricals["material"].argmax(dim=-1)[0])]
    parameters["band"] = BANDS[int(prediction.categoricals["band"].argmax(dim=-1)[0])]

    x0, y0, x1, y1 = bounds
    px, py = prediction.position[0].tolist()
    parameters["position"] = [x0 + px * (x1 - x0), y0 + py * (y1 - y0)]

    nodes = sorted(graph.nodes.values(), key=lambda n: n.node_id)
    for kind, key in (("source", "source_id"), ("object", "object_id"), ("room", "room_id")):
        scores = prediction.identities.get(kind)
        if scores is None or not nodes:
            continue
        index = int(scores.argmax(dim=-1)[0])
        if 0 <= index < len(nodes):
            parameters[key] = nodes[index].node_id

    return {"class": name, "parameters": parameters}
