"""Prompt assembly and the constrained action grammar.

The same prompt is given to FLaME and to every baseline: the task role, a
description of the data plane, the action grammar, the serialised scene graph,
one representative scene with five demonstrations, and the current state. What
differs between methods is only how the field belief is represented - flattened
posterior values, uniform patch tokens, or the hierarchical memory with its
typed descriptors.

The counterfactual memory is included only for questions that carry an
intervention.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

from ..data_plane import DataPlane

SYSTEM_PROMPT = (
    "You are an embodied spatial process reasoning agent. Use only QUESTION, ROBOT_STATE, "
    "VALID_REGIONS, SCENE_GRAPH_JSON, FACTUAL_MEMORY, and, when supplied, COUNTERFACTUAL_MEMORY. "
    "The posterior mean estimates the spatial process, while posterior variance represents "
    "epistemic uncertainty from sparse observations. The scene graph and memories may be "
    "incomplete.\n"
    "Navigate: Select one identifier from VALID_REGIONS only when additional evidence may change "
    "the answer. A deterministic planner computes a collision free path, collects process "
    "measurements and RGB D observations, and updates the scene graph and field belief. Do not "
    "invent regions, coordinates, or paths.\n"
    '{"action":"navigate","region_id":"<valid region>"}\n'
    "Answer: Return the final grounded response and terminate the interaction.\n"
    '{"action":"answer","answer":"<grounded response>"}\n'
    "Do not invent rooms, objects, sources, measurements, field values, spatial relations, or "
    "intervention effects. Respect the candidate set specified in the question. Numerical answers "
    "must include units and only supported precision. Navigate only when unresolved evidence may "
    "alter the conclusion. For counterfactual questions, compare COUNTERFACTUAL_MEMORY with "
    "FACTUAL_MEMORY and describe the change as predicted rather than physically observed. "
    "Return exactly one valid JSON action and no additional text."
)

# Placeholder that marks where a projected memory token is spliced into the
# embedding sequence. One placeholder per token, so the prompt grows by one
# position per token while the descriptors carry the readable content.
MEMORY_PLACEHOLDER = "<|memory|>"


@dataclass
class Demonstration:
    question: str
    action: str

    def render(self) -> str:
        return f"QUESTION: {self.question}\nACTION: {self.action}"


@dataclass
class PromptParts:
    system: str
    demonstrations: List[str]
    question: str
    robot_state: str
    valid_regions: List[str]
    scene_graph: str
    factual_memory: List[str]
    counterfactual_memory: List[str] = field(default_factory=list)

    def render(self) -> str:
        blocks = [self.system, ""]
        if self.demonstrations:
            blocks.append("EXAMPLES (one representative scene):")
            blocks.extend(self.demonstrations)
            blocks.append("")
        blocks.append(f"QUESTION: {self.question}")
        blocks.append(f"ROBOT_STATE: {self.robot_state}")
        blocks.append("VALID_REGIONS: " + ", ".join(self.valid_regions))
        blocks.append("SCENE_GRAPH_JSON: " + self.scene_graph)
        blocks.append("FACTUAL_MEMORY:")
        blocks.extend(self.factual_memory)
        if self.counterfactual_memory:
            blocks.append("COUNTERFACTUAL_MEMORY:")
            blocks.extend(self.counterfactual_memory)
        blocks.append("ACTION:")
        return "\n".join(blocks)

    def memory_slots(self) -> int:
        return sum(line.count(MEMORY_PLACEHOLDER)
                   for line in self.factual_memory + self.counterfactual_memory)


def build_prompt(
    question: str,
    plane: DataPlane,
    factual_descriptors: Sequence[str],
    counterfactual_descriptors: Sequence[str] = (),
    demonstrations: Sequence[Demonstration] = (),
    with_placeholders: bool = True,
) -> PromptParts:
    """Assemble the context chi_t for one interaction step."""
    def decorate(lines: Sequence[str]) -> List[str]:
        if not with_placeholders:
            return list(lines)
        return [f"{MEMORY_PLACEHOLDER} {line}" for line in lines]

    return PromptParts(
        system=SYSTEM_PROMPT,
        demonstrations=[d.render() for d in demonstrations],
        question=question,
        robot_state=plane.robot.describe(),
        valid_regions=plane.valid_regions(),
        scene_graph=json.dumps(plane.graph.to_json(), separators=(",", ":")),
        factual_memory=decorate(factual_descriptors),
        counterfactual_memory=decorate(counterfactual_descriptors),
    )


def flattened_posterior(plane: DataPlane, resolution: int = 48, decimals: int = 1) -> str:
    """Serialisation used by the flattened-posterior baseline.

    The evaluation raster is decimated before serialisation because the full
    grid would exceed every backbone's context window; the same decimation is
    applied for all backbones so the comparison stays matched.
    """
    from ..raster import resample_field

    belief = resample_field(plane.belief, resolution)
    mean = np.round(belief.mean, decimals).tolist()
    log_variance = np.round(np.log(belief.variance + 1e-6), decimals).tolist()
    return json.dumps({"mean_dbm": mean, "log_variance": log_variance}, separators=(",", ":"))


def patch_grid(tokens: int, aspect: float) -> Tuple[int, int]:
    """Rows and columns of a uniform grid that realises a token budget.

    A square grid would waste part of the budget whenever it is not a perfect
    square - a 54-token budget would yield 49 - so the factorisation closest to
    the aspect ratio of the map is used instead, and the full budget is spent.
    """
    best, best_cost = (1, tokens), float("inf")
    for rows in range(1, tokens + 1):
        cols = tokens // rows
        if cols == 0:
            break
        realised = rows * cols
        # Spend the budget first, then match the shape of the map.
        cost = (tokens - realised) * 10.0 + abs((cols / rows) - aspect)
        if cost < best_cost:
            best, best_cost = (rows, cols), cost
    return best


def uniform_patch_descriptors(plane: DataPlane, tokens: int = 54) -> List[str]:
    """Serialisation used by the patch-token baseline.

    The raster is divided into a uniform grid and each cell becomes one token
    with its position and regional statistics.
    """
    belief = plane.belief
    x0, y0, x1, y1 = belief.bounds
    aspect = max(x1 - x0, 1e-6) / max(y1 - y0, 1e-6)
    rows, cols = patch_grid(tokens, aspect)
    out: List[str] = []
    for i in range(rows):
        for j in range(cols):
            rect = (
                x0 + j * (x1 - x0) / cols,
                y0 + i * (y1 - y0) / rows,
                x0 + (j + 1) * (x1 - x0) / cols,
                y0 + (i + 1) * (y1 - y0) / rows,
            )
            stats = belief.region_statistics(rect)
            cx, cy = 0.5 * (rect[0] + rect[2]), 0.5 * (rect[1] + rect[3])
            mean = stats["mean"] if np.isfinite(stats["mean"]) else 0.0
            std = stats["std"] if np.isfinite(stats["std"]) else 0.0
            out.append(
                f"[patch={len(out)} center=({cx:.2f},{cy:.2f}) mean={mean:.2f} std={std:.2f}]"
            )
    return out


DEFAULT_DEMONSTRATIONS: List[Demonstration] = [
    Demonstration(
        question="Which room is the access point in?",
        action='{"action":"answer","answer":"The access point is in Room_2, near (4.20, 8.10) m, '
               'where the posterior mean peaks at -31.40 dBm."}',
    ),
    Demonstration(
        question="Is the signal stronger in Room_1 or Room_4?",
        action='{"action":"answer","answer":"Room_1 is stronger, averaging -48.30 dBm against '
               '-61.70 dBm in Room_4, a difference of 13.40 dB."}',
    ),
    Demonstration(
        question="How much of the floor area is above -55 dBm?",
        action='{"action":"navigate","region_id":"Room_3"}',
    ),
    Demonstration(
        question="Which region is the belief least certain about?",
        action='{"action":"answer","answer":"Room_3 is the least certain, with a posterior standard '
               'deviation of 6.10 dB against 1.80 dB in the best sampled region."}',
    ),
    Demonstration(
        question="What happens in Room_5 if the access point moves to the corridor?",
        action='{"action":"answer","answer":"The counterfactual memory predicts Room_5 improving from '
               '-62.00 dBm to -44.00 dBm, an 18.00 dB gain, because the predicted path is shorter and '
               'crosses one fewer wall. This is a prediction, not a measurement."}',
    ),
]
