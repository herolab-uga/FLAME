"""Dataset generation.

One invocation produces, for every scene of a split:

    scenes/            the privileged scene description
    planes/            one data plane per sampling budget: the GP posterior, the
                       observed scene graph, and the robot state
    questions/         the generated questions with their verified answers
    counterfactual/    factual and re-rendered counterfactual fields for the
                       intervention pairs used to train the transition network

Four sampling budgets are produced per scene, so the memory sees the same
environment under different levels of uncertainty. Scenes are independent, so a
run can be sharded across processes with ``--shard`` and ``--num-shards``.

Example:

    python -m flame_sim.generate_dataset --split train --scenes 4000 --out data
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from flame.data_plane import DataPlane

from .config import SPLITS, SPLIT_SIZES, SimulatorConfig
from .environment import SimulatedEnvironment
from .interventions import FIELD_CLASS_NAMES, Intervention, sample, sample_composition
from .layout import generate_scene
from .propagation import RadioField
from .qa.generate import generate_for_scene, write_questions
from .qa.schema import Template, load_templates, split_templates
from .scene import Scene

# Sampling budgets each scene is stored at. The four densities span the
# under-sampled through well-sampled regimes of the evaluation protocol.
BUDGETS: Tuple[int, ...] = (20, 50, 100, 200)

# Complexity mix. Scenes are drawn round-robin so every split covers all three.
COMPLEXITY_ORDER: Tuple[str, ...] = ("simple", "medium", "complex")

DEFAULT_TEMPLATE_PACK = os.path.join(os.path.dirname(__file__), "templates", "example_pack.json")


def build_scene(seed: int, split: str, index: int) -> Scene:
    complexity = COMPLEXITY_ORDER[index % len(COMPLEXITY_ORDER)]
    return generate_scene(seed=seed, complexity=complexity, split=split)


def save_plane(path: str, plane: DataPlane, budget: int) -> None:
    np.savez_compressed(
        path,
        xs=plane.belief.xs,
        ys=plane.belief.ys,
        mean=plane.belief.mean.astype(np.float32),
        variance=plane.belief.variance.astype(np.float32),
        valid=plane.belief.valid,
        graph=json.dumps(plane.graph.to_json()),
        robot=json.dumps({
            "x": plane.robot.x, "y": plane.robot.y, "theta": plane.robot.theta,
            "remaining_steps": plane.robot.remaining_steps,
            "measurements": plane.robot.measurements,
            "travelled_m": plane.robot.travelled_m,
        }),
        sources=json.dumps([
            {"position": list(s.position), "strength_dbm": s.strength_dbm, "region": s.region}
            for s in plane.sources
        ]),
        budget=budget,
    )


def counterfactual_pairs(
    scene: Scene,
    rng: np.random.Generator,
    split: str,
    n_non_null: int = 5,
    resolution: int = 128,
) -> Dict[str, np.ndarray]:
    """Render the factual field and its counterfactuals for one scene.

    Five non-null interventions and one null intervention are drawn per state,
    matching the pair count used for the transition network.
    """
    from .interventions import apply_all

    field = RadioField(scene)
    _, _, factual = field.raster(resolution)

    edits: List[List[Intervention]] = []
    while len(edits) < n_non_null:
        if rng.random() < 0.25:
            composition = sample_composition(scene, rng, split, classes=FIELD_CLASS_NAMES)
            if len(composition) == 2:
                edits.append(composition)
                continue
        intervention = sample(scene, rng, split, classes=FIELD_CLASS_NAMES)
        if not intervention.is_null:
            edits.append([intervention])
    edits.append([Intervention("null", {})])

    fields = []
    records = []
    for group in edits:
        edited_scene = apply_all(scene, group)
        _, _, edited = RadioField(edited_scene, field.config).raster(resolution)
        fields.append(edited.astype(np.float32))
        records.append([i.to_json() for i in group])

    return {
        "factual": factual.astype(np.float32),
        "counterfactual": np.stack(fields, axis=0),
        "edits": json.dumps(records),
    }


def generate_split(
    split: str,
    n_scenes: int,
    out_dir: str,
    templates: Sequence[Template],
    budgets: Sequence[int] = BUDGETS,
    shard: int = 0,
    num_shards: int = 1,
    with_counterfactuals: bool = True,
    questions_per_scene: Optional[int] = None,
    config: Optional[SimulatorConfig] = None,
    verbose: bool = True,
) -> None:
    spec = SPLITS[split]
    seed_lo, seed_hi = spec.seeds
    if n_scenes > seed_hi - seed_lo + 1:
        raise ValueError(
            f"{split} split reserves {seed_hi - seed_lo + 1} floorplan seeds, "
            f"which is fewer than the {n_scenes} scenes requested"
        )

    root = os.path.join(out_dir, split)
    for sub in ("scenes", "planes", "questions", "counterfactual"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    started = time.time()
    produced = 0
    for index in range(n_scenes):
        if index % num_shards != shard:
            continue
        seed = seed_lo + index
        try:
            scene = build_scene(seed, split, index)
        except Exception as exc:                       # a rejected structural draw
            if verbose:
                print(f"[{split}] seed {seed}: {exc}")
            continue

        scene.save(os.path.join(root, "scenes", f"{scene.scene_id}.json"))
        rng = np.random.default_rng(seed ^ 0x5EED)

        env = SimulatedEnvironment(scene, config=config, seed=seed)
        collected = 0
        for budget in budgets:
            # Budgets are prefixes of one continuing episode, so the same
            # trajectory is seen at four levels of coverage.
            env.reset(initial_budget=budget - collected + env.n_measurements)
            collected = env.n_measurements
            plane = env.data_plane(res=config.gp.encoder_raster if config else 128)
            save_plane(os.path.join(root, "planes", f"{scene.scene_id}_t{budget:03d}.npz"),
                       plane, budget)

            if with_counterfactuals:
                payload = counterfactual_pairs(scene, rng, split)
                np.savez_compressed(
                    os.path.join(root, "counterfactual", f"{scene.scene_id}_t{budget:03d}.npz"),
                    **payload,
                )

        questions = generate_for_scene(
            scene, plane, templates, env.perception.observed_room_supports(),
            rng, split, questions_per_scene,
        )
        write_questions(os.path.join(root, "questions", f"{scene.scene_id}.json"), questions)

        produced += 1
        if verbose and produced % 10 == 0:
            elapsed = time.time() - started
            print(f"[{split}] {produced} scenes, {elapsed / produced:.1f} s/scene", flush=True)

    if verbose:
        print(f"[{split}] finished {produced} scenes in {time.time() - started:.0f} s")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=sorted(SPLITS), default="train")
    parser.add_argument("--scenes", type=int, default=None,
                        help="number of scenes; defaults to the size of the split")
    parser.add_argument("--out", default="data")
    parser.add_argument("--templates", default=DEFAULT_TEMPLATE_PACK)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--questions-per-scene", type=int, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--no-counterfactuals", action="store_true")
    parser.add_argument("--template-split", action="store_true",
                        help="use only the template families assigned to this split")
    args = parser.parse_args(argv)

    templates = load_templates(args.templates)
    if args.template_split:
        train_templates, test_templates = split_templates(templates)
        templates = train_templates if args.split in ("train", "val") else test_templates

    generate_split(
        split=args.split,
        n_scenes=args.scenes if args.scenes is not None else SPLIT_SIZES[args.split],
        out_dir=args.out,
        templates=templates,
        budgets=args.budgets,
        shard=args.shard,
        num_shards=args.num_shards,
        with_counterfactuals=not args.no_counterfactuals,
        questions_per_scene=args.questions_per_scene,
    )


if __name__ == "__main__":
    main()
