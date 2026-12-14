"""Evaluation driver.

Runs one system over the questions of a split, in either the closed-loop
condition, where the agent may sense before answering, or the fixed-evidence
condition, where it answers from the data plane it starts with. Scoring applies
the deterministic tolerance rules first and then the blinded judge, whose score
the failed checks cap.

Evaluation scenes are initialised across the sampling budgets so that a reported
number is not an average over one density. Each scene is a separate environment
and each question a separate episode, restarted from the scene's initial data
plane so that questions do not accumulate each other's measurements.

Example:

    python -m flame.eval.run --data data --split test --checkpoint runs/llm/best.pt \\
        --backbone /path/to/local/model --trials 5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flame_sim.config import SimulatorConfig
from flame_sim.environment import SimulatedEnvironment
from flame_sim.qa.generate import read_questions
from flame_sim.qa.schema import QuestionRecord
from flame_sim.scene import Scene

from ..agent.loop import run_episode, run_fixed_evidence
from . import deterministic
from .judge import RubricJudge, neutral_rewrite
from .metrics import (DETERMINISTIC_CATEGORIES, Aggregate, EpisodeScore, aggregate,
                      clustered_std, coverage_of_interval,
                      negative_log_predictive_density, paired_bootstrap, trial_summary)


def evaluate_scene(
    policy,
    scene: Scene,
    records: Sequence[QuestionRecord],
    judge: Optional[RubricJudge],
    initial_budget: int,
    interaction_limit: int = 10,
    closed_loop: bool = True,
    seed: int = 0,
    config: Optional[SimulatorConfig] = None,
    style_normalise: bool = False,
    calibration: Optional[List[Dict[str, float]]] = None,
    reports: Optional[List[deterministic.DeterministicReport]] = None,
) -> List[Dict[str, Any]]:
    """Answer every question of one scene, each from the same starting plane."""
    results: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        environment = SimulatedEnvironment(
            scene, config=config, seed=seed * 1000 + index, interaction_limit=interaction_limit
        )
        environment.reset(initial_budget=initial_budget)

        if closed_loop:
            episode = run_episode(policy, environment, record.question, interaction_limit)
        else:
            episode = run_fixed_evidence(policy, environment, record.question)

        if calibration is not None:
            calibration.append(_calibration(environment))

        answer = episode.answer
        if style_normalise and judge is not None:
            # Every answer passes through the same rewriter, so a judge that
            # rewards specificity cannot separate the systems on style alone.
            answer = neutral_rewrite(answer, judge.complete)

        report = deterministic.evaluate(record, answer)
        if reports is not None:
            reports.append(report)
        entry: Dict[str, Any] = {
            "question_id": record.question_id,
            "scene_id": record.scene_id,
            "category": record.category,
            "question": record.question,
            "reference": record.answer,
            "answer": answer,
            "deterministic": report.as_dict(),
            "episode": episode.summary(),
        }
        if judge is not None:
            verdict = judge.score(record.question, record.answer, answer, report.results)
            entry["judge"] = {"score": verdict.score, "capped_from": verdict.capped_from,
                              "reason": verdict.reason}
        results.append(entry)
    return results


def _calibration(environment: SimulatedEnvironment) -> Dict[str, float]:
    """Empirical coverage of the belief against the field it estimates.

    The posterior variance drives the epistemic tokens, the sensing targets and
    the uncertainty questions, so field error alone would not say whether it is
    trustworthy.
    """
    belief = environment.belief(environment.config.gp.encoder_raster)
    _, _, truth = environment.field.raster(environment.config.gp.encoder_raster)
    mask = belief.valid
    errors = (belief.mean - truth)[mask]
    sigmas = belief.std[mask]
    return {
        "measurements": float(environment.n_measurements),
        "coverage_90": coverage_of_interval(errors, sigmas, 0.9),
        "nlpd": negative_log_predictive_density(errors, sigmas),
        "field_rmse_db": float(np.sqrt(np.mean(errors ** 2))),
    }


def to_scores(entries: Sequence[Dict[str, Any]], closed_loop: bool = True) -> List[EpisodeScore]:
    scores: List[EpisodeScore] = []
    for entry in entries:
        judge = entry.get("judge")
        if judge is None:
            continue
        episode = entry["episode"]
        scores.append(
            EpisodeScore(
                question_id=entry["question_id"],
                scene_id=entry["scene_id"],
                category=entry["category"],
                answer_score=10.0 * judge["score"],
                steps=episode["steps"],
                measurements=episode["measurements"],
                distance_m=episode["distance_m"],
                deterministic_pass=entry["deterministic"]["passed"],
                embodied=closed_loop,
            )
        )
    return scores


def run(
    policy,
    data_root: str,
    split: str = "test",
    judge: Optional[RubricJudge] = None,
    scenes: Optional[int] = None,
    questions_per_scene: Optional[int] = None,
    budgets: Sequence[int] = (20, 50, 100, 200, 300),
    closed_loop: bool = True,
    interaction_limit: int = 10,
    seed: int = 0,
    output: Optional[str] = None,
    style_normalise: bool = False,
    report_calibration: bool = True,
) -> Dict[str, Any]:
    question_files = sorted(glob.glob(os.path.join(data_root, split, "questions", "*.json")))
    if scenes is not None:
        question_files = question_files[:scenes]
    if not question_files:
        raise FileNotFoundError(f"no questions under {os.path.join(data_root, split, 'questions')}")

    rng = np.random.default_rng(seed)
    entries: List[Dict[str, Any]] = []
    calibration: Optional[List[Dict[str, float]]] = [] if report_calibration else None
    reports: List[deterministic.DeterministicReport] = []
    started = time.time()

    for index, path in enumerate(question_files):
        scene_id, _, records = read_questions(path)
        scene_path = os.path.join(data_root, split, "scenes", f"{scene_id}.json")
        if not os.path.exists(scene_path):
            continue
        scene = Scene.load(scene_path)
        if questions_per_scene is not None:
            records = records[:questions_per_scene]
        budget = int(rng.choice(list(budgets)))
        entries.extend(
            evaluate_scene(
                policy, scene, records, judge, budget, interaction_limit,
                closed_loop, seed=seed + index, style_normalise=style_normalise,
                calibration=calibration, reports=reports,
            )
        )

    payload: Dict[str, Any] = {
        "split": split,
        "closed_loop": closed_loop,
        "seed": seed,
        "style_normalised": style_normalise,
        "questions": len(entries),
        "elapsed_s": round(time.time() - started, 1),
        "deterministic": deterministic_summary(entries),
        "calibration": summarise_calibration(calibration),
        "entries": entries,
    }

    if calibration:
        payload["calibration"] = _summarise_calibration(calibration)

    scores = to_scores(entries, closed_loop)
    if scores:
        summary = aggregate(scores)
        payload["aggregate"] = summary.as_dict()
        payload["clustered_std"] = {
            "overall": round(clustered_std(scores), 2),
            "embodied": round(clustered_std(scores, "embodied_score"), 2),
        }
        # Explanatory questions admit no single scalar rule, so the
        # deterministic subset covers the other six categories.
        payload["deterministic_subset"] = deterministic.summarise(
            [r for r in reports if r.category in DETERMINISTIC_CATEGORIES]
        )

    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        with open(output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
    return payload


def _summarise_calibration(records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Coverage and negative log predictive density by sampling density.

    The bins are the ones the robustness analysis uses, because the posterior is
    closest to nominal where it has been constrained by observations.
    """
    bins = ((20, 50), (50, 100), (100, 200), (200, 10 ** 6))
    out: Dict[str, Any] = {}
    for lo, hi in bins:
        subset = [r for r in records if lo <= r["measurements"] < hi]
        if not subset:
            continue
        out[f"t_{lo}_{hi if hi < 10 ** 6 else 'plus'}"] = {
            "coverage_90": round(float(np.mean([r["coverage_90"] for r in subset])), 3),
            "nlpd": round(float(np.mean([r["nlpd"] for r in subset])), 3),
            "field_rmse_db": round(float(np.mean([r["field_rmse_db"] for r in subset])), 2),
            "episodes": len(subset),
        }
    return out


def deterministic_summary(entries: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Pass rate of the tolerance rules, per category and over the subset.

    Explanatory questions ask for a ranked decomposition and admit no single
    scalar rule, so they are excluded here while remaining in the overall score.
    """
    from collections import defaultdict

    grouped: Dict[str, List[bool]] = defaultdict(list)
    for entry in entries:
        if entry["category"] not in DETERMINISTIC_CATEGORIES:
            continue
        grouped[entry["category"]].append(bool(entry["deterministic"]["passed"]))

    out = {category: round(100.0 * sum(v) / len(v), 2) for category, v in grouped.items()}
    total = [v for values in grouped.values() for v in values]
    out["subset"] = round(100.0 * sum(total) / len(total), 2) if total else float("nan")
    return out


def measure_calibration(scene: Scene, budget: int, seed: int = 0,
                        resolution: int = 128) -> Dict[str, float]:
    """Coverage of the nominal predictive interval for one initial plane.

    The posterior variance drives the epistemic tokens, the sensing targets and
    the uncertainty questions, so field error alone would not show whether the
    belief can be trusted at the density the episode starts from.
    """
    from flame_sim.propagation import RadioField, valid_mask

    environment = SimulatedEnvironment(scene, seed=seed)
    environment.reset(initial_budget=budget)
    belief = environment.belief(resolution)
    _, _, truth = RadioField(scene).raster(resolution)
    mask = valid_mask(scene, belief.xs, belief.ys)

    errors = (belief.mean - truth)[mask]
    sigmas = belief.std[mask]
    return {
        "budget": float(budget),
        "coverage_90": round(coverage_of_interval(errors, sigmas, 0.9), 3),
        "nlpd": round(negative_log_predictive_density(errors, sigmas), 3),
        "field_rmse_db": round(float(np.sqrt(np.mean(errors ** 2))), 3),
    }


def summarise_calibration(records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Group the per-scene calibration by initial sampling density."""
    if not records:
        return {}
    bins = ((20, 50), (51, 100), (101, 200), (201, 300))
    out: Dict[str, Any] = {}
    for lo, hi in bins:
        inside = [r for r in records if lo <= r["budget"] <= hi]
        if not inside:
            continue
        out[f"t_{lo}_{hi}"] = {
            "scenes": len(inside),
            "coverage_90": round(float(np.mean([r["coverage_90"] for r in inside])), 3),
            "nlpd": round(float(np.mean([r["nlpd"] for r in inside])), 3),
            "field_rmse_db": round(float(np.mean([r["field_rmse_db"] for r in inside])), 3),
        }
    return out


def compare(left: str, right: str, value: str = "answer_score") -> Dict[str, Any]:
    """Paired scene-level difference between two evaluation reports.

    Scenes present in both runs are paired and the bootstrap resamples scenes,
    which is the unit the questions are clustered by.
    """
    with open(left, encoding="utf-8") as fh:
        a = json.load(fh)
    with open(right, encoding="utf-8") as fh:
        b = json.load(fh)

    left_scores = to_scores(a["entries"], a.get("closed_loop", True))
    right_scores = to_scores(b["entries"], b.get("closed_loop", True))
    difference, interval = paired_bootstrap(left_scores, right_scores, value)
    return {
        "value": value,
        "difference": round(difference, 2),
        "interval": [round(interval[0], 2), round(interval[1], 2)],
        "scenes": len({s.scene_id for s in left_scores} & {s.scene_id for s in right_scores}),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--split", default="test")
    parser.add_argument("--checkpoint", default=None, help="trained FLaME checkpoint")
    parser.add_argument("--backbone", default=None, help="local path or identifier of the backbone")
    parser.add_argument("--baseline", choices=("flattened_posterior", "patch_tokens"), default=None,
                        help="evaluate a baseline representation instead of FLaME")
    parser.add_argument("--patch-tokens", type=int, default=54)
    parser.add_argument("--scenes", type=int, default=None)
    parser.add_argument("--questions-per-scene", type=int, default=None)
    parser.add_argument("--fixed-evidence", action="store_true")
    parser.add_argument("--interaction-limit", type=int, default=10)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--style-normalise", action="store_true",
                        help="rewrite every answer into a fixed style before judging")
    parser.add_argument("--judge-model", default=None,
                        help="judge model identifier; the key is read from OPENAI_API_KEY")
    parser.add_argument("--compare-with", default=None,
                        help="an earlier report to compare against, paired by scene")
    parser.add_argument("--out", default="runs/evaluation")
    args = parser.parse_args(argv)

    judge = None
    if args.judge_model:
        from .judge import openai_completion
        judge = RubricJudge(openai_completion(args.judge_model))

    policy = _load_policy(args)

    summaries: List[Aggregate] = []
    for trial in range(args.trials):
        payload = run(
            policy,
            data_root=args.data,
            split=args.split,
            judge=judge,
            scenes=args.scenes,
            questions_per_scene=args.questions_per_scene,
            closed_loop=not args.fixed_evidence,
            interaction_limit=args.interaction_limit,
            seed=trial,
            style_normalise=args.style_normalise,
            output=os.path.join(args.out, f"trial_{trial}.json"),
        )
        if "aggregate" in payload:
            print(f"trial {trial}: {json.dumps(payload['aggregate'])}", flush=True)
            summaries.append(aggregate(to_scores(payload["entries"], not args.fixed_evidence)))

    if len(summaries) > 1:
        for key in ("overall", "numerical", "embodied"):
            mean, std = trial_summary(summaries, key)
            print(f"{key}: {mean:.1f} +/- {std:.1f} over {len(summaries)} trials")

    if args.compare_with:
        result = compare(os.path.join(args.out, "trial_0.json"), args.compare_with)
        print(f"paired difference: {json.dumps(result)}")


def _load_policy(args: argparse.Namespace):
    from ..llm.backbone import BackboneConfig, CausalBackbone

    if args.backbone is None:
        raise SystemExit("--backbone is required: evaluation needs a language model")
    backbone = CausalBackbone(BackboneConfig(model_name=args.backbone))

    if args.baseline is not None:
        from .baselines import BaselineConfig, PromptBaseline
        return PromptBaseline(
            backbone, BaselineConfig(representation=args.baseline, patch_tokens=args.patch_tokens)
        )

    import torch

    from ..llm.policy import FLaME
    policy = FLaME(backbone=backbone)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        policy.load_state_dict(state["model"], strict=False)
    policy.eval()
    return policy


if __name__ == "__main__":
    main()
