#!/usr/bin/env python3
"""Python reference outputs for the JS engine parity tests (tests/*.test.js).

Uses the repo's own implementations:
  * release/flame/flame_sim/gp.py           GP posterior + log marginal likelihood, on 50 noisy
                                            readings in the FLaME-Sim home sim-medium-5107
                                            (test split; no lab data, so the file can ship publicly)
  * release/flame/flame/llm/prompt.py       SYSTEM_PROMPT + demonstrations (verbatim text)
  * release/flame/flame/llm/descriptors.py  descriptor formatting
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, SITE  # noqa: E402

# the Python package: release/flame in our workspace, the repository root in the public release
sys.path.insert(0, str(next(p for p in (REPO / "release" / "flame", REPO) if (p / "flame_sim").is_dir())))
from flame_sim.gp import GaussianProcessField  # noqa: E402
from flame_sim.layout import generate_scene  # noqa: E402
from flame_sim.propagation import RadioField  # noqa: E402
from flame.llm import prompt as P  # noqa: E402
from flame.llm.descriptors import describe_token  # noqa: E402
from flame.memory.supports import Support  # noqa: E402


def main():
    out = {}
    scene = generate_scene(5107, "medium", split="test")   # the site's sim-medium-5107 home
    b = scene.bounds
    rng = np.random.default_rng(3)
    rects = [r.rect for r in scene.rooms.values()]
    area = np.array([(r.x1 - r.x0) * (r.y1 - r.y0) for r in rects])
    pick = rng.choice(len(rects), 50, p=area / area.sum())
    X = np.array([[rng.uniform(rects[i].x0, rects[i].x1), rng.uniform(rects[i].y0, rects[i].y1)] for i in pick])
    y = RadioField(scene).at(X, noise_rng=rng)       # readings with the scene's measurement noise
    gp = GaussianProcessField(b)
    gp.length_scale, gp.signal_std, gp.noise_std = 2.0, 9.0, 1.8
    gp._next_optimise = 10 ** 9                      # fixed hyper-parameters for the parity test
    gp.add(X, y)
    Q = np.c_[rng.uniform(b.x0, b.x1, 40), rng.uniform(b.y0, b.y1, 40)]
    mean, var = gp.predict(Q)
    out["gp"] = {
        "X": gp.X.tolist(), "y": gp.y.tolist(), "hp": [2.0, 9.0, 1.8],
        "Q": Q.tolist(), "mean": mean.tolist(), "var": var.tolist(),
        "lml": gp.log_marginal_likelihood(2.0, 9.0, 1.8),
    }
    gp.optimise()
    out["gp"]["opt"] = {"hp": [gp.length_scale, gp.signal_std, gp.noise_std],
                        "lml": gp.log_marginal_likelihood(gp.length_scale, gp.signal_std, gp.noise_std)}

    out["prompt"] = {
        "system": P.SYSTEM_PROMPT,
        "demonstrations": [d.render() for d in P.DEFAULT_DEMONSTRATIONS],
    }
    s = Support(kind="room", rect=(5.0, 2.7, 8.1, 5.6), mask=np.ones((2, 2), bool), label="Room_3", parent=0)
    s.statistics = {"mean": -58.734, "std": 4.2, "min": -69.11, "max": -49.824,
                    "uncertainty_mean": 1.84, "uncertainty_max": 3.9201}
    out["descriptor"] = {"support": {"kind": "room", "rect": [5.0, 2.7, 8.1, 5.6], "label": "Room_3", "parent": 0,
                                     "statistics": s.statistics},
                         "full": describe_token(37, s), "compact": describe_token(37, s, fmt="compact"),
                         "minimal": describe_token(37, s, fmt="minimal"),
                         "edited": describe_token(37, s, state="counterfactual")}
    dst = SITE / "tests" / "reference.json"
    dst.write_text(json.dumps(out))
    print(f"[reference] wrote {dst} (gp n={len(gp.y)}, opt hp={out['gp']['opt']['hp']})")


if __name__ == "__main__":
    main()
