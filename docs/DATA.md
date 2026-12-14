# Data

No corpus is distributed. This describes what the generator produces, how the
splits are separated, and what has to be supplied to reproduce the full setting.

## Layout

```
data/<split>/
  scenes/<scene_id>.json                  privileged scene description
  planes/<scene_id>_t<budget>.npz         data plane at one sampling budget
  questions/<scene_id>.json               questions, answers and typed targets
  counterfactual/<scene_id>_t<budget>.npz factual and counterfactual fields
```

A plane holds the posterior mean and variance rasters, the validity mask, the
observed scene graph, the robot state and the source hypotheses. A question file
holds the generated questions with their verified answers, the typed target, any
interventions, and the mapping from simulator rooms to the identifiers the agent
assigned - the mapping stays on the simulator side and is used only to evaluate
programs and grade answers.

## Splits

| Parameter | Train | Validation | Test |
| --- | --- | --- | --- |
| Floorplan seeds | 0-3999 | 4000-4399 | 5000-6499 |
| Source power (dBm) | [-33, -27] | [-33, -27] | [-35, -25] |
| Path loss exponent | [2.2, 3.8] | [2.2, 3.8] | [2.0, 4.2] |
| Measurement noise (dB) | [1.0, 3.0] | [1.0, 3.0] | [1.0, 4.0] |
| Objects per scene | [8, 40] | [8, 40] | [8, 50] |
| Material classes | 6 of 8 | 6 of 8 | all 8 |
| Power multiplier | [0.5, 2.0] | [0.5, 2.0] | [0.25, 3.0] |
| Intervention compositions | shared | shared | 14 held out |

Seed ranges are disjoint, so no test floorplan can coincide with a training one.
Test scenes extend beyond the training support on every continuous parameter and
draw from the two material classes held out of training. The fourteen held-out
compositions are listed in `flame_sim/interventions.py`; a test question that
combines them exercises generalisation of the transition network rather than
recall.

Validation scenes are used for architecture selection, stopping and checkpoint
selection. Every setting is frozen before test evaluation.

## Sampling budgets

Each scene is stored at four budgets, which are prefixes of one continuing
episode, so the memory sees the same environment under different levels of
uncertainty. Evaluation scenes are initialised across the range [20, 300] to
span the under-sampled through well-sampled regimes; reporting one density alone
would misstate the contribution of the representation, since the gap between
methods is widest where evidence is sparse.

## Question templates

`flame_sim/templates/example_pack.json` is an illustrative pack that shows the
authoring format and exercises all seven categories end to end. It is not the
pack used for the reported experiments: that pack is authored separately and
distributed with the dataset.

A template is one semantic program, five paraphrases that vary the wording
without touching the program, and an answer form whose placeholders are filled
from the values the program computes. Splitting is by program family, so all
paraphrases of a template stay in one split and no test question shares a
program with a training question.

To add a template, register a program in `flame_sim/qa/programs.py` with its
category, slots and target type, then add an entry to a pack naming that
program. `python -m pytest tests/test_reasoning.py` checks the pack is
well formed.

## Admissibility

A template is instantiated on a scene only if the quantities its program needs
can be derived from the data plane the model receives, or are introduced
explicitly by the intervention statement. Programs range over the regions the
agent has actually mapped, and a question whose answer would name an unmapped
region is rejected: no sensing action could resolve it. Because material
identity is not part of the data plane, an intervention acting on a material has
to name the entity it applies to, which the vocabulary enforces by requiring an
entity identifier for `change_material`.

## Size

At the default settings a scene occupies roughly 1 MB across its four planes and
its counterfactual pairs. Generating the three splits is CPU-bound and shards
across processes with `--shard` and `--num-shards`.
