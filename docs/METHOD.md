# Method

Where each component of the method lives, and the settings it runs with.

## Problem

An embodied agent acts in a planar environment that contains a latent scalar
field. At interaction step `t` it holds a data plane `P_t = (G_t, mu_t,
sigma_t^2)` and an embodied state `b_t = (T_t, kappa_t)`, receives a question
`Q`, and may either navigate to a region or answer. Everything lives in one
shared world frame: the occupancy map, the graph entities, the field rasters,
the source hypotheses, the robot pose and the parameters of an intervention.

| Symbol | Meaning | Module |
| --- | --- | --- |
| `G_t` | observed semantic graph | `flame/scene_graph.py`, `flame/perception/incremental_graph.py` |
| `mu_t, sigma_t^2` | posterior mean and variance | `flame_sim/gp.py` |
| `b_t` | robot pose and remaining budget | `flame/data_plane.py` |
| `M_t` | hierarchical spatial memory | `flame/memory/` |
| `e = (u, theta)`, `z_cf` | structured edit and its latent | `flame/counterfactual/intervention_encoder.py` |
| `Phi_theta` | transition network | `flame/counterfactual/transition.py` |
| `A` | action space | `flame/llm/action.py` |

## Field estimation

`flame_sim/gp.py`. Isotropic squared exponential covariance; posterior by the
standard conditioning equations. Hyperparameters are optimised by marginal
likelihood after the first 20 observations and then every 25, within
`l in [0.25, 8.0] m`, `sigma_f in [1, 30] dB`, `sigma_n in [0.5, 8] dB`. A
constant mean equal to the median of the measurements is removed before fitting
and added back after prediction, which is stable when the first observations
come from a weak-signal region.

Measurements are thinned to 0.15 m so a long straight drive cannot dominate the
covariance matrix. Above 300 support points, recent measurements are retained in
full and older ones sub-sampled by farthest point sampling, which bounds the
update cost while preserving coverage.

The posterior is evaluated on a 512 x 512 grid. The field encoder reads a
128 x 128 area-average decimation of `[mu, log(sigma^2 + 1e-6)]`; a decoded
field is bilinearly upsampled back to 512 x 512 before any comparison. The two
resolutions are kept distinct throughout: `flame/raster.py`.

Source hypotheses are local maxima of the posterior mean, merged within 1.0 m.
They are derived from the same observations available to every method and are
not simulator annotations.

## Hierarchical spatial memory

`flame/memory/`. Supports (`supports.py`) partition the scene into six types:
global, room, patch (~1.5 m squares), boundary (0.35 m band around mapped
structure), object (footprints above 0.15 m^2) and epistemic (connected
components above the room's 80th percentile variance, components under 0.25 m^2
removed). Memory is rebuilt at every interaction, so token geometry never goes
stale as the graph grows.

The scene encoder (`encoders.py`) is a relation-aware graph attention network:
three layers, four heads, width 256, residual connections, layer normalisation,
dropout 0.1, with adjacency, containment, proximity and connectivity modulating
the attention logits. Node labels enter through a frozen text embedding; no
encoder weights are shipped, and the fallback is a deterministic character
trigram projection.

The field encoder is four convolution blocks of width 32, 64, 128, 256; the
first three use 3 x 3 kernels with stride 2, group normalisation and GELU, and
the last uses stride 1. Cells receive a two-dimensional sinusoidal positional
encoding defined in the world frame.

A token is formed by two layers of four-head cross-attention with the pooled
structural feature as query and the field features inside the support as keys
and values, then offset by an embedding of its typed descriptor. A deterministic
priority rule caps the memory at 160 tokens: global and room tokens are retained
unconditionally, then epistemic, boundary, object and patch tokens ranked by
area times posterior variance. The realised count follows scene complexity.

The objective (`losses.py`) is `L_rec + 0.2 L_align + 0.1 L_hier`.
`L_rec` is an L1 on the posterior mean plus 0.5 times an L1 on the log variance,
over valid cells only. `L_align` is a symmetric InfoNCE at temperature 0.07
between the structural and field views of a support: it asks the two encoders to
agree on which region they describe, which a plain distance would not. `L_hier`
pulls a parent token towards the area-weighted mean of its children.

## Counterfactual model

`flame/counterfactual/`. The intervention encoder uses the question
representation as a query over the factual memory, followed by two transformer
layers of width 256 with four heads. It predicts one of twenty classes including
null, and type-specific parameters: identities as pointers over graph nodes,
positions normalised by the map dimensions, scalars normalised by their valid
simulator range. Removing the memory conditioning is a supported ablation and is
what makes a reference such as "the router in the hall" unresolvable.

The transition network operates on patch tokens, because patch supports give a
common spatial basis before and after an edit while rooms, objects and epistemic
pockets need not have counterparts in the edited world. A learned intervention
token combines the class embedding, the normalised parameters and `z_cf`; four
transformer blocks with eight heads and feed-forward width 1024 predict a
residual. A shared field decoder maps factual and counterfactual patch tokens to
rasters.

The objective is `L_field + 0.5 L_change + 0.25 L_edit`. The change term
prevents a model from scoring well by reproducing the factual field wherever the
edit has little effect; the edit term keeps the latent a representation of a
specific intervention rather than of the question in general.

The transition outputs a predicted field, not a probabilistic belief. It carries
no predictive uncertainty of its own, and nothing downstream treats it as if it
did.

## Grounding the language model

`flame/llm/`. The adapter is layer normalisation and a two-layer projection from
256 to the embedding width of the backbone. Factual and counterfactual tokens
share the adapter and are separated by a learned state embedding. Each projected
token is accompanied by a typed descriptor giving its type, parent, label,
centroid, extent and regional statistics; the compact and minimal formats are
lower-cost operating points.

The prompt (`prompt.py`) carries the task role, the action grammar, the
question, the robot state, the valid regions, the serialised scene graph, one
representative scene with five demonstrations, and the memory. The model emits
one JSON action. The parser rejects an invalid region and reprompts once; at the
interaction limit the model must answer. The same parser is applied to every
method.

The backbone is adapted with LoRA of rank 32, scaling 64 and dropout 0.05 on the
attention and feed-forward projections, with base weights in NF4 and computation
in bfloat16. The adapter, action head and stopping head are trained in full.
Decoding is deterministic at temperature zero.

## Closed-loop reasoning

`flame/agent/loop.py` implements the procedure: build the memory, infer an
intervention when the question carries one, obtain one action, and either answer
or plan to the selected region, collect observations, update the data plane and
rebuild. The environment interface is `navigate` and `data_plane`, which the
simulator and the physical system both provide.

The training objective is terminal-answer supervision plus an auxiliary sensing
term (`flame/agent/sensing_targets.py`):

```
L = - sum_j log p(a*_j | chi_{j,l_j})
    - 0.5 sum_j sum_{t < l_j} sum_{r in R_{j,t}} q(r) log p(Navigate(r) | chi_{j,t})
```

`q` is a softmax at temperature 0.2 of the information gain over the regions
whose evidence can affect the answer. The term is applied only where the
reference episode continued sensing, so it supervises which region to sense
given that the agent senses, not whether to sense. Ground-truth relevance builds
the targets and nothing else; at evaluation the model chooses freely among the
observed regions.

## Evaluation

`flame/eval/`. Every answer is checked against its typed target with the
tolerance rules, then scored by a blinded judge on a 0-10 rubric which the
failed checks cap. Explanatory questions ask for a ranked decomposition and
admit no single scalar rule, so they are excluded from the deterministic subset
while remaining in the overall score.

Because the framework contains a renderer, the control for the learned
counterfactual transition is explicit re-simulation rather than another language
model: `flame/eval/resimulation.py` parses the intervention, applies it to the
scene the agent estimated, and re-renders. It runs at three levels of privilege
- oracle geometry and materials, the estimated graph with oracle materials, and
the estimated graph with a default material prior - which separates the deficit
due to estimated geometry from the deficit due to unknown materials.

The embodied score discounts answer quality by interaction cost,
`E_i = A_i / (1 + 0.5 l_i / 10)`, and the raw answer score, the measurements,
the travel distance and the number of interactions are reported separately. The
independent unit for dispersion is the scene; comparisons are paired scene-level
differences with bootstrap intervals.

## Compute

Two 80 GB accelerators, 256 GB of host memory and a fast local disk are enough
for the full pipeline. The 70B configuration needs four-bit base weights,
activation checkpointing and parameter sharding across two devices; a 7-8B
configuration fits on one. Scene generation is CPU-bound and parallelises across
processes; closed-loop evaluation runs at batch size one because each action
determines the next observation.

Approximate wall-clock on that configuration: memory pretraining under a day,
counterfactual training around a day, adapting a 7-8B backbone half a day, and
adapting a 70B backbone under two days. Reduced-precision base weights and
parameter-efficient adaptation roughly double these on smaller devices.
