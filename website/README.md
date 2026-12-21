# FLaME project website

Two static pages that run entirely in the browser, with no server.

- `index.html`, the project page: the paper's title, links and abstract, the method figure (shown
  stage by stage), one section for the real world and FLaME-Sim, and the paper's results. Every
  real-world experiment is shown at once, with the person's question, its videos as a collage and
  FLaME's answer. The FLaME-Sim part holds Figure 2, the FLaME-Sim videos and a recorded Qwen run.
- `playground.html`, the playground: a console to ask an LLM about our laboratory (shown as its
  point cloud or mesh) or a FLaME-Sim scene, and an editor to apply interventions in FLaME-Sim.

The pages use the paper's terms (measurements, WiFi sources, scenes, interaction steps,
fixed-evidence and closed-loop embodied reasoning).

## Build

Node 22 or later.

```bash
npm ci
npm test                 # engine, prompt and layout tests
npm run build:public     # open-source build into dist/
python3 -m http.server -d dist 8080
```

`npm run build:public` is what GitHub Pages serves (`.github/workflows/pages.yml`). It carries the
laboratory package (`public/assets/data/lab-*`), which holds the floorplan, the rooms, the list of
objects, the ground-truth field and the measurements the robot collected, and the laboratory's
point clouds (`public/assets/pc/`) and meshes (`public/assets/mesh/`). The playground's questions
about our laboratory use them. The orthophotos are kept out of this repository.

## Edit

- `site.config.js`: authors, affiliations, links (paper and arXiv show "soon" until set), BibTeX,
  an optional OpenAI-compatible endpoint, the fine-tuned in-browser model (`llm.flame.url`) and
  how the FLaME-Sim scene graph starts (`simGraph`).
- `index.html`: the page text. `site/main.js` lists the experiment videos, their layout and
  FLaME's answers.
- `playground.html`: the playground's text. `site/console.js` lists its scenarios.
- `site/style.css`: the page design.

## Layout

```
index.html, site/      the project page and the playground, their scripts and stylesheet
src/engine/            field model, Gaussian process, planner, spatial memory, prompts, the
                       language-model loop and backends (runs in a Web Worker)
src/ui/                interface parts: video collage, animated figure, agent console, intervention
                       editor, charts
public/assets/         the laboratory package and FLaME-Sim scenes (data/), the laboratory's point
                       clouds (pc/) and meshes (mesh/), the recorded Qwen episode (traces/), paper
                       figures (img/), videos (video/)
tools/build.mjs        the build (esbuild)
tools/export_sim.py    regenerates the FLaME-Sim scenes in public/assets/data/ from flame_sim
tools/make_reference.py  regenerates tests/reference.json (Python outputs the JS ports are tested against)
tests/                 vitest tests
```

Both Python tools run from the repository root after `pip install -e .`, for example
`python website/tools/export_sim.py`.

## Language models in the playground

The playground prompts a language model with FLaME's memory descriptors and a few worked examples
(in-context learning): Qwen2.5 running in the browser through WebGPU (WebLLM), Qwen through Puter,
OpenAI and Claude models with the visitor's own API key, or any OpenAI-compatible endpoint. Claude
is called with the official Anthropic SDK (`@anthropic-ai/sdk`). A key stays in the browser tab
(session storage), goes only to its provider and is never stored in the page.

- Questions about our laboratory use the paper's fixed-evidence reasoning: the LLM answers from the
  measurements the robot collected there and does not collect new ones. The supplement reports this
  setting over real perception as well.
- In the FLaME-Sim scenes the LLM drives the robot in closed loop. At each step it calls a tool
  that reads the robot's belief, sends the robot to sense a region or drive somewhere, or gives the
  final answer (`src/engine/agent.js`, `src/engine/tools.js`). The tools read only the belief, never
  the ground truth.
- Each prompt holds two worked examples picked for the question from expert runs in FLaME-Sim
  training scenes (`src/engine/demos.js`). In our closed-loop evaluation on held-out scenes they
  raised the base Qwen2.5 7B from 53% to 77% correct.
- The in-browser model runs with an 8,192-token context, so its prompt is shortened to fit
  (`src/engine/session.js`). The furniture in the scene graph is dropped before the memories are
  shortened.

The in-browser list starts with our Qwen2.5 3B fine-tuned on FLaME-Sim scenes
([weights](https://huggingface.co/Krishna311002/FLaME-Qwen2.5-3B-Instruct-q4f16_1-MLC), 1.5 GB), then
the 7B ([weights](https://huggingface.co/Krishna311002/FLaME-Qwen2.5-7B-Instruct-q4f16_1-MLC), 4.3 GB).
Both scored about the same in our closed-loop evaluation, so the smaller download comes first. They
answer by calling tools that read the robot's map, measurements and scene graph, and in the
FLaME-Sim scenes they also drive the robot. Like FLaME, they were trained only on FLaME-Sim training scenes. Our
laboratory and the test scenes were held out. They are models for this website, not the paper's FLaME model with memory tokens.

A model fine-tuned with FLaME can be served at an OpenAI-compatible endpoint and chosen under Your endpoint.
