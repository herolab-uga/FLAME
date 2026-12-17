# FLaME project website

A static page: the paper's title, links and abstract, the method figure (shown stage by stage), the
real-world experiment videos as a collage, a playground in our lab, the FLaME-Sim playground (ask the
robot, edit a home) and the paper's results. It runs entirely in the browser, with no server.

## Build

Node 22 or later.

```bash
npm ci
npm test                 # engine, prompt and layout tests
npm run build:public     # open-source build into dist/
python3 -m http.server -d dist 8080
```

`npm run build:public` is what GitHub Pages serves (`.github/workflows/pages.yml`). It carries the
reduced lab package (`public/assets/data/lab-*`: floor plan, rooms, furniture list, ground-truth
field and pre-collected readings), which the real-world playground runs on. `npm run build` also
offers the lab's scan views (point cloud and mesh), whose files are kept out of this repository.

## Edit

- `site.config.js`: authors, affiliations, links (paper and arXiv show "soon" until set), BibTeX,
  and an optional OpenAI-compatible endpoint for a model fine-tuned with FLaME.
- `index.html`: the page text. `site/main.js` lists the experiment videos and their layout.
- `site/style.css`: the page design.

## Layout

```
index.html, site/      the page, its script and stylesheet
src/engine/            field model, Gaussian process, planner, spatial memory, prompts, the
                       language-model loop and backends (runs in a Web Worker)
src/ui/                interface parts: video collage, animated figure, agent console, simulator editor,
                       charts
public/assets/         the lab package and FLaME-Sim homes (data/), the recorded Qwen episode
                       (traces/), paper figures (img/), videos (video/)
tools/build.mjs        the build (esbuild)
tools/export_sim.py    regenerates the FLaME-Sim homes in public/assets/data/ from flame_sim
tools/make_reference.py  regenerates tests/reference.json (Python outputs the JS ports are tested against)
tests/                 vitest tests
```

Both Python tools run from the repository root after `pip install -e .`, for example
`python website/tools/export_sim.py`.

## Language models in the demo

The demo prompts a language model with FLaME's memory descriptors and a few worked examples
(in-context learning): Qwen2.5 running in the browser through WebGPU (WebLLM), Qwen through
Puter, or any OpenAI-compatible endpoint. Keys stay in the browser session and are never stored
in the page. The demo adds two rules to the paper's loop (`src/engine/agent.js`, `src/engine/session.js`):

- While the robot has no readings, the model may only choose a room to drive to. It still picks
  the room. Without this rule the base models answered every question of the empty lab without
  measuring.
- The in-browser model runs with an 8,192-token context, so its prompt is shortened to fit. The
  furniture in the scene graph is dropped before the memories are shortened.

For the best results, fine-tune a model with FLaME and serve it at an endpoint.
