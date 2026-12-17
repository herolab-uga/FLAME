# FLaME

This repository contains the code that implements the work "FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes" (AAAI 2027), together with FLaME-Sim, the simulator and dataset generator used to train and evaluate it, and the source of the [project website](https://herolab-uga.github.io/FLAME/). The following figure shows the conceptual overview of FLaME:

![](Images/overview.png)


### Experimental Demonstration and Video
[![FLaME in our lab: a person asks which of two rooms has better WiFi, and the robot answers after measuring both. Click to play the full video with sound.](Images/flame-video.jpg)](https://herolab-uga.github.io/FLAME/assets/video/flame-experiments.mp4)

**[Watch the full video (4½ min, with sound)](https://herolab-uga.github.io/FLAME/assets/video/flame-experiments.mp4)**. It opens with a question asked in our lab (which of two rooms has better WiFi), then shows the robot building the data plane, two experiments that start without any readings, two that start from 50 pre-collected readings (one of them a what-if question), the tokens of the spatial memory, and two runs in FLaME-Sim. Each experiment can also be played panel by panel on the [project website](https://herolab-uga.github.io/FLAME/#real).

## Requirements & Environment Setup
The package needs Python 3.9 or newer and has been tested with Python 3.13 on Linux. FLaME-Sim, the memory, the counterfactual model and the evaluation harness run on a CPU. Training stage three and evaluation with a language model need a GPU.

1. **Clone the Repository**:
    ```bash
    git clone https://github.com/herolab-uga/FLAME.git
    cd FLAME
    ```
2. **Python Environment** (recommended):
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```
3. **Core Installation** (NumPy, SciPy and PyTorch):
    ```bash
    pip install -e .
    ```
4. **Language-Model Backbone** (`transformers`, `peft`, `accelerate` and `bitsandbytes`), needed for training stage three and for evaluation:
    ```bash
    pip install -e ".[llm]"
    ```
5. **Judge** (optional): any OpenAI-compatible endpoint. The key is read from `OPENAI_API_KEY` at run time. No credentials are stored in this repository.
    ```bash
    pip install -e ".[judge]"
    ```
6. **Tests**:
    ```bash
    pip install -e ".[dev]"
    pytest tests -q
    ```
7. **Website** (optional, Node.js 22):
    ```bash
    cd website
    npm ci
    npm test
    npm run build:public    # writes website/dist, served with: python3 -m http.server -d dist 8080
    ```

## Modules
- **FLaME-Sim** (`flame_sim/`): Generates homes at three complexity levels, renders the WiFi field with the propagation model, estimates it with a Gaussian process, plans paths with A*, applies the twenty intervention classes, and writes questions whose answers are computed by deterministic programs.
- **Data Plane** (`flame/data_plane.py`, `flame/scene_graph.py`, `flame/perception/`): The robot's partially observed scene graph and the Gaussian-process mean and variance of the field.
- **Hierarchical Spatial Memory** (`flame/memory/`): Field, scene and language encoders whose tokens are fused by cross-modal attention, and a field decoder.
- **Counterfactual Model** (`flame/counterfactual/`): An intervention encoder and a transformer transition network that predict the memory after an edit, such as moving the router or closing a door.
- **Language Model Interface** (`flame/llm/`): Textual descriptors, the prompt, the action grammar and the adapter that connects the memory to the language model.
- **Embodied Agent** (`flame/agent/`): The closed loop in which the language model picks a region, the planner drives the robot there and new readings update the belief, until the agent answers.
- **Training** (`flame/train/`): The three training stages.
- **Evaluation** (`flame/eval/`): Deterministic tolerance checks, the blinded judge, metrics, baselines and analytic re-simulation.
- **Real-World Adapters** (`flame/realworld/`): Adapters for a physical robot. `docs/REALWORLD.md` describes the setup.
- **Isaac Sim Environment** (`flame_isaac/`): FLaME's environment for NVIDIA Isaac Sim, with a ray-traced WiFi field and a physical robot body. `flame_isaac/assets/` holds two FLaME-Sim scenes and the TurtleBot2e. The script that drives Isaac Sim itself is not included.
- **Project Website** (`website/`): The source of the project page. A push to `main` that changes it rebuilds the site and deploys it to GitHub Pages (`.github/workflows/pages.yml`). The furniture models and textures of the 3-D homes are CC0 assets from [Poly Haven](https://polyhaven.com) (sources in `website/public/assets/models/manifest.json`).
- **Configs, Docs and Scripts** (`configs/`, `docs/`, `scripts/`): The settings of a run, the method and data documentation (`docs/METHOD.md`, `docs/DATA.md`), and one-command scripts for dataset generation, training and evaluation.

## Datasets
- **FLaME-Sim (open source)**
  - Generate the three splits. Scenes are independent, so a split can be sharded across processes with `--shard i --num-shards n`.
    ```bash
    python -m flame_sim.generate_dataset --split train --scenes 4000 --out data
    python -m flame_sim.generate_dataset --split val   --scenes 400  --out data
    python -m flame_sim.generate_dataset --split test  --scenes 1500 --out data
    ```
  - Each scene holds its description, one data plane per sampling budget, its questions with verified answers, and the factual and counterfactual fields of its intervention pairs. `docs/DATA.md` describes the format and the splits.
  - Nine test homes (three per complexity level) with their dense ground-truth fields are in `website/public/assets/data/`, and they can be edited in the browser on the project website.
- **Real-World Data (reduced release)**
  - The real-world experiments use data that our TurtleBot2e collected in our lab. This data is real.
  - Released: a reduced package for the three lab scenarios (Empty, Under-sampled and Well-sampled) in `website/public/assets/data/lab-*.json` and `.bin`. It holds the 2-D floor plan, the room names, the furniture list, the ground-truth WiFi field and the readings taken before each question. On the project website, questions about the lab are answered from these readings.
  - Not released: the point cloud, the mesh, the orthophoto, the photos and the raw robot logs.

## Training and Evaluation
Run the three training stages in order. Each writes `best.pt` to its output directory.
```bash
python -m flame.train.memory --data data --out runs/memory
python -m flame.train.counterfactual --data data --memory runs/memory/best.pt --out runs/counterfactual
python -m flame.train.llm --data data --backbone /path/to/local/model \
    --memory runs/memory/best.pt --counterfactual runs/counterfactual/best.pt --out runs/llm
```
Then evaluate on the test split. Add `--fixed-evidence` for the non-embodied condition. The baselines run through the same driver.
```bash
python -m flame.eval.run --data data --split test --checkpoint runs/llm/best.pt \
    --backbone /path/to/local/model --judge-model <judge> --trials 5 --out runs/evaluation

python -m flame.eval.run --data data --split test --backbone /path/to/local/model \
    --judge-model <judge> --baseline patch_tokens --patch-tokens 54
python -m flame.eval.run --data data --split test --backbone /path/to/local/model \
    --judge-model <judge> --baseline flattened_posterior
```
`scripts/train_all.sh` and `scripts/evaluate.sh` run these steps with one command each.

## Contributions

- **Sai Krishna Ghanta** - PhD Candidate
- **Dr. Ramviyas Parasuraman** - Lab Director

### [Heterogeneous Robotics Lab](https://hero.uga.edu/)
School of Computing, University of Georgia.


![](Images/Lab.png)

For further information, please contact Dr. Ramviyas Parasuraman at [ramviyas@uga.edu](mailto:ramviyas@uga.edu).
