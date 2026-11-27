# BIRA-MPPI

**Belief-Informed Responsiveness-Aware Model Predictive Path Integral Control**
for robot navigation among pedestrians who may react to the robot. The planner
estimates how strongly each pedestrian responds, then uses a Virtual Risk
Corridor (VRC) model to predict pedestrian motion for each candidate robot
trajectory. It scores trajectories with Mean-CVaR, which combines average cost
with the cost of the worst outcomes. It improves the control sequence for each
of five proposal modes separately, predicts pedestrian motion again for those
five sequences, and selects the next control.

![BIRA-MPPI control loop: update responsiveness beliefs, sample robot plans in five modes, predict and score each candidate, refine each mode independently, re-evaluate the five refined plans, and execute the best plan's first control. Both evaluation passes share the same responsiveness samples.](docs/assets/bira-mppi-overview.svg)

CV-MPPI, fixed-responsiveness VRC-MPPI, and belief-aware BIRA-MPPI are **planners**.
`nominal`, `pass_left`, `pass_right`, `yield`, and `pass_first` are the five
internal **proposal modes shared by those planners**.

## Installation and running

The supported runtime is **Ubuntu x86_64 with an NVIDIA GPU**, an NVIDIA
driver and a CUDA-enabled PyTorch installation. Python 3.11 is specified for
Conda; the source requires Python >=3.10.

From the project root directory, create and activate a new Conda environment:

```bash
conda env create -f environment.yml
conda activate bira-mppi
```

For closed-loop simulation, install SocNavGym and Python-RVO2 at the pinned
versions after installing the project dependencies. Building RVO2 also
requires Git, a C++ compiler, Make and CMake >=3.16,<4 (included in the Conda
environment above). The Conda environment installs Cython 0.29.36 through the `socnav` dependency group.

```bash
python -m pip install --no-build-isolation --no-deps \
  'pyrvo2 @ git+https://github.com/sybrenstuvel/Python-RVO2.git@c2c46ba8d59556aa10faf03479293236efea154d'
python -m pip install --no-deps \
  'socnavgym @ git+https://github.com/gnns4hri/SocNavGym.git@1ef13ee604b71730e9ec7f2d9fd9cb2e8b796549'
```

The environment installs `opencv-python-headless`, which provides `cv2` without
GUI support. Do not also install `opencv-python`. SocNavGym lists the latter as
a dependency, so `pip check` may report it as missing even when `cv2` is available.

Check that PyTorch can access the GPU before running a planner:

```bash
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

## Repository structure

The installed package has three parts: the planning algorithm in `core/`,
SocNavGym integration in `socnav/`, and experiment workflows in `experiments/`.
Documentation lives outside the package.

```text
src/bira_mppi/
├── paths.py                      # Project root discovery for experiment paths and provenance
├── core/
│   ├── planner.py                 # Stateful planner and control cycle
│   ├── config.py                  # Planner configuration
│   ├── types.py                   # Observations, context and decisions
│   ├── planning.py                # Candidate and prediction batch types
│   ├── prediction.py              # Deterministic predictor contracts
│   ├── stochastic_prediction.py   # Stochastic predictor contracts
│   ├── belief/                    # Responsiveness posterior and observation inference
│   ├── mppi/                      # Proposals, sampling, rollout, costs and MPPI updates
│   └── vrc/                       # Corridor geometry, forces and pedestrian prediction
├── socnav/
│   ├── adapter.py                 # SocNavGym environment and state extraction
│   ├── conversion.py              # Simulator states to core planner inputs
│   ├── dynamics.py                # Robot motion model used by SocNavGym
│   ├── planners.py                # Simulator-facing planner wrappers
│   ├── responsiveness.py          # Observation inference adapter
│   ├── runner.py                  # Episode execution and paired evaluation
│   ├── evaluation.py              # Programmatic evaluation API
│   ├── variants.py                # Evaluation variant definitions
│   └── runtime.py                 # Runtime checks and metadata
└── experiments/
    ├── table1_navigation.py       # Planner comparison command
    ├── table2_risk_ablation.py    # Risk ablation command
    ├── figure3_navigation.py      # Decision recording and plotting command
    ├── figure4_belief.py          # Belief evolution command
    ├── shared/                   # Configuration, execution inputs, metrics and artifacts
    ├── navigation/               # Navigation execution, recording, analysis and plotting
    │   └── configs/              # Navigation JSON presets and SocNavGym YAML
    └── belief/                   # Belief scene, execution, analysis, reports and plots
        └── configs/              # Belief experiment JSON presets

docs/                             # Architecture, algorithm and experiment guides
tests/                            # Unit, contract, integration and paper tests
environment.yml                   # Conda environment
pyproject.toml                    # Package dependencies and bundled configuration files
```

`core/` accepts NumPy scene observations, uses PyTorch for planning, and receives
a robot dynamics function from its caller. `socnav/` translates simulator
observations and executed controls into those inputs. Experiment workflows
configure runs, call the simulator integration, save results, and analyze them.
Generated data and figures go under `outputs/` and `figures/`, both ignored by Git.

[`paths.py`](src/bira_mppi/paths.py) provides the shared `PROJECT_ROOT` used for
default experiment output paths, source snapshots and runtime provenance.
It first uses the `PROJECT_ROOT` environment variable, then
`BIRA_MPPI_PROJECT_ROOT`; otherwise, it searches upward from the module for the
nearest `pyproject.toml` and falls back to the current working directory if none
is found. Set an override before starting an experiment command when using an
installed package with a separate source checkout. Bundled experiment presets
are located relative to their package modules.

## Reading and extending the code

Start with [the architecture guide](docs/architecture.md), then read
`core/types.py`, `core/config.py` and `core/planner.py`. The planner's control
cycle is `reset_episode`, `plan`, then `observe_transition` after applying the
selected control. Read `socnav/conversion.py` and `socnav/planners.py` to see how
that interface connects to the simulator.

| Topic | Guide |
|---|---|
| Motion proposals and mode configuration | [Interaction modes](docs/interaction_modes.md) |
| Navigation costs | [MPPI costs](docs/mppi_cost.md) |
| Mean/CVaR trajectory evaluation | [Pedestrian risk](docs/stochastic_pedestrian_risk.md) |
| Pedestrian prediction and sample dimensions | [Stochastic VRC prediction](docs/stochastic_vrc_prediction.md) |
| Responsiveness estimation from observed motion | [Responsiveness observation](docs/responsiveness_observation.md) |
| Experiment modules, configuration, episode records, metrics and adding experiments | [Experiment organization](docs/experiments.md) |
| Paper commands, parameters and outputs | [Paper reproduction](docs/paper_reproduction.md) |

Configure the algorithm with `StructuredModeMPPIConfig`, `InteractionModeConfig`,
`MPPICostConfig` and `PedestrianRiskConfig`. To supply a pedestrian predictor,
implement the contracts in `core/prediction.py` and, for stochastic predictions,
`core/stochastic_prediction.py`, then pass it as `pedestrian_predictor` to
`StructuredModePlanner`. Reuse the same responsiveness samples when comparing
sampled and improved trajectories within a decision.

Add experiments under `src/bira_mppi/experiments/`, grouped by what they measure.
Reuse `navigation/` for navigation comparisons and `belief/` for responsiveness
experiments. Keep common configuration, metrics and artifact handling in
`shared/`, and place parameter files in the relevant `configs/` directory.
Use `socnav.evaluation.EvaluationRequest` and `run_evaluation` for programmatic
simulator evaluation. The four paper modules provide command-line entry points
over the experiment workflows. See [the experiment guide](docs/experiments.md)
for the responsibilities of individual modules and how to add an experiment.

## Paper reproduction

[The paper experiment guide](docs/paper_reproduction.md) maps each result to
its code, commands and output files.
Experiment settings are split between
[navigation presets](src/bira_mppi/experiments/navigation/configs/) and
[belief presets](src/bira_mppi/experiments/belief/configs/).

The four entry points correspond to these results:

| Result | Module under `bira_mppi.experiments` |
|---|---|
| Table I: CV-MPPI, VRC-MPPI and BIRA-MPPI comparison | `table1_navigation` |
| Table II: mean, CVaR and Mean-CVaR ablation | `table2_risk_ablation` |
| Fig. 3: navigation decision recording and visualization | `figure3_navigation` |
| Fig. 4: responsiveness belief evolution | `figure4_belief` |

Each command provides two operations: `--run` executes the experiment or
records planner decisions; `--aggregate` processes saved data into metrics and
figures. Simulation requires the simulator environment above; aggregation uses
existing data without simulation.

New runs use the JSON presets and simulator YAML bundled with the package.
For Table I, Table II and Fig. 4, `--config` selects a complete experiment
configuration such as a saved `run_config.json`. Table I and Table II also accept
`--force-strength`, `--maximum-force` and `--device`. For other Table I parameter
changes, use `--custom --config PATH`; the saved configuration marks the run as
custom.

```bash
python -m bira_mppi.experiments.table1_navigation --run \
  --output-root outputs/table1-new
python -m bira_mppi.experiments.table1_navigation --aggregate --output-root outputs/table1-new

python -m bira_mppi.experiments.table2_risk_ablation --run \
  --output-root outputs/table2-new
python -m bira_mppi.experiments.table2_risk_ablation --aggregate --output-root outputs/table2-new

python -m bira_mppi.experiments.figure3_navigation --run \
  --source outputs/table1-new --output-dir outputs/figure3-recording
python -m bira_mppi.experiments.figure3_navigation --aggregate \
  --recording outputs/figure3-recording --output-dir figures/figure3

python -m bira_mppi.experiments.figure4_belief --run \
  --output-dir outputs/figure4-new
python -m bira_mppi.experiments.figure4_belief --aggregate --output-dir outputs/figure4-new
```

An unchanged run resumes completed seeds. Use a separate output directory when
changing configuration, source code or runtime. Fig. 3 recording reads a completed
Table I run and requires its saved configuration, source archive and matching
runtime; aggregation generates figures from the resulting recording.

### Single-scene navigation demo

With the `bira-mppi` environment active and FFmpeg with `libx264` on your path,
run this file from the project root.

```bash
python demo_navigation.py
```

The script runs all three Table I planners on `avoid00` with seed `1030`.
It saves the Table I results, the verified Figure 3 recording, the paper
snapshots, and **`outputs/demo-avoid00-seed1030/avoid00-seed1030.mp4`**.
The video follows BIRA-MPPI from its initial pose through its final action at
the simulation frame rate. Running the script again renders the saved recording.
Use `--output-dir PATH` with a new directory for a fresh simulation.
