# Paper experiments

Simulation and planning require Ubuntu x86_64, an NVIDIA GPU and CUDA-enabled
PyTorch. Follow the [installation instructions](../README.md#installation-and-running).

[Navigation presets](../src/bira_mppi/experiments/navigation/configs/) and
[belief presets](../src/bira_mppi/experiments/belief/configs/) define the
experiment parameters.
[socnavgym.yaml](../src/bira_mppi/experiments/navigation/configs/socnavgym.yaml) configures the
simulator. Each run saves all parameter values with its results.

| Result | Module under `bira_mppi.experiments` | Purpose |
|---|---|---|
| Table I | `table1_navigation` | Compare CV-MPPI, VRC-MPPI and BIRA-MPPI navigation |
| Table II | `table2_risk_ablation` | Compare mean, CVaR and Mean-CVaR risk aggregation |
| Fig. 3 | `figure3_navigation` | Record and visualize navigation decisions |
| Fig. 4 | `figure4_belief` | Plot responsiveness belief evolution |

Use `--run` to execute an experiment or record decisions. Use `--aggregate` to
process saved results into metrics and figures without running simulation.
Outputs are written under `outputs/` and `figures/`, which are ignored by Git.

## Table I

```bash
python -m bira_mppi.experiments.table1_navigation --run --output-root outputs/table1
python -m bira_mppi.experiments.table1_navigation --aggregate --output-root outputs/table1
```

The experiment compares three planners with ten ORCA pedestrians and avoidance
probabilities 0, 0.5 and 1 (the chance that a pedestrian avoids the robot).
Each condition uses seeds 1000–1049, a 12 m square map,
robot start (-4,-4), goal (4,4), time step 0.1 s and an episode limit of 350 steps.

Planning uses a horizon of 40 and five proposal modes with 180 samples each.
VRC force strength/maximum are 1.5/2.5; temporal cost decay is 0.98. BIRA-MPPI
uses linear-Gaussian inference and Mean-CVaR with S=16, alpha=0.8 and beta=0.4.
The complete parameters are in
[paper_comparison.json](../src/bira_mppi/experiments/navigation/configs/paper_comparison.json)
and [parameters.json](../src/bira_mppi/experiments/navigation/configs/parameters.json).

`--aggregate` writes `paper_metrics.json` and `paper_metrics.csv`, including
success rate, pedestrian collision rate, navigation time, path length and
planning latency. Time and path means use successful episodes. Latency excludes
the first decision of each episode and weights remaining decisions equally.
Incomplete runs are marked in the report.

`--config PATH` selects a complete configuration. `--force-strength`,
`--maximum-force` and `--device` override individual settings. Use
`--custom --config PATH` for other parameter changes.

## Table II

```bash
python -m bira_mppi.experiments.table2_risk_ablation --run --output-root outputs/table2
python -m bira_mppi.experiments.table2_risk_ablation --aggregate --output-root outputs/table2
```

The ablation compares mean-only, CVaR-only and Mean-CVaR evaluation under online
responsiveness inference. It uses avoidance probability 0, seeds 1000–1029,
VRC force strength 0.5 and maximum force 1.6. Other shared settings follow Table I.
Beta is unused for mean-only and CVaR-only; Mean-CVaR uses beta=0.4.

Outputs are `paper_metrics.json` and `paper_metrics.csv` with success rate,
pedestrian collision rate and planning latency.

## Fig. 3

First complete a Table I run, then record a selected episode:

```bash
python -m bira_mppi.experiments.figure3_navigation --run \
  --source outputs/table1 --output-dir outputs/figure3-recording
python -m bira_mppi.experiments.figure3_navigation --aggregate \
  --recording outputs/figure3-recording --output-dir figures/figure3
```

The default episode is condition `avoid00`, seed 1030; use `--condition` and
`--seed` to select another episode. Recording loads the source archive and
configuration saved with the Table I results and requires a matching Python, PyTorch, CUDA and simulator versions.
It saves executed trajectories, sampled candidate trajectories, improved plans,
pedestrian predictions and VRC geometry.

Aggregation generates PNG/PDF figures from those recorded arrays. Default
snapshots are at 10, 12, 14.4 and 18 s. Use `--times`, `--bounds XMIN XMAX YMIN YMAX`,
`--dpi` and `--formats png pdf` to adjust the output. The selected times must
exist in the recording.

## Fig. 4

```bash
python -m bira_mppi.experiments.figure4_belief --run --output-dir outputs/figure4
python -m bira_mppi.experiments.figure4_belief --aggregate --output-dir outputs/figure4
```

This experiment uses three ORCA pedestrians in staggered encounters on a 12 m
map. The robot moves from (-5,row) to (5,row). Two pedestrians cross from opposite
sides and a third approaches head-on. It uses seeds 1000–1049, avoidance
probabilities 0, 0.5 and 1, VRC force strength/maximum 1.5/2.5, and S=16,
alpha=0.8, beta=0.4.

`--config` selects a complete configuration. `--seeds`, `--device` and
`--max-steps` select a smaller set of seeds, a device or a shorter episode
limit; shortened runs are marked in the output.

Aggregation generates `figure4_belief.png`, `figure4_belief.pdf` and
JSON/CSV/Markdown reports from saved beliefs. Curves use pedestrians reaching
20 measurement updates in all three conditions. Pedestrians are averaged within
episodes, then episodes receive equal weight. Confidence intervals at each
update count use 2000 bootstrap resamples with
seed 7301. Each resample uses the same episode seeds across all three avoidance
conditions, keeping their initial conditions paired.

Run configuration, source code and runtime must remain consistent when resuming
an experiment. Use a separate output directory when changing them.
