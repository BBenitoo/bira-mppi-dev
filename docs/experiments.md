# Experiment code

The installed experiment code is in `src/bira_mppi/experiments/`:

| Module | Responsibility |
|---|---|
| `shared/config.py` | Load JSON parameter files and list experiment conditions |
| `shared/execution.py` | Build planner requests and record model settings |
| `shared/artifacts.py` | Save result files, source code, file hashes and runtime versions; prevent concurrent writes |
| `shared/metrics.py` | Combine episode summaries into navigation metrics |
| `navigation/config.py` | Load navigation parameters and check required experiment settings |
| `navigation/run.py` | Compare planners using the same environment seeds and resume completed seeds |
| `navigation/analysis.py` | Check saved episodes and calculate navigation metrics |
| `navigation/recording.py` | Save candidate trajectories, predictions and controls while replaying a selected episode |
| `navigation/plotting.py` | Plot recorded robot and pedestrian trajectories |
| `belief/run.py` | Run the belief experiment using matching seeds across avoidance conditions |
| `belief/scene.py` | Set up the three pedestrians and their starting positions and goals |
| `belief/data.py` | Extract responsiveness estimates from episode records and check their time and pedestrian IDs |
| `belief/analysis.py` | Check saved records and calculate belief statistics |
| `belief/reporting.py`, `belief/plotting.py` | Export reports and generate figures |

The four paper command modules are at the experiment package root. Table I and
Table II both use the navigation modules. See [the paper guide](paper_reproduction.md)
for commands and outputs.

## Configuration files

Navigation parameters are in `navigation/configs/`: `paper_comparison.json`,
`risk_ablation.json`, `decision_recording.json`, shared `parameters.json`, and
simulator configuration `socnavgym.yaml`. Belief experiment parameters are in
`belief/configs/paper_evolution.json`. These files are included in the installed
package. `navigation.config.protocols()` loads the parameter files into a
single dictionary used by the paper commands.

Each run saves all parameter values, a source archive including the JSON and
YAML files, and runtime versions. Offline analysis reads the saved files.
Resuming or recording a run requires matching source code and runtime. Use a
separate output directory after changing source code or configuration.

## Executed episodes and planner records

Replay records and planner records use different time indices. `initial_state` is frame
zero. Replay frame i describes the state **after** action i, at (i+1) dt; planner
frame i describes decision i at i dt. Belief diagnostics attached to that planner
frame contain the posterior **after** executing the interval, with
`observation_index = step_index + 1`. The terminal transition is retained.

| Saved file or field | Contents |
|---|---|
| Episode summary | Outcome events, seeds, steps, path distance and planning timing |
| `replay_trace.frames` | Actual post-action robot/human states and applied controls |
| `planner_trace.frames` | Optional selected modes and responsiveness estimates after the observed time step |
| Fig. 3 NPZ | All candidate trajectories, improved plans, selected pedestrian predictions and VRC geometry |
| Fig. 4 `belief.json` | Prior and all posterior rows, measurement update counts and information |

Quantitative success is the simulator `SUCCESS` event. The collision
summary counts `COLLISION_HUMAN`; generic object/wall collisions or leaving the
map do not count as pedestrian collisions. `TIMEOUT` and `OUT_OF_MAP` are
separate recorded event flags. A shortened runner limit is not an environment
timeout. Navigation time uses the successful episode's final simulator
`TIME_TO_REACH_GOAL`. Path length sums Euclidean increments of actual robot
poses. Both are averaged over successful episodes only. Freezing uses applied
speed and pre-action distance-to-goal. Planning latency excludes each episode's
first decision; aggregation weights remaining decisions equally.

The episode runner can save executed robot and pedestrian states and posterior
observations when called from Python. Fig. 3 recording also saves candidate
trajectories, costs, predictions and selected controls.

## Adding an experiment

Group experiments by what they measure, such as navigation or responsiveness
learning. Give parameter files descriptive names independent of paper numbering.

For a navigation comparison, use `navigation.run.run` with a complete experiment
configuration. Put code that loads and checks navigation settings in
`navigation/config.py`. To run an edited saved configuration with the Table I
command, pass `--custom --config PATH`.

Put metrics shared by experiments in `shared/metrics.py`. Keep statistics and
plots used by one experiment type in `navigation/` or `belief/`. Analysis reads
saved configuration and episode files without starting the simulator. Add a
separate directory when an experiment needs a different execution procedure or
records different data.

Fig. 3 saves candidate trajectories, pedestrian predictions, costs and selected
controls. Fig. 4 uses `record_belief=True` to save responsiveness estimates.
`record_diagnostics` on the episode runner or evaluation request records the
observations and posterior values used by these experiments.
