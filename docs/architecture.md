# Architecture and reading guide

## Planner calls

Read `src/bira_mppi/core/planner.py` in this order:

1. `reset_episode` creates the pedestrian predictor, initializes the robot's
   control sequence, seeds the random generators and resets the optional
   responsiveness observer.
2. `plan` samples pedestrian responsiveness once, predicts motion and scores
   candidate robot trajectories, then improves the control sequence for each
   proposal mode with MPPI. It returns the optimization result and selected mode
   and keeps the selected controls until the robot's motion has been observed.
3. `observe_transition` receives observations from before and after execution
   and the control actually applied. It updates responsiveness once and saves
   the selected control sequence for the next decision.

At the next decision, proposal generation drops the first control from that
sequence and repeats its final control to fill the horizon. This is the warm
start. The same responsiveness samples are used for sampled and improved robot
trajectories within a decision. Prediction and scoring do not update the belief.

`core/` does not import the simulator adapter, experiment runner or plotting
code. Supply a robot motion function with signature
`dynamics(states, controls, dt) -> next_states`. It receives `[N, 3]` robot poses
`[x, y, heading]` and `[N, 2]` controls `[linear speed, angular speed]`.

## Planner inputs and outputs

`core/types.py` defines the planner's input and output types:

| Type | Contents |
|---|---|
| `NavigationState` | Robot pose, goal, measured control and radius; pedestrian IDs, positions, velocities and radii in matching row order |
| `PlanningContext` | Random seed, time step, maximum pedestrian speed and robot control limits |
| `ResponsivenessObservation` | Measured robot pose and pedestrian IDs, positions and velocities |
| `PlanningDecision` | Optimization result and selected proposal mode |
| `PlanningBudget` | Number of sampled candidates and improved trajectories for the configured modes |

Scene arrays use NumPy, positions in world coordinates, distances in metres,
angles in radians and time in seconds. Do not change the arrays between `plan`
and `observe_transition`. Prediction and MPPI calculations use PyTorch on the
configured device. Apply `decision.result.selected_controls[0]` as the next
robot control.

```python
from bira_mppi.core.config import StructuredModeMPPIConfig
from bira_mppi.core.planner import StructuredModePlanner
from bira_mppi.core.types import NavigationState, PlanningContext
```

Initialize the planner with the robot motion function. Then call
`reset_episode(scene, context)`, `plan(scene, step_index)`, and
`observe_transition(scene, observed_next_scene, applied_control)`.
The last argument is the control actually applied during that time step.

## Algorithm modules

- `core/mppi/`: generate control proposals, sample controls, compute robot
  trajectories, score them with mean/CVaR costs and improve each mode separately.
- `core/vrc/`: build corridor geometry, calculate forces and predict pedestrian
  motion, with deterministic and sampled responsiveness values.
- `core/belief/posterior.py`: propagate Gaussian responsiveness estimates,
  update them from measurements and sample values within the configured bounds.
- `core/belief/observer.py`: match pedestrians by ID, estimate forces over the
  observed time step and update responsiveness with a linear-Gaussian or EKF model.

CV prediction, fixed-responsiveness VRC prediction and the three belief risk
variants share the proposal generation and MPPI update code.

## Connecting a simulator

`socnav/conversion.py` converts simulator observations into the planner's input
types. `socnav/dynamics.py` calculates the robot's new heading first, then moves
it using that heading. `socnav/planners.py` calls a `StructuredModePlanner` stored
as `planner.algorithm`, converts its result into a `PlannerCommand`, checks the
applied control and forwards the observed motion to the algorithm.

Fig. 3 recording keeps the complete optimization result, including candidate
trajectories and costs. Fig. 4 uses `record_belief=True` to save the responsiveness
estimates after each observed time step.

`socnav/responsiveness.py` passes executed motion to an external observer for
observation-only experiments. In belief-aware planning, the core planner owns
the observer and applies each observation once.

Use the four paper commands to run and aggregate experiments, or
`socnav.evaluation.EvaluationRequest` and `run_evaluation` to build an experiment
in Python. Each run saves its configuration, source code and runtime versions.
Resuming or recording from a saved run requires those inputs to match.

See [the experiment guide](experiments.md) for experiment modules,
configuration files and instructions for adding an experiment.
