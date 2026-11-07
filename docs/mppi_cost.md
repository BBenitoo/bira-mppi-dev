# MPPI cost configuration

`MPPICostConfig` in `src/bira_mppi/core/mppi/cost.py` stores cost weights and decay
parameters shared by CV, fixed-responsiveness VRC and belief-aware VRC planners.
Its fields cannot be changed after construction; create a new configuration to
use different values.

| Field | Default |
| --- | ---: |
| `goal_weight` | 0.1 |
| `collision_weight` | 100.0 |
| `smoothness_weight` | 0.1 |
| `terminal_weight` | 0.1 |
| `collision_decay` | 20.0 |
| `collision_temporal_decay` | 0.95 |

`DEFAULT_COST_CONFIG` and `MPPICostConfig()` provide these defaults. Temporal
decay must lie in [0, 1]. Weights must be finite and non-negative; distance decay
must be finite and positive. The `alpha` argument on cost functions overrides distance
decay and is distinct from CVaR confidence. Planners read distance
decay from `cost_config.collision_decay`.

## Objective and indexing

For robot candidate n, responsiveness sample s, H future steps, P pedestrians,
robot position
x[n,t+1], predicted pedestrian position y[n,s,p,t], control u[n,t], goal g, and
collision radius r:

```text
q[n,s,t] = sum(p=0..P-1) min(exp(-d * (||x[n,t+1] - y[n,s,p,t]||_2 - r)), 1)

J[n,s] = sum(t=0..H-1) {
    w_goal * ||x[n,t+1] - g||_2
  + w_collision * (1 + gamma**t) * q[n,s,t]
  + w_smoothness * ||u[n,t] - u[n,t-1]||_2
} + w_terminal * ||x[n,H] - g||_2
```

Here d is `collision_decay` in inverse metres and gamma is
`collision_temporal_decay` (default 0.95). The goal/progress term is the
distance-to-goal term, not a signed difference between successive
distances. All norms are Euclidean, not squared. Time t is a zero-based step
index, not seconds. The first previous control is zero (`u[n,-1] = 0`). The terminal state also contributes the last
stage's goal term. There is no extra dt multiplier or control-effort penalty.
The collision radius is robot radius + maximum pedestrian radius + extra
clearance. Empty pedestrian sets contribute exactly zero proximity cost.

Deterministic CV/VRC score one pedestrian forecast per robot candidate. Belief
variants define one complete trajectory cost per candidate and responsiveness
sample, giving shape `[N, S]`. For each candidate, combine its S costs using
mean, upper-tail CVaR, or `(1-beta)*mean + beta*CVaR`.

Goal, smoothness and terminal costs are identical across responsiveness samples
for a fixed robot trajectory. The implementation calculates those terms once
and adds them after combining the pedestrian costs. This gives the same result
as combining complete costs: adding the same constant to every sample shifts
both mean and CVaR by that constant.
See the [risk convention and estimator](stochastic_pedestrian_risk.md).
Sampled candidates and refined trajectories use identical cost settings.

## Setting cost parameters

Programmatic use:

```python
from bira_mppi.core.mppi.cost import MPPICostConfig
from bira_mppi.core.config import StructuredModeMPPIConfig

config = StructuredModeMPPIConfig(cost_config=MPPICostConfig())
```

`EvaluationRequest.cost_config` accepts the same configuration for programmatic
experiments. To change a paper experiment, edit every field of
`planner.cost_config` in a complete saved configuration and run:

```bash
python -m bira_mppi.experiments.table1_navigation --run --custom \
  --config /path/to/custom/run_config.json --output-root outputs/custom-cost
```

Include every `planner.cost_config` field in the experiment configuration and
use matching values in each variant's saved settings. The packaged paper
configurations include all fields; Table I uses `collision_temporal_decay=0.98`.
Use a separate output directory after changing parameters.
