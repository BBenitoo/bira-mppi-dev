# Stochastic pedestrian safety risk

`bira_mppi.core.mppi.risk` scores a stochastic prediction batch and returns
costs `[M, S]`: one pedestrian collision cost per robot candidate and sampled
set of responsiveness values. It combines the S costs into one risk value per
candidate, with shape `[M]`. Belief experiment modes use this risk for both
sampled trajectories and the trajectories improved by MPPI. The default
`deterministic_vrc` mode predicts with fixed responsiveness and does not perform
belief inference or responsiveness sampling.

## Safety penalty

For robot states `[M, H+1, 3]` and predicted pedestrian positions
`[M, S, P, H, 2]`, the complete safety loss is

```text
L[m,s] = sum(h=0..H-1) collision_weight * (1 + collision_temporal_decay**h) *
           sum(i=0..P-1) min(exp(-collision_decay * (||x_robot[m,h+1] - x_ped[m,s,i,h]|| - radius)), 1)
```

The [cost configuration](mppi_cost.md) supplies `collision_weight`
and `collision_decay`, with defaults of 100 and 20.
`collision_temporal_decay` defaults to 0.95; paper experiments explicitly set it
to 0.98. Use the same configuration across variants in a comparison.

`pedestrian_collision_cost()` in `core/mppi/cost.py` is the shared helper
used by `stage_cost()` and the stochastic safety scorer. The caller supplies
the collision radius (robot radius + maximum human radius + configured extra clearance).
There is no extra timestep multiplier. Horizon index zero is the first future
state, not the current observation. Empty pedestrian sets give zero safety loss.

Nested `torch.vmap` computes costs for all candidates and responsiveness
samples. For each pair, sum over pedestrians at each time step, then sum over
the H future steps. Robot trajectories are shared across the S samples without
copying their tensors. Finally, combine the S complete trajectory costs.
There is no aggregation across candidates or modes, and no per-timestep CVaR.

## Mean and CVaR over sampled trajectory costs

Each of the S sampled sets of responsiveness values has probability `1/S`.
Conditional Value at Risk (CVaR) is the average cost in the worst `1-alpha`
fraction of outcomes. `alpha` must lie in `[0,1)`; for example, alpha=0.8 selects
the worst 20%. It is separate from the collision formula's distance decay 20.

```text
mean:      R[m] = mean_s L[m,s]
cvar:      R[m] = min_eta { eta + mean_s max(L[m,s] - eta, 0) / (1-alpha) }
mean_cvar: R[m] = (1-beta) * mean_s L[m,s] + beta * CVaR_alpha(L[m,:])
```

The blend uses a plus sign and `beta` in `[0,1]`. Beta is ignored in the pure
mean and CVaR modes. In `mean_cvar`, beta zero returns the mean directly without
computing a quantile; beta one returns CVaR. All modes with S=1 return the sole
loss directly. Alpha zero makes CVaR equal to the mean.

The implementation selects the one-based order statistic
`min(floor(alpha*S) + 1, S)` for eta. If `alpha*S` is an integer, this is the
upper endpoint of a minimizing quantile interval; otherwise it is the inverse
empirical CDF quantile. The `min_eta` formula above includes a fractional
contribution when the worst `1-alpha` fraction ends partway through a sample's
probability mass. A linearly interpolated quantile or an unweighted mean of
the largest `ceil((1-alpha)*S)` values generally gives a different estimator.
For losses `[0,1,2,10]`, mean is 3.25, CVaR at alpha 0.5 is 6, and CVaR at alpha
0.6 is 7 (`(10 + 0.6*2) / 1.6`).

Only predicted positions affect the safety loss. Responsiveness parameters
and uncertainty are not penalized directly. Goal, smoothness and terminal costs
are calculated separately and have the same value across samples for a fixed
robot candidate. Adding that value after mean/CVaR aggregation gives the same
result as adding it to every sample before aggregation. `StochasticVRCCostEvaluator`
uses this calculation for both sampled and improved robot trajectories.

## Configuration and usage

`StructuredModeMPPIConfig.pedestrian_risk` defaults to `None`. To configure this
API, supply `PedestrianRiskConfig(risk_mode, alpha, beta, S)` explicitly. S is
the number of sampled sets of pedestrian responsiveness values, not the number of robot
candidates. No default enables uncertainty or modifies proposal sampling.

A saved variant's `risk` object requires all four fields, for example:

```json
{"risk_mode": "mean_cvar", "alpha": 0.9, "beta": 0.4, "S": 16}
```

These values illustrate the format. Set the planner's `experiment_mode` to a
belief mode to use them in planning; supplying risk settings alone does not
activate responsiveness sampling. Saved model settings include the experiment
mode, inference parameters, risk parameters and rule for choosing the random seed.

Use the API with the [stochastic predictor](stochastic_vrc_prediction.md):

```python
from bira_mppi.core.stochastic_prediction import ResponsivenessSamples
from bira_mppi.core.mppi.risk import PedestrianRiskConfig, score_stochastic_pedestrian_risk

risk_config = PedestrianRiskConfig("mean_cvar", alpha=0.9, beta=0.4, S=16)
# After processing the real observation; uncertainty_rng is separate from MPPI.
samples = ResponsivenessSamples.from_belief(
    belief, risk_config.S, generator=uncertainty_rng
)
predictions = predictor.predict_stochastic(
    scene, robot_states, responsiveness_samples=samples,
    pedestrian_ids=current_state.human_ids,
)
safety = score_stochastic_pedestrian_risk(
    robot_states, predictions, collision_radius, risk_config
)
# safety.sample_losses: [M, S]; safety.risk: [M]
```

For refined robot trajectories, recompute predictions using the same `samples`
values and score them with the same configuration. The scorer draws no random
values and changes neither beliefs nor predictions. It checks that the
prediction's sample count matches S and supports
float32/float64 on CPU and CUDA. Checking for NaN or infinite values may wait for
GPU results; the cost calculations run on the input tensor's device.


## Active planner modes and exact total cost

For candidate m, with position x and physical control u = [v, omega], the active
belief-mode cost is exactly the following decomposition (up to floating-point
summation order):

```text
J_nonhuman[m] = sum(h=0..H-1) {
                   0.1 * ||x[m,h+1] - goal||_2
                 + 0.1 * ||u[m,h] - u_previous[m,h]||_2
               } + 0.1 * ||x[m,H] - goal||_2
u_previous[m,0] = [0,0]
u_previous[m,h] = u[m,h-1]  for h > 0
J[m] = J_nonhuman[m] + R_pedestrian[m]
```

The terminal position contributes both a stage goal term and a terminal goal
term. Smoothness starts from a zero previous action rather than the last
executed action. No control effort or
importance correction is introduced. The evaluator obtains J_nonhuman by calling
the stage/terminal scorer with an empty pedestrian set, avoiding
subtraction of large collision terms or duplication of navigation formulas.
Belief modes reject custom stage/terminal cost functions so all sample costs
use the formula above. Deterministic mode supports custom cost functions.

| `StructuredModeMPPIConfig.experiment_mode` | Pedestrian contribution | Inference and uncertainty |
| --- | --- | --- |
| `deterministic_vrc` (default) | Deterministic VRC collision cost | Disabled by default |
| `belief_mean` | Mean of L over S | Online Gaussian update and bounded sampling |
| `belief_cvar` | Upper-tail CVaR of L | Same update and sampling |
| `belief_mean_cvar` | `(1-beta)*mean + beta*CVaR` | Same update and sampling |

All belief modes use the VRC predictor. Set
`StructuredModeMPPIConfig.experiment_mode`, `responsiveness_inference`, and
`pedestrian_risk`; the risk mode must match the selected experiment mode.
The inference parameters are specified in the
[observation documentation](responsiveness_observation.md).

Paper comparisons and risk ablations use the Table I and Table II entry points
in [the experiment guide](paper_reproduction.md). Use separate output
paths for custom comparison runs. `StructuredModeMPPIConfig.uncertainty_seed`
optionally sets the responsiveness generator's seed; otherwise each episode
uses its planner seed in a separate Torch generator on the planner device.
The rule for choosing the random seed is saved with the model settings. Generator state persists
across decisions and resets at episode boundaries. One `[S,P]` array is sampled after updating the belief from observed motion.
The same values are reused for all sampled and improved robot trajectories,
including when candidates are processed in batches.

In belief modes the planner owns the observer and consumes each executed
transition exactly once in `observe_transition()`, including the terminal/last
transition passed by the runner. Planning only reads the current belief. A second
external observer is rejected. The inference-only ablation uses the default
deterministic mode with an external `ResponsivenessObserver`. Pedestrian IDs must remain fixed within each episode.

Stochastic prediction batches expose `nonhuman_cost: [M]`,
`pedestrian_risk: [M]` and `pedestrian_sample_losses: [M,S]` in metadata, for both
sampled and refined trajectories. Posterior observations remain under
`planner_trace.frames[].diagnostics.responsiveness`. Fig. 3 plots selected recorded pedestrian trajectories; costs use all S
responsiveness samples.

Risk modes can change refined trajectories, selected controls, later
observations and warm starts. Compare cost components on identical trajectories
when isolating the effect of risk aggregation.

Detailed posterior recording uses `record_belief=True` on the planner or
programmatic evaluation request. [Fig. 4](paper_reproduction.md#fig-4) documents the
recorded observations and posterior fields, and how statistics are averaged
within and across episodes.
