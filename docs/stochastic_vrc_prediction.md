# Responsiveness uncertainty in VRC prediction

`VRCResponsePredictor.predict_stochastic()` predicts pedestrian motion for each
sampled set of responsiveness values. `predict()` uses fixed responsiveness
values and returns positions with shape `[M, P, H, 2]`: robot candidates,
pedestrians, future time steps and x/y coordinates. Belief experiment modes use
stochastic prediction and the
[stochastic safety risk evaluator](stochastic_pedestrian_risk.md) for sampled
and refined candidates.

## Reuse the same responsiveness samples within a decision

Create a separate Torch generator once per episode and keep it across decisions.
Record the generator seed and number of samples in experiments using this API.
After processing the latest real observation, sample the current belief once:

```python
import torch

from bira_mppi.core.stochastic_prediction import ResponsivenessSamples

# At episode initialization, separate from the MPPI proposal generator:
uncertainty_rng = torch.Generator(device=belief.mu.device)
uncertainty_rng.manual_seed(responsiveness_seed)

# At the next decision boundary, after the observation update:
samples = ResponsivenessSamples.from_belief(
    belief, num_samples=S, generator=uncertainty_rng
)
sampled_predictions = predictor.predict_stochastic(
    sampled_scene,
    sampled_robot_states,
    responsiveness_samples=samples,
    pedestrian_ids=current_state.human_ids,
)

# If evaluating refined robot trajectories in the same decision:
refined_predictions = predictor.predict_stochastic(
    refined_scene,
    refined_robot_states,
    responsiveness_samples=samples,
    pedestrian_ids=current_state.human_ids,
)
```

The scene's robot controls must match the supplied robot trajectories. Its
pedestrian rows must follow the explicitly supplied ID order, which is checked
against the IDs stored in `ResponsivenessSamples`. Prediction does not draw
new samples or modify the belief.
`from_belief()` requires a separate generator and rejects Torch's default
generators so responsiveness sampling does not advance the generator used to
sample robot controls. It samples responsiveness from the bounded Gaussian
distribution and stores the pedestrian IDs in matching order.

Sample values have shape `[S, P]`: S sampled sets of responsiveness values for
P pedestrians. Each row contains one value per pedestrian. The predictor uses
those rows directly rather than combining every possible sample across
pedestrians. Reuse the same values for all candidate robot trajectories and
for the improved trajectories in a decision, including when processing
candidates in batches. Draw new values for the next decision. Do not modify
the sample tensor during prediction. Explicit `ResponsivenessSamples(ids,
rho_samples)` construction also supports fixed draws for controlled tests.

## Predicting positions and arranging tensor axes

The output `StochasticPredictionBatch.predicted_states` is `[M, S, P, H, 2]`,
where M is the number of robot candidates, S is the number of sampled sets of
responsiveness values, P is the number of pedestrians and H is the number of
future time steps. Position index zero is the first future step. Mode IDs have
shape `[M]`: one proposal mode per robot candidate. They do not index
responsiveness samples.

For robot candidate m, responsiveness sample s and pedestrian i, acceleration is
`(v_baseline_i - v_msi) / max(relaxation_time, 1e-6) + rho_si * f_vrc_msi`.
The lower bound of `1e-6` prevents division by zero or a very small relaxation
time. Responsiveness stays fixed over H and scales the VRC force after clipping,
applying the distance cutoff and combining preview forces with time discounting.
Velocity is integrated, capped at the maximum speed, then used to update position.

The nominal model uses velocity relaxation and a speed cap without
pedestrian-pedestrian forces.

Pedestrian positions and velocities during prediction use `[M, S, P, 2]`.
The robot-force calculation temporarily combines
the S/P axes to `[M, S*P, 2]`; that force acts independently on each supplied
pedestrian position. The axes are restored before updating dynamics. VRC tubes
are built once per robot candidate, without copying them across S. Baseline
velocities and responsiveness values are shared across robot candidates. Complexity
is O(M*S*P*H) for a fixed preview length. Candidates can be processed in batches
using the same responsiveness samples;
by default all candidates are processed together.

With all responsiveness values equal to one, each set of samples gives the
same predicted positions as the deterministic predictor, up to floating-point
rounding. Zero responsiveness removes
only VRC acceleration, retaining nominal relaxation and the speed cap. The deterministic baseline uses `predict()`.

An optional compiled CUDA backend is available in `core/vrc/compiled_prediction.py`.
