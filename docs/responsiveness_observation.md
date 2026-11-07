# Responsiveness observation inference

The observer estimates pedestrian responsiveness from robot and pedestrian
motion measured before and after each executed control. In the observation-only
ablation, these estimates are recorded without affecting planning. With the default
`experiment_mode="deterministic_vrc"`, `ModeMPPIVRCPlanner` remains deterministic
with or without this external observer.
The estimates are not used to predict pedestrians, generate robot candidates,
score trajectories or calculate MPPI weights in this mode.
The optional `ResponsivenessObserver` runs in `run_socnavgym_episode` only after
a real `SocNavStep` has returned. Without an observer, no belief module is
imported by the runner, and no belief state, sampling, or inference is performed.

For programmatic evaluation, set `EvaluationRequest.planner="vrc"` and supply
`responsiveness_config=Path("inference.json")`. Direct algorithm callers use
`ResponsivenessInferenceConfig` from `core/belief/observer.py`. The configuration
requires all of:

- `rho_prior_mean`, `rho_prior_var`, `rho_max`;
- `Q_rho`: variance added per observation interval;
- `kappa_min`: minimum measurement information;
- `noise_covariance`: symmetric positive-definite 2x2 acceleration covariance,
  in `(metres/second^2)^2`.

The prior, process variance, information threshold and noise covariance must be
chosen explicitly. `update_method` selects `saturation_ekf` (the default for standalone inference
configuration) or `linear_gaussian` (Bayesian/FEP update). Belief inference itself remains
opt-in; this default does not activate it on deterministic planners. For programmatic use, pass a configured `ResponsivenessObserver`
as `responsiveness_observer` to `run_socnavgym_episode`. The observer obtains
the actual episode's VRC, force, and pedestrian parameters from
`planner.episode_pedestrian_predictor` after reset.

## What is inferred from each interval

At observation t, the observer differences the same ID's observed velocities
at t-1 and t and divides by the environment time step to obtain `a_obs`.
Each prediction initializes its baseline velocity from the observation, so the
first **pre-cap nominal force** `f_nom` is zero. This is distinct from the
effective nominal acceleration `a_nom = (clip_speed(v) - v) / dt`, which can be
nonzero for observations above the speed limit. The nonlinear update clips once,
after adding nominal and robot-induced forces; it does not subtract a clipped
nominal acceleration and then assume the remaining response is linear in rho.

The force used in the observation update is calculated from a VRC tube built
from the two observed robot poses at t-1 and t and the applied linear and angular
speeds during that interval.
The force is evaluated at the pedestrians' previous observed positions,
with discounted preview restricted to the observed endpoints. No robot
trajectory is predicted or extrapolated for this calculation. The VRC uses its configured distance ahead of the robot. The force estimates realized
motion; simulator dynamics can differ from the prediction model.

This convention deliberately excludes sampled candidates, refined candidates,
and the unexecuted tail of the winning plan. Observed motion may differ from
predicted motion, and only the observed poses/applied control are used.

The propagated Gaussian prior is updated only when kappa meets its threshold.
No sample is drawn. The Gaussian mean remains unbounded; `rho_max` defines the
upper limit for responsiveness samples used in planning. It does not clip the
Gaussian mean or variance. As with the standalone model, this is approximate
Gaussian inference, not exact recursive truncated-normal inference.

## Saturated observation model and Gaussian approximation

The model in `core/vrc/observation.py:saturated_acceleration_observation` is

\[
w(\rho) = v + \Delta t (f^{nom} + \rho f), \qquad
h(\rho) = \frac{\operatorname{clip}_{v_{max}}(w(\rho))-v}{\Delta t},
\quad a_{obs} = h(\rho)+\epsilon,\quad \epsilon\sim\mathcal N(0,\Sigma_\epsilon).
\]

`clip` projects velocity onto the Euclidean speed ball, exactly as the predictor
does; it is not a component-wise clamp. The observer uses the actual episode's
`maximum_speed`, time step and executed-interval force. The pure observation
function also accepts nonzero pre-cap nominal acceleration. The observer passes
zero for the predictor's first relaxation step.

For `saturation_ekf`, first propagate `mu_minus = mu`, `var_minus = var + Q_rho`.
Evaluate `h` and its derivative at `mu_minus`. Away from the speed boundary:

\[
H = \frac{\partial h}{\partial\rho} =
\begin{cases}
f, & \|w\| < v_{max},\\
\frac{v_{max}}{\|w\|}(I-u u^T)f,\quad u=w/\|w\|, & \|w\| > v_{max}.
\end{cases}
\]

At equality, choose the outer (saturated) derivative; for `v_max=0`, use zero.
At rest with a positive limit, `H=f`. With `kappa = H^T Sigma^-1 H`, perform the
measurement update only if `kappa >= kappa_min`:

\[
P^+ = \frac{P^-}{1+P^-\kappa},\qquad
\mu^+ = \mu^- + P^+H^T\Sigma_\epsilon^{-1}(a_{obs}-h(\mu^-)).
\]

The implementation uses a stable Gaussian precision calculation
with effective observation `a_obs - h(mu_minus) + H*mu_minus`. Without saturation
this reduces to the linear Gaussian update to floating-point tolerance.
With saturation, radial force cannot produce speed changes but transverse force
can still change direction: information is computed from `H`, not the raw force.
For example, an outward force at maximum speed and an observed zero acceleration
must not spuriously decrease responsiveness or its variance. Propagation still
occurs even if the measurement is uninformative.

This is **local EKF inference**, not exact inference of a nonlinear or truncated
posterior. If the prior mean lies on a flat saturated plateau, `H=0` and the filter
cannot use evidence from a distant unsaturated part of the likelihood, even when
the full nonlinear posterior would be informative. It retains the propagated
prior instead of fabricating information. Posterior means/variances remain the
parameters of the Gaussian approximation; `mu` is not clipped to the sampling
bounds. Planning samples use the bounded distribution.

For `linear_gaussian`, the observation equations are:
`r = a_obs - a_nom`, `r = rho*f + epsilon`, `kappa = f^T Sigma^-1 f`. This is useful
as the simple inference ablation but does not model the speed-saturation
nonlinearity. Choose it explicitly with `"update_method": "linear_gaussian"`.

### Choosing the update method in experiment configuration

In a saved `EvaluationVariant` configuration, `inference.method: "gaussian_bayes"` always
selects `linear_gaussian`. Use
`inference.method: "saturation_ekf"` for the speed-saturated likelihood, with the same
six explicit prior/noise parameters. An optional `config.update_method` must agree
with the method. The saved configuration includes the selected update method
so loading it through the Python API uses that method.
Paper entry points require `gaussian_bayes` / `linear_gaussian`
inference. Use a separate variant and output directory for EKF experiments. The episode initialization record and posterior observation records include
the selected update method.

## Pedestrian IDs, episode reset and recorded estimates

Only one previous observation is retained: robot pose, pedestrian IDs, positions,
and velocities. Observation indices must be consecutive; duplicate or skipped
updates are rejected. Terminal observations and observations at the runner's
step limit are consumed too.

The observer aligns by ID, initializes arrivals from the configured prior, and
immediately removes missing IDs. Reappearing IDs start fresh without differencing
velocities across a gap. Episode reset clears all previous beliefs/history.
The SocNavGym adapter and runner require a fixed ID set within an episode.
Arrival/departure handling is provided by the observer; tracking is the caller's
responsibility.

With `EvaluationRequest.record_diagnostics=True`, each `planner_trace.frames[]` entry's
`diagnostics.responsiveness` contains the posterior after that step's
execution, with `observation_index = step_index + 1` and a `pedestrians` mapping
keyed by ID. Each row contains `mu_rho`, `sigma_rho`, `kappa`, and
`measurement_updated`. `sigma_rho` is the underlying Gaussian standard deviation.
The initial belief and complete inference/model configuration are recorded under
`reset_info.responsiveness`. The runner accounts for inference time separately from MPPI planning latency.

The separate [stochastic VRC prediction API](stochastic_vrc_prediction.md) can
propagate samples from these beliefs. Explicit
[belief experiment modes](stochastic_pedestrian_risk.md#active-planner-modes-and-exact-total-cost)
use it in MPPI costs. In those modes the planner owns this same observer;
the runner can record its diagnostics without applying the observation twice.
Diagnostic recording is optional; disabling recording does not disable inference.

Enable `record_belief=True` on a belief-aware planner or evaluation request to
save the observations and posterior values after each step. Fig. 4 enables it
by default. [Fig. 4](paper_reproduction.md#fig-4) documents the
recorded observations and posterior fields, and how statistics are averaged
within and across episodes.
