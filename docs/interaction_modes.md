# Structured MPPI interaction modes

The default proposal set is `nominal`, `pass_left`, `pass_right`, `yield`, and
`pass_first`. Each mode has its own sampled population, normalized MPPI weights,
and refined control sequence. The controller selects one refined sequence and
executes its first control. All modes use the same navigation goal, objective,
control bounds, and configured pedestrian predictor/risk functional.

The speed modes describe proposal biases: `yield` encourages slowing and
`pass_first` encourages earlier passage. They do not enforce crossing order or
guarantee that the selected action is safe. They add no collision override,
acceleration state, safety constraint, or additional cost term.

## Starting control sequence and speed bias over time

Let the last winning control sequence be
$U^{old}=[u^{old}_0,\ldots,u^{old}_{H-1}]$, with
$u_h=(v_h,\omega_h)$ in m/s and rad/s. To start the next decision, drop the first control and repeat the last control
to fill H steps (the warm start):

$$
\bar u_h = u^{old}_{\min(h+1,H-1)},\qquad h=0,\ldots,H-1.
$$

For $H\ge2$, scale the time index to [0,1] and define a speed-bias multiplier that is
largest at the first step:

$$
\tau_h=\frac{h}{H-1},\qquad
b_h=\exp\left[-\frac12\left(\frac{\tau_h}{w_v}\right)^2\right].
$$

Thus $b_0=1$; the speed bias smoothly fades toward the end of the horizon.
`speed_profile_width` measures width on this [0,1] time scale, not in seconds. Its physical Gaussian width is
$w_v(H-1)\Delta t$: with the benchmark $H=40$, $\Delta t=0.1$ s and $w_v=0.35$,
this is 1.365 s. At the last step $b_{H-1}\approx0.01688$, so the bias approaches
but does not become exactly zero.

## Mode means before clipping

The nominal mean is $\mu^{nom}_h=\bar u_h$.

Let $g_1,g_2$ be Gaussian curves with configured centers and widths, each scaled
so its maximum sampled value is one. The angular-speed offsets are:

$$
\delta\omega_h=A_\omega\left[g_1(\tau_h)
-\frac{\sum_jg_1(\tau_j)}{\sum_jg_2(\tau_j)}g_2(\tau_h)\right],
$$

$$
\mu^{left}_h=(\bar v_h,\bar\omega_h+\delta\omega_h),\qquad
\mu^{right}_h=(\bar v_h,\bar\omega_h-\delta\omega_h).
$$

The discrete angular perturbation sums to zero before clipping. This restores
the reference heading change, not necessarily the same spatial path.

The speed proposals are

$$
\boxed{\mu^{yield}_{v,h}=\big[1-(1-s_y)b_h\big]\bar v_h},\qquad
\mu^{yield}_{\omega,h}=\bar\omega_h,
$$

$$
\boxed{\mu^{first}_{v,h}=\bar v_h+d_h\,\Delta v_f\,b_h},\qquad
\mu^{first}_{\omega,h}=\bar\omega_h.
$$

Here $s_y\in[0,1]$ is the yield speed fraction and $\Delta v_f\ge0$ is the
pass-first speed increment in m/s. For nonzero reference speeds,
$d_h=\operatorname{sign}(\bar v_h)$. At a zero-speed step, use the most recent
nonzero sign in the shifted reference; leading zero-speed steps inherit the
first nonzero sign in that reference. An entirely stationary reference uses
$d_h=+1$ (body-forward). This is computed from the existing plan on the tensor's
device; it uses no simulator intent or future observation.

Yield therefore reduces the magnitude of both forward and reverse motion.
Pass-first increases the magnitude in the planned direction, including reverse
motion; at rest it can propose a launch. Both preserve the angular-velocity
schedule, so changing speed also changes turning curvature. Every resulting
robot path is rolled out and evaluated again.

| Parameter | Default | Meaning |
|---|---:|---|
| `yield_speed_scale` | 0.25 | First-step yield mean retains 25% of nominal speed |
| `pass_first_speed_increment` | 0.40 m/s | First-step increase in speed magnitude, before clipping |
| `speed_profile_width` | 0.35 | Width of the normalized Gaussian envelope |

For a constant nominal $v=0.8$ m/s, the first-step means are nominal $0.8$,
yield $0.2$, and pass-first $1.2$ m/s before clipping. With a 1 m/s upper bound,
the pass-first sampling center becomes $1.0$ m/s. For $v=-0.8$, the corresponding
values are $-0.8$, $-0.2$, and $-1.2$ m/s before clipping. `yield_speed_scale=0`
places the first yield mean at zero; a scale of 1 disables its speed bias.
A zero pass-first increment disables that speed bias.

## Sampling, independent refinement, and selection

The sampler first clips each mean and then clips the noisy controls:

$$
\hat\mu^{m}_h=\operatorname{clip}(\mu^{m}_h,u_{min},u_{max}),\qquad
u^{m,k}_h=\operatorname{clip}(\hat\mu^{m}_h+\epsilon^{m,k}_h,u_{min},u_{max}),
$$

where the existing noise is independent over samples and horizon steps,
$\epsilon\sim\mathcal N(0,\operatorname{diag}(\sigma_v^2,\sigma_\omega^2))$.
The speed modes do not draw additional random numbers while building means.
Gaussian samples can overlap between modes; no extra ordering constraint is
applied to sampled or refined controls.

For candidate trajectory cost $J_{m,k}$ and temperature $\lambda$, each mode
normalizes its own weights and refines its own controls:

$$
a_{m,k}=\frac{\exp[-(J_{m,k}-J_{m,min})/\lambda]}
{\sum_{j=1}^{K_m}\exp[-(J_{m,j}-J_{m,min})/\lambda]},\qquad
U_m^*=\sum_{k=1}^{K_m}a_{m,k}U_{m,k}.
$$

Robot trajectories and candidate-specific pedestrian predictions are recomputed
for every $U_m^*$. Selection is $m^*=\arg\min_m J(U_m^*)$, and the executed control
is $u^{exec}=U_{m^*,0}^*$. Different modes are never averaged together.

For belief-aware planning, sample S sets of responsiveness values for P
pedestrians, giving shape $[S,P]$. Use the same values for all candidate and
improved trajectories in a decision. Mean/CVaR combines complete trajectory
costs across the S samples. A separate random generator draws responsiveness
values so those draws do not change robot control sampling. All modes use the
same prediction and cost functions.

## Configuration

`InteractionModeConfig()` enables all five modes with 64 samples per mode
(320 total). The paper protocol uses 180 per mode (900 total) and refines five
trajectories. Record the sample allocation with each experiment.

```python
from bira_mppi.core.config import StructuredModeMPPIConfig
from bira_mppi.core.mppi.interaction_modes import InteractionModeConfig, INTERACTION_MODE_NAMES

config = StructuredModeMPPIConfig(mode_config=InteractionModeConfig(
    mode_sample_counts=dict.fromkeys(INTERACTION_MODE_NAMES, 180),
    yield_speed_scale=0.25,
    pass_first_speed_increment=0.4,
    speed_profile_width=0.35,
))
```

In Python, provide counts for all five mode names in `InteractionModeConfig`.
Modes are evaluated in the order listed in `INTERACTION_MODE_NAMES`.
