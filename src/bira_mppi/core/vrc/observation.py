"""One-step acceleration likelihood consistent with VRC velocity integration."""

from __future__ import annotations

import math

import torch


def saturated_acceleration_observation(
    rho: torch.Tensor,
    previous_velocities: torch.Tensor,
    nominal_force: torch.Tensor,
    vrc_force: torch.Tensor,
    *,
    dt: float,
    maximum_speed: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return h(rho) and dh/drho, both [P, 2], for rho [P].

    h = (clip_speed(v + dt * (f_nom + rho * f_vrc)) - v) / dt.
    ``nominal_force`` is the acceleration *before* speed clipping, not the
    effective acceleration of a separately clipped nominal step. All tensors
    share dtype/device and pedestrian order; no candidates or RNG are involved.

    At a saturated speed, with u = v_trial / ||v_trial||, the Jacobian is
    vmax / ||v_trial|| * (I - u u^T) f_vrc. At the non-differentiable boundary
    we choose this outer derivative, conservatively discarding radial evidence.
    A zero speed limit has identically zero derivative, including at rest.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not math.isfinite(maximum_speed) or maximum_speed < 0:
        raise ValueError("maximum_speed must be finite and non-negative")
    if rho.ndim != 1 or rho.dtype not in (torch.float32, torch.float64):
        raise ValueError("rho must have shape [pedestrians] and float32/float64 dtype")
    for name, value in (("rho", rho), ("previous_velocities", previous_velocities),
                        ("nominal_force", nominal_force), ("vrc_force", vrc_force)):
        if name != "rho" and value.shape != (rho.shape[0], 2):
            raise ValueError(f"{name} must have shape [pedestrians, 2]")
        if value.dtype != rho.dtype or value.device != rho.device:
            raise ValueError(f"{name} must share rho device and dtype")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")

    trial_velocity = previous_velocities + (nominal_force + rho[:, None] * vrc_force) * dt
    speed = torch.linalg.vector_norm(trial_velocity, dim=-1, keepdim=True)
    safe_speed = speed.clamp_min(torch.finfo(rho.dtype).tiny)
    # Keep the same norm projection and arithmetic order as the predictor.
    scale = torch.clamp(maximum_speed / safe_speed, max=1.0)
    acceleration = (trial_velocity * scale - previous_velocities) / dt
    direction = trial_velocity / safe_speed
    tangential_force = vrc_force - direction * (direction * vrc_force).sum(-1, keepdim=True)
    jacobian = torch.where(speed < maximum_speed, vrc_force, scale * tangential_force)
    return acceleration, jacobian
