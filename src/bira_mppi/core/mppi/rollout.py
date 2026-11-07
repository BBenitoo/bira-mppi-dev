"""Robot control conversion and dynamics rollout stages."""

from __future__ import annotations

from typing import Callable

import torch


def rollout_robot(
    initial_state: torch.Tensor,
    controls: torch.Tensor,
    dynamics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    dim_state: int,
) -> torch.Tensor:
    """Roll out any control population and include the initial state at index 0."""
    if controls.ndim < 2:
        raise ValueError(
            "controls must have shape [..., horizon, control_dim]"
        )

    population_shape = controls.shape[:-2]
    horizon = controls.shape[-2]
    control_dim = controls.shape[-1]
    population_size = 1
    for size in population_shape:
        population_size *= size

    flat_controls = controls.reshape(population_size, horizon, control_dim)
    state = torch.as_tensor(
        initial_state,
        device=controls.device,
        dtype=controls.dtype,
    )
    flat_states = torch.zeros(
        population_size,
        horizon + 1,
        dim_state,
        device=controls.device,
        dtype=controls.dtype,
    )
    flat_states[:, 0, :] = state.expand(population_size, -1)
    for step in range(horizon):
        flat_states[:, step + 1, :] = dynamics(
            flat_states[:, step, :],
            flat_controls[:, step, :],
        )
    return flat_states.reshape(*population_shape, horizon + 1, dim_state)


__all__ = ["rollout_robot"]
