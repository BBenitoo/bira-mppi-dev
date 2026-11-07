"""Warm-start state for receding-horizon MPPI."""

from __future__ import annotations

import torch


def shift_warm_start(
    optimal_controls: torch.Tensor | None,
    *,
    horizon: int,
    dim_control: int,
) -> torch.Tensor | None:
    """Drop the executed control and pad/truncate to the requested horizon."""
    if (
        optimal_controls is None
        or optimal_controls.ndim != 2
        or optimal_controls.shape[0] == 0
        or optimal_controls.shape[1] != dim_control
        or horizon <= 0
    ):
        return None
    shifted = optimal_controls[1:]
    if shifted.shape[0] >= horizon:
        return shifted[:horizon]
    padding = optimal_controls[-1:].expand(horizon - shifted.shape[0], -1)
    return torch.cat([shifted, padding], dim=0)


__all__ = ["shift_warm_start"]
