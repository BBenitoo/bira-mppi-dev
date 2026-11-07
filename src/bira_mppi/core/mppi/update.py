"""MPPI importance weighting and reference updates."""

from __future__ import annotations

import torch


def compute_mppi_weights(
    costs: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Compute minimum-shifted softmax weights along the sample axis."""
    betas = torch.min(costs, dim=-1, keepdim=True).values
    return torch.softmax(-(costs - betas) / temperature, dim=-1)


def update_reference(
    samples: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Return the sample-weighted control reference for every leading mode."""
    if samples.ndim < 3:
        raise ValueError("samples must have shape [..., samples, horizon, control_dim]")
    if weights.shape != samples.shape[:-2]:
        raise ValueError("weights must match the sample population dimensions")
    return torch.sum(weights[..., None, None] * samples, dim=-3)


__all__ = [
    "compute_mppi_weights",
    "update_reference",
]
