"""Control sampling for MPPI."""

from __future__ import annotations

from typing import Protocol

import torch


class ControlNoiseSource(Protocol):
    """Noise distribution interface consumed by :func:`sample_controls`."""

    def rsample(self, sample_shape: torch.Size) -> torch.Tensor: ...


def sample_controls(
    reference_controls: torch.Tensor,
    num_samples: int,
    rng: ControlNoiseSource,
    *,
    lower_bound: torch.Tensor,
    upper_bound: torch.Tensor,
) -> torch.Tensor:
    """Return the complete bounded MPPI control population.

    A reference shaped ``[..., horizon, control_dim]`` produces samples shaped
    ``[..., num_samples, horizon, control_dim]``. ``rng`` is the existing
    reparameterized noise distribution; its ``rsample`` call consumes PyTorch's
    current RNG state exactly once, preserving the prior sampling behavior.
    """
    if reference_controls.ndim < 2:
        raise ValueError(
            "reference_controls must end with [horizon, control_dim]"
        )
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    horizon = reference_controls.shape[-2]
    sample_shape = torch.Size(
        [*reference_controls.shape[:-2], num_samples, horizon]
    )
    action_noises = rng.rsample(sample_shape=sample_shape)
    return torch.clamp(
        reference_controls.unsqueeze(-3) + action_noises,
        lower_bound,
        upper_bound,
    )


__all__ = ["ControlNoiseSource", "sample_controls"]
