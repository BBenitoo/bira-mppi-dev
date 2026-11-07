"""Opt-in contracts for shared responsiveness realizations and predictions.

These contracts are separate from the deterministic four-axis PredictionBatch.
Preparing realizations is a decision-boundary operation; candidate prediction
only reads the resulting bundle and never samples or updates a belief.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Mapping

import torch

from bira_mppi.core.belief.posterior import ResponsivenessBelief


@dataclass(frozen=True)
class ResponsivenessSamples:
    """Joint realizations ``rho_samples: [S, P]`` in explicit pedestrian-ID order.

    Row s contains one responsiveness value per pedestrian, held fixed for the
    entire horizon. Share this bundle across all sampled/refined candidates and
    candidate chunks in a decision. Treat the contained tensor as read-only.
    Manually supplied values must be finite and nonnegative; ``from_belief``
    additionally bounds draws by that belief's configured rho_max.
    """

    pedestrian_ids: tuple[int, ...]
    rho_samples: torch.Tensor

    def __post_init__(self) -> None:
        ids = tuple(self.pedestrian_ids)
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in ids
        ) or len(set(ids)) != len(ids):
            raise ValueError("pedestrian_ids must contain unique integers")
        object.__setattr__(self, "pedestrian_ids", tuple(int(value) for value in ids))
        samples = self.rho_samples
        if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] != len(ids):
            raise ValueError("rho_samples must have shape [samples > 0, pedestrians]")
        if samples.dtype not in (torch.float32, torch.float64):
            raise ValueError("rho_samples must use float32 or float64")
        if not bool((torch.isfinite(samples) & (samples >= 0)).all()):
            raise ValueError("rho_samples must be finite and nonnegative")

    @classmethod
    def from_belief(
        cls,
        belief: ResponsivenessBelief,
        num_samples: int,
        *,
        generator: torch.Generator,
    ) -> ResponsivenessSamples:
        """Draw once per decision using an explicit, separate Torch RNG stream.

        Create/seed the generator once per episode on the belief's device and
        retain it across decisions. The default CPU/CUDA generators are rejected
        because using them would consume the MPPI proposal stream. No tensor is
        transferred, no generator is reseeded, and no belief parameter changes.
        """
        if not isinstance(generator, torch.Generator):
            raise TypeError("a separate torch.Generator is required")
        generator_device = generator.device
        if generator_device.type == "cuda" and generator_device.index is None:
            generator_device = torch.device("cuda", torch.cuda.current_device())
        if generator_device != belief.mu.device:
            raise ValueError("generator and belief must share a device")
        if generator is torch.default_generator or (
            generator.device.type == "cuda"
            and any(generator is default for default in torch.cuda.default_generators)
        ):
            raise ValueError("use a separate generator, not a default proposal RNG")
        return cls(
            belief.pedestrian_ids,
            belief.sample(num_samples, generator=generator),
        )

    @property
    def num_samples(self) -> int:
        return self.rho_samples.shape[0]


@dataclass(frozen=True)
class StochasticPredictionBatch:
    """Predicted positions [M, S, P, H, 2], excluding the current observation.

    M is robot candidates, S is joint uncertainty realizations, P is pedestrians,
    H is future steps. Candidate mode IDs remain [M] and never index S. The
    current deterministic cost interface deliberately does not accept this type.
    """

    predicted_states: torch.Tensor
    responsiveness_samples: ResponsivenessSamples
    mode_ids: torch.Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        states = self.predicted_states
        samples = self.responsiveness_samples.rho_samples
        if (
            states.ndim != 5
            or states.shape[0] == 0
            or states.shape[1:3] != samples.shape
            or states.shape[-1] != 2
        ):
            raise ValueError(
                "predicted_states must have shape "
                "[candidates > 0, samples, pedestrians, horizon, 2] aligned with rho_samples"
            )
        if states.device != samples.device or states.dtype != samples.dtype:
            raise ValueError("predictions and responsiveness must share device and dtype")
        if self.mode_ids is not None and self.mode_ids.shape != (states.shape[0],):
            raise ValueError("mode_ids must have shape [candidates]")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def num_candidates(self) -> int:
        return self.predicted_states.shape[0]

    @property
    def num_samples(self) -> int:
        return self.predicted_states.shape[1]

    @property
    def horizon(self) -> int:
        return self.predicted_states.shape[3]


__all__ = ["ResponsivenessSamples", "StochasticPredictionBatch"]
