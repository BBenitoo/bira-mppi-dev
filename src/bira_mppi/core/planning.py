"""Algorithm-neutral planning data contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class CandidateBatch:
    """A batch of robot trajectory candidates from any generator.

    Controls have shape [candidates, horizon, control_dim] and states have
    shape [candidates, horizon + 1, state_dim]. State index zero is the current
    robot state.
    """

    candidate_controls: torch.Tensor
    candidate_states: torch.Tensor
    candidate_costs: torch.Tensor | None = None
    mode_ids: torch.Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        controls = self.candidate_controls
        states = self.candidate_states
        if controls.ndim != 3:
            raise ValueError(
                "candidate_controls must have shape "
                "[candidates, horizon, control_dim]"
            )
        if states.ndim != 3:
            raise ValueError(
                "candidate_states must have shape "
                "[candidates, horizon + 1, state_dim]"
            )
        if controls.shape[0] == 0:
            raise ValueError("candidate batch must not be empty")
        if states.shape[0] != controls.shape[0]:
            raise ValueError("candidate controls and states must have equal batch size")
        if states.shape[1] != controls.shape[1] + 1:
            raise ValueError("candidate states must contain horizon + 1 time points")
        if self.candidate_costs is not None and self.candidate_costs.shape != (
            controls.shape[0],
        ):
            raise ValueError("candidate_costs must have shape [candidates]")
        if self.mode_ids is not None and self.mode_ids.shape != (controls.shape[0],):
            raise ValueError("mode_ids must have shape [candidates]")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def num_candidates(self) -> int:
        return self.candidate_controls.shape[0]

    @property
    def horizon(self) -> int:
        return self.candidate_controls.shape[1]


@dataclass(frozen=True)
class PredictionBatch:
    """Mode-aligned future agent-state predictions.

    Predicted states have shape
    [modes, agents, horizon, predicted_state_dim]. The time axis excludes the
    current state: index zero represents the first future state.
    """

    predicted_states: torch.Tensor
    mode_ids: torch.Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.predicted_states.ndim != 4:
            raise ValueError(
                "predicted_states must have shape "
                "[modes, agents, horizon, predicted_state_dim]"
            )
        if (
            self.mode_ids is not None
            and self.mode_ids.shape != (self.predicted_states.shape[0],)
        ):
            raise ValueError("mode_ids must have shape [modes]")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def num_modes(self) -> int:
        return self.predicted_states.shape[0]

    @property
    def horizon(self) -> int:
        return self.predicted_states.shape[2]


__all__ = [
    "CandidateBatch",
    "PredictionBatch",
]
