"""Algorithm-independent pedestrian prediction interfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import torch

from bira_mppi.core.planning import PredictionBatch


@dataclass(frozen=True)
class PedestrianPredictionScene:
    """Current scene data made available to pedestrian predictors.

    ``robot_candidate_controls`` is optional because some predictors, such as
    constant velocity, are independent of robot motion. Predictors that build
    control-dependent geometry may require it.
    """

    current_agent_positions: torch.Tensor
    current_agent_velocities: torch.Tensor
    dt: float
    robot_candidate_controls: torch.Tensor | None = None
    mode_ids: torch.Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        positions = self.current_agent_positions
        velocities = self.current_agent_velocities
        if (
            positions.ndim not in (2, 3)
            or velocities.shape != positions.shape
            or positions.shape[-1] != 2
            or (positions.ndim == 3 and positions.shape[0] != 1)
        ):
            raise ValueError(
                "current agent positions and velocities must have shape "
                "[agents, 2] or [1, agents, 2]"
            )
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if (
            self.robot_candidate_controls is not None
            and (
                self.robot_candidate_controls.ndim != 3
                or self.robot_candidate_controls.shape[-1] != 2
            )
        ):
            raise ValueError(
                "robot_candidate_controls must have shape "
                "[candidates, horizon, 2]"
            )
        if self.mode_ids is not None and self.mode_ids.ndim != 1:
            raise ValueError("mode_ids must have shape [candidates]")
        object.__setattr__(self, "metadata", dict(self.metadata))


@runtime_checkable
class PedestrianPredictor(Protocol):
    """Predict future pedestrian states for each robot candidate."""

    def predict(
        self,
        scene: PedestrianPredictionScene,
        robot_candidate_states: torch.Tensor,
        belief: object | None = None,
    ) -> PredictionBatch: ...


__all__ = [
    "PedestrianPredictionScene",
    "PedestrianPredictor",
]
