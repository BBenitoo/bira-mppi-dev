"""Translate SocNavGym executed transitions into core responsiveness observations."""
from __future__ import annotations
from typing import Any
import torch
from bira_mppi.core.belief.observer import (
    ResponsivenessInferenceConfig,
    ResponsivenessObserver as CoreResponsivenessObserver,
    executed_vrc_force, nominal_observation_acceleration,
)
from bira_mppi.core.vrc.prediction import VRCResponsePredictor
from .adapter import SocNavState, SocNavStep
from .conversion import observation
from .runner import EpisodeContext


class ResponsivenessObserver(CoreResponsivenessObserver):
    """Use the core observer with the runner's existing SocNavGym callback API."""

    def reset_episode(
        self, initial_state: SocNavState, context: EpisodeContext, *,
        predictor: VRCResponsePredictor, device: torch.device,
    ) -> None:
        super().reset_episode(
            observation(initial_state), dt=context.time_step, predictor=predictor, device=device,
        )

    def observe_transition(self, transition: SocNavStep, *, observation_index: int) -> dict[str, Any]:
        return super().observe_transition(
            observation(transition.state), transition.applied_control,
            observation_index=observation_index,
        )


__all__ = [
    "ResponsivenessInferenceConfig", "ResponsivenessObserver",
    "executed_vrc_force", "nominal_observation_acceleration",
]
