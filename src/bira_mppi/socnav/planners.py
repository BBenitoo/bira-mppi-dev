"""SocNavGym adapters for the simulator-independent structured-mode planner."""
from __future__ import annotations
from typing import Any, Callable
import numpy as np
import torch
from bira_mppi.core.config import StructuredModeMPPIConfig
from bira_mppi.core.planner import StructuredModePlanner
from bira_mppi.core.prediction import PedestrianPredictor
from bira_mppi.core.mppi.cost import stage_cost, terminal_cost
from bira_mppi.core.mppi.structured_mode_mppi import StructuredModePlanningResult
from bira_mppi.core.vrc.forces import RobotForceParameters
from bira_mppi.core.vrc.geometry import VRCParameters
from bira_mppi.core.vrc.prediction import ConstantVelocityPredictor, PedestrianPredictionParameters
from .adapter import SocNavState, SocNavStep
from .conversion import navigation_state, planning_context
from .dynamics import socnav_diff_drive_dynamics
from .runner import EpisodeContext, PlannerCommand


class StructuredModeMPPIPlanner:
    """Convert observations/commands and delegate algorithm state to ``algorithm``.

    Full-population retention supports native experiment recording without
    participating in prediction, risk evaluation or belief updates.
    """
    name = "structured-mode-mppi"
    pedestrian_prediction_kind = "vrc"

    def __init__(
        self, *, config: StructuredModeMPPIConfig | None = None,
        device: str | torch.device | None = None,
        pedestrian_predictor: PedestrianPredictor | None = None,
        vrc_params: VRCParameters | None = None,
        robot_force_params: RobotForceParameters | None = None,
        prediction_params: PedestrianPredictionParameters | None = None,
        stage_cost_fn: Callable[..., torch.Tensor] = stage_cost,
        terminal_cost_fn: Callable[..., torch.Tensor] = terminal_cost,
        record_belief: bool = False,
        retain_full_result: bool = False,
    ) -> None:
        if not isinstance(retain_full_result, bool):
            raise TypeError("retain_full_result must be a boolean")
        self.algorithm = StructuredModePlanner(
            dynamics=socnav_diff_drive_dynamics, config=config, device=device,
            pedestrian_predictor=pedestrian_predictor,
            prediction_kind=self.pedestrian_prediction_kind,
            vrc_params=vrc_params, robot_force_params=robot_force_params,
            prediction_params=prediction_params, stage_cost_fn=stage_cost_fn,
            terminal_cost_fn=terminal_cost_fn, record_belief=record_belief,
        )
        self.retain_full_result = retain_full_result
        self._context: EpisodeContext | None = None
        self._pending_command: PlannerCommand | None = None
        self._last_result: StructuredModePlanningResult | None = None

    @property
    def config(self):
        return self.algorithm.config

    @property
    def device(self):
        return self.algorithm.device

    @property
    def budget(self):
        return self.algorithm.budget



    @property
    def warm_start_shape(self):
        return self.algorithm.warm_start_shape

    @property
    def warm_start_controls(self):
        return self.algorithm.warm_start_controls

    @property
    def episode_pedestrian_predictor(self):
        return self.algorithm.episode_pedestrian_predictor

    @property
    def responsiveness_observer(self):
        return self.algorithm.responsiveness_observer

    @property
    def last_result(self) -> StructuredModePlanningResult | None:
        return self._last_result

    @property
    def time_step(self) -> float:
        return self.algorithm.time_step

    def synchronize(self) -> None:
        self.algorithm.synchronize()

    def reset_episode(self, initial_state: SocNavState, context: EpisodeContext) -> None:
        self.algorithm.reset_episode(navigation_state(initial_state), planning_context(context))
        self._context = context
        self._pending_command = None
        self._last_result = None

    def plan(self, state: SocNavState, step_index: int) -> PlannerCommand:
        decision = self.algorithm.plan(navigation_state(state), step_index)
        result = decision.result
        control = result.selected_controls[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        command = PlannerCommand(control, decision.diagnostics)
        self._pending_command = command
        self._last_result = result if self.retain_full_result else None
        return command

    def observe_transition(
        self, previous_state: SocNavState, command: PlannerCommand, transition: SocNavStep,
    ) -> None:
        if self._context is None:
            raise RuntimeError("reset_episode() must be called before planning")
        if self._pending_command is None:
            raise RuntimeError("plan() must be called before observe_transition()")
        if command is not self._pending_command:
            raise RuntimeError("observe_transition() received a different command")
        if not np.allclose(transition.requested_control, command.control, rtol=0.0, atol=1e-6):
            raise RuntimeError("environment transition does not match planner command")
        self.algorithm.observe_transition(
            navigation_state(previous_state), navigation_state(transition.state),
            transition.applied_control,
        )
        self._pending_command = None


class ModeMPPICVPlanner(StructuredModeMPPIPlanner):
    """SocNavGym adapter with constant-velocity pedestrian prediction."""
    name = "mode-mppi-cv"
    pedestrian_prediction_kind = "constant_velocity"

    def __init__(self, *args: Any, pedestrian_predictor: PedestrianPredictor | None = None, **kwargs: Any) -> None:
        super().__init__(
            *args, pedestrian_predictor=(ConstantVelocityPredictor() if pedestrian_predictor is None else pedestrian_predictor),
            **kwargs,
        )


class ModeMPPIVRCPlanner(StructuredModeMPPIPlanner):
    """SocNavGym adapter with candidate-conditioned VRC pedestrian prediction."""
    name = "mode-mppi-vrc"
    pedestrian_prediction_kind = "vrc"


__all__ = [
    "ModeMPPICVPlanner", "ModeMPPIVRCPlanner", "StructuredModeMPPIConfig",
    "StructuredModeMPPIPlanner", "socnav_diff_drive_dynamics",
]
