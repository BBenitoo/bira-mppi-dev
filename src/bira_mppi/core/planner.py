"""Stateful MPPI planning with optional online responsiveness inference.

Read reset_episode, plan and observe_transition for the complete control cycle.
The robot dynamics are injected; no simulator, experiment or renderer is imported.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Iterator
import numpy as np
import torch
from torch.distributions.multivariate_normal import MultivariateNormal
from .config import StructuredModeMPPIConfig
from .prediction import PedestrianPredictor
from .types import NavigationState, PlanningContext, PlanningDecision
from .belief.observer import ResponsivenessObserver
from .mppi.cost import stage_cost, terminal_cost
from .mppi.structured_mode_mppi import plan_structured_modes
from .vrc.forces import RobotForceParameters
from .vrc.geometry import VRCParameters
from .vrc.prediction import PedestrianPredictionParameters, VRCResponsePredictor


@dataclass
class _PendingPlan:
    state: NavigationState
    selected_controls: torch.Tensor


class StructuredModePlanner:
    """Own one warm start, independent proposal/sample RNGs and a causal observer."""
    def __init__(
        self, *, dynamics: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
        config: StructuredModeMPPIConfig | None = None,
        device: str | torch.device | None = None,
        pedestrian_predictor: PedestrianPredictor | None = None,
        prediction_kind: str = "vrc",
        vrc_params: VRCParameters | None = None,
        robot_force_params: RobotForceParameters | None = None,
        prediction_params: PedestrianPredictionParameters | None = None,
        stage_cost_fn: Callable[..., torch.Tensor] = stage_cost,
        terminal_cost_fn: Callable[..., torch.Tensor] = terminal_cost,
        record_belief: bool = False,
    ) -> None:
        if not isinstance(record_belief, bool):
            raise TypeError("record_belief must be a boolean")
        self.config = config or StructuredModeMPPIConfig()
        if record_belief and self.config.experiment_mode == "deterministic_vrc":
            raise ValueError("belief recording requires an explicit belief experiment mode")
        self.record_belief = record_belief
        self.device = self._resolve_device(device)
        self.budget = self.config.budget
        self.prediction_kind = prediction_kind
        self._robot_dynamics = dynamics
        self._provided_predictor = pedestrian_predictor
        self._vrc_template = vrc_params or VRCParameters()
        self._robot_force_params = robot_force_params or RobotForceParameters()
        self._prediction_template = prediction_params or PedestrianPredictionParameters()
        if self.config.experiment_mode != "deterministic_vrc":
            if prediction_kind != "vrc":
                raise ValueError("belief modes require the VRC planner")
            if stage_cost_fn is not stage_cost or terminal_cost_fn is not terminal_cost:
                raise ValueError("belief modes require navigation costs")
        self._stage_cost = (
            partial(stage_cost, cost_config=self.config.cost_config)
            if stage_cost_fn is stage_cost else stage_cost_fn
        )
        self._terminal_cost = (
            partial(terminal_cost, cost_config=self.config.cost_config)
            if terminal_cost_fn is terminal_cost else terminal_cost_fn
        )
        self._context: PlanningContext | None = None
        self._episode_predictor: PedestrianPredictor | None = None
        self._previous_optimal_controls: torch.Tensor | None = None
        self._pending: _PendingPlan | None = None
        self._responsiveness_observer: ResponsivenessObserver | None = None
        self._observation_index = 0
        self._uncertainty_seed = None


    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        requested = torch.device(device)
        if requested.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested for the planner but is unavailable"
                )
            return torch.device("cuda")
        if requested.type != "cpu":
            raise ValueError(f"unsupported planner device: {requested}")
        return requested

    @property
    def warm_start_shape(self) -> tuple[int, ...] | None:
        controls = self._previous_optimal_controls
        return None if controls is None else tuple(controls.shape)

    @property
    def warm_start_controls(self) -> torch.Tensor | None:
        controls = self._previous_optimal_controls
        return None if controls is None else controls.detach().clone()

    @property
    def episode_pedestrian_predictor(self) -> PedestrianPredictor:
        """Active episode model, also used to configure optional observation inference."""
        self._assert_ready()
        assert self._episode_predictor is not None
        return self._episode_predictor

    @property
    def responsiveness_observer(self):
        """Planner-owned causal observer only in explicitly enabled belief modes."""
        return getattr(self, "_responsiveness_observer", None)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def dynamics(self):
        self._assert_ready()
        return self._dynamics

    @property
    def time_step(self) -> float:
        self._assert_ready()
        return self._context.time_step


    def reset_episode(
        self,
        initial_state: NavigationState,
        context: PlanningContext,
    ) -> None:
        self._validate_state_arrays(initial_state)
        self._context = context
        self._initial_goal = initial_state.goal.copy()
        self._human_ids = initial_state.pedestrian_ids
        self._human_radii = initial_state.pedestrian_radii.copy()
        self._robot_radius = float(initial_state.robot_radius)
        maximum_human_radius = (
            float(initial_state.pedestrian_radii.max())
            if initial_state.pedestrian_radii.size
            else 0.0
        )
        self._collision_radius = (
            initial_state.robot_radius
            + maximum_human_radius
            + self.config.extra_clearance
        )
        self._lower_bound = torch.tensor(
            context.control_low,
            device=self.device,
            dtype=torch.float32,
        )
        self._upper_bound = torch.tensor(
            context.control_high,
            device=self.device,
            dtype=torch.float32,
        )
        sigma = torch.as_tensor(
            self.config.mppi_sigma,
            device=self.device,
            dtype=torch.float32,
        )
        self._noise_distribution = MultivariateNormal(
            loc=torch.zeros(2, device=self.device, dtype=torch.float32),
            covariance_matrix=torch.diag(sigma.square()),
        )

        def dynamics(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            return self._robot_dynamics(state, action, context.time_step)

        self._dynamics = dynamics
        episode_vrc_params = replace(
            self._vrc_template,
            robot_radius=float(initial_state.robot_radius),
            pedestrian_radius=(
                maximum_human_radius
                if initial_state.pedestrian_radii.size
                else self._vrc_template.pedestrian_radius
            ),
        )
        episode_prediction_params = replace(
            self._prediction_template,
            maximum_speed=context.max_pedestrian_speed,
        )
        self._episode_predictor = self._provided_predictor or VRCResponsePredictor(
            vrc_params=episode_vrc_params,
            force_params=self._robot_force_params,
            prediction_params=episode_prediction_params,
            chunk_size=self.config.prediction_chunk_size,
            stochastic_backend=self.config.stochastic_backend,
        )

        # At an episode boundary the measured physical control is the only
        # available warm start. Later decisions replace this with exactly one
        # selected refined sequence; per-mode persistent warm starts are never kept.
        measured_control = torch.tensor(
            initial_state.robot_control,
            device=self.device,
            dtype=torch.float32,
        )
        measured_control = torch.clamp(
            measured_control,
            self._lower_bound,
            self._upper_bound,
        )
        self._previous_optimal_controls = measured_control.expand(
            self.config.horizon,
            -1,
        ).clone()
        self._pending = None
        self._initialize_episode_rng(context.planner_seed)
        if self.config.experiment_mode != "deterministic_vrc":
            from bira_mppi.core.belief.observer import ResponsivenessObserver

            self._responsiveness_observer = ResponsivenessObserver(
                self.config.responsiveness_inference, planning_uses_belief=True,
                record_diagnostics=self.record_belief
            )
            self._responsiveness_observer.reset_episode(
                initial_state.observation, dt=context.time_step, predictor=self._episode_predictor, device=self.device
            )
            self._observation_index = 0
            self._uncertainty_seed = (
                context.planner_seed if self.config.uncertainty_seed is None
                else self.config.uncertainty_seed
            )
            self._uncertainty_rng = torch.Generator(device=self.device)
            self._uncertainty_rng.manual_seed(self._uncertainty_seed)

    def _initialize_episode_rng(self, seed: int) -> None:
        with torch.random.fork_rng(devices=self._fork_rng_devices()):
            torch.manual_seed(int(seed))
            if self.device.type == "cuda":
                torch.cuda.manual_seed(int(seed))
            self._cpu_rng_state = torch.random.get_rng_state().clone()
            if self.device.type == "cuda":
                self._cuda_rng_state = torch.cuda.get_rng_state(self.device).clone()
            else:
                self._cuda_rng_state = None

    def _fork_rng_devices(self) -> list[int]:
        if self.device.type != "cuda":
            return []
        return [
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        ]

    @contextmanager
    def _episode_rng(self) -> Iterator[None]:
        if self._cpu_rng_state is None:
            raise RuntimeError("reset_episode() must initialize the planner RNG")
        with torch.random.fork_rng(devices=self._fork_rng_devices()):
            torch.random.set_rng_state(self._cpu_rng_state)
            if self.device.type == "cuda":
                if self._cuda_rng_state is None:
                    raise RuntimeError("CUDA planner RNG state is missing")
                torch.cuda.set_rng_state(self._cuda_rng_state, self.device)
            try:
                yield
            finally:
                self._cpu_rng_state = torch.random.get_rng_state().clone()
                if self.device.type == "cuda":
                    self._cuda_rng_state = torch.cuda.get_rng_state(
                        self.device
                    ).clone()

    def plan(self, state: NavigationState, step_index: int) -> PlanningDecision:
        self._assert_ready()
        if self._pending is not None:
            raise RuntimeError(
                "observe_transition() must commit the previous command before plan()"
            )
        if step_index < 0:
            raise ValueError("step_index must be non-negative")
        self._validate_episode_state(state)
        if (
            self._previous_optimal_controls is None
            or self._lower_bound is None
            or self._upper_bound is None
            or self._noise_distribution is None
            or self._episode_predictor is None
            or self._dynamics is None
            or self._collision_radius is None
            or self._context is None
        ):
            raise RuntimeError("planner episode state is incomplete")

        robot_state = torch.tensor(
            state.robot_state,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, 3)
        goal = torch.tensor(
            state.goal,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, 2)
        human_positions = torch.tensor(
            state.pedestrian_positions,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, -1, 2)
        human_velocities = torch.tensor(
            state.pedestrian_velocities,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, -1, 2)

        evaluator_options = {}
        if self.config.experiment_mode != "deterministic_vrc":
            from bira_mppi.core.stochastic_prediction import ResponsivenessSamples
            from bira_mppi.core.mppi.stochastic_cost import StochasticVRCCostEvaluator

            samples = ResponsivenessSamples.from_belief(
                self._responsiveness_observer.belief, self.config.pedestrian_risk.S,
                generator=self._uncertainty_rng,
            )
            evaluator_options["trajectory_evaluator"] = StochasticVRCCostEvaluator(
                predictor=self._episode_predictor, samples=samples,
                pedestrian_ids=state.pedestrian_ids, positions=human_positions,
                velocities=human_velocities, dt=self._context.time_step,
                goal=goal, radius=self._collision_radius, config=self.config.pedestrian_risk,
                cost_config=self.config.cost_config,
            )

        with self._episode_rng(), torch.no_grad():
            result = plan_structured_modes(
                initial_state=robot_state,
                previous_optimal_controls=self._previous_optimal_controls,
                navigation_goal=goal,
                current_agent_positions=human_positions,
                current_agent_velocities=human_velocities,
                dt=self._context.time_step,
                collision_radius=self._collision_radius,
                dynamics=self._dynamics,
                noise_source=self._noise_distribution,
                lower_bound=self._lower_bound,
                upper_bound=self._upper_bound,
                mode_config=self.config.mode_config,
                temperature=self.config.mppi_lambda,
                pedestrian_predictor=self._episode_predictor,
                stage_cost=self._stage_cost,
                terminal_cost=self._terminal_cost,
                **evaluator_options,
            )

        selected_controls = result.selected_controls.detach()
        diagnostics = {
            "selected_mode_id": int(result.selected_mode),
            "selected_mode": result.selected_mode.name.lower(),
        }
        self._pending = _PendingPlan(state, selected_controls.clone())
        return PlanningDecision(result, diagnostics)


    def observe_transition(
        self, previous_state: NavigationState, current_state: NavigationState,
        applied_control: np.ndarray,
    ) -> None:
        """Update from one executed transition, then commit the unshifted winner."""
        self._assert_ready()
        pending = self._pending
        if pending is None:
            raise RuntimeError("plan() must be called before observe_transition()")
        self._assert_same_state(previous_state, pending.state)
        self._validate_episode_state(previous_state)
        self._validate_episode_state(current_state)
        if self.config.experiment_mode != "deterministic_vrc":
            self._responsiveness_observer.observe_transition(
                current_state.observation, applied_control,
                observation_index=self._observation_index + 1,
            )
            self._observation_index += 1
        # The next proposal generation performs the only warm-start shift.
        self._previous_optimal_controls = pending.selected_controls
        self._pending = None


    @staticmethod
    def _validate_state_arrays(state: NavigationState) -> None:
        if state.robot_state.shape != (3,) or not np.isfinite(
            state.robot_state
        ).all():
            raise ValueError("navigation robot_state must be finite with shape (3,)")
        if state.goal.shape != (2,) or not np.isfinite(state.goal).all():
            raise ValueError("navigation goal must be finite with shape (2,)")
        if state.robot_control.shape != (2,) or not np.isfinite(state.robot_control).all():
            raise ValueError("robot_control must be finite with shape (2,)")
        count = len(state.pedestrian_ids)
        if len(set(state.pedestrian_ids)) != count:
            raise ValueError("pedestrian IDs must be unique")
        if (state.pedestrian_positions.shape != (count, 2)
                or state.pedestrian_velocities.shape != (count, 2)):
            raise ValueError("pedestrian positions and velocities must have shape (P, 2) aligned with IDs")
        if not np.isfinite(state.pedestrian_positions).all() or not np.isfinite(
            state.pedestrian_velocities
        ).all():
            raise ValueError("pedestrian states must be finite")
        if (state.pedestrian_radii.shape != (count,)
                or not np.isfinite(state.pedestrian_radii).all()
                or np.any(state.pedestrian_radii <= 0)):
            raise ValueError("pedestrian radii must be positive, finite and aligned with IDs")
        if not np.isfinite(state.robot_radius) or state.robot_radius <= 0:
            raise ValueError("robot_radius must be finite and positive")

    def _validate_episode_state(self, state: NavigationState) -> None:
        self._validate_state_arrays(state)
        if state.pedestrian_ids != self._human_ids:
            raise RuntimeError("navigation human identity/order changed within the episode")
        if not np.allclose(state.goal, self._initial_goal, rtol=0.0, atol=1e-6):
            raise RuntimeError("navigation robot goal changed within the episode")
        if not np.allclose(
            state.pedestrian_radii,
            self._human_radii,
            rtol=0.0,
            atol=1e-6,
        ):
            raise RuntimeError("navigation human radii changed within the episode")
        if not np.isclose(
            state.robot_radius,
            self._robot_radius,
            rtol=0.0,
            atol=1e-6,
        ):
            raise RuntimeError("navigation robot radius changed within the episode")

    @staticmethod
    def _assert_same_state(actual: NavigationState, expected: NavigationState) -> None:
        if (
            actual.pedestrian_ids != expected.pedestrian_ids
            or not np.allclose(
                actual.robot_state,
                expected.robot_state,
                rtol=0.0,
                atol=1e-6,
            )
            or not np.allclose(
                actual.pedestrian_positions,
                expected.pedestrian_positions,
                rtol=0.0,
                atol=1e-6,
            )
            or not np.allclose(
                actual.pedestrian_velocities,
                expected.pedestrian_velocities,
                rtol=0.0,
                atol=1e-6,
            )
        ):
            raise RuntimeError("observe_transition() previous state is stale")

    def _assert_ready(self) -> None:
        if self._context is None or self._episode_predictor is None:
            raise RuntimeError("reset_episode() must be called before planning")
