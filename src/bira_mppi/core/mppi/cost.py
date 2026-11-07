"""Trajectory scoring for MPPI and nominal candidates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable

import torch


DEFAULT_COLLISION_DECAY = 20.0


@dataclass(frozen=True)
class MPPICostConfig:
    """Cost scales and pedestrian temporal decay.

    collision_decay is inverse distance (1/m), independent of CVaR confidence.
    Pedestrian temporal weighting is 1 + collision_temporal_decay**t, with t the
    zero-based prediction-step index. No horizon or pedestrian normalization.
    """

    goal_weight: float = 0.1
    collision_weight: float = 100.0
    smoothness_weight: float = 0.1
    terminal_weight: float = 0.1
    collision_decay: float = DEFAULT_COLLISION_DECAY
    collision_temporal_decay: float = 0.95

    def __post_init__(self) -> None:
        for name in (
            "goal_weight", "collision_weight", "smoothness_weight",
            "terminal_weight", "collision_decay", "collision_temporal_decay",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name == "collision_decay" and value == 0):
                raise ValueError(f"{name} must be {'positive' if name == 'collision_decay' else 'non-negative'}")

        if self.collision_temporal_decay > 1:
            raise ValueError("collision_temporal_decay must lie in [0, 1]")


DEFAULT_COST_CONFIG = MPPICostConfig()
LEGACY_COST_CONFIG = MPPICostConfig(collision_temporal_decay=0.99)
BALANCED_COST_CONFIG = MPPICostConfig(
    goal_weight=0.1, collision_weight=100.0,
    smoothness_weight=0.1, terminal_weight=0.1,
)


def pedestrian_collision_cost(
    position: torch.Tensor,
    obstacle_state: torch.Tensor,
    radius: float,
    time: torch.Tensor,
    alpha: float | None = None,
    *,
    cost_config: MPPICostConfig = DEFAULT_COST_CONFIG,
) -> torch.Tensor:
    """Weighted pedestrian penalty for one future step.

    position: [B, 2]; obstacle_state: [P, state_dim >= 2]; result: [B].
    Preserve the original exponential proximity penalty, saturation at one,
    sum over pedestrians, and collision_weight * (1 + collision_temporal_decay**time) weighting.
    The optional legacy alpha argument overrides configured distance decay;
    it is not a CVaR confidence level.
    """
    alpha = cost_config.collision_decay if alpha is None else alpha
    displacement = position.unsqueeze(1) - obstacle_state[:, :2].unsqueeze(0)
    distances = torch.linalg.vector_norm(displacement, dim=2)
    collision_cost = torch.exp(-alpha * (distances - radius)).clamp(max=1.0)
    collision_cost = collision_cost.sum(dim=1)
    return cost_config.collision_weight * (1.0 + cost_config.collision_temporal_decay**time) * collision_cost


def stage_cost(
    state: torch.Tensor,
    action: torch.Tensor,
    goal: torch.Tensor,
    obstacle_state: torch.Tensor,
    radius: float,
    time: torch.Tensor,
    prev_action: torch.Tensor | None = None,
    alpha: float | None = None,
    *,
    cost_config: MPPICostConfig = DEFAULT_COST_CONFIG,
) -> torch.Tensor:
    """Score progress, collision risk, and control smoothness for one step."""
    position = state[:, :2]
    goal_cost = torch.linalg.vector_norm(position - goal, dim=1)
    cost = cost_config.goal_weight * goal_cost + pedestrian_collision_cost(
        position, obstacle_state, radius, time, alpha=alpha, cost_config=cost_config
    )
    if prev_action is not None:
        cost = cost + cost_config.smoothness_weight * torch.linalg.vector_norm(
            action - prev_action,
            dim=1,
        )
    return cost


def terminal_cost(
    state: torch.Tensor, goal: torch.Tensor,
    *, cost_config: MPPICostConfig = DEFAULT_COST_CONFIG,
) -> torch.Tensor:
    """Score final Euclidean distance to the navigation goal."""
    return cost_config.terminal_weight * torch.linalg.vector_norm(state[:, :2] - goal, dim=1)


def score_trajectories(
    states: torch.Tensor,
    controls: torch.Tensor,
    goal: torch.Tensor,
    obstacle_state: torch.Tensor,
    radius: float,
    *,
    stage_cost: Callable[..., torch.Tensor],
    terminal_cost: Callable[..., torch.Tensor],
    post_control_states: bool = True,
) -> torch.Tensor:
    """Score trajectories against shared or candidate-aligned obstacles.

    ``obstacle_state`` may contain one prediction shared by every robot
    candidate, with shape ``[pedestrians, horizon, state_dim]``, or one
    prediction per candidate, with shape
    ``[candidates, pedestrians, horizon, state_dim]``.  In the aligned case,
    candidate row ``i`` is scored exclusively against obstacle row ``i``.
    """
    horizon = controls.shape[1]
    initial_prev_action = torch.zeros_like(controls[:, :1, :])
    prev_actions = torch.cat(
        [initial_prev_action, controls[:, :-1, :]],
        dim=1,
    )
    times = torch.arange(horizon, device=states.device)

    def cost_for_time(
        state: torch.Tensor,
        control: torch.Tensor,
        obstacle: torch.Tensor,
        prev_action: torch.Tensor,
        time: torch.Tensor,
        fixed_goal: torch.Tensor,
        fixed_radius: float,
    ) -> torch.Tensor:
        return stage_cost(
            state,
            control,
            fixed_goal,
            obstacle,
            fixed_radius,
            time=time,
            prev_action=prev_action,
        )

    vectorized_cost = torch.vmap(
        cost_for_time,
        in_dims=(1, 1, 1, 1, 0, None, None),
        out_dims=1,
    )
    state_slice = states[:, 1:, :] if post_control_states else states[:, :-1, :]
    if obstacle_state.ndim == 3:
        stage_costs = vectorized_cost(
            state_slice,
            controls,
            obstacle_state,
            prev_actions,
            times,
            goal,
            radius,
        )
    elif obstacle_state.ndim == 4:
        if obstacle_state.shape[0] != controls.shape[0]:
            raise ValueError(
                "candidate-aligned obstacle and control counts must match"
            )
        if obstacle_state.shape[2] != horizon:
            raise ValueError(
                "candidate-aligned obstacle and control horizons must match"
            )

        def cost_for_trajectory(
            trajectory_states: torch.Tensor,
            trajectory_controls: torch.Tensor,
            trajectory_obstacles: torch.Tensor,
            trajectory_prev_actions: torch.Tensor,
        ) -> torch.Tensor:
            return vectorized_cost(
                trajectory_states.unsqueeze(0),
                trajectory_controls.unsqueeze(0),
                trajectory_obstacles,
                trajectory_prev_actions.unsqueeze(0),
                times,
                goal,
                radius,
            )[0]

        stage_costs = torch.vmap(
            cost_for_trajectory,
            in_dims=(0, 0, 0, 0),
            out_dims=0,
        )(
            state_slice,
            controls,
            obstacle_state,
            prev_actions,
        )
    else:
        raise ValueError(
            "obstacle_state must have shape [pedestrians, horizon, state_dim] "
            "or [candidates, pedestrians, horizon, state_dim]"
        )

    terminal_costs = terminal_cost(states[:, -1, :2], goal)
    return torch.sum(stage_costs, dim=1) + terminal_costs


__all__ = [
    "MPPICostConfig", "DEFAULT_COST_CONFIG", "LEGACY_COST_CONFIG", "BALANCED_COST_CONFIG",
    "DEFAULT_COLLISION_DECAY", "pedestrian_collision_cost",
    "score_trajectories", "stage_cost", "terminal_cost",
]
