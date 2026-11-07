"""Stochastic pedestrian safety losses and sample-axis risk aggregation.

Only the pedestrian penalty is used here. Goal/progress, smoothness,
and terminal terms remain outside this safety functional. For a fixed robot
candidate those terms are constant across realizations, so they are
added unchanged by the active stochastic candidate evaluator (mean and CVaR are translation equivariant). This module does
not change the MPPI update or draw responsiveness samples.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import TYPE_CHECKING, Callable, Literal

import torch

from bira_mppi.core.mppi.cost import pedestrian_collision_cost

if TYPE_CHECKING:
    from bira_mppi.core.stochastic_prediction import StochasticPredictionBatch


@dataclass(frozen=True)
class PedestrianRiskConfig:
    """Explicit risk settings; S counts joint responsiveness realizations.

    alpha is upper-tail CVaR confidence in [0, 1), unrelated to the collision
    penalty's distance decay parameter. beta is the mean/CVaR blending weight
    in [0, 1] and is used only by mean_cvar. No setting enables belief inference
    or changes the live deterministic planner by itself.
    """

    risk_mode: Literal["mean", "cvar", "mean_cvar"]
    alpha: float
    beta: float
    S: int

    def __post_init__(self) -> None:
        if self.risk_mode not in ("mean", "cvar", "mean_cvar"):
            raise ValueError("risk_mode must be mean, cvar, or mean_cvar")
        if not math.isfinite(self.alpha) or not 0 <= self.alpha < 1:
            raise ValueError("alpha must be finite in [0, 1)")
        if not math.isfinite(self.beta) or not 0 <= self.beta <= 1:
            raise ValueError("beta must be finite in [0, 1]")
        if isinstance(self.S, bool) or not isinstance(self.S, Integral) or self.S <= 0:
            raise ValueError("S must be a positive integer")
        object.__setattr__(self, "S", int(self.S))


@dataclass(frozen=True)
class PedestrianRiskResult:
    """Full-horizon sample_losses: [M, S] and aggregated risk: [M]."""

    sample_losses: torch.Tensor
    risk: torch.Tensor


def score_pedestrian_safety_losses(
    robot_states: torch.Tensor,
    pedestrian_predictions: torch.Tensor,
    radius: float,
    *,
    collision_cost: Callable[..., torch.Tensor] = pedestrian_collision_cost,
) -> torch.Tensor:
    """Apply the existing weighted pedestrian cost, yielding L: [M, S].

    robot_states: [M, H+1, 3]; pedestrian_predictions: [M, S, P, H, 2].
    Time index h pairs robot state h+1 with pedestrian prediction h, exactly
    as the deterministic trajectory scorer. The helper sums over
    pedestrians first, including its time-dependent weight; then we sum H.
    Candidate and realization axes are retained, never reduced or interchanged.
    Nested vmap broadcasts robot trajectories without copying them over S.

    A custom collision helper must implement the same single-step contract:
    positions [B, 2], obstacles [P, 2], radius, time -> weighted safety [B].
    """
    if robot_states.ndim != 3 or robot_states.shape[0] == 0 or robot_states.shape[2] != 3:
        raise ValueError("robot_states must have shape [candidates > 0, horizon+1, 3]")
    if (
        pedestrian_predictions.ndim != 5
        or pedestrian_predictions.shape[0] != robot_states.shape[0]
        or pedestrian_predictions.shape[1] == 0
        or pedestrian_predictions.shape[3] != robot_states.shape[1] - 1
        or pedestrian_predictions.shape[4] != 2
    ):
        raise ValueError("pedestrian_predictions must have aligned shape [M, S > 0, P, H, 2]")
    if robot_states.dtype not in (torch.float32, torch.float64):
        raise ValueError("trajectory states must use float32 or float64")
    if (
        pedestrian_predictions.device != robot_states.device
        or pedestrian_predictions.dtype != robot_states.dtype
    ):
        raise ValueError("robot and pedestrian states must share device and dtype")
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative")
    if not bool(torch.isfinite(robot_states).all()) or not bool(
        torch.isfinite(pedestrian_predictions).all()
    ):
        raise ValueError("trajectory states must be finite")
    horizon = pedestrian_predictions.shape[3]
    if horizon == 0:
        return robot_states.new_zeros(pedestrian_predictions.shape[:2])
    times = torch.arange(horizon, device=robot_states.device)

    def for_time(position, pedestrians, time):
        return collision_cost(position.unsqueeze(0), pedestrians, radius, time=time)[0]

    def for_realization(positions, pedestrians):
        stage_losses = torch.vmap(for_time, in_dims=(0, 1, 0))(
            positions, pedestrians, times
        )
        return stage_losses.sum(dim=0)

    for_candidate = torch.vmap(for_realization, in_dims=(None, 0))
    return torch.vmap(for_candidate, in_dims=(0, 0))(
        robot_states[:, 1:, :2], pedestrian_predictions
    )


def _validate_losses(losses: torch.Tensor) -> None:
    if losses.ndim != 2 or losses.shape[0] == 0 or losses.shape[1] == 0:
        raise ValueError("losses must have shape [candidates > 0, samples > 0]")
    if losses.dtype not in (torch.float32, torch.float64):
        raise ValueError("losses must use float32 or float64")
    if not bool(torch.isfinite(losses).all()):
        raise ValueError("losses must be finite")


def _empirical_cvar(losses: torch.Tensor, alpha: float) -> torch.Tensor:
    if losses.shape[1] == 1:
        return losses[:, 0]
    if alpha == 0:
        return losses.mean(dim=1)
    # Choose an empirical RU minimizer, not a linearly interpolated quantile.
    # At alpha*S integer, this selects the upper endpoint of the minimizing
    # quantile interval. Otherwise it is the usual inverse empirical CDF.
    rank = min(math.floor(alpha * losses.shape[1]) + 1, losses.shape[1])
    eta = losses.kthvalue(rank, dim=1).values
    excess = (losses - eta[:, None]).clamp_min(0.0)
    return eta + excess.mean(dim=1) / (1.0 - alpha)


def empirical_cvar(losses: torch.Tensor, alpha: float) -> torch.Tensor:
    """Upper-tail empirical Rockafellar-Uryasev CVaR, reducing [M, S] to [M].

    Return min_eta eta + mean_s(max(L_s - eta, 0)) / (1-alpha).
    Equal sample masses are 1/S; a fractional tail boundary contributes its
    fractional mass. Averaging ceil(S*(1-alpha)) largest losses is generally
    NOT equivalent. alpha=0 gives the mean; S=1 gives the single loss exactly.
    """
    _validate_losses(losses)
    if not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must be finite in [0, 1)")
    return _empirical_cvar(losses, alpha)


def aggregate_pedestrian_risk(
    losses: torch.Tensor, config: PedestrianRiskConfig
) -> torch.Tensor:
    """Reduce only the realization axis of complete safety losses [M, S]."""
    _validate_losses(losses)
    if losses.shape[1] != config.S:
        raise ValueError("loss sample count must equal configured S")
    if losses.shape[1] == 1:
        return losses[:, 0]
    if config.risk_mode == "mean" or (
        config.risk_mode == "mean_cvar" and config.beta == 0
    ):
        # Directly return the mean for exact beta=0 recovery (no tail work).
        return losses.mean(dim=1)
    cvar = _empirical_cvar(losses, config.alpha)
    if config.risk_mode == "cvar" or config.beta == 1:
        return cvar
    return (1.0 - config.beta) * losses.mean(dim=1) + config.beta * cvar


def score_stochastic_pedestrian_risk(
    robot_states: torch.Tensor,
    predictions: StochasticPredictionBatch,
    radius: float,
    config: PedestrianRiskConfig,
    *,
    collision_cost: Callable[..., torch.Tensor] = pedestrian_collision_cost,
) -> PedestrianRiskResult:
    """Score a sampled or refined prediction batch using the same risk rule.

    No Gaussian sigma, entropy, or belief parameter is added to the cost.
    The only uncertainty input is the already predicted pedestrian trajectories.
    The active stochastic candidate evaluator adds unchanged nonhuman terms
    before passing the total cost to existing MPPI weighting and mode selection.
    """
    if predictions.num_samples != config.S:
        raise ValueError("prediction sample count must equal configured S")
    losses = score_pedestrian_safety_losses(
        robot_states, predictions.predicted_states, radius, collision_cost=collision_cost
    )
    return PedestrianRiskResult(losses, aggregate_pedestrian_risk(losses, config))


__all__ = [
    "PedestrianRiskConfig",
    "PedestrianRiskResult",
    "aggregate_pedestrian_risk",
    "empirical_cvar",
    "score_pedestrian_safety_losses",
    "score_stochastic_pedestrian_risk",
]
