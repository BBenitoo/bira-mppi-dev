"""Mode-selective MPPI with candidate-conditioned pedestrian prediction.

The sampled population is flat only for batching.  Importance weights are
normalized separately inside each interaction mode, and every sampled and
refined robot trajectory receives its own aligned pedestrian prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Callable, Mapping

import torch

from bira_mppi.core.planning import CandidateBatch, PredictionBatch
from bira_mppi.core.prediction import (
    PedestrianPredictionScene,
    PedestrianPredictor,
)
from bira_mppi.core.mppi.cost import score_trajectories
from bira_mppi.core.mppi.interaction_modes import (
    InteractionMode,
    InteractionModeConfig,
    StructuredInteractionModeGenerator,
)
from bira_mppi.core.mppi.rollout import rollout_robot
from bira_mppi.core.mppi.sampler import ControlNoiseSource
from bira_mppi.core.mppi.update import compute_mppi_weights, update_reference


if TYPE_CHECKING:
    from bira_mppi.core.stochastic_prediction import StochasticPredictionBatch


@dataclass(frozen=True)
class StructuredModePlanningResult:
    """Complete result of one structured, mode-selective MPPI decision.

    ``robot_candidates`` and ``candidate_predictions`` contain the flat
    sampled population of size ``N = sum(K_m)``.  The refined tensors and
    predictions contain exactly one row per structured mode.  Keeping those
    two population sizes explicit prevents a sampled candidate index from
    being confused with a refined mode index. Predictions retain [M,P,H,2]
    in deterministic mode and [M,S,P,H,2] in explicit belief modes.
    """

    robot_candidates: CandidateBatch
    candidate_predictions: PredictionBatch | StochasticPredictionBatch
    candidate_weights: torch.Tensor
    refined_controls: torch.Tensor
    refined_states: torch.Tensor
    refined_predictions: PredictionBatch | StochasticPredictionBatch
    refined_costs: torch.Tensor
    selected_mode: InteractionMode
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        candidates = self.robot_candidates
        mode_ids = candidates.mode_ids
        candidate_costs = candidates.candidate_costs
        if mode_ids is None:
            raise ValueError("structured candidates must have mode_ids")
        if candidate_costs is None:
            raise ValueError("structured candidates must have candidate_costs")
        if not bool(torch.all(torch.isfinite(candidate_costs))):
            raise ValueError("candidate_costs must be finite")
        if self.candidate_predictions.predicted_states.shape[0] != candidates.num_candidates:
            raise ValueError(
                "candidate predictions must contain one row per sampled candidate"
            )
        if self.candidate_predictions.horizon != candidates.horizon:
            raise ValueError("candidate prediction and control horizons must match")
        prediction_mode_ids = self.candidate_predictions.mode_ids
        if prediction_mode_ids is None or not torch.equal(
            prediction_mode_ids,
            mode_ids,
        ):
            raise ValueError(
                "candidate prediction mode_ids must exactly match candidate mode_ids"
            )
        if self.candidate_weights.shape != (candidates.num_candidates,):
            raise ValueError("candidate_weights must have shape [candidates]")
        if self.candidate_weights.device != candidate_costs.device:
            raise ValueError("candidate weights and costs must share a device")
        if not bool(torch.all(torch.isfinite(self.candidate_weights))):
            raise ValueError("candidate_weights must be finite")
        if not bool(torch.all(self.candidate_weights >= 0)):
            raise ValueError("candidate_weights must be non-negative")

        modes = self.modes
        num_modes = len(modes)
        horizon = candidates.horizon
        control_dim = candidates.candidate_controls.shape[-1]
        state_dim = candidates.candidate_states.shape[-1]
        if self.refined_controls.shape != (num_modes, horizon, control_dim):
            raise ValueError(
                "refined_controls must have shape [modes, horizon, control_dim]"
            )
        if self.refined_states.shape != (num_modes, horizon + 1, state_dim):
            raise ValueError(
                "refined_states must have shape [modes, horizon + 1, state_dim]"
            )
        if self.refined_predictions.predicted_states.shape[0] != num_modes:
            raise ValueError(
                "refined predictions must contain exactly one row per mode"
            )
        if self.refined_predictions.horizon != horizon:
            raise ValueError("refined prediction and control horizons must match")
        if (
            self.refined_predictions.predicted_states.shape[-3]
            != self.candidate_predictions.predicted_states.shape[-3]
        ):
            raise ValueError(
                "sampled and refined predictions must contain the same pedestrians"
            )
        expected_mode_ids = torch.arange(
            num_modes,
            device=mode_ids.device,
            dtype=mode_ids.dtype,
        )
        refined_mode_ids = self.refined_predictions.mode_ids
        if refined_mode_ids is None or not torch.equal(
            refined_mode_ids,
            expected_mode_ids,
        ):
            raise ValueError(
                "refined prediction mode_ids must enumerate the active modes"
            )
        if self.refined_costs.shape != (num_modes,):
            raise ValueError("refined_costs must have shape [modes]")
        if not bool(torch.all(torch.isfinite(self.refined_costs))):
            raise ValueError("refined_costs must be finite")
        if int(self.selected_mode) != int(torch.argmin(self.refined_costs).item()):
            raise ValueError("selected_mode must minimize the refined trajectory costs")

        known_mode_mask = torch.zeros_like(mode_ids, dtype=torch.bool)
        for mode in modes:
            mask = mode_ids == int(mode)
            known_mode_mask |= mask
            if not bool(torch.any(mask)):
                raise ValueError(
                    f"sample population is missing mode {mode.name.lower()}"
                )
            mode_weight_sum = self.candidate_weights[mask].sum()
            if not bool(
                torch.isclose(
                    mode_weight_sum,
                    torch.ones_like(mode_weight_sum),
                    rtol=1e-5,
                    atol=1e-6,
                )
            ):
                raise ValueError(
                    "candidate weights must be normalized independently inside "
                    f"mode {mode.name.lower()}"
                )
        if not bool(torch.all(known_mode_mask)):
            raise ValueError("candidate mode_ids contains an unknown mode")
        object.__setattr__(self, "diagnostics", dict(self.diagnostics))

    @property
    def modes(self) -> tuple[InteractionMode, ...]:
        """Active modes in refined-row order, including legacy three-mode runs."""
        names = self.robot_candidates.metadata.get("mode_names")
        if names is not None:
            modes = tuple(InteractionMode[name.upper()] for name in names)
            if modes not in (tuple(InteractionMode)[:3], tuple(InteractionMode)):
                raise ValueError("candidate mode names must be the legacy or full mode set")
            return modes
        return _modes_from_ids(self.robot_candidates.mode_ids)

    @property
    def selected_controls(self) -> torch.Tensor:
        return self.refined_controls[int(self.selected_mode)]

    @property
    def selected_states(self) -> torch.Tensor:
        return self.refined_states[int(self.selected_mode)]

    @property
    def selected_predictions(self) -> torch.Tensor:
        """Selected mode: [P,H,2] deterministic, [S,P,H,2] stochastic."""
        return self.refined_predictions.predicted_states[int(self.selected_mode)]


def score_candidate_conditioned_trajectories(
    states: torch.Tensor,
    controls: torch.Tensor,
    goal: torch.Tensor,
    candidate_obstacle_states: torch.Tensor,
    radius: float,
    *,
    stage_cost: Callable[..., torch.Tensor],
    terminal_cost: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Score row ``i`` only against pedestrian prediction row ``i``.

    Candidate and pedestrian axes are vectorized together by the common
    trajectory scorer.  No weighting, reduction, or obstacle broadcast spans
    candidate rows.
    """
    if states.ndim != 3 or controls.ndim != 3:
        raise ValueError("states and controls must be candidate batches")
    if states.shape[0] != controls.shape[0]:
        raise ValueError("state and control candidate counts must match")
    if states.shape[1] != controls.shape[1] + 1:
        raise ValueError("states must contain horizon + 1 time points")
    if (
        candidate_obstacle_states.ndim != 4
        or candidate_obstacle_states.shape[0] != controls.shape[0]
        or candidate_obstacle_states.shape[2] != controls.shape[1]
        or candidate_obstacle_states.shape[-1] != 2
    ):
        raise ValueError(
            "candidate_obstacle_states must have shape "
            "[candidates, pedestrians, horizon, 2]"
        )

    fixed_goal = goal.squeeze(0)
    return score_trajectories(
        states,
        controls,
        fixed_goal,
        candidate_obstacle_states,
        radius,
        stage_cost=stage_cost,
        terminal_cost=terminal_cost,
        post_control_states=True,
    )


def _modes_from_ids(mode_ids: torch.Tensor) -> tuple[InteractionMode, ...]:
    """Infer a supported contiguous mode set for standalone/legacy callers."""
    unique_ids = torch.unique(mode_ids, sorted=True)
    count = unique_ids.numel()
    if count not in (3, len(InteractionMode)) or not torch.equal(
        unique_ids, torch.arange(count, device=mode_ids.device, dtype=mode_ids.dtype)
    ):
        raise ValueError("mode_ids must contain the legacy or full interaction mode set")
    return tuple(InteractionMode)[:count]


def refine_modes_independently(
    candidate_controls: torch.Tensor,
    candidate_costs: torch.Tensor,
    mode_ids: torch.Tensor,
    *,
    temperature: float,
    modes: tuple[InteractionMode, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one independent MPPI weighting/update inside every mode.

    Returns one refined control sequence per active mode and a flat weight
    vector aligned with the input candidates.  No normalization or weighted average ever spans
    candidates from different modes.
    """
    if candidate_controls.ndim != 3 or candidate_controls.shape[0] == 0:
        raise ValueError(
            "candidate_controls must have shape [candidates, horizon, control_dim]"
        )
    if candidate_costs.shape != (candidate_controls.shape[0],):
        raise ValueError("candidate_costs must have shape [candidates]")
    if mode_ids.shape != (candidate_controls.shape[0],):
        raise ValueError("mode_ids must have shape [candidates]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not math.isfinite(temperature):
        raise ValueError("temperature must be finite")
    if mode_ids.device != candidate_controls.device:
        raise ValueError("mode_ids and candidate controls must share a device")
    if candidate_costs.device != candidate_controls.device:
        raise ValueError("candidate costs and controls must share a device")
    if not bool(torch.all(torch.isfinite(candidate_costs))):
        raise ValueError("candidate_costs must be finite")

    if modes is None:
        modes = _modes_from_ids(mode_ids)
    elif modes not in (tuple(InteractionMode)[:3], tuple(InteractionMode)):
        raise ValueError("modes must be the legacy or full interaction mode set")
    known_mode_mask = torch.zeros_like(mode_ids, dtype=torch.bool)
    candidate_weights = torch.empty_like(candidate_costs)
    refined_controls = []
    for mode in modes:
        mode_mask = mode_ids == int(mode)
        known_mode_mask |= mode_mask
        if not bool(torch.any(mode_mask)):
            raise ValueError(f"sample population is missing mode {mode.name.lower()}")
        mode_costs = candidate_costs[mode_mask]
        mode_weights = compute_mppi_weights(mode_costs, temperature)
        candidate_weights[mode_mask] = mode_weights
        mode_samples = candidate_controls[mode_mask]
        refined_controls.append(
            update_reference(
                mode_samples.unsqueeze(0),
                mode_weights.unsqueeze(0),
            )[0]
        )
    if not bool(torch.all(known_mode_mask)):
        raise ValueError("mode_ids contains an unknown interaction mode")
    return torch.stack(refined_controls), candidate_weights


def _predict_aligned(
    *,
    predictor: PedestrianPredictor,
    current_agent_positions: torch.Tensor,
    current_agent_velocities: torch.Tensor,
    dt: float,
    controls: torch.Tensor,
    states: torch.Tensor,
    mode_ids: torch.Tensor,
    phase: str,
) -> PredictionBatch:
    scene = PedestrianPredictionScene(
        current_agent_positions=current_agent_positions,
        current_agent_velocities=current_agent_velocities,
        dt=dt,
        robot_candidate_controls=controls,
        mode_ids=mode_ids,
        metadata={"phase": phase},
    )
    predictions = predictor.predict(scene, states)
    if predictions.num_modes != controls.shape[0]:
        raise RuntimeError(
            f"{phase} prediction must return one row per robot trajectory"
        )
    if predictions.horizon != controls.shape[1]:
        raise RuntimeError(f"{phase} prediction horizon is not aligned")
    if predictions.mode_ids is None or not torch.equal(
        predictions.mode_ids,
        mode_ids,
    ):
        raise RuntimeError(f"{phase} prediction mode_ids are not aligned")
    return predictions




def plan_structured_modes(
    *,
    initial_state: torch.Tensor,
    previous_optimal_controls: torch.Tensor,
    navigation_goal: torch.Tensor,
    current_agent_positions: torch.Tensor,
    current_agent_velocities: torch.Tensor,
    dt: float,
    collision_radius: float,
    dynamics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise_source: ControlNoiseSource,
    lower_bound: torch.Tensor,
    upper_bound: torch.Tensor,
    mode_config: InteractionModeConfig,
    temperature: float,
    pedestrian_predictor: PedestrianPredictor,
    stage_cost: Callable[..., torch.Tensor],
    terminal_cost: Callable[..., torch.Tensor],
    dim_state: int = 3,
    trajectory_evaluator: Callable[..., tuple[Any, torch.Tensor]] | None = None,
) -> StructuredModePlanningResult:
    """Execute all eight structured-mode MPPI stages for one decision.

    An optional trajectory_evaluator changes only aligned prediction/scoring
    in the sampled and refined passes. It must reuse one decision's latent
    samples and return (predictions, total_costs[M]); MPPI updates are shared.
    With no evaluator, the original deterministic calls execute unchanged.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    if not math.isfinite(collision_radius) or collision_radius < 0:
        raise ValueError("collision_radius must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")

    # Stages 1--3: form the configured means, sample locally, flatten without merging,
    # and roll out every physical-control candidate with H+1 robot states.
    generator = StructuredInteractionModeGenerator(
        dynamics=dynamics,
        noise_source=noise_source,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        config=mode_config,
        dim_state=dim_state,
    )
    sampled_candidates = generator.generate(
        initial_state=initial_state,
        previous_optimal_controls=previous_optimal_controls,
        navigation_goal=navigation_goal,
    )
    sampled_mode_ids = sampled_candidates.mode_ids
    if sampled_mode_ids is None:
        raise RuntimeError("structured generator did not preserve mode IDs")

    # Stages 4--5: prediction and cost stay aligned row-for-row.
    if trajectory_evaluator is None:
        candidate_predictions = _predict_aligned(
            predictor=pedestrian_predictor,
            current_agent_positions=current_agent_positions,
            current_agent_velocities=current_agent_velocities,
            dt=dt,
            controls=sampled_candidates.candidate_controls,
            states=sampled_candidates.candidate_states,
            mode_ids=sampled_mode_ids,
            phase="sampled",
        )
        # Use the same complete stage-plus-terminal cost here and for the refined
        # pass below so the two selection stages remain comparable.
        candidate_costs = score_candidate_conditioned_trajectories(
            sampled_candidates.candidate_states,
            sampled_candidates.candidate_controls,
            navigation_goal,
            candidate_predictions.predicted_states,
            collision_radius,
            stage_cost=stage_cost,
            terminal_cost=terminal_cost,
        )
    else:
        candidate_predictions, candidate_costs = trajectory_evaluator(
            states=sampled_candidates.candidate_states,
            controls=sampled_candidates.candidate_controls,
            mode_ids=sampled_mode_ids, phase="sampled",
        )
    candidates = CandidateBatch(
        candidate_controls=sampled_candidates.candidate_controls,
        candidate_states=sampled_candidates.candidate_states,
        candidate_costs=candidate_costs,
        mode_ids=sampled_mode_ids,
        metadata=sampled_candidates.metadata,
    )

    # Stage 6: each mode owns its normalization and weighted control update.
    refined_controls, candidate_weights = refine_modes_independently(
        candidates.candidate_controls,
        candidate_costs,
        sampled_mode_ids,
        temperature=temperature,
        modes=mode_config.modes,
    )

    # Stage 7: refined weighted means are new trajectories, so roll out,
    # predict, and score every mode again before selecting a mode.
    refined_states = rollout_robot(
        initial_state,
        refined_controls,
        dynamics,
        dim_state=dim_state,
    )
    refined_mode_ids = torch.arange(
        len(mode_config.modes),
        device=sampled_mode_ids.device,
        dtype=sampled_mode_ids.dtype,
    )
    if trajectory_evaluator is None:
        refined_predictions = _predict_aligned(
            predictor=pedestrian_predictor,
            current_agent_positions=current_agent_positions,
            current_agent_velocities=current_agent_velocities,
            dt=dt,
            controls=refined_controls,
            states=refined_states,
            mode_ids=refined_mode_ids,
            phase="refined",
        )
        refined_costs = score_candidate_conditioned_trajectories(
            refined_states,
            refined_controls,
            navigation_goal,
            refined_predictions.predicted_states,
            collision_radius,
            stage_cost=stage_cost,
            terminal_cost=terminal_cost,
        )
    else:
        refined_predictions, refined_costs = trajectory_evaluator(
            states=refined_states, controls=refined_controls,
            mode_ids=refined_mode_ids, phase="refined",
        )
    selected_mode = InteractionMode(int(torch.argmin(refined_costs).item()))
    diagnostics = {"selected_mode": selected_mode.name.lower()}
    return StructuredModePlanningResult(
        robot_candidates=candidates,
        candidate_predictions=candidate_predictions,
        candidate_weights=candidate_weights,
        refined_controls=refined_controls,
        refined_states=refined_states,
        refined_predictions=refined_predictions,
        refined_costs=refined_costs,
        selected_mode=selected_mode,
        diagnostics=diagnostics,
    )


__all__ = [
    "StructuredModePlanningResult",
    "plan_structured_modes",
    "refine_modes_independently",
    "score_candidate_conditioned_trajectories",
]
