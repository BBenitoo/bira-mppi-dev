"""Opt-in candidate evaluator: unchanged navigation cost plus pedestrian risk."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import torch

from bira_mppi.core.prediction import PedestrianPredictionScene
from bira_mppi.core.stochastic_prediction import ResponsivenessSamples
from bira_mppi.core.mppi.cost import (
    DEFAULT_COST_CONFIG, MPPICostConfig, pedestrian_collision_cost,
    score_trajectories, stage_cost, terminal_cost,
)
from bira_mppi.core.mppi.risk import PedestrianRiskConfig, score_stochastic_pedestrian_risk
from bira_mppi.core.vrc.prediction import VRCResponsePredictor


class StochasticVRCCostEvaluator:
    """One decision's immutable inputs, shared by sampled/refined evaluations.

    No belief updates or random draws occur here. Each call recomputes all
    pedestrian trajectories for its robot candidates. Cost components in the
    returned prediction metadata retain candidate/sample axes for audits.
    """

    def __init__(self, *, predictor: VRCResponsePredictor, samples: ResponsivenessSamples,
                 pedestrian_ids: tuple[int, ...], positions: torch.Tensor,
                 velocities: torch.Tensor, dt: float, goal: torch.Tensor,
                 radius: float, config: PedestrianRiskConfig,
                 cost_config: MPPICostConfig = DEFAULT_COST_CONFIG) -> None:
        self.predictor = predictor
        self.samples = samples
        self.pedestrian_ids = pedestrian_ids
        self.positions = positions
        self.velocities = velocities
        self.dt = dt
        self.goal = goal
        self.radius = radius
        self.config = config
        self.cost_config = cost_config
        self._stage_cost = partial(stage_cost, cost_config=cost_config)
        self._terminal_cost = partial(terminal_cost, cost_config=cost_config)
        self._collision_cost = partial(pedestrian_collision_cost, cost_config=cost_config)

    def __call__(self, *, states, controls, mode_ids, phase):
        scene = PedestrianPredictionScene(
            current_agent_positions=self.positions,
            current_agent_velocities=self.velocities,
            dt=self.dt, robot_candidate_controls=controls, mode_ids=mode_ids,
            metadata={"phase": phase},
        )
        predictions = self.predictor.predict_stochastic(
            scene, states, responsiveness_samples=self.samples,
            pedestrian_ids=self.pedestrian_ids,
        )
        # Empty pedestrian input removes exactly the pedestrian term.
        # Reuse the original stage/terminal scorer, including zero initial
        # previous action, post-control indexing, weights and horizon reduction.
        nonhuman = score_trajectories(
            states, controls, self.goal.squeeze(0), states.new_empty(0, controls.shape[1], 2),
            self.radius, stage_cost=self._stage_cost, terminal_cost=self._terminal_cost,
        )
        safety = score_stochastic_pedestrian_risk(
            states, predictions, self.radius, self.config,
            collision_cost=self._collision_cost,
        )
        predictions = replace(predictions, metadata={
            **predictions.metadata, "phase": phase,
            "nonhuman_cost": nonhuman,
            "pedestrian_risk": safety.risk,
            "pedestrian_sample_losses": safety.sample_losses,
        })
        return predictions, nonhuman + safety.risk
