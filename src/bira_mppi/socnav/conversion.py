"""Translate simulator state into the algorithm's physical scene inputs."""
import numpy as np

from bira_mppi.core.types import (
    NavigationState, PlanningContext, ResponsivenessObservation,
)
from .adapter import SocNavState
from .runner import EpisodeContext


def navigation_state(state: SocNavState) -> NavigationState:
    return NavigationState(
        robot_state=state.robot_state,
        goal=state.goal,
        robot_control=np.asarray(
            [state.robot_body_velocity[0], state.robot_body_velocity[2]],
            dtype=np.float32,
        ),
        robot_radius=state.robot_radius,
        pedestrian_ids=state.human_ids,
        pedestrian_positions=state.human_positions,
        pedestrian_velocities=state.human_velocities,
        pedestrian_radii=state.human_radii,
    )


def observation(state: SocNavState) -> ResponsivenessObservation:
    return ResponsivenessObservation(
        state.human_ids, state.robot_state,
        state.human_positions, state.human_velocities,
    )


def planning_context(context: EpisodeContext) -> PlanningContext:
    return PlanningContext(
        planner_seed=context.planner_seed,
        time_step=context.time_step,
        max_pedestrian_speed=context.max_human_speed,
        control_low=context.control_low,
        control_high=context.control_high,
    )
