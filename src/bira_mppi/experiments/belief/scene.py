"""Seed-paired, staggered ORCA encounters for the belief separation experiment.

Only episode initialization differs from the ordinary SocNavGym adapter. All
agents move immediately under the installed ORCA policy; goal changes and
termination subsequently follow the production simulator. Nominal encounter
times describe straight, unobstructed 1 m/s motion, not scripted event times.
Closed-loop avoidance can delay, reorder, or prevent realized encounters.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
from typing import Any

import numpy as np

from bira_mppi.socnav.adapter import SocNavGymAdapter, SocNavGymAdapterError


SCENE_ID = "staggered_orca_abc_v1"


def scenario_for_seed(seed: int) -> dict[str, Any]:
    """Return a JSON-ready scene using a local RNG independent of policy pp.

    IDs 1/2/3 identify A/B/C in the pinned three-human simulator. Robot travel
    is left-to-right. A crosses from below, B from above, and C approaches
    head-on with a nonzero lateral offset whose sign varies across seeds.
    All positions/goals fit within the 12 m map. The hand-placed endpoints use
    more of the map than the simulator's *random sampling* 1.5 m margin.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("scene seed must be a nonnegative integer")
    rng = np.random.default_rng(int(seed))
    row = float(rng.uniform(-0.10, 0.10))
    time_a, time_b = (float(value) for value in rng.uniform([-0.12, -0.12], [0.12, 0.12]) + [1.5, 3.3])
    start_c = float(rng.uniform(5.2, 5.4))
    offset_c = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.34))
    humans = []
    for human_id, role, position, goal, velocity, time in (
        (1, "A", [-5.0 + time_a, row - time_a], [-5.0 + time_a, 5.3], [0.0, 1.0], time_a),
        (2, "B", [-5.0 + time_b, row + time_b], [-5.0 + time_b, -5.3], [0.0, -1.0], time_b),
        (3, "C", [start_c, row + offset_c], [-5.3, row + offset_c], [-1.0, 0.0], (start_c + 5.0) / 2.0),
    ):
        humans.append({
            "id": human_id, "role": role, "position": position, "goal": goal,
            "velocity": velocity, "speed": 1.0,
            "orientation": math.atan2(velocity[1], velocity[0]),
            "nominal_encounter_time": time,
        })
    return {
        "scene_id": SCENE_ID, "seed": int(seed), "map_size": [12.0, 12.0],
        "nominal_robot_speed": 1.0,
        "robot": {"id": 0, "position": [-5.0, row], "goal": [5.0, row],
                  "orientation": 0.0, "goal_orientation": 0.0, "velocity": [0.0, 0.0]},
        "humans": humans,
    }


class StaggeredEncounterAdapter(SocNavGymAdapter):
    """Production adapter with experiment-specific reset geometry only.

    ``reset_info['staggered_encounters']`` contains both the intended
    specification and actual initial geometry, including pedestrian goals
    omitted from the ordinary observation. The latter also records the
    simulator's seed-dependent ORCA parameters for pairing verification.
    """

    def _reset_environment(
        self, *, seed: int | None, options: Mapping[str, Any] | None,
    ) -> Any:
        if seed is None:
            raise ValueError("paired staggered encounters require an explicit seed")
        specification = scenario_for_seed(seed)
        _, info = super()._reset_environment(seed=seed, options=options)
        base = self.unwrapped
        humans = base.dynamic_humans
        if (tuple(human.id for human in humans) != (1, 2, 3)
                or base.robot.id != 0 or any(human.policy != "orca" for human in humans)):
            raise SocNavGymAdapterError("staggered encounters require exactly three dynamic ORCA agents with IDs 1, 2, 3")
        for name in ("static_humans", "walls", "plants", "tables", "laptops", "chairs",
                     "moving_interactions", "static_interactions", "h_l_interactions"):
            if getattr(base, name):
                raise SocNavGymAdapterError(f"staggered encounters require an empty {name} collection")
        for name, expected in (("MAP_X", 12.0), ("MAP_Y", 12.0),
                               ("MAX_ADVANCE_HUMAN", 1.0), ("MAX_ADVANCE_ROBOT", 1.0)):
            if not math.isclose(float(getattr(base, name)), expected, rel_tol=0, abs_tol=1e-12):
                raise SocNavGymAdapterError(f"staggered encounters require {name}={expected}")
        if len({float(human.prob_to_avoid_robot) for human in humans}) != 1:
            raise SocNavGymAdapterError("all three humans must share the condition's avoidance probability")

        robot = base.robot
        robot_spec = specification["robot"]
        robot.x, robot.y = robot_spec["position"]
        robot.goal_x, robot.goal_y = robot_spec["goal"]
        robot.orientation = robot_spec["orientation"]
        robot.goal_a = robot_spec["goal_orientation"]
        robot.vel_x = robot.vel_y = robot.vel_a = 0.0
        base.goals[robot.id].x, base.goals[robot.id].y = robot_spec["goal"]
        base.robot_orca = copy.deepcopy(robot)
        for human, human_spec in zip(humans, specification["humans"]):
            human.x, human.y = human_spec["position"]
            human.set_goal(*human_spec["goal"])
            human.orientation = human_spec["orientation"]
            human.speed = human_spec["speed"]
            human.initial_x, human.initial_y = human.x, human.y
            human.initial_orientation = human.orientation
            base.goals[human.id].x, base.goals[human.id].y = human_spec["goal"]

        # Reset cached geometry after relocating the freshly reset entities.
        # No steps have run, so counters/termination flags retain normal reset
        # values. Rebuild both robot-frame and wrapper world-frame observations.
        base.prev_goal_distance = math.hypot(robot.goal_x - robot.x, robot.goal_y - robot.y)
        base.prev_vel = np.zeros(2, dtype=np.float32)
        base.prev_a = np.zeros(2, dtype=np.float32)
        base._prev_observations.clear()
        base._current_observations.clear()
        base.populate_prev_obs()
        base._get_obs()
        base.reward_calculator.re_init(base)
        observation = self.env._get_world_frame_obs()
        initial_ground_truth = {
            "robot": {"id": robot.id, "position": [robot.x, robot.y],
                      "goal": [robot.goal_x, robot.goal_y], "orientation": robot.orientation,
                      "goal_orientation": robot.goal_a, "velocity": [robot.vel_x, robot.vel_y],
                      "angular_velocity": robot.vel_a},
            "humans": [{
                "id": human.id, "role": human_spec["role"],
                "position": [human.x, human.y], "goal": [human.goal_x, human.goal_y],
                "orientation": human.orientation, "speed": human.speed,
                "velocity": [human.speed * math.cos(human.orientation),
                             human.speed * math.sin(human.orientation)],
                "policy": human.policy,
            } for human, human_spec in zip(humans, specification["humans"])],
            "orca_parameters": {name: float(getattr(base, name)) for name in (
                "orca_neighborDist", "orca_timeHorizon", "orca_timeHorizonObst", "orca_maxSpeed")},
        }
        reset_info = dict(info)
        reset_info["staggered_encounters"] = {
            "specification": specification, "initial_ground_truth": initial_ground_truth,
        }
        reset_info["avoid_probability"] = float(humans[0].prob_to_avoid_robot)
        return observation, reset_info
