"""Simulator-independent inputs and outputs for the stateful planner.

Positions, velocities and controls use world coordinates and physical units.
Input arrays must remain unchanged while a planning decision is pending.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

if TYPE_CHECKING:
    from .mppi.structured_mode_mppi import StructuredModePlanningResult


@dataclass(frozen=True)
class ResponsivenessObservation:
    """Measured robot pose [3] and ID-aligned pedestrian position/velocity [P, 2]."""

    pedestrian_ids: tuple[int, ...]
    robot_state: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.pedestrian_ids)
        if self.robot_state.shape != (3,) or not np.isfinite(self.robot_state).all():
            raise ValueError("observed robot_state must be finite with shape (3,)")
        if self.positions.shape != (count, 2) or self.velocities.shape != (count, 2):
            raise ValueError("observed pedestrian positions/velocities must have shape (P, 2) aligned with IDs")
        if not np.isfinite(self.positions).all() or not np.isfinite(self.velocities).all():
            raise ValueError("observed pedestrian states must be finite")


@dataclass(frozen=True)
class NavigationState:
    """Current scene; robot_control contains measured physical [v, omega]."""

    robot_state: np.ndarray
    goal: np.ndarray
    robot_control: np.ndarray
    robot_radius: float
    pedestrian_ids: tuple[int, ...]
    pedestrian_positions: np.ndarray
    pedestrian_velocities: np.ndarray
    pedestrian_radii: np.ndarray

    @property
    def observation(self) -> ResponsivenessObservation:
        return ResponsivenessObservation(
            self.pedestrian_ids, self.robot_state,
            self.pedestrian_positions, self.pedestrian_velocities,
        )


@dataclass(frozen=True)
class PlanningContext:
    """Timing, physical limits and seed needed by the algorithm for one episode."""

    planner_seed: int
    time_step: float
    max_pedestrian_speed: float
    control_low: np.ndarray
    control_high: np.ndarray

    def __post_init__(self) -> None:
        low = np.asarray(self.control_low, dtype=np.float32).copy()
        high = np.asarray(self.control_high, dtype=np.float32).copy()
        if low.shape != (2,) or high.shape != (2,):
            raise ValueError("physical control limits must have shape (2,)")
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("physical control limits must be finite")
        if np.any(low >= high):
            raise ValueError("every physical control lower bound must be below high")
        if not math.isfinite(self.time_step) or self.time_step <= 0:
            raise ValueError("time_step must be finite and positive")
        if not math.isfinite(self.max_pedestrian_speed) or self.max_pedestrian_speed <= 0:
            raise ValueError("max_pedestrian_speed must be finite and positive")
        low.setflags(write=False)
        high.setflags(write=False)
        object.__setattr__(self, "control_low", low)
        object.__setattr__(self, "control_high", high)


@dataclass(frozen=True)
class PlanningDecision:
    """One completed optimization; the caller executes its first selected control."""

    result: StructuredModePlanningResult
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanningBudget:
    """Algorithmic samples spent by one planning decision."""

    robot_candidates: int
    refinement_rollouts: int
    mode_names: tuple[str, ...] = ()
    samples_per_mode: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.robot_candidates <= 0 or self.refinement_rollouts <= 0:
            raise ValueError("planning budget counts must be positive")
        mode_names = tuple(self.mode_names)
        samples_per_mode = dict(self.samples_per_mode)
        if bool(mode_names) != bool(samples_per_mode):
            raise ValueError(
                "mode_names and samples_per_mode must be provided together"
            )
        if mode_names:
            if len(set(mode_names)) != len(mode_names) or any(
                not isinstance(name, str) or not name for name in mode_names
            ):
                raise ValueError("mode_names must be unique non-empty strings")
            if set(samples_per_mode) != set(mode_names):
                raise ValueError("samples_per_mode must map every mode name")
            if any(
                isinstance(count, bool)
                or not isinstance(count, int)
                or count <= 0
                for count in samples_per_mode.values()
            ):
                raise ValueError("samples_per_mode counts must be positive integers")
            if sum(samples_per_mode.values()) != self.robot_candidates:
                raise ValueError(
                    "robot_candidates must equal the summed mode populations"
                )
            if self.refinement_rollouts != len(mode_names):
                raise ValueError(
                    "mode-aware refinement_rollouts must equal the mode count"
                )
        object.__setattr__(self, "mode_names", mode_names)
        object.__setattr__(self, "samples_per_mode", samples_per_mode)
