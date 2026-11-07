"""Structured multimodal control proposals for mode-selective MPPI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Callable, Mapping

import torch

from bira_mppi.core.planning import CandidateBatch
from bira_mppi.core.mppi.rollout import rollout_robot
from bira_mppi.core.mppi.sampler import ControlNoiseSource, sample_controls
from bira_mppi.core.mppi.state import shift_warm_start


class InteractionMode(IntEnum):
    NOMINAL = 0
    PASS_LEFT = 1
    PASS_RIGHT = 2
    YIELD = 3
    PASS_FIRST = 4


INTERACTION_MODE_NAMES = tuple(mode.name.lower() for mode in InteractionMode)
LEGACY_INTERACTION_MODE_NAMES = INTERACTION_MODE_NAMES[:3]


class _ImmutableModeSampleCounts(dict[str, int]):
    """A JSON/deepcopy-friendly dict snapshot with mutation disabled."""

    @staticmethod
    def _reject_mutation(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("mode_sample_counts is immutable")

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    clear = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    setdefault = _reject_mutation
    update = _reject_mutation
    __ior__ = _reject_mutation

    def __copy__(self) -> _ImmutableModeSampleCounts:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> _ImmutableModeSampleCounts:
        memo[id(self)] = self
        return self

    def __reduce__(
        self,
    ) -> tuple[type[_ImmutableModeSampleCounts], tuple[dict[str, int]]]:
        return type(self), (dict(self),)

    def __reduce_ex__(
        self,
        protocol: int,
    ) -> tuple[type[_ImmutableModeSampleCounts], tuple[dict[str, int]]]:
        del protocol
        return self.__reduce__()


def _default_sample_counts() -> dict[str, int]:
    # Initial closed-loop validation budget. This is deliberately
    # configuration-driven and is not a theoretically fixed allocation.
    return {name: 64 for name in INTERACTION_MODE_NAMES}


@dataclass(frozen=True)
class InteractionModeConfig:
    """Parameters controlling structured means and per-mode sample budgets."""

    # Initial closed-loop validation defaults, not theoretically fixed
    # constants. Keep them explicit so later ablations can change one
    # proposal parameter without changing the other modes.
    angular_pulse_amplitude: float = 0.30
    angular_first_center: float = 0.25
    angular_second_center: float = 0.75
    angular_first_width: float = 0.10
    angular_second_width: float = 0.10
    yield_speed_scale: float = 0.25
    pass_first_speed_increment: float = 0.40  # m/s, before control clipping
    speed_profile_width: float = 0.35  # normalized horizon time
    mode_sample_counts: Mapping[str, int] = field(
        default_factory=_default_sample_counts
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.angular_pulse_amplitude):
            raise ValueError("angular_pulse_amplitude must be finite")
        if self.angular_pulse_amplitude < 0:
            raise ValueError("angular_pulse_amplitude must be non-negative")
        for name, center in (
            ("angular_first_center", self.angular_first_center),
            ("angular_second_center", self.angular_second_center),
        ):
            if not math.isfinite(center) or not 0.0 <= center <= 1.0:
                raise ValueError(f"{name} must lie in normalized time [0, 1]")
        for name, width in (
            ("angular_first_width", self.angular_first_width),
            ("angular_second_width", self.angular_second_width),
        ):
            if not math.isfinite(width) or width <= 0:
                raise ValueError(f"{name} must be positive")

        if (
            isinstance(self.yield_speed_scale, bool)
            or not math.isfinite(self.yield_speed_scale)
            or not 0.0 <= self.yield_speed_scale <= 1.0
        ):
            raise ValueError("yield_speed_scale must lie in [0, 1]")
        if (
            isinstance(self.pass_first_speed_increment, bool)
            or not math.isfinite(self.pass_first_speed_increment)
            or self.pass_first_speed_increment < 0.0
        ):
            raise ValueError("pass_first_speed_increment must be finite and non-negative")
        if (
            isinstance(self.speed_profile_width, bool)
            or not math.isfinite(self.speed_profile_width)
            or self.speed_profile_width <= 0.0
        ):
            raise ValueError("speed_profile_width must be finite and positive")

        sample_counts = dict(self.mode_sample_counts)
        if set(sample_counts) not in (
            set(LEGACY_INTERACTION_MODE_NAMES), set(INTERACTION_MODE_NAMES)
        ):
            raise ValueError(
                "mode_sample_counts must define the legacy three modes "
                "or all five modes: " + ", ".join(INTERACTION_MODE_NAMES)
            )
        if any(
            not isinstance(count, int) or isinstance(count, bool) or count <= 0
            for count in sample_counts.values()
        ):
            raise ValueError("every mode sample count must be a positive integer")
        object.__setattr__(
            self,
            "mode_sample_counts",
            _ImmutableModeSampleCounts({
                name: sample_counts[name]
                for name in INTERACTION_MODE_NAMES if name in sample_counts
            }),
        )

    @property
    def mode_names(self) -> tuple[str, ...]:
        """Active modes in stable enum/row order; legacy IDs remain 0, 1, 2."""
        return tuple(self.mode_sample_counts)

    @property
    def modes(self) -> tuple[InteractionMode, ...]:
        return tuple(InteractionMode[name.upper()] for name in self.mode_names)

    @property
    def total_samples(self) -> int:
        return sum(self.mode_sample_counts.values())


def _smooth_basis(
    normalized_time: torch.Tensor,
    *,
    center: float,
    width: float,
) -> torch.Tensor:
    basis = torch.exp(-0.5 * ((normalized_time - center) / width).square())
    return basis / basis.max().clamp_min(torch.finfo(basis.dtype).tiny)


def build_interaction_mode_means(
    previous_optimal_controls: torch.Tensor,
    config: InteractionModeConfig,
) -> torch.Tensor:
    """Return unclipped mode means with shape ``[active_modes, horizon, 2]``.

    The nominal sequence is the receding-horizon shift of the prior solution.
    Smooth pulses use normalized horizon time. The second angular basis is
    rescaled to match the first basis's discrete integral, so the paired
    perturbation restores heading without changing the navigation goal.
    Speed modes use a front-loaded Gaussian envelope: yield scales signed
    velocity toward zero, while pass_first increases its magnitude. A zero
    nominal speed inherits the last nonzero direction (first nonzero for a
    leading stop, body-forward for an all-zero sequence). Both retain
    nominal angular velocity; these are proposal biases, not safety constraints.
    """
    if (
        previous_optimal_controls.ndim != 2
        or previous_optimal_controls.shape[0] < 2
        or previous_optimal_controls.shape[1] != 2
        or not previous_optimal_controls.is_floating_point()
    ):
        raise ValueError(
            "previous_optimal_controls must have shape [horizon >= 2, 2] "
            "and floating-point dtype"
        )
    horizon = previous_optimal_controls.shape[0]
    nominal = shift_warm_start(
        previous_optimal_controls,
        horizon=horizon,
        dim_control=2,
    )
    if nominal is None:
        raise ValueError("a previous optimal control sequence is required")

    normalized_time = torch.linspace(
        0.0,
        1.0,
        horizon,
        device=nominal.device,
        dtype=nominal.dtype,
    )
    first_angular_basis = _smooth_basis(
        normalized_time,
        center=config.angular_first_center,
        width=config.angular_first_width,
    )
    second_angular_basis = _smooth_basis(
        normalized_time,
        center=config.angular_second_center,
        width=config.angular_second_width,
    )
    second_angular_basis = second_angular_basis * (
        first_angular_basis.sum() / second_angular_basis.sum()
    )
    angular_perturbation = config.angular_pulse_amplitude * (
        first_angular_basis - second_angular_basis
    )

    means = nominal.unsqueeze(0).expand(len(config.modes), -1, -1).clone()
    means[InteractionMode.PASS_LEFT, :, 1] += angular_perturbation
    means[InteractionMode.PASS_RIGHT, :, 1] -= angular_perturbation
    if InteractionMode.YIELD in config.modes:
        speed_envelope = torch.exp(
            -0.5 * (normalized_time / config.speed_profile_width).square()
        )
        nominal_velocity = nominal[:, 0]
        means[InteractionMode.YIELD, :, 0] = nominal_velocity * (
            1.0 - (1.0 - config.yield_speed_scale) * speed_envelope
        )
        # Fill stopped portions from the established signed motion, so a
        # reverse warm start does not acquire an accidental forward pulse.
        indices = torch.arange(horizon, device=nominal.device)
        moving = nominal_velocity != 0.0
        last_moving = torch.where(moving, indices, -1).cummax(dim=0).values
        first_moving = moving.to(torch.long).argmax()
        first_velocity = nominal_velocity.gather(0, first_moving.reshape(1)).squeeze(0)
        initial_direction = torch.where(first_velocity < 0.0, -1.0, 1.0)
        direction = torch.where(
            last_moving >= 0,
            nominal_velocity[last_moving.clamp_min(0)].sign(),
            initial_direction,
        )
        means[InteractionMode.PASS_FIRST, :, 0] = nominal_velocity + (
            direction * config.pass_first_speed_increment * speed_envelope
        )
    return means


class StructuredInteractionModeGenerator:
    """Sample and roll out a flat heterogeneous interaction-mode population."""

    def __init__(
        self,
        *,
        dynamics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        noise_source: ControlNoiseSource,
        lower_bound: torch.Tensor,
        upper_bound: torch.Tensor,
        config: InteractionModeConfig | None = None,
        dim_state: int = 3,
    ) -> None:
        if dim_state <= 0:
            raise ValueError("dim_state must be positive")
        if lower_bound.shape != (2,) or upper_bound.shape != (2,):
            raise ValueError("control bounds must have shape [2]")
        if torch.any(lower_bound > upper_bound):
            raise ValueError("lower_bound must not exceed upper_bound")
        self.dynamics = dynamics
        self.noise_source = noise_source
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.config = config or InteractionModeConfig()
        self.dim_state = dim_state

    def generate(
        self,
        *,
        initial_state: torch.Tensor,
        previous_optimal_controls: torch.Tensor,
        navigation_goal: torch.Tensor,
    ) -> CandidateBatch:
        """Return sampled candidates without creating mode-specific goals."""
        raw_means = build_interaction_mode_means(
            previous_optimal_controls,
            self.config,
        )
        lower_bound = self.lower_bound.to(
            device=raw_means.device,
            dtype=raw_means.dtype,
        )
        upper_bound = self.upper_bound.to(
            device=raw_means.device,
            dtype=raw_means.dtype,
        )
        mode_means = torch.clamp(raw_means, lower_bound, upper_bound)

        sampled_controls = []
        mode_ids = []
        sample_mode_names: list[str] = []
        for mode in self.config.modes:
            mode_name = mode.name.lower()
            sample_count = self.config.mode_sample_counts[mode_name]
            sampled_controls.append(
                sample_controls(
                    mode_means[mode],
                    sample_count,
                    self.noise_source,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                )
            )
            mode_ids.append(
                torch.full(
                    (sample_count,),
                    int(mode),
                    device=raw_means.device,
                    dtype=torch.long,
                )
            )
            sample_mode_names.extend([mode_name] * sample_count)

        candidate_controls = torch.cat(sampled_controls, dim=0)
        candidate_mode_ids = torch.cat(mode_ids, dim=0)
        candidate_states = rollout_robot(
            initial_state,
            candidate_controls,
            self.dynamics,
            dim_state=self.dim_state,
        )
        return CandidateBatch(
            candidate_controls=candidate_controls,
            candidate_states=candidate_states,
            mode_ids=candidate_mode_ids,
            metadata={
                "generator": "structured_interaction_modes",
                "mode_names": self.config.mode_names,
                "sample_mode_names": tuple(sample_mode_names),
                "mode_sample_counts": dict(self.config.mode_sample_counts),
                "mode_mean_controls": mode_means,
                "unclipped_mode_mean_controls": raw_means,
                "navigation_goal": navigation_goal.clone(),
            },
        )


__all__ = [
    "INTERACTION_MODE_NAMES",
    "LEGACY_INTERACTION_MODE_NAMES",
    "InteractionMode",
    "InteractionModeConfig",
    "StructuredInteractionModeGenerator",
    "build_interaction_mode_means",
]
