"""Algorithm configuration shared by standalone and simulator controllers."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING
from .mppi.cost import MPPICostConfig
from .mppi.interaction_modes import InteractionModeConfig
from .types import PlanningBudget

if TYPE_CHECKING:
    from .mppi.risk import PedestrianRiskConfig
    from .belief.observer import ResponsivenessInferenceConfig


@dataclass(frozen=True)
class StructuredModeMPPIConfig:
    """Configuration for the structured-mode production MPPI controller."""

    # These are initial closed-loop validation defaults, not theoretically
    # fixed constants. In particular, each mode owns a configurable sample
    # count through ``mode_config``; equal populations are only the initial
    # production setting.
    horizon: int = 80
    mppi_sigma: tuple[float, float] = (0.1, 0.35)
    mppi_lambda: float = 0.1
    mode_config: InteractionModeConfig = field(
        default_factory=InteractionModeConfig
    )
    cost_config: MPPICostConfig = field(default_factory=MPPICostConfig)
    prediction_chunk_size: int | None = None
    extra_clearance: float = 0.0
    # Explicit activation preserves the independently runnable deterministic path.
    pedestrian_risk: PedestrianRiskConfig | None = None
    experiment_mode: str = "deterministic_vrc"
    responsiveness_inference: ResponsivenessInferenceConfig | None = None
    uncertainty_seed: int | None = None
    stochastic_backend: str = "eager"

    def __post_init__(self) -> None:
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 2
        ):
            raise ValueError("horizon must be at least 2")
        if (
            len(self.mppi_sigma) != 2
            or any(not math.isfinite(value) or value <= 0 for value in self.mppi_sigma)
        ):
            raise ValueError("mppi_sigma must contain two positive values")
        if not math.isfinite(self.mppi_lambda) or self.mppi_lambda <= 0:
            raise ValueError("mppi_lambda must be positive")
        if not isinstance(self.mode_config, InteractionModeConfig):
            raise TypeError("mode_config must be an InteractionModeConfig")
        if not isinstance(self.cost_config, MPPICostConfig):
            raise TypeError("cost_config must be an MPPICostConfig")
        if self.prediction_chunk_size is not None and (
            isinstance(self.prediction_chunk_size, bool)
            or not isinstance(self.prediction_chunk_size, int)
            or self.prediction_chunk_size <= 0
        ):
            raise ValueError("prediction_chunk_size must be a positive integer")
        if not math.isfinite(self.extra_clearance) or self.extra_clearance < 0:
            raise ValueError("extra_clearance must be non-negative")
        if self.pedestrian_risk is not None:
            from bira_mppi.core.mppi.risk import PedestrianRiskConfig

            if not isinstance(self.pedestrian_risk, PedestrianRiskConfig):
                raise TypeError("pedestrian_risk must be a PedestrianRiskConfig")

        if self.stochastic_backend not in ("eager", "compiled"):
            raise ValueError("stochastic_backend must be eager or compiled")
        modes = {"deterministic_vrc", "belief_mean", "belief_cvar", "belief_mean_cvar"}
        if self.experiment_mode not in modes:
            raise ValueError(f"experiment_mode must be one of {sorted(modes)}")
        if self.uncertainty_seed is not None and (
            isinstance(self.uncertainty_seed, bool)
            or not isinstance(self.uncertainty_seed, int)
            or not 0 <= self.uncertainty_seed < 2**63
        ):
            raise ValueError("uncertainty_seed must be an integer in [0, 2**63)")
        if self.experiment_mode != "deterministic_vrc":
            from bira_mppi.core.belief.observer import ResponsivenessInferenceConfig

            if not isinstance(self.responsiveness_inference, ResponsivenessInferenceConfig):
                raise ValueError("belief modes require responsiveness_inference configuration")
            if self.pedestrian_risk is None or (
                self.pedestrian_risk.risk_mode != self.experiment_mode.removeprefix("belief_")
            ):
                raise ValueError("belief experiment mode must match pedestrian_risk.risk_mode")

    @property
    def mode_sample_counts(self) -> dict[str, int]:
        return dict(self.mode_config.mode_sample_counts)

    @property
    def budget(self) -> PlanningBudget:
        # Every sampled trajectory is a first-class robot candidate.  The
        # second pass evaluates exactly one refined trajectory per mode.
        return PlanningBudget(
            robot_candidates=self.mode_config.total_samples,
            refinement_rollouts=len(self.mode_config.modes),
            mode_names=self.mode_config.mode_names,
            samples_per_mode=self.mode_sample_counts,
        )
