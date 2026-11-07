"""Responsiveness inference from measured robot and pedestrian transitions.

No forecasts, selected-plan tails, simulator objects or random draws enter the
observation update. Applied physical control belongs to the observed interval.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import math
from typing import Any
import numpy as np
import torch
from .posterior import ResponsivenessBelief
from ..types import ResponsivenessObservation
from ..vrc.forces import RobotForceParameters, force_from_tensor_vrc_tube
from ..vrc.geometry import VRCParameters, build_tensor_vrc_tube
from ..vrc.observation import saturated_acceleration_observation
from ..vrc.prediction import PedestrianPredictionParameters, VRCResponsePredictor


@dataclass(frozen=True)
class ResponsivenessInferenceConfig:
    """Explicit prior/noise parameters and a selectable observation update.

    Q_rho is variance per observation interval. noise_covariance is a shared
    2-D acceleration covariance in (metres/second^2)^2. mu/var parameterize the
    underlying Gaussian, not the moments of its bounded planning approximation.
    """

    rho_prior_mean: float
    rho_prior_var: float
    rho_max: float
    Q_rho: float
    kappa_min: float
    noise_covariance: tuple[tuple[float, float], tuple[float, float]]
    update_method: str = "saturation_ekf"

    def __post_init__(self) -> None:
        if self.update_method not in ("saturation_ekf", "linear_gaussian"):
            raise ValueError("update_method must be saturation_ekf or linear_gaussian")
        if not math.isfinite(self.rho_prior_mean):
            raise ValueError("rho_prior_mean must be finite")
        for name in ("rho_prior_var", "rho_max", "Q_rho", "kappa_min"):
            value = getattr(self, name)
            positive = name in ("rho_prior_var", "rho_max")
            if not math.isfinite(value) or (value <= 0 if positive else value < 0):
                raise ValueError(f"invalid {name}")
        covariance = torch.as_tensor(self.noise_covariance, dtype=torch.float64)
        if covariance.shape != (2, 2) or not bool(torch.isfinite(covariance).all()):
            raise ValueError("noise_covariance must be finite with shape [2, 2]")
        if not torch.allclose(covariance, covariance.T):
            raise ValueError("noise_covariance must be symmetric")
        _, info = torch.linalg.cholesky_ex(covariance)
        if bool(info != 0):
            raise ValueError("noise_covariance must be positive definite")
        object.__setattr__(
            self, "noise_covariance", tuple(tuple(row) for row in covariance.tolist())
        )


def executed_vrc_force(
    previous_robot_state: torch.Tensor,
    observed_robot_state: torch.Tensor,
    applied_control: torch.Tensor,
    previous_pedestrian_positions: torch.Tensor,
    *,
    vrc_params: VRCParameters,
    force_params: RobotForceParameters,
    prediction_params: PedestrianPredictionParameters,
) -> torch.Tensor:
    """VRC force [P, 2] over the completed, observed robot interval.

    Robot states: [3] each; applied_control: [2]; pedestrian positions: [P, 2].
    Build a one-interval tube from the two measured poses and the applied
    [v, omega]. The existing force preview is restricted to those two observed
    endpoints (or fewer if configured). Pedestrians are evaluated at their
    previous observed positions, matching the rollout's pre-integration force
    evaluation. There is no extrapolation, selected-plan tail, or MPPI input.
    This is a discrete realized-interval force regressor, not a force sensor.
    """
    tube = build_tensor_vrc_tube(
        states=torch.stack((previous_robot_state, observed_robot_state)).unsqueeze(0),
        controls_uni=applied_control.reshape(1, 1, 2),
        params=vrc_params,
    )
    return force_from_tensor_vrc_tube(
        pedestrian_positions=previous_pedestrian_positions.unsqueeze(0),
        vrc_tube=tube,
        current_index=0,
        force_params=force_params,
        preview_steps=min(prediction_params.preview_steps, tube.length),
        discount=prediction_params.preview_discount,
    )[0]


def nominal_observation_acceleration(
    previous_velocities: torch.Tensor,
    *,
    dt: float,
    prediction_params: PedestrianPredictionParameters,
) -> torch.Tensor:
    """First-step acceleration [P, 2] of the existing model with VRC removed.

    Each forecast initializes baseline_velocities = velocities = v_observed.
    Hence its first relaxation acceleration is exactly zero. The only possible
    nominal velocity change is the existing speed cap. Evaluate that closed
    form directly, avoiding position differencing and its cancellation error.
    No simulator goals, future velocities, or inferred intentions are used.
    """
    speed = torch.linalg.vector_norm(previous_velocities, dim=-1, keepdim=True)
    speed_scale = torch.clamp(
        prediction_params.maximum_speed
        / speed.clamp_min(torch.finfo(previous_velocities.dtype).tiny),
        max=1.0,
    )
    return (previous_velocities * speed_scale - previous_velocities) / dt


@dataclass(frozen=True)
class _Observation:
    """Minimum one-step history: IDs, robot pose [3], human p/v [P, 2]."""

    pedestrian_ids: tuple[int, ...]
    robot_state: torch.Tensor
    positions: torch.Tensor
    velocities: torch.Tensor

    @classmethod
    def from_observation(cls, state: ResponsivenessObservation, device: torch.device) -> _Observation:
        return cls(
            state.pedestrian_ids,
            torch.tensor(state.robot_state, device=device, dtype=torch.float32),
            torch.tensor(state.positions, device=device, dtype=torch.float32),
            torch.tensor(state.velocities, device=device, dtype=torch.float32),
        )


class ResponsivenessObserver:
    """Persistent per-ID inference, updated once for every real observation.

    Missing IDs are removed immediately; new/reappearing IDs start from the
    prior without a velocity difference across an unobserved gap. ID
    reconciliation supports explicit arrivals and departures without treating
    array row numbers as identities.
    """

    def __init__(self, config: ResponsivenessInferenceConfig, *, planning_uses_belief: bool = False, record_diagnostics: bool = False) -> None:
        self.config = config
        self.planning_uses_belief = planning_uses_belief
        self.record_diagnostics = record_diagnostics
        self.belief: ResponsivenessBelief | None = None
        self._previous: _Observation | None = None
        self._observation_index = 0

    def reset_episode(
        self,
        initial_state: ResponsivenessObservation,
        *,
        dt: float,
        predictor: VRCResponsePredictor,
        device: torch.device,
    ) -> None:
        """Reset all history using the episode's actual prediction parameters."""
        if not isinstance(predictor, VRCResponsePredictor):
            raise TypeError("responsiveness observation requires a VRCResponsePredictor")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("observation dt must be finite and positive")
        self._device = device
        self._dt = dt
        self._vrc_params = replace(predictor.vrc_params)
        self._force_params = replace(predictor.force_params)
        self._prediction_params = replace(predictor.prediction_params)
        self._noise_covariance = torch.tensor(
            self.config.noise_covariance, device=device, dtype=torch.float32
        )
        self.belief = self._initialize(initial_state.pedestrian_ids)
        self._previous = _Observation.from_observation(initial_state, device)
        self._observation_index = 0
        self._kappa = torch.zeros_like(self.belief.mu)
        self._measurement_used = torch.zeros_like(self.belief.mu, dtype=torch.bool)
        if self.record_diagnostics:
            self._residual = self.belief.mu.new_zeros(len(initial_state.pedestrian_ids), 2)
            self._actual_force = torch.zeros_like(self._residual)
            self._predicted_acceleration = torch.zeros_like(self._residual)
            self._observation_jacobian = torch.zeros_like(self._residual)
            self._innovation = torch.zeros_like(self._residual)
            self._evidence_available = torch.zeros_like(self.belief.mu, dtype=torch.bool)

    def _initialize(self, ids: tuple[int, ...]) -> ResponsivenessBelief:
        return ResponsivenessBelief.initialize(
            ids,
            rho_prior_mean=self.config.rho_prior_mean,
            rho_prior_var=self.config.rho_prior_var,
            rho_max=self.config.rho_max,
            device=self._device,
        )

    @torch.no_grad()
    def observe_transition(
        self, observation: ResponsivenessObservation, applied_control: np.ndarray, *, observation_index: int
    ) -> dict[str, Any]:
        """Consume exactly the next observation, including terminal transitions.

        Neither requested_control nor any planner command is accepted as the
        force source. Measured poses and applied_control are the only robot
        motion inputs. All numerical work is vectorized over IDs.
        """
        if self._previous is None or self.belief is None:
            raise RuntimeError("reset_episode() must precede observation updates")
        if observation_index != self._observation_index + 1:
            raise RuntimeError("observation updates must be consecutive and unique")
        previous = self._previous
        current = _Observation.from_observation(observation, self._device)
        # New IDs receive the prior; missing IDs are deliberately not retained.
        updated = self._initialize(current.pedestrian_ids)
        kappa = torch.zeros_like(updated.mu)
        measurement_used = torch.zeros_like(updated.mu, dtype=torch.bool)
        if self.record_diagnostics:
            residual_log = updated.mu.new_zeros(len(current.pedestrian_ids), 2)
            force_log = torch.zeros_like(residual_log)
            prediction_log = torch.zeros_like(residual_log)
            jacobian_log = torch.zeros_like(residual_log)
            innovation_log = torch.zeros_like(residual_log)
            evidence_available = torch.zeros_like(updated.mu, dtype=torch.bool)
        old_indices = {human_id: row for row, human_id in enumerate(previous.pedestrian_ids)}
        matches = [
            (row, old_indices[human_id])
            for row, human_id in enumerate(current.pedestrian_ids)
            if human_id in old_indices
        ]
        if matches:
            indices = torch.tensor(matches, device=self._device, dtype=torch.long)
            new_rows, old_rows = indices.unbind(dim=1)
            continuing_ids = tuple(current.pedestrian_ids[row] for row, _ in matches)
            prior = ResponsivenessBelief(
                continuing_ids,
                self.belief.mu[old_rows],
                self.belief.var[old_rows],
                self.belief.rho_max,
            ).propagate_prior(self.config.Q_rho)
            previous_velocities = previous.velocities[old_rows]
            observed_acceleration = (
                current.velocities[new_rows] - previous_velocities
            ) / self._dt
            nominal_acceleration = nominal_observation_acceleration(
                previous_velocities, dt=self._dt, prediction_params=self._prediction_params
            )
            actual_force = executed_vrc_force(
                previous.robot_state,
                current.robot_state,
                torch.tensor(applied_control, device=self._device, dtype=torch.float32),
                previous.positions[old_rows],
                vrc_params=self._vrc_params,
                force_params=self._force_params,
                prediction_params=self._prediction_params,
            )
            if self.config.update_method == "linear_gaussian":
                # Preserved Bayesian/FEP ablation, including its original
                # post-cap nominal residual and force-based information gate.
                result = prior.measurement_update(
                    observed_acceleration - nominal_acceleration,
                    actual_force,
                    self._noise_covariance,
                    kappa_min=self.config.kappa_min,
                )
                if self.record_diagnostics:
                    predicted_acceleration = nominal_acceleration + prior.mu[:, None] * actual_force
                    observation_jacobian = actual_force
            else:
                # Every forecast starts with baseline_velocity = observed v,
                # so the first *pre-cap* nominal relaxation force is zero.
                # Clipping is applied once, after adding the VRC response.
                predicted_acceleration, observation_jacobian = saturated_acceleration_observation(
                    prior.mu, previous_velocities, torch.zeros_like(previous_velocities),
                    actual_force, dt=self._dt,
                    maximum_speed=self._prediction_params.maximum_speed,
                )
                result = prior.linearized_measurement_update(
                    observed_acceleration, predicted_acceleration, observation_jacobian,
                    self._noise_covariance, kappa_min=self.config.kappa_min,
                )
            updated.mu[new_rows] = result.belief.mu
            updated.var[new_rows] = result.belief.var
            kappa[new_rows] = result.kappa
            measurement_used[new_rows] = result.measurement_used
            if self.record_diagnostics:
                residual_log[new_rows] = observed_acceleration - nominal_acceleration
                force_log[new_rows] = actual_force
                prediction_log[new_rows] = predicted_acceleration
                jacobian_log[new_rows] = observation_jacobian
                innovation_log[new_rows] = observed_acceleration - predicted_acceleration
                evidence_available[new_rows] = True

        self.belief = updated
        self._previous = current
        self._observation_index = observation_index
        self._kappa = kappa
        self._measurement_used = measurement_used
        if self.record_diagnostics:
            self._residual = residual_log
            self._actual_force = force_log
            self._predicted_acceleration = prediction_log
            self._observation_jacobian = jacobian_log
            self._innovation = innovation_log
            self._evidence_available = evidence_available
        return self.diagnostics()

    def metadata(self) -> dict[str, Any]:
        """Record inference parameters and the executed-interval convention."""
        if self.belief is None:
            raise RuntimeError("reset_episode() must precede metadata")
        return {
            "config": asdict(self.config),
            "vrc_params": asdict(self._vrc_params),
            "force_params": asdict(self._force_params),
            "prediction_params": asdict(self._prediction_params),
            "force_source": "observed_robot_endpoints_and_applied_control",
            "force_evaluation": "previous_human_positions",
            "planning_uses_belief": self.planning_uses_belief,
            "record_diagnostics": self.record_diagnostics,
        }

    def diagnostics(self) -> dict[str, Any]:
        """Small serializable snapshot; sigma_rho is sqrt(underlying var)."""
        if self.belief is None:
            raise RuntimeError("reset_episode() must precede diagnostics")
        rows = torch.stack(
            (self.belief.mu, self.belief.var.sqrt(), self._kappa, self._measurement_used),
            dim=1,
        ).tolist()
        snapshot = {
            "observation_index": self._observation_index,
            "update_method": self.config.update_method,
            "pedestrians": {
                str(human_id): {
                    "mu_rho": mu,
                    "sigma_rho": sigma,
                    "kappa": kappa,
                    "measurement_updated": bool(used),
                }
                for human_id, (mu, sigma, kappa, used)
                in zip(self.belief.pedestrian_ids, rows)
            },
        }
        if self.record_diagnostics:
            evidence = torch.cat((self._residual, self._actual_force,
                                  self._evidence_available[:, None],
                                  self._predicted_acceleration, self._observation_jacobian,
                                  self._innovation), dim=1).tolist()
            for human_id, values in zip(self.belief.pedestrian_ids, evidence):
                snapshot["pedestrians"][str(human_id)].update({
                    "pedestrian_id": human_id,
                    "observed_acceleration_residual": values[:2] if values[4] else None,
                    "actual_vrc_force": values[2:4] if values[4] else None,
                    "evidence_available": bool(values[4]),
                    "predicted_acceleration": values[5:7] if values[4] else None,
                    "observation_jacobian": values[7:9] if values[4] else None,
                    "acceleration_innovation": values[9:11] if values[4] else None,
                })
        return snapshot
