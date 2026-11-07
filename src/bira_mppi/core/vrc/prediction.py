"""Pedestrian prediction conditioned on VRC geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from bira_mppi.core.planning import PredictionBatch
from bira_mppi.core.prediction import PedestrianPredictionScene
from bira_mppi.core.vrc.forces import (
    DEFAULT_ROBOT_FORCE_PARAMETERS,
    RobotForceParameters,
    force_from_tensor_vrc_tube,
)
from bira_mppi.core.vrc.geometry import (
    DEFAULT_VRC_PARAMETERS,
    TensorVRCTube,
    VRCParameters,
    build_tensor_vrc_tube,
)


if TYPE_CHECKING:
    from bira_mppi.core.stochastic_prediction import (
        ResponsivenessSamples,
        StochasticPredictionBatch,
    )


@dataclass
class PedestrianPredictionParameters:
    """Parameters for a VRC-conditioned pedestrian rollout."""

    relaxation_time: float = 0.5
    maximum_speed: float = 2.0
    preview_steps: int = 8
    preview_discount: float = 0.85


def constant_velocity_prediction(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    horizon: int,
    dt: float,
) -> torch.Tensor:
    """Predict positions with shape ``[1, pedestrians, 2, horizon]``."""
    offsets = (
        torch.arange(
            1,
            horizon + 1,
            device=positions.device,
            dtype=positions.dtype,
        )
        * dt
    )
    return positions.unsqueeze(-1) + velocities.unsqueeze(-1) * offsets


def predict_pedestrians_with_tensor_vrc(
    current_positions: torch.Tensor,
    current_velocities: torch.Tensor,
    vrc_tube: TensorVRCTube,
    horizon: int,
    dt: float,
    force_params: RobotForceParameters,
    relaxation_time: float = 0.5,
    maximum_speed: float = 2.0,
    preview_steps: int = 8,
    preview_discount: float = 0.85,
) -> torch.Tensor:
    """Roll out all branch-conditioned pedestrian predictions on one device.

    Only the time recurrence remains in Python. Branches, pedestrians, and VRC
    preview ellipses are evaluated by batched Torch operations.

    Returns:
        Predicted positions with shape ``[B, P, horizon, 2]``.
    """
    if current_positions.ndim == 3:
        if current_positions.shape[0] != 1:
            raise ValueError("current_positions batch dimension must be 1")
        current_positions = current_positions.squeeze(0)
    if current_velocities.ndim == 3:
        if current_velocities.shape[0] != 1:
            raise ValueError("current_velocities batch dimension must be 1")
        current_velocities = current_velocities.squeeze(0)
    if (
        current_positions.ndim != 2
        or current_velocities.ndim != 2
        or current_positions.shape != current_velocities.shape
        or current_positions.shape[-1] != 2
    ):
        raise ValueError(
            "current_positions and current_velocities must have shape [1, P, 2] "
            "or [P, 2]"
        )
    if horizon < 0 or horizon > vrc_tube.length:
        raise ValueError("horizon must be between 0 and the VRC tube length")

    device = vrc_tube.centers.device
    dtype = vrc_tube.centers.dtype
    positions = current_positions.to(device=device, dtype=dtype)
    velocities = current_velocities.to(device=device, dtype=dtype)
    positions = positions.unsqueeze(0).expand(
        vrc_tube.num_branches, -1, -1
    ).clone()
    velocities = velocities.unsqueeze(0).expand(
        vrc_tube.num_branches, -1, -1
    ).clone()
    baseline_velocities = velocities.clone()
    prediction = torch.empty(
        vrc_tube.num_branches,
        positions.shape[1],
        horizon,
        2,
        device=device,
        dtype=dtype,
    )

    preview_offsets = torch.arange(
        max(preview_steps, 0),
        device=device,
        dtype=dtype,
    )
    preview_weights = torch.pow(
        torch.as_tensor(preview_discount, device=device, dtype=dtype),
        preview_offsets,
    )
    relaxation_denominator = max(relaxation_time, 1e-6)

    for step in range(horizon):
        vrc_force = force_from_tensor_vrc_tube(
            pedestrian_positions=positions,
            vrc_tube=vrc_tube,
            current_index=step,
            force_params=force_params,
            preview_steps=preview_steps,
            discount=preview_discount,
            preview_weights=preview_weights,
        )
        relaxation_force = (
            baseline_velocities - velocities
        ) / relaxation_denominator
        velocities = velocities + (relaxation_force + vrc_force) * dt

        speed = torch.linalg.vector_norm(
            velocities,
            dim=-1,
            keepdim=True,
        )
        speed_scale = torch.clamp(
            maximum_speed / speed.clamp_min(torch.finfo(dtype).tiny),
            max=1.0,
        )
        velocities = velocities * speed_scale
        positions = positions + velocities * dt
        prediction[:, :, step, :] = positions

    return prediction


def build_branch_pedestrian_predictions(
    branch_states: torch.Tensor,
    branch_controls: torch.Tensor,
    current_positions: torch.Tensor,
    current_velocities: torch.Tensor,
    vrc_params: VRCParameters,
    force_params: RobotForceParameters,
    prediction_params: PedestrianPredictionParameters,
    dt: float,
) -> torch.Tensor:
    """Build and roll out all branch-conditioned predictions on one device."""
    horizon = branch_controls.shape[1]
    vrc_tube = build_tensor_vrc_tube(
        states=branch_states,
        controls_uni=branch_controls,
        params=vrc_params,
    )
    return predict_pedestrians_with_tensor_vrc(
        current_positions=current_positions,
        current_velocities=current_velocities,
        vrc_tube=vrc_tube,
        horizon=horizon,
        dt=dt,
        force_params=force_params,
        relaxation_time=prediction_params.relaxation_time,
        maximum_speed=prediction_params.maximum_speed,
        preview_steps=prediction_params.preview_steps,
        preview_discount=prediction_params.preview_discount,
    )


def _candidate_dimensions(
    scene: PedestrianPredictionScene,
    robot_candidate_states: torch.Tensor,
) -> tuple[int, int]:
    if (
        robot_candidate_states.ndim != 3
        or robot_candidate_states.shape[0] == 0
        or robot_candidate_states.shape[1] < 2
        or robot_candidate_states.shape[-1] != 3
    ):
        raise ValueError(
            "robot_candidate_states must have shape "
            "[candidates, horizon + 1, 3]"
        )
    num_candidates = robot_candidate_states.shape[0]
    horizon = robot_candidate_states.shape[1] - 1
    if scene.mode_ids is not None and scene.mode_ids.shape != (num_candidates,):
        raise ValueError("scene mode_ids must have one entry per robot candidate")
    return num_candidates, horizon


def _reject_belief(belief: object | None) -> None:
    if belief is not None:
        raise NotImplementedError("pedestrian belief conditioning is not implemented")


class ConstantVelocityPredictor:
    """Broadcast one robot-independent forecast across all candidates."""

    def predict(
        self,
        scene: PedestrianPredictionScene,
        robot_candidate_states: torch.Tensor,
        belief: object | None = None,
    ) -> PredictionBatch:
        _reject_belief(belief)
        num_candidates, horizon = _candidate_dimensions(
            scene,
            robot_candidate_states,
        )
        current_positions = scene.current_agent_positions
        current_velocities = scene.current_agent_velocities
        if current_positions.ndim == 2:
            current_positions = current_positions.unsqueeze(0)
            current_velocities = current_velocities.unsqueeze(0)
        shared_prediction = (
            constant_velocity_prediction(
                current_positions,
                current_velocities,
                horizon,
                scene.dt,
            )
            .squeeze(0)
            .transpose(1, 2)
        )
        predictions = (
            shared_prediction.unsqueeze(0)
            .expand(num_candidates, -1, -1, -1)
            .contiguous()
        )
        return PredictionBatch(
            predicted_states=predictions,
            mode_ids=scene.mode_ids,
            metadata={
                "predictor": "constant_velocity",
                "candidate_conditioned": False,
            },
        )


class VRCResponsePredictor:
    """Predict one VRC-conditioned pedestrian response per robot candidate."""

    def __init__(
        self,
        *,
        vrc_params: VRCParameters | None = None,
        force_params: RobotForceParameters | None = None,
        prediction_params: PedestrianPredictionParameters | None = None,
        chunk_size: int | None = None,
        stochastic_backend: str = "eager",
    ) -> None:
        if chunk_size is not None and (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ValueError("chunk_size must be a positive integer")
        self.vrc_params = vrc_params or DEFAULT_VRC_PARAMETERS
        self.force_params = force_params or DEFAULT_ROBOT_FORCE_PARAMETERS
        self.prediction_params = (
            prediction_params or PedestrianPredictionParameters()
        )
        self.chunk_size = chunk_size
        if stochastic_backend not in ("eager", "compiled"):
            raise ValueError("stochastic_backend must be eager or compiled")
        self.stochastic_backend = stochastic_backend

    def predict(
        self,
        scene: PedestrianPredictionScene,
        robot_candidate_states: torch.Tensor,
        belief: object | None = None,
    ) -> PredictionBatch:
        _reject_belief(belief)
        num_candidates, horizon = _candidate_dimensions(
            scene,
            robot_candidate_states,
        )
        candidate_controls = scene.robot_candidate_controls
        if candidate_controls is None:
            raise ValueError(
                "VRCResponsePredictor requires robot_candidate_controls in scene"
            )
        if candidate_controls.shape != (num_candidates, horizon, 2):
            raise ValueError(
                "robot candidate controls and states must have aligned "
                "candidate and horizon dimensions"
            )

        chunk_size = self.chunk_size or num_candidates
        chunk_predictions = []
        for start in range(0, num_candidates, chunk_size):
            stop = min(start + chunk_size, num_candidates)
            chunk_predictions.append(
                build_branch_pedestrian_predictions(
                    branch_states=robot_candidate_states[start:stop],
                    branch_controls=candidate_controls[start:stop],
                    current_positions=scene.current_agent_positions,
                    current_velocities=scene.current_agent_velocities,
                    vrc_params=self.vrc_params,
                    force_params=self.force_params,
                    prediction_params=self.prediction_params,
                    dt=scene.dt,
                )
            )
        predictions = torch.cat(chunk_predictions, dim=0)
        return PredictionBatch(
            predicted_states=predictions,
            mode_ids=scene.mode_ids,
            metadata={
                "predictor": "vrc_response",
                "candidate_conditioned": True,
                "chunk_size": self.chunk_size,
            },
        )

    def predict_stochastic(
        self,
        scene: PedestrianPredictionScene,
        robot_candidate_states: torch.Tensor,
        *,
        responsiveness_samples: ResponsivenessSamples,
        pedestrian_ids: Sequence[int],
    ) -> StochasticPredictionBatch:
        """Opt-in [M, S, P, H, 2] prediction from a fixed decision sample bundle.

        Reuse the same bundle for sampled and refined robot candidates. The
        explicit ID order must match the scene's pedestrian rows. No belief is
        updated or sampled here; the deterministic predict() path is unchanged.
        """
        from bira_mppi.core.vrc.stochastic_prediction import predict_stochastic_vrc

        return predict_stochastic_vrc(
            self,
            scene,
            robot_candidate_states,
            responsiveness_samples=responsiveness_samples,
            pedestrian_ids=pedestrian_ids,
        )


__all__ = [
    "ConstantVelocityPredictor",
    "PedestrianPredictionParameters",
    "VRCResponsePredictor",
    "build_branch_pedestrian_predictions",
    "constant_velocity_prediction",
    "predict_pedestrians_with_tensor_vrc",
]
