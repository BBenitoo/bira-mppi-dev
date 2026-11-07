"""Candidate-conditioned VRC prediction with shared responsiveness realizations.

The current nominal pedestrian model is velocity relaxation plus a speed cap;
it has no pedestrian-pedestrian force. The only scaled term is the existing
robot-induced VRC force, after its clipping, cutoff, and preview aggregation.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from bira_mppi.core.prediction import PedestrianPredictionScene
from bira_mppi.core.stochastic_prediction import (
    ResponsivenessSamples,
    StochasticPredictionBatch,
)
from bira_mppi.core.vrc.forces import RobotForceParameters, force_from_tensor_vrc_tube
from bira_mppi.core.vrc.geometry import TensorVRCTube, build_tensor_vrc_tube
from bira_mppi.core.vrc.prediction import (
    PedestrianPredictionParameters,
    VRCResponsePredictor,
    _candidate_dimensions,
)


def predict_pedestrians_with_tensor_vrc_samples(
    current_positions: torch.Tensor,
    current_velocities: torch.Tensor,
    vrc_tube: TensorVRCTube,
    horizon: int,
    dt: float,
    rho_samples: torch.Tensor,
    force_params: RobotForceParameters,
    prediction_params: PedestrianPredictionParameters,
    *, backend: str = "eager",
) -> torch.Tensor:
    """Return positions [M, S, P, H, 2] with rho [S, P] fixed over H.

    Current p/v: [P, 2] or [1, P, 2]; VRC geometry: M branches, H+1 poses.
    Geometry remains [M, H+1, ...], never repeated across S. Only for the
    pedestrian-independent robot force query, reshape [M, S, P, 2] into
    [M, S*P, 2], then restore the distinct sample/pedestrian axes immediately.
    Baseline velocities and rho are broadcast views, not per-candidate copies.
    The opt-in compiled CUDA backend fuses the original force/integration step
    and uses time-major backing storage; the logical output axes are unchanged.
    The only Python loop is the recurrent horizon; no joint Cartesian product
    over pedestrians is constructed. Preview length adds the same fixed factor
    as in deterministic VRC, giving O(M*S*P*H) for a fixed preview setting.
    """
    positions = (
        current_positions.squeeze(0) if current_positions.ndim == 3 else current_positions
    )
    velocities = (
        current_velocities.squeeze(0) if current_velocities.ndim == 3 else current_velocities
    )
    if (
        positions.ndim != 2
        or positions.shape[-1] != 2
        or velocities.shape != positions.shape
    ):
        raise ValueError(
            "current positions and velocities must have shape [P, 2] or [1, P, 2]"
        )
    if horizon < 0 or horizon > vrc_tube.length:
        raise ValueError("horizon must be between 0 and the VRC tube length")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    num_candidates = vrc_tube.num_branches
    num_pedestrians = positions.shape[0]
    if (
        rho_samples.ndim != 2
        or rho_samples.shape[0] == 0
        or rho_samples.shape[1] != num_pedestrians
    ):
        raise ValueError("rho_samples must have shape [samples > 0, pedestrians]")
    device, dtype = vrc_tube.centers.device, vrc_tube.centers.dtype
    if rho_samples.device != device or rho_samples.dtype != dtype:
        raise ValueError("rho_samples and VRC geometry must share device and dtype")
    if not bool((torch.isfinite(rho_samples) & (rho_samples >= 0)).all()):
        raise ValueError("rho_samples must be finite and nonnegative")
    if backend not in ("eager", "compiled"):
        raise ValueError("stochastic backend must be eager or compiled")
    if backend == "compiled" and device.type != "cuda":
        raise ValueError("compiled stochastic prediction requires CUDA")
    num_samples = rho_samples.shape[0]
    positions = positions.to(device=device, dtype=dtype)[None, None]
    baseline_velocities = velocities.to(device=device, dtype=dtype)[None, None]
    positions = positions.expand(num_candidates, num_samples, num_pedestrians, 2)
    velocities = baseline_velocities.expand_as(positions)
    responsiveness = rho_samples[None, :, :, None]
    if backend == "compiled":
        # The recurrent loop writes one complete time slice. Time-major storage
        # makes those measured-hot writes coalesced; expose the same logical axes
        # as a view, without a full-trajectory transpose/copy on return.
        prediction = torch.empty(
            horizon, num_candidates, num_samples, num_pedestrians, 2,
            device=device, dtype=dtype,
        ).permute(1, 2, 3, 0, 4)
    else:
        prediction = torch.empty(
            num_candidates, num_samples, num_pedestrians, horizon, 2,
            device=device, dtype=dtype,
        )
    preview_weights = torch.pow(
        torch.as_tensor(prediction_params.preview_discount, device=device, dtype=dtype),
        torch.arange(max(prediction_params.preview_steps, 0), device=device, dtype=dtype),
    )
    relaxation_denominator = max(prediction_params.relaxation_time, 1e-6)
    fused_step = None
    if backend == "compiled" and num_pedestrians > 0 and prediction_params.preview_steps > 0:
        from bira_mppi.core.vrc.compiled_prediction import compiled_step

        fused_step = compiled_step()
    for step in range(horizon):
        if fused_step is not None:
            end = min(step + prediction_params.preview_steps, vrc_tube.length)
            # Views of already constructed geometry; never repeat over S/P.
            window = TensorVRCTube(**{
                name: getattr(vrc_tube, name)[:, step:end]
                for name in ("centers", "headings", "lateral_headings", "longitudinal_radii",
                             "lateral_radii", "inv_longitudinal_radius_sq", "inv_lateral_radius_sq")
            })
            positions, velocities = fused_step(
                positions, velocities, baseline_velocities, responsiveness, window,
                preview_weights[:end-step], force_params, prediction_params, dt,
            )
            prediction[:, :, :, step, :] = positions
            continue
        vrc_force = force_from_tensor_vrc_tube(
            pedestrian_positions=positions.reshape(
                num_candidates, num_samples * num_pedestrians, 2
            ),
            vrc_tube=vrc_tube,
            current_index=step,
            force_params=force_params,
            preview_steps=prediction_params.preview_steps,
            discount=prediction_params.preview_discount,
            preview_weights=preview_weights,
        ).reshape(num_candidates, num_samples, num_pedestrians, 2)
        relaxation_force = (baseline_velocities - velocities) / relaxation_denominator
        velocities = velocities + (relaxation_force + responsiveness * vrc_force) * dt
        speed = torch.linalg.vector_norm(velocities, dim=-1, keepdim=True)
        speed_scale = torch.clamp(
            prediction_params.maximum_speed / speed.clamp_min(torch.finfo(dtype).tiny),
            max=1.0,
        )
        velocities = velocities * speed_scale
        positions = positions + velocities * dt
        prediction[:, :, :, step, :] = positions
    return prediction


def predict_stochastic_vrc(
    predictor: VRCResponsePredictor,
    scene: PedestrianPredictionScene,
    robot_candidate_states: torch.Tensor,
    *,
    responsiveness_samples: ResponsivenessSamples,
    pedestrian_ids: Sequence[int],
) -> StochasticPredictionBatch:
    """Evaluate a fixed decision's realizations without drawing or updating them."""
    if tuple(pedestrian_ids) != responsiveness_samples.pedestrian_ids:
        raise ValueError("pedestrian_ids must match the responsiveness sample ID order")
    num_candidates, horizon = _candidate_dimensions(scene, robot_candidate_states)
    controls = scene.robot_candidate_controls
    if controls is None or controls.shape != (num_candidates, horizon, 2):
        raise ValueError("stochastic VRC requires aligned robot_candidate_controls [M, H, 2]")
    if scene.current_agent_positions.shape[-2] != len(pedestrian_ids):
        raise ValueError("pedestrian_ids must align with scene positions and velocities")
    samples = responsiveness_samples.rho_samples
    if (
        samples.device != robot_candidate_states.device
        or samples.dtype != robot_candidate_states.dtype
    ):
        raise ValueError("samples and robot candidates must share device and dtype")

    chunk_size = predictor.chunk_size or num_candidates
    predictions = []
    for start in range(0, num_candidates, chunk_size):
        stop = min(start + chunk_size, num_candidates)
        tube = build_tensor_vrc_tube(
            states=robot_candidate_states[start:stop],
            controls_uni=controls[start:stop],
            params=predictor.vrc_params,
        )
        predictions.append(predict_pedestrians_with_tensor_vrc_samples(
            current_positions=scene.current_agent_positions,
            current_velocities=scene.current_agent_velocities,
            vrc_tube=tube,
            horizon=horizon,
            dt=scene.dt,
            rho_samples=samples,
            force_params=predictor.force_params,
            prediction_params=predictor.prediction_params,
            backend=predictor.stochastic_backend,
        ))
    return StochasticPredictionBatch(
        predicted_states=(
            predictions[0] if len(predictions) == 1 else torch.cat(predictions, dim=0)
        ),
        responsiveness_samples=responsiveness_samples,
        mode_ids=scene.mode_ids,
        metadata={
            "predictor": "stochastic_vrc_response",
            "candidate_conditioned": True,
            "chunk_size": predictor.chunk_size,
            "num_responsiveness_samples": responsiveness_samples.num_samples,
            "stochastic_backend": predictor.stochastic_backend,
        },
    )


__all__ = ["predict_pedestrians_with_tensor_vrc_samples", "predict_stochastic_vrc"]
