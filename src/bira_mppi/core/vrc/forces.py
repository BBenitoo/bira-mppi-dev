"""Repulsive force models induced by VRC geometry."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from bira_mppi.core.vrc.geometry import TensorVRCTube


@dataclass
class RobotForceParameters:
    strength: float = 1.5
    decay: float = 0.35
    influence_cutoff: float = 2.5
    maximum_force: float = 2.5


DEFAULT_ROBOT_FORCE_PARAMETERS = RobotForceParameters()


def force_from_tensor_vrc_tube(
    pedestrian_positions: torch.Tensor,
    vrc_tube: TensorVRCTube,
    current_index: int,
    force_params: RobotForceParameters,
    preview_steps: int = 8,
    discount: float = 0.85,
    preview_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calculate VRC forces for all branches and pedestrians in one batch.

    Args:
        pedestrian_positions: Positions with shape ``[B, P, 2]``.
        vrc_tube: Batched VRC geometry with ``B`` branches.
        current_index: First VRC time index included in the preview.

    Returns:
        Force tensor with shape ``[B, P, 2]``.
    """
    if (
        pedestrian_positions.ndim != 3
        or pedestrian_positions.shape[0] != vrc_tube.num_branches
        or pedestrian_positions.shape[-1] != 2
    ):
        raise ValueError(
            "pedestrian_positions must have shape [B, P, 2] and match "
            "the VRC branch count"
        )
    if current_index < 0:
        raise ValueError("current_index must be non-negative")

    end_index = min(
        current_index + preview_steps,
        vrc_tube.length,
    )
    if current_index >= end_index:
        return torch.zeros_like(pedestrian_positions)

    centers = vrc_tube.centers[:, current_index:end_index, :]
    headings = vrc_tube.headings[:, current_index:end_index, :]
    lateral_headings = vrc_tube.lateral_headings[:, current_index:end_index]
    inv_longitudinal_radius_sq = vrc_tube.inv_longitudinal_radius_sq[
        :, current_index:end_index
    ]
    inv_lateral_radius_sq = vrc_tube.inv_lateral_radius_sq[
        :, current_index:end_index
    ]

    displacement = pedestrian_positions.unsqueeze(2) - centers.unsqueeze(1)
    longitudinal_heading = headings.unsqueeze(1)
    lateral_heading = lateral_headings.unsqueeze(1)

    longitudinal_displacement = torch.sum(
        displacement * longitudinal_heading,
        dim=-1,
    )
    lateral_displacement = torch.sum(
        displacement * lateral_heading,
        dim=-1,
    )
    squared_distance = (
        longitudinal_displacement.square()
        * inv_longitudinal_radius_sq.unsqueeze(1)
        + lateral_displacement.square()
        * inv_lateral_radius_sq.unsqueeze(1)
    )
    rho = torch.sqrt(torch.clamp_min(squared_distance, 0.0))

    longitudinal_normal = (
        longitudinal_displacement
        * inv_longitudinal_radius_sq.unsqueeze(1)
    )
    lateral_normal = (
        lateral_displacement
        * inv_lateral_radius_sq.unsqueeze(1)
    )
    normal = (
        longitudinal_normal.unsqueeze(-1) * longitudinal_heading
        + lateral_normal.unsqueeze(-1) * lateral_heading
    )
    normal_norm = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    normalized_normal = normal / normal_norm.clamp_min(1e-8)
    fallback_normal = lateral_heading.expand_as(normal)
    normalized_normal = torch.where(
        normal_norm < 1e-8,
        fallback_normal,
        normalized_normal,
    )

    magnitude = force_params.strength * torch.exp(
        (1.0 - rho) / force_params.decay
    )
    magnitude = torch.clamp(magnitude, max=force_params.maximum_force)
    ellipse_forces = magnitude.unsqueeze(-1) * normalized_normal
    ellipse_forces = torch.where(
        (rho < force_params.influence_cutoff).unsqueeze(-1),
        ellipse_forces,
        torch.zeros_like(ellipse_forces),
    )

    preview_length = end_index - current_index
    if preview_weights is None:
        preview_offsets = torch.arange(
            preview_length,
            device=pedestrian_positions.device,
            dtype=pedestrian_positions.dtype,
        )
        preview_weights = torch.pow(
            torch.as_tensor(
                discount,
                device=pedestrian_positions.device,
                dtype=pedestrian_positions.dtype,
            ),
            preview_offsets,
        )
    else:
        if preview_weights.numel() < preview_length:
            raise ValueError("preview_weights is shorter than the preview window")
        preview_weights = preview_weights.to(
            device=pedestrian_positions.device,
            dtype=pedestrian_positions.dtype,
        )[:preview_length]

    total_force = torch.sum(
        ellipse_forces * preview_weights.view(1, 1, -1, 1),
        dim=2,
    )
    total_weight = torch.sum(preview_weights)
    return torch.where(
        total_weight < 1e-8,
        total_force,
        total_force / total_weight.clamp_min(1e-8),
    )


__all__ = [
    "DEFAULT_ROBOT_FORCE_PARAMETERS",
    "RobotForceParameters",
    "force_from_tensor_vrc_tube",
]
