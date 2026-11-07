"""Geometry primitives and builders for velocity-reachable corridors."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class VRCParameters:
    robot_radius: float = 0.35
    pedestrian_radius: float = 0.30
    personal_margin: float = 0.20

    forward_time_headway: float = 0.8
    lateral_time_headway: float = 0.15

    braking_deceleration: float = 1.0
    angular_gain: float = 0.15
    center_shift_ratio: float = 0.5

    min_longitudinal_radius: float = 0.75
    max_longitudinal_radius: float = 3.0

    min_lateral_radius: float = 0.70
    max_lateral_radius: float = 1.50


DEFAULT_VRC_PARAMETERS = VRCParameters()


@dataclass
class TensorVRCTube:
    """Batched VRC representation that stays on the Torch device.

    All tensors include a leading branch dimension and a time dimension:
    ``centers`` and ``headings`` have shape ``[B, T, 2]`` while the radii
    have shape ``[B, T]``.
    """

    centers: torch.Tensor
    headings: torch.Tensor
    lateral_headings: torch.Tensor
    longitudinal_radii: torch.Tensor
    lateral_radii: torch.Tensor
    inv_longitudinal_radius_sq: torch.Tensor
    inv_lateral_radius_sq: torch.Tensor

    @property
    def num_branches(self) -> int:
        return self.centers.shape[0]

    @property
    def length(self) -> int:
        return self.centers.shape[1]


def build_tensor_vrc_tube(
    states: torch.Tensor,
    controls_uni: torch.Tensor,
    params: VRCParameters,
) -> TensorVRCTube:
    """Build VRC tubes for every branch without leaving the Torch device.

    Args:
        states: Robot states with shape ``[B, H + 1, 3]``.
        controls_uni: Unicycle controls with shape ``[B, H, 2]``.
        params: VRC geometry parameters.
    """
    if states.ndim != 3 or states.shape[-1] != 3:
        raise ValueError("states must have shape [B, H + 1, 3]")
    if controls_uni.ndim != 3 or controls_uni.shape[-1] != 2:
        raise ValueError("controls_uni must have shape [B, H, 2]")
    if states.shape[0] != controls_uni.shape[0]:
        raise ValueError("states and controls_uni must have the same branch count")
    if states.shape[1] != controls_uni.shape[1] + 1:
        raise ValueError("states must contain exactly one more step than controls_uni")
    if controls_uni.shape[1] == 0:
        raise ValueError("controls_uni must contain at least one control step")

    controls_for_states = torch.cat(
        [controls_uni, controls_uni[:, -1:, :]],
        dim=1,
    )
    linear_velocity = controls_for_states[..., 0]
    angular_velocity = controls_for_states[..., 1]
    speed = torch.abs(linear_velocity)

    base_radius = (
        params.robot_radius
        + params.pedestrian_radius
        + params.personal_margin
    )
    braking_denominator = max(
        2.0 * params.braking_deceleration,
        1e-2,
    )
    longitudinal_radii = (
        base_radius
        + params.forward_time_headway * speed
        + speed.square() / braking_denominator
    ).clamp(
        min=params.min_longitudinal_radius,
        max=params.max_longitudinal_radius,
    )
    lateral_radii = (
        base_radius
        + params.lateral_time_headway * speed
        + params.angular_gain * torch.abs(angular_velocity)
    ).clamp(
        min=params.min_lateral_radius,
        max=params.max_lateral_radius,
    )

    theta = states[..., 2]
    headings = torch.stack(
        [torch.cos(theta), torch.sin(theta)],
        dim=-1,
    )
    lateral_headings = torch.stack(
        [-headings[..., 1], headings[..., 0]],
        dim=-1,
    )
    center_shift = (
        params.center_shift_ratio
        * params.forward_time_headway
        * linear_velocity
    )
    centers = states[..., :2] + center_shift.unsqueeze(-1) * headings

    return TensorVRCTube(
        centers=centers,
        headings=headings,
        lateral_headings=lateral_headings,
        longitudinal_radii=longitudinal_radii,
        lateral_radii=lateral_radii,
        inv_longitudinal_radius_sq=longitudinal_radii.square().reciprocal(),
        inv_lateral_radius_sq=lateral_radii.square().reciprocal(),
    )


__all__ = [
    "DEFAULT_VRC_PARAMETERS",
    "TensorVRCTube",
    "VRCParameters",
    "build_tensor_vrc_tube",
]
