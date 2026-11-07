"""Robot motion semantics matching SocNavGym execution."""
import torch


def socnav_diff_drive_dynamics(
    state: torch.Tensor,
    action: torch.Tensor,
    delta_t: float,
) -> torch.Tensor:
    """Apply SocNavGym v1's rotate-first differential-drive dynamics.

    SocNavGym updates the heading before translating the robot. The function
    is batched and preserves the input device and dtype.
    """
    if state.ndim != 2 or state.shape[-1] != 3:
        raise ValueError("state must have shape [batch, 3]")
    if action.ndim != 2 or action.shape != (state.shape[0], 2):
        raise ValueError("action must have shape [batch, 2]")
    if delta_t <= 0:
        raise ValueError("delta_t must be positive")

    next_heading_unwrapped = state[:, 2] + action[:, 1] * delta_t
    next_heading = torch.atan2(
        torch.sin(next_heading_unwrapped),
        torch.cos(next_heading_unwrapped),
    )
    displacement = action[:, 0] * delta_t
    return torch.stack(
        (
            state[:, 0] + displacement * torch.cos(next_heading),
            state[:, 1] + displacement * torch.sin(next_heading),
            next_heading,
        ),
        dim=1,
    )
