"""Optional CUDA kernel fusion of the existing stochastic VRC timestep.

Compiles a single recurrent step, not H unrolled copies. No random draws,
geometry construction, input mutation or change to the force definition.
"""
from functools import lru_cache

import torch

from bira_mppi.core.vrc.forces import force_from_tensor_vrc_tube


def stochastic_step(positions, velocities, baseline_velocities, responsiveness,
                    tube, weights, force_params, prediction_params, dt):
    force = force_from_tensor_vrc_tube(
        positions.reshape(positions.shape[0], -1, 2), tube, 0, force_params,
        preview_steps=tube.length, discount=prediction_params.preview_discount,
        preview_weights=weights,
    ).reshape_as(positions)
    relaxation = (baseline_velocities - velocities) / max(prediction_params.relaxation_time, 1e-6)
    velocities = velocities + (relaxation + responsiveness * force) * dt
    speed = torch.linalg.vector_norm(velocities, dim=-1, keepdim=True)
    scale = torch.clamp(prediction_params.maximum_speed /
                        speed.clamp_min(torch.finfo(velocities.dtype).tiny), max=1.0)
    velocities = velocities * scale
    return positions + velocities * dt, velocities


@lru_cache(maxsize=1)
def compiled_step():
    # Emulate eager intermediate rounding and disable fast math/FMA. Reduction
    # and libdevice implementations may still differ in the last few bits.
    # Dynamic candidate/sample/pedestrian/preview axes limit recompilation.
    return torch.compile(stochastic_step, fullgraph=True, dynamic=True, options={
        "emulate_precision_casts": True,
        "use_fast_math": False,
        "triton.cudagraphs": False,
    })
