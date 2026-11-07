"""Standalone, ID-aligned Gaussian responsiveness beliefs.

The stored ``mu`` and ``var`` parameterize an *underlying* Gaussian. Propagation
and linear measurement updates are ordinary Gaussian operations; nonlinear
observations may use a local EKF linearization. Neither is exact recursive
truncated-normal inference. Planning may approximate the physical belief by
conditioning that Gaussian on ``0 <= responsiveness <= rho_max`` using
``sample()``. In particular, ``mu`` is never clipped or replaced by a truncated
mean. This module has no planner integration or global RNG state of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Sequence

import torch


def _finite_scalar(value: float, name: str, *, positive: bool = False) -> None:
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {qualifier}")


@dataclass(frozen=True)
class ResponsivenessBelief:
    """Gaussian parameters ``mu: [P]``, ``var: [P]`` in pedestrian-ID order.

    Parameters and responsiveness are dimensionless. Variances must be strictly
    positive; zero variance does not define the requested Gaussian precision or
    a truncated Gaussian with a mean outside its support. Near-zero positive
    variances are supported without an arbitrary variance floor.

    Operations return new beliefs and never mutate their inputs. Callers retain
    the returned state between observations and must align measurement rows to
    ``pedestrian_ids``. No data association or episode lifecycle is inferred.
    """

    pedestrian_ids: tuple[int, ...]
    mu: torch.Tensor
    var: torch.Tensor
    rho_max: float

    def __post_init__(self) -> None:
        ids = tuple(self.pedestrian_ids)
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in ids
        ):
            raise ValueError("pedestrian_ids must contain integers")
        if len(set(ids)) != len(ids):
            raise ValueError("pedestrian_ids must be unique")
        object.__setattr__(self, "pedestrian_ids", tuple(int(value) for value in ids))
        _finite_scalar(self.rho_max, "rho_max", positive=True)
        if self.mu.shape != (len(ids),) or self.var.shape != self.mu.shape:
            raise ValueError("mu and var must have shape [pedestrians]")
        if self.mu.dtype not in (torch.float32, torch.float64):
            raise ValueError("belief parameters must use float32 or float64")
        if self.var.dtype != self.mu.dtype or self.var.device != self.mu.device:
            raise ValueError("mu and var must share device and dtype")
        valid_parameters = (
            torch.isfinite(self.mu) & torch.isfinite(self.var) & (self.var > 0)
        )
        if not bool(valid_parameters.all()):
            raise ValueError("mu must be finite and var must be finite and positive")
        if self.rho_max > torch.finfo(self.mu.dtype).max:
            raise ValueError("rho_max must be representable in the belief dtype")

    @classmethod
    def initialize(
        cls,
        pedestrian_ids: Sequence[int],
        *,
        rho_prior_mean: float,
        rho_prior_var: float,
        rho_max: float,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ResponsivenessBelief:
        """Initialize every tracked pedestrian from explicit prior parameters."""
        if not math.isfinite(rho_prior_mean):
            raise ValueError("rho_prior_mean must be finite")
        _finite_scalar(rho_prior_var, "rho_prior_var", positive=True)
        ids = tuple(pedestrian_ids)
        return cls(
            pedestrian_ids=ids,
            mu=torch.full((len(ids),), rho_prior_mean, device=device, dtype=dtype),
            var=torch.full((len(ids),), rho_prior_var, device=device, dtype=dtype),
            rho_max=rho_max,
        )

    def propagate_prior(self, Q_rho: float) -> ResponsivenessBelief:
        """Apply one random-walk transition: mu^- = mu, var^- = var + Q_rho.

        ``Q_rho`` is variance per update interval, not a continuous-time rate.
        Measurement updating does not perform this propagation implicitly.
        """
        _finite_scalar(Q_rho, "Q_rho")
        return ResponsivenessBelief(
            self.pedestrian_ids, self.mu.clone(), self.var + Q_rho, self.rho_max
        )

    def measurement_update(
        self,
        residual: torch.Tensor,
        vrc_force: torch.Tensor,
        noise_covariance: torch.Tensor,
        *,
        kappa_min: float,
    ) -> ResponsivenessBeliefUpdate:
        """Update an already-propagated prior from r_i = rho_i f_i + epsilon.

        ``residual`` and ``vrc_force``: [P, 2], in the same acceleration units
        and ID order. ``noise_covariance``: [2, 2] shared across pedestrians or
        [P, 2, 2], symmetric positive definite, in squared acceleration units.
        All inputs must share the belief's device and dtype.

        With kappa = f^T Sigma^-1 f and eta = f^T Sigma^-1 r, the requested
        precision update is var_post = 1 / (1 / var + kappa) and
        mu_post = var_post * (mu / var + eta). Multiplying numerator and
        denominator by var avoids taking the reciprocal of a tiny variance.
        Rows with kappa < kappa_min retain this prior exactly.
        """
        _finite_scalar(kappa_min, "kappa_min")
        count = len(self.pedestrian_ids)
        if residual.shape != (count, 2) or vrc_force.shape != (count, 2):
            raise ValueError("residual and vrc_force must have shape [pedestrians, 2]")
        if noise_covariance.shape not in ((2, 2), (count, 2, 2)):
            raise ValueError("noise_covariance must have shape [2, 2] or [pedestrians, 2, 2]")
        for name, value in (
            ("residual", residual),
            ("vrc_force", vrc_force),
            ("noise_covariance", noise_covariance),
        ):
            if value.dtype != self.mu.dtype or value.device != self.mu.device:
                raise ValueError(f"{name} must share the belief device and dtype")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite")
        if not torch.allclose(noise_covariance, noise_covariance.transpose(-1, -2)):
            raise ValueError("noise_covariance must be symmetric")
        cholesky, info = torch.linalg.cholesky_ex(noise_covariance)
        if bool((info != 0).any()):
            raise ValueError("noise_covariance must be positive definite")

        # Whiten both vectors in one batched solve; never explicitly invert
        # Sigma. The final axis selects f or r, the middle axis is acceleration.
        whitened = torch.linalg.solve_triangular(
            cholesky, torch.stack((vrc_force, residual), dim=-1), upper=False
        )
        whitened_force, whitened_residual = whitened.unbind(dim=-1)
        kappa = whitened_force.square().sum(dim=-1)
        eta = (whitened_force * whitened_residual).sum(dim=-1)
        if not bool((torch.isfinite(kappa) & torch.isfinite(eta)).all()):
            raise ValueError("measurement information overflowed the belief dtype")
        denominator = 1.0 + self.var * kappa
        posterior_var = self.var / denominator
        posterior_mu = self.mu / denominator + posterior_var * eta
        measurement_used = kappa >= kappa_min
        posterior = ResponsivenessBelief(
            self.pedestrian_ids,
            torch.where(measurement_used, posterior_mu, self.mu),
            torch.where(measurement_used, posterior_var, self.var),
            self.rho_max,
        )
        return ResponsivenessBeliefUpdate(posterior, kappa, measurement_used)

    def linearized_measurement_update(
        self,
        observed_acceleration: torch.Tensor,
        predicted_acceleration: torch.Tensor,
        observation_jacobian: torch.Tensor,
        noise_covariance: torch.Tensor,
        *,
        kappa_min: float,
    ) -> ResponsivenessBeliefUpdate:
        """EKF update of an already-propagated prior using h(mu) and H=h'(mu).

        All observation vectors are [P, 2]. Linearizing h at this prior's mu
        gives the effective linear observation y - h(mu) + H * mu = H*rho + e.
        Reuse the Gaussian precision update with kappa = H^T Sigma^-1 H.
        Equivalently, mu_post = mu + var_post * H^T Sigma^-1 (y - h(mu)).
        This is a local Gaussian approximation, not exact nonlinear or bounded
        Bayesian inference. In particular a locally flat h provides no update.
        """
        for name, value in (("observed_acceleration", observed_acceleration),
                            ("predicted_acceleration", predicted_acceleration),
                            ("observation_jacobian", observation_jacobian)):
            if value.shape != (len(self.pedestrian_ids), 2):
                raise ValueError(f"{name} must have shape [pedestrians, 2]")
            if value.dtype != self.mu.dtype or value.device != self.mu.device:
                raise ValueError(f"{name} must share the belief device and dtype")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite")
        effective_observation = (
            observed_acceleration - predicted_acceleration
            + observation_jacobian * self.mu[:, None]
        )
        return self.measurement_update(
            effective_observation, observation_jacobian, noise_covariance,
            kappa_min=kappa_min,
        )

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw rho: [S, P] from N(mu, var) conditioned on [0, rho_max].

        This bounded planning distribution approximates the recursively updated
        physical belief; its moments are not the stored Gaussian parameters.
        Samples use the belief device/dtype. With ``generator=None``, draws
        consume the current Torch RNG, including an enclosing planner fork_rng
        context. An explicit device-matched generator permits a separate future
        uncertainty stream without consuming MPPI proposal randomness. Neither
        mode reseeds or resets RNG state.
        """
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, Integral)
            or num_samples <= 0
        ):
            raise ValueError("num_samples must be a positive integer")
        return _sample_truncated_gaussian(self, int(num_samples), generator)


@dataclass(frozen=True)
class ResponsivenessBeliefUpdate:
    """Posterior and diagnostics: kappa: [P], measurement_used: bool [P]."""

    belief: ResponsivenessBelief
    kappa: torch.Tensor
    measurement_used: torch.Tensor


def _sample_truncated_gaussian(
    belief: ResponsivenessBelief,
    num_samples: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Vectorized rejection sampling, including narrow intervals and far tails.

    Use a normal proposal inside the support, a uniform proposal when the
    interval is narrower than sigma, and a truncated exponential envelope when
    the Gaussian mean lies outside. The latter avoids vanishing acceptance in
    distant tails and CDF subtraction/underflow. Only unresolved rejection
    rounds loop in Python, with one completion check per round; there are no
    loops over samples or pedestrians and no host transfers of sample arrays.
    """
    mu, sigma = belief.mu, belief.var.sqrt()
    width = belief.rho_max
    shape = (num_samples, len(belief.pedestrian_ids))
    samples = torch.empty(shape, device=mu.device, dtype=mu.dtype)
    if not belief.pedestrian_ids:
        return samples

    left_tail = mu <= 0.0
    tail = left_tail | (mu >= width)
    uniform = (~tail) & (sigma >= width)
    distance = torch.where(left_tail, -mu, (mu - width).clamp_min(0.0))
    # For standardized tail boundary a >= 0 choose alpha satisfying
    # alpha - a = 1/alpha. The physical exponential scale sigma/alpha is
    # computed without squaring a or dividing distance by a tiny sigma.
    tail_scale = sigma * (
        sigma / (0.5 * distance + torch.hypot(0.5 * distance, sigma))
    )
    # Guard representational underflow only, not a belief variance floor. Keep
    # subnormal scales: finfo.tiny alone would unnecessarily widen small tails.
    finfo = torch.finfo(mu.dtype)
    tail_scale = tail_scale.clamp_min(finfo.tiny * finfo.eps)
    exponential_mass = -torch.expm1(-width / tail_scale)
    pending = torch.ones(shape, device=mu.device, dtype=torch.bool)

    while True:
        uniforms = torch.rand(
            (2, *shape), device=mu.device, dtype=mu.dtype, generator=generator
        )
        normal = torch.randn(
            shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        offset = -tail_scale * torch.log1p(-uniforms[0] * exponential_mass)
        tail_proposal = torch.where(left_tail, offset, width - offset)
        proposal = torch.where(
            tail,
            tail_proposal,
            torch.where(uniform, width * uniforms[0], mu + sigma * normal),
        )
        # Envelope acceptance ratios, with a zero log ratio for normal draws.
        log_acceptance = torch.where(
            tail,
            -0.5 * (offset / sigma - tail_scale / sigma).square(),
            torch.where(uniform, -0.5 * ((proposal - mu) / sigma).square(), 0.0),
        )
        accepted = (
            pending
            & (proposal >= 0.0)
            & (proposal <= width)
            & (uniforms[1].log() <= log_acceptance)
        )
        samples = torch.where(accepted, proposal, samples)
        pending = pending & ~accepted
        if not bool(pending.any()):
            return samples


__all__ = ["ResponsivenessBelief", "ResponsivenessBeliefUpdate"]
