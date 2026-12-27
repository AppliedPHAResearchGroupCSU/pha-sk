"""
The PHA direction: modified Hessian, barrier, filter and sign rule.

`pha.pure` owns the outer algorithm -- the radius schedule and the advancing
clock -- and asks this module for the direction of each step.

A step picks the top of the modified Hessian

    beta * Hess H(sigma) - diag(Lambda''(t, sigma))

where H is the objective being *ascended*, Lambda'' the
potential's barrier at clock t, and sigma the point in the potential's own
(cube) units. The direction is projected off sigma and filtered to an effective
rank; the caller scales it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import torch

from pha.hessian import LANCZOS_GAP_TOLERANCE
from pha.spectral import spectral_increment
from pha.tap import renormalize as renormalize_barrier
from pha.tap import resolvent_center_width

#: How the matrix-free path finds the top of the spectrum; see `PHAEngine`.
EIGENSOLVERS = ("converged", "fixed")
INCREMENTS = ("spectral", "random")


def barrier_stats(curvature: torch.Tensor, diagnostics: dict) -> dict:
    """How much the entropic barrier Lambda''(t, sigma_i) can steer this step.

    The step moves along the top eigenvectors of beta * Hess(H) - diag(Lambda'').
    A constant diagonal moves every eigenvalue equally and leaves every
    eigenvector alone -- the matrix-free path subtracts the mean for exactly
    that reason -- so only the *spread* of Lambda'' across coordinates can
    change the direction PHA takes. `barrier_spread_ratio` compares that spread
    with the width of the top of the modified spectrum the filter chooses from:
    near zero, beta's potential is a uniform shift and the step is the loss
    Hessian's; order one or more, the barrier is choosing the direction.
    """
    width = diagnostics.get("lambda_max", float("nan")) - diagnostics.get("lambda_min", float("nan"))
    std = curvature.std().item() if curvature.numel() > 1 else 0.0
    return {
        "barrier_mean": curvature.mean().item(),
        "barrier_std": std,
        "barrier_min": curvature.min().item(),
        "barrier_max": curvature.max().item(),
        "barrier_spread_ratio": std / width if width > 0 else float("nan"),
    }


@dataclass
class PHAEngine:
    """Everything that turns (objective, point, clock) into a PHA direction.

    `objective` must offer `dim`, `value`, `hessian` (dense path) and
    `hessian_operator` (matrix-free path); see `pha.objectives.Objective`.

    `eigensolver` says how the matrix-free path finds the top of the spectrum:

      "converged" (the default) runs Lanczos until every Ritz pair the step's
          filter weights has converged -- each residual within
          `lanczos_tolerance` of the gaps to its neighbours, see
          pha.hessian._lanczos_ritz. At target_rank 1 that is the top pair;
          above it, every kept pair whose amplitude in the step is at least
          `lanczos_tolerance` of the largest, since the filter mixes them and
          solves its width from all of them. `lanczos_iters` is the cap
          (default LANCZOS_CONVERGED_CAP), and the run starts from the
          previous step's top Ritz vector (`last_ritz_vector`).
      "fixed" runs exactly `lanczos_iters` iterations (default max(4k, 40),
          64 at krylov_rank 16) from a random vector. It is kept for
          comparison. Once spins reach the wall it is
          wrong: the barrier stretches the modified spectrum to ~1e3-1e4 over
          top gaps of 0.01-0.5, and 64 iterations return a mixture of a dozen
          eigenvectors, 0.5-1.5 below lambda_1.

    The warm start is cheap insurance rather than the fix. Its random-number
    draws match a cold start's, so the stream stays paired with "fixed" runs.
    Along an exact-eigenvector SK trajectory (the dense path, n = 1,600,
    beta = 20) consecutive top eigenvectors overlapped only 0.08-0.37 at six of
    seven points sampled from step 40 on -- a step drives its own direction's
    spins toward the wall, so the next top lies elsewhere -- and over 24 states
    the warm start reached overlap 0.99 in 184 iterations against 192 cold, and
    the stopping rule in 262 against 283. It pays where the top direction
    persists, early in the schedule (16-56 iterations against 52-72 at steps 8,
    16 and 24). What fixes the step is running to convergence.

    With `use_resolvent`, "converged" takes the dense path whenever the
    dimension is at most RESOLVENT_DENSE_LIMIT, whatever `matrix_free` says.
    Theorem 4.1's filter spans ~40-60 directions at simulable n and the
    matrix-free path keeps `krylov_rank` (16) Ritz pairs, so it silently
    truncated the filter the theorem is about. Above the limit it still
    truncates to `krylov_rank` pairs, every one the window weights converged;
    raise `krylov_rank` there to keep more of the window.
    """

    #: Largest dimension at which the resolvent filter goes dense: one eigh of a
    #: 2,048-square matrix is ~0.6 s on a laptop CPU, the dense SK Hessian is
    #: stored anyway.
    RESOLVENT_DENSE_LIMIT: ClassVar[int] = 2048

    beta: float
    potential: object
    target_rank: float
    generator: torch.Generator | None = None
    matrix_free: bool = False
    krylov_rank: int | None = None
    lanczos_iters: int | None = None
    renormalize: bool = False
    use_resolvent: bool = False
    select_sign: bool = False
    device: torch.device | None = None
    dtype: torch.dtype = torch.float64
    eigensolver: str = "converged"
    lanczos_tolerance: float = LANCZOS_GAP_TOLERANCE
    #: "converged" only: start Lanczos from `last_ritz_vector`. False runs the
    #: converged eigensolver from a random vector every step -- the control for
    #: what the warm start buys, and the way around its blind spot (see
    #: pha.hessian._lanczos_ritz) on an operator where it could bite.
    warm_start: bool = True
    #: "random" replaces the top-of-spectrum direction with an isotropic one,
    #: projected off sigma and scaled like the real one -- the control for whether
    #: the Hessian picks a better step than chance. It spends no Hessian-vector
    #: product; the radius schedule, clock and sign choice are unchanged.
    increment: str = "spectral"
    #: Dense path only: build and diagonalise the modified Hessian in this dtype
    #: (the barrier too, from sigma cast up) instead of sigma's. A float32 iterate
    #: against a barrier of ~1/t leaves the landscape below float32 round-off
    #: (see `spectral_increment`'s `spectrum_shift`); float64 keeps it. The
    #: direction comes back in sigma's dtype. None: sigma's own, as before.
    dense_dtype: torch.dtype | None = None
    #: Put the eigenvalues each step computed in `diagnostics["eigenvalues"]`
    #: (see `spectral_increment`): the whole spectrum dense, the top Ritz values
    #: matrix-free. Off: nothing is kept.
    record_spectrum: bool = False
    #: The top Ritz vector of the last matrix-free step; "converged" starts the
    #: next step's Lanczos from it. Set it to None to start the next one cold.
    last_ritz_vector: torch.Tensor | None = field(default=None, init=False, repr=False,
                                                  compare=False)

    def __post_init__(self):
        if self.eigensolver not in EIGENSOLVERS:
            raise ValueError(f"eigensolver must be one of {EIGENSOLVERS}, got {self.eigensolver!r}")
        if self.increment not in INCREMENTS:
            raise ValueError(f"increment must be one of {INCREMENTS}, got {self.increment!r}")

    @property
    def converges(self) -> bool:
        return self.eigensolver == "converged"

    def uses_matrix_free(self, dim: int) -> bool:
        """Whether a step at this dimension takes the matrix-free path."""
        return self.matrix_free and not (self.converges and self.use_resolvent
                                         and dim <= self.RESOLVENT_DENSE_LIMIT)

    def lanczos_start(self, dim: int, device: torch.device) -> torch.Tensor | None:
        """The Lanczos start for the next matrix-free step, or None to start cold.

        A vector from a problem of another size or on another device is no
        guess at all here -- the engine was reused on a different objective --
        so it is dropped rather than coerced.
        """
        previous = self.last_ritz_vector
        if not (self.converges and self.warm_start) or previous is None:
            return None
        device = torch.device(device)
        same_device = (previous.device.type == device.type
                       and None in (previous.device.index, device.index)
                       or previous.device == device)
        if previous.numel() != dim or not same_device:
            self.last_ritz_vector = None
            return None
        return previous

    def barrier(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """Lambda''(t, sigma), renormalised per Section 5 if asked."""
        curvature = self.potential.second_derivative(t, sigma)
        if self.renormalize or self.use_resolvent:
            curvature, _ = renormalize_barrier(curvature, self.beta)
        return curvature

    def modified_hessian(self, objective, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """Dense beta * Hess H - diag(Lambda'')."""
        return self.beta * objective.hessian(sigma) - torch.diag(self.barrier(t, sigma))

    def shifted_operator(self, objective, t: float, sigma: torch.Tensor):
        """The modified Hessian as v -> Mv with the barrier's mean removed.

        The barrier is ~1/t early in the schedule and can dwarf the landscape
        curvature by four orders of magnitude; in float32 that buries the signal
        under round-off and Lanczos builds its basis out of noise. Removing a
        constant from the diagonal moves every eigenvalue by that constant and
        no eigenvector, so this is a change of origin, not an approximation.
        """
        curvature = self.barrier(t, sigma)
        hamiltonian = objective.hessian_operator(sigma)
        shift = float(curvature.mean())
        return (lambda v: self.beta * hamiltonian(v) - curvature * v + shift * v), shift, curvature

    def direction(self, objective, sigma: torch.Tensor, t: float,
                  normalize_to: float | None = None) -> tuple[torch.Tensor, dict]:
        """The filtered top-of-spectrum direction at sigma, orthogonal to sigma.

        Returns (u, diagnostics). u has norm `normalize_to` (unit if None);
        its sign is the filter's, not yet chosen -- see `choose_sign`.
        """
        n = objective.dim
        scale = normalize_to if normalize_to is not None else 1.0
        if self.increment == "random":
            return self._random_direction(sigma, t, scale)
        if self.uses_matrix_free(n):
            operator, shift, curvature = self.shifted_operator(objective, t, sigma)
            device = self.device if self.device is not None else sigma.device
            u, diagnostics = spectral_increment(
                operator, orthogonal_to=sigma, target_rank=self.target_rank,
                generator=self.generator, normalize_to=scale, dim=n,
                krylov_rank=self.krylov_rank, lanczos_iters=self.lanczos_iters,
                device=device,
                dtype=sigma.dtype, spectrum_shift=shift,
                resolvent=(resolvent_center_width(curvature, self.beta, n)
                           if self.use_resolvent else None),
                lanczos_start=self.lanczos_start(n, device),
                lanczos_tolerance=self.lanczos_tolerance if self.converges else None,
                return_spectrum=self.record_spectrum)
            # A copy, not the column: a view would keep the whole lifted Ritz
            # basis (dim x k, or dim x m in the fixed mode) alive between steps.
            self.last_ritz_vector = diagnostics.pop("top_ritz_vector").detach().clone()
        else:
            wide = (sigma if self.dense_dtype in (None, sigma.dtype)
                    else sigma.to(self.dense_dtype))
            curvature = self.barrier(t, wide)
            # modified_hessian, with the barrier already evaluated above
            hessian = self.beta * objective.hessian(sigma).to(wide.dtype) - torch.diag(curvature)
            u, diagnostics = spectral_increment(
                hessian, orthogonal_to=wide,
                target_rank=self.target_rank, generator=self.generator,
                normalize_to=scale,
                resolvent=(resolvent_center_width(curvature, self.beta, n)
                           if self.use_resolvent else None),
                return_spectrum=self.record_spectrum)
            u = u.to(sigma.dtype)
        diagnostics["clock"] = t
        diagnostics.update(barrier_stats(curvature, diagnostics))
        return u, diagnostics

    def _random_direction(self, sigma: torch.Tensor, t: float,
                          scale: float) -> tuple[torch.Tensor, dict]:
        """An isotropic direction with the real step's projection and norm.

        The spectral path projects its draw off sigma (Pi_perp) and rescales it,
        so this does the same to a Gaussian; whatever the spectral step gains
        over it is what the Hessian bought. The spectrum fields are NaN because
        none was computed.
        """
        u = torch.randn(sigma.numel(), generator=self.generator,
                        device=sigma.device, dtype=sigma.dtype)
        norm = sigma.norm()
        if norm > 1e-12:
            direction = sigma / norm
            u = u - torch.dot(u, direction) * direction
        u = u * (scale / u.norm())
        nan = float("nan")
        return u, {"increment": "random", "clock": t, "lambda_min": nan, "lambda_max": nan,
                   "filter_width": nan, "filter_effective_rank": nan,
                   "spectrum_is_truncated": False}

    def choose_sign(self, objective, sigma: torch.Tensor,
                    increment: torch.Tensor, diagnostics: dict) -> torch.Tensor:
        """Keep the better of +-increment by the objective (one extra evaluation).

        Algorithm 2 draws the sign at random. On SK the first-order term that
        sign controls is a mean-zero walk worth ~1% of the energy; keeping the
        better sign turns it into gain. Off unless `select_sign`.
        """
        if not self.select_sign:
            return increment
        forward = objective.value(sigma + increment)
        backward = objective.value(sigma - increment)
        flipped = backward > forward
        diagnostics["sign_flipped"] = bool(flipped)
        return -increment if flipped else increment
