"""
Objectives PHA can ascend.

PHA maximizes `obj(t, sigma) = beta * H(sigma) - V(t, sigma)`. Everything it
needs from `H` is a value and a Hessian, so anything providing those can be
optimized -- but only the quadratic case carries the theorem.
"""

from __future__ import annotations

import math

from typing import Callable, Protocol

import torch


class Objective(Protocol):
    """A Hamiltonian to be *maximized*.

    `hessian` returns a dense matrix and is only usable while `dim` is small.
    `hessian_operator` returns `v -> H @ v` and is what scales; PHA only ever
    needs the top of the spectrum, which Lanczos recovers from products alone.
    """

    dim: int

    def value(self, sigma: torch.Tensor) -> float: ...
    def hessian(self, sigma: torch.Tensor) -> torch.Tensor: ...
    def hessian_operator(self, sigma: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]: ...


class SKObjective:
    """Sherrington-Kirkpatrick: H(sigma) = sigma^T A sigma, A_ij iid N(0, 1/n).

    This is the case Jekel-Sandhu-Shi actually prove, so it is the only place
    PHA can be validated against a known answer rather than against itself.

    Under this normalization E[H(sigma)H(sigma')] = n * R^2 where R is the
    overlap, i.e. xi(q) = q^2. The standard SK convention has xi(q) = q^2/2 and
    ground-state energy density P* = 0.7632 (Parisi), so H here is sqrt(2) times
    that field and

        max_sigma H(sigma) / n  ->  sqrt(2) * 0.7632  ~=  1.0793

    which is the number `pha.pure` is measured against.
    """

    #: Parisi ground-state energy density under this normalization.
    GROUND_STATE_DENSITY = 1.0793

    def __init__(self, n: int, seed: int | None = None,
                 device: torch.device | None = None,
                 dtype: torch.dtype = torch.float64):
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
        A = torch.randn(n, n, generator=generator, dtype=dtype) / (n ** 0.5)
        self.dim = n
        self.A = A.to(device) if device is not None else A
        # sigma^T A sigma == sigma^T A_sym sigma, and only the symmetric part
        # has a meaningful spectrum.
        self.A_sym = (self.A + self.A.T) / 2.0
        self._hessian = 2.0 * self.A_sym          # constant: H is quadratic

    def value(self, sigma: torch.Tensor) -> float:
        return torch.dot(sigma, self.A_sym @ sigma).item()

    def energy_density(self, sigma: torch.Tensor) -> float:
        """H(sigma) / n -- the quantity with a finite limit."""
        return self.value(sigma) / self.dim

    def hessian(self, sigma: torch.Tensor) -> torch.Tensor:
        return self._hessian

    def hessian_operator(self, sigma: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """H is constant for a quadratic, so this is just a matmul.

        Provided for interface parity -- at SK sizes the dense path is both
        exact and cheaper, and `pha.pure` will pick it.
        """
        return lambda v: self._hessian @ v

    # -- baselines, so "did PHA work?" has something to be answered against ---

    def random_energy_density(self, seed: int | None = None) -> float:
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        sigma = (torch.randint(0, 2, (self.dim,), generator=g,
                               dtype=self._hessian.dtype) * 2 - 1)
        return self.energy_density(sigma)

    def greedy_energy_density(self, seed: int | None = None,
                              restarts: int = 1,
                              max_flips_per_restart: int | None = None) -> float:
        """Steepest-ascent local search to a true local optimum, best of `restarts`.

        The honest baseline: if PHA cannot beat local search, the implementation
        is wrong. It has to actually reach a local optimum to be honest, though
        -- an earlier version capped the run at 100 flips regardless of n, which
        at n=800 meant it stopped after flipping an eighth of the spins and
        understated the baseline badly (0.558 vs the 0.90 it really reaches).

        Terminates only when no single flip improves H, which is the definition
        of the local optimum PHA is supposed to escape.
        """
        cap = max_flips_per_restart if max_flips_per_restart is not None else 20 * self.dim
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        diagonal = torch.diag(self.A_sym)
        best_density = float("-inf")

        for _ in range(restarts):
            sigma = (torch.randint(0, 2, (self.dim,), generator=g,
                                   dtype=self._hessian.dtype) * 2 - 1)
            for _ in range(cap):
                # Flipping i changes H by -4*sigma_i*(A_sym sigma)_i + 4*A_ii
                delta = -4.0 * sigma * (self.A_sym @ sigma) + 4.0 * diagonal
                best = int(torch.argmax(delta))
                if delta[best] <= 1e-12:
                    break                       # local optimum reached
                sigma[best] = -sigma[best]
            best_density = max(best_density, self.energy_density(sigma))

        return best_density
