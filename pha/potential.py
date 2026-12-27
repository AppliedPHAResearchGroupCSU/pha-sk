"""
The instance-independent potential subtracted from the objective in PHA.

Jekel-Sandhu-Shi (arXiv:2408.02360), Definition 3.1:

    V_beta(t, sigma) = sum_i Lambda_gamma(t, sigma_i)  +  beta^2 n * int_t^1 F_mu(s) s ds

where `Lambda_gamma` is a regularized Fenchel-Legendre conjugate (in space) of
the solution to the Parisi PDE. Two things follow from that definition and both
matter here:

  * The second term depends only on `t`, so it contributes nothing to the
    Hessian and is omitted entirely.
  * The exact `Lambda_gamma` needs the Parisi measure. `ParisiPotential` gets
    it from the solver in `parisi.py`. Use this one.

`RelaxedBinaryEntropy` is the retired surrogate of departure D12, kept as the
control for that row. It is *not* the potential the theorem is about -- see
`ParisiPotential` for how it differs.
"""

from __future__ import annotations

from typing import Protocol

import math

import numpy as np
import torch


class Potential(Protocol):
    """Per-coordinate potential; only its second derivative enters the Hessian."""

    def second_derivative(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """Diagonal of grad^2 V at `sigma` and clock `t`, shape == sigma.shape."""
        ...


class RelaxedBinaryEntropy:
    """Lambda''(t, y) = 1 / (t * (1 - y^2)).

    Binary entropy h(y) has h''(y) = -1/(1 - y^2), so this is -h''/t: a barrier
    that diverges as a coordinate approaches a corner of the cube, scaled by the
    clock.

    The 1/t factor is the annealing schedule and it runs in the direction the
    algorithm needs. Early (t small) the barrier is enormous, which holds the
    iterate near the origin where PHA starts. Late (t -> 1) it relaxes and the
    Hamiltonian's own curvature dominates, letting coordinates run out toward
    the corners before rounding.

    At sigma = 0 the barrier is uniform, `(1/t) * I`, so it shifts the whole
    spectrum without touching the eigenvectors -- which is why the divergence at
    t -> 0 is harmless: the first step is exactly Subag's, following the top
    eigenvector of the Hamiltonian's Hessian.
    """

    def __init__(self, epsilon: float = 1e-6, max_curvature: float = 1e8):
        self.epsilon = epsilon
        self.max_curvature = max_curvature

    def second_derivative(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        if t <= 0.0:
            raise ValueError(
                f"clock must be positive (got t={t}); PHA runs t = (k+1)*eta, "
                "never t = 0"
            )
        y = torch.clamp(sigma, -1.0 + self.epsilon, 1.0 - self.epsilon)
        return torch.clamp(1.0 / (t * (1.0 - y ** 2)), max=self.max_curvature)


def scaled_gamma(beta: float, edge: float = 2.0 * math.sqrt(2.0), margin: float = 100.0) -> float:
    """gamma for which the barrier can always out-curve the landscape.

    Lambda'' = 1 / (d_xx Phi + gamma) is at most 1/gamma, while the landscape
    term in the step is beta * (Hessian edge), 2*sqrt(2)*beta on SK. With a fixed gamma = 1e-3 the cap is 1000 whatever beta
    is, and the barrier stops holding coordinates in the cube long before the
    two meet at beta ~ 350. At beta = 50 the cap is 7 times the landscape and
    PHA's rounded SK energy, with sign selection and renormalisation, is about
    2.5% lower than with this gamma (13 instances of 13, n = 200 to 1000); at
    beta = 10, 35 times, the two agree. The paper never meets this -- it takes
    gamma = eta^(1/8) with eta ~ e^(-beta^2) -- so this keeps 1/gamma `margin`
    times the landscape.
    """
    return 1.0 / (margin * beta * edge)


#: The fixed floor of the paper's common protocol.
FIXED_GAMMA = 1e-3


def default_gamma(beta: float) -> float:
    """The floor a potential gets when none is named.

    `FIXED_GAMMA`, tightened to `scaled_gamma(beta)` wherever that is smaller,
    which is from beta ~ 3.5. Never softer than the fixed floor, so nothing
    changes below that beta; above it the cap 1/gamma stays 100 times the
    landscape instead of falling toward it.
    """
    return min(FIXED_GAMMA, scaled_gamma(beta))


def resolve_gamma(gamma: float | str, beta: float) -> float:
    """A gamma setting as a number: "auto" is `default_gamma`, "scaled" is
    `scaled_gamma`, anything else is the number itself."""
    if gamma == "auto":
        return default_gamma(beta)
    if gamma == "scaled":
        return scaled_gamma(beta)
    return float(gamma)


class ParisiPotential:
    """The potential of Definition 3.1, from an actual Parisi PDE solve.

    Proposition 2.7 gives the second derivative without any numerical Legendre
    transform:

        d_yy Lambda_gamma(t, y) = 1 / ( d_xx Phi(t, x) + gamma )
          where x solves  d_x Phi(t, x) + gamma * x = y

    The map `x -> d_x Phi(t,x) + gamma x` is strictly increasing, so it inverts
    by interpolation on the stored grid.

    The surrogate is not the replica-symmetric limit. `1/(t(1-y^2))` is the *terminal
    condition* `d_yy Lambda(1,y) = 1/(1-y^2)` divided by `t`, and that `1/t`
    has no counterpart in the paper. The true RS limit (mu a single atom) is
    `1/(1-y^2)` with no time dependence at all.

    The difference is not cosmetic. Writing `v = 1/Lambda''`, at beta = 3:

        y      surrogate t=0   true t=0    surrogate t=0.5   true t=0.5
        0.0        0.000        0.2357          0.500          0.3753
        0.8        0.000        0.1004          0.180          0.1535

    A surrogate that vanishes at t=0 freezes the algorithm at the start of the
    schedule, and the true `Lambda''` is bounded (Prop 2.11: between 1/(1+gamma)
    and 1/gamma) where the surrogate diverges.

    `gamma` left as None is `default_gamma(beta)`.
    """

    def __init__(self, beta: float, gamma: float | None = None,
                 pieces: int = 64, substeps: int = 4, iterations: int = 200,
                 y_window: float | None = 4.0):
        from pha.parisi import cached_solution, windowed_solution
        gamma = default_gamma(beta) if gamma is None else float(gamma)
        self.beta, self.gamma = beta, gamma
        # Only the columns the lookup can reach (|y| <= y_window), unless asked
        # for the full grid; see windowed_solution.
        self.solution = (windowed_solution(beta, y_window=y_window, gamma=gamma, pieces=pieces,
                                           substeps=substeps, iterations=iterations)
                         if y_window is not None else
                         cached_solution(beta, pieces=pieces, substeps=substeps,
                                         iterations=iterations))
        self.q_star = self.solution.q_star
        solved = self.solution
        # y = d_x Phi + gamma x, increasing in x on every slice; and the value
        # Lambda'' takes at each grid point. Inverting y -> x and reading the
        # curvature there is one interpolation in y, since both are linear in
        # the same grid cell.
        self._y = solved.dx_phi + gamma * solved.x[None, :]
        self._curvature = solved.dxx_phi
        self._tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _table(self, device, dtype):
        """The lookup tables on `device`, built once per device and dtype."""
        key = (str(device), dtype)
        if key not in self._tables:
            self._tables[key] = (torch.as_tensor(self._y, dtype=dtype, device=device),
                                 torch.as_tensor(self._curvature, dtype=dtype, device=device))
        return self._tables[key]

    def second_derivative(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """Lambda''(t, sigma), computed on sigma's own device.

        `torch.searchsorted` inverts the monotone map without leaving the
        device, so a step forces no GPU sync.
        """
        solved = self.solution
        # Nearest stored time slice; the grid is fine enough that interpolating
        # in t buys nothing next to the cost of the Hessian-vector products.
        index = int(np.argmin(np.abs(solved.t - min(max(t, 0.0), 1.0))))
        y_table, curvature_table = self._table(sigma.device, sigma.dtype)
        y_of_x, curvature = y_table[index], curvature_table[index]
        y = sigma.detach().reshape(-1)
        right = torch.searchsorted(y_of_x, y.contiguous()).clamp(1, len(y_of_x) - 1)
        y0, y1 = y_of_x[right - 1], y_of_x[right]
        weight = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0)   # clamp: np.interp holds the end values
        value = curvature[right - 1] + weight * (curvature[right] - curvature[right - 1])
        return (1.0 / torch.clamp(value + self.gamma, min=self.gamma)).reshape(sigma.shape)


def self_consistency(potential: Potential, beta: float, t: float,
                     samples: int = 20000, steps: int = 400,
                     seed: int = 0) -> tuple[float, float]:
    """Check the two identities the algorithm's correctness rests on at time `t`.

    Returns `(2 beta^2 E[v^2], E[Y_t^2])`, which should be `(1, t)`.

    Section 2.5 makes the first the condition under which the top of the
    modified Hessian's spectrum sits at zero -- the entire reason `obj` stays
    approximately constant along the path, and the hypothesis Theorem 4.1 is
    stated under. Getting it wrong does not break the code; it quietly costs
    objective on every step, which is exactly the failure mode that is hard to
    notice and easy to mistake for the algorithm underperforming.

    `Y_t` is not Gaussian and must not be approximated as such -- it is the
    Auffinger-Chen diffusion `dY = sqrt(2) beta v(t, Y) dW` started at 0, whose
    quadratic variation is `E Y_t^2 = t` under fRSB. Sampling it from a normal
    of variance `t` gives a check that fails on a *correct* potential, which is
    worse than no check at all.
    """
    generator = torch.Generator().manual_seed(seed)
    y = torch.zeros(samples, dtype=torch.float64)
    dt = t / max(steps, 1)

    for step in range(steps):
        clock = max((step + 0.5) * dt, 1e-6)
        v = 1.0 / potential.second_derivative(clock, y)
        noise = torch.randn(samples, generator=generator, dtype=torch.float64)
        y = (y + (2 ** 0.5) * beta * v * noise * (dt ** 0.5)).clamp(-0.999, 0.999)

    v = 1.0 / potential.second_derivative(max(t, 1e-6), y)
    return float(2 * beta ** 2 * (v ** 2).mean()), float((y ** 2).mean())
