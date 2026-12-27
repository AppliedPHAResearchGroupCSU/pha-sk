"""
Potential Hessian Ascent on the solid cube, run to completion.

Jekel-Sandhu-Shi, arXiv:2408.02360, Algorithm 1:

    beta <- 10/eps
    eta  <- Theta(e^-beta^2)
    K    <- ceil(q*(beta) / eta)
    obj(t, sigma) <- beta * sigma^T A sigma - V_beta(t, sigma)
    sigma_0 <- (0, ..., 0)
    for k in 0..K-1:
        Q_k <- smoothed projector to top part of spectrum of grad^2 obj(k*eta, sigma_k)
        u_k ~ N(0, Q_k^2)
        sigma_{k+1} <- sigma_k + eta^(1/2) u_k
    return sigma_K rounded to {+-1}^n

Four things define the outer algorithm, as opposed to the inner step:

  1. It starts at the **origin** and builds the solution outward, rather than
     at a random interior point.
  2. The clock **advances**: the iterates are supposed to track an SDE in `t`.
  3. Many small steps on a schedule.
  4. **No gradient step at all.** PHA navigates by curvature precisely because
     the gradient vanishes along the path it wants to follow.

Radius schedule
---------------
Increments are drawn orthogonal to the current iterate and normalized to
||u|| = sqrt(n), so by Pythagoras

    ||sigma_{k+1}||^2 = ||sigma_k||^2 + eta * n   =>   ||sigma_k||^2 = k * eta * n

exactly. After K = q*/eta steps the iterate sits at ||sigma_K||^2 = q* * n, which
is the radius the algorithm is supposed to reach. This replaces the paper's
`2*beta*b_tilde*n^delta` normalisation of Q^2 with something that makes the
schedule exact and is checkable -- `test_pure_pha.py` asserts it every step.

Scope
-----
The theorem is an asymptotic PTAS with beta = 10/eps and eta = Theta(e^-beta^2),
which is astronomically small. The defaults here are practical values, so this
is the algorithm's *shape* at usable cost, not the parameter regime the proof
covers. The SK validation in the tests is what tells us the shape works.

How far outside that regime we are is worth stating in numbers, because it is
the reason for most of the gap between what this reaches and what the theorem
promises: Theorem 6.12 assumes n^(1/90) * eta >= 1 alongside line 3's
eta = Theta(e^-beta^2), which together need n ~ 1e352 at beta = 3, and Theorem
4.1's error terms are O(n^-delta) with delta <= 1/17, so they are O(1) at n in
the hundreds. The paper reports no numerical experiments, so there is no
published figure to reproduce.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch

from pha.objectives import Objective
from pha.potential import Potential, RelaxedBinaryEntropy
from pha.engine import PHAEngine, barrier_stats  # noqa: F401  (barrier_stats re-exported)
from pha.hessian import LANCZOS_GAP_TOLERANCE




@dataclass
class PHATrace:
    """Per-step record. `radius_error` is the integrity check, not decoration."""

    step: list[int] = field(default_factory=list)
    clock: list[float] = field(default_factory=list)
    energy_density: list[float] = field(default_factory=list)
    radius_sq: list[float] = field(default_factory=list)
    radius_error: list[float] = field(default_factory=list)
    lambda_max: list[float] = field(default_factory=list)
    filter_effective_rank: list[float] = field(default_factory=list)
    #: Hessian-vector products the step's Lanczos spent (0 on the dense path),
    #: and whether the Ritz pairs its filter weights converged (always on the
    #: dense path).
    #: `filter_effective_rank` and `lambda_max` come from the Ritz values and
    #: read the same whether or not it did, so these are the only record of it.
    lanczos_iterations: list[int] = field(default_factory=list)
    lanczos_converged: list[bool] = field(default_factory=list)

    def max_radius_error(self) -> float:
        return max(self.radius_error) if self.radius_error else 0.0


@dataclass
class PHAResult:
    sigma: torch.Tensor          # the relaxed iterate in the solid cube
    rounded: torch.Tensor        # sigma rounded to {+-1}^n
    energy_density: float        # H(rounded) / n
    relaxed_energy_density: float
    steps: int
    trace: PHATrace


class PurePHA:
    """Algorithm 1, run to completion. Not an optimizer step -- a whole ascent."""

    #: Above this dimension, default to the matrix-free path. A dense modified
    #: Hessian costs O(dim^2) memory and O(dim^3) per step.
    DENSE_DIM_LIMIT = 512

    def __init__(
        self,
        objective: Objective,
        beta: float = 1.0,
        eta: float = 0.01,
        q_star: float = 1.0,
        potential: Potential | None = None,
        target_rank: float = 4.0,
        seed: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        matrix_free: bool | None = None,
        krylov_rank: int | None = None,
        lanczos_iters: int | None = None,
        renormalize: bool = False,
        use_resolvent: bool = False,
        select_sign: bool = False,
        eigensolver: str = "converged",
        lanczos_tolerance: float = LANCZOS_GAP_TOLERANCE,
        increment: str = "spectral",
        dense_dtype: torch.dtype | None = None,
        record_spectrum: bool = False,
    ):
        if not 0 < eta <= q_star:
            raise ValueError(f"need 0 < eta <= q_star, got eta={eta}, q_star={q_star}")

        self.objective = objective
        self.beta = beta
        self.eta = eta
        self.q_star = q_star
        self.potential = potential if potential is not None else RelaxedBinaryEntropy()
        self.target_rank = target_rank
        self.dtype = dtype

        # Dense is exact and cheaper while the problem is small; past a few
        # hundred dimensions an O(dim^3) eigendecomposition every step stops
        # being viable, and past a few thousand the matrix does not fit at all.
        self.matrix_free = (objective.dim > self.DENSE_DIM_LIMIT
                            if matrix_free is None else matrix_free)
        self.krylov_rank = (krylov_rank if krylov_rank is not None
                            else max(int(4 * target_rank), 16))
        #: The matrix-free eigensolver (see PHAEngine). With the default
        #: "converged" Lanczos stops once every Ritz pair the filter weights has
        #: converged -- the top pair at target_rank 1 -- and `lanczos_iters` is
        #: the cap (default LANCZOS_CONVERGED_CAP); "fixed" spends exactly
        #: `lanczos_iters` (default 64) from a random vector.
        self.eigensolver = eigensolver
        self.lanczos_iters = lanczos_iters
        # Measured on SK at n=200, beta=3, K=120, target_rank 1, 3 seeds, as a
        # percentage of the asymptotic Parisi ground state:
        #
        #     renormalise  resolvent  select_sign   energy
        #     -----------  ---------  -----------   ------
        #        off          off        off         84.1%
        #        on           off        off         84.3%
        #        on           on         off         59.1%
        #        off          off        on          88.8%
        #        on           off        on          89.6%
        #        on           on         on          81.1%
        #
        # The renormalisation is free-to-slightly-positive, which is what the
        # theory predicts: it enforces 2 beta^2 tr(D^-2) = 1, an identity that
        # holds automatically once the potential is the real Parisi one, so the
        # correction it applies should be small. (It was measured as harmful
        # against the old surrogate potential, which did not satisfy the
        # identity and so got rewritten rather than nudged.)
        #
        # The resolvent filter costs 25 points, and the reason is the size of
        # n rather than a defect in Theorem 4.1. Every error term there is
        # O(n^-delta) with delta <= 1/17, and n^-delta = 0.73 at n = 200 --
        # the corrections are the same order as the quantity they correct.
        # Reaching n^delta = 10, where the theorem starts to say something
        # quantitative, needs n ~ 1e17. The filter it prescribes passes an
        # effective rank of 25.6 at n = 200 against the 1 that actually works
        # here, so at simulable n it is close to isotropic noise.
        #
        # Both therefore default OFF: faithful to the paper, and outside the
        # regime where fidelity buys anything.
        # Theorem 4.1 states a~ and b~ *for diagonal matrices D >= 0 with
        # 2 beta^2 tr(D^-2) = 1* -- the Section 5 renormalisation is a
        # hypothesis of the theorem, not an independent knob. Asking for the
        # resolvent filter without it evaluates a~/b~ outside their domain of
        # definition, so the two are coupled here rather than left orthogonal.
        self.renormalize = renormalize or use_resolvent
        self.use_resolvent = use_resolvent
        #: Deviation from Algorithm 2 line 10, which draws u_k ~ N(0, Q_k^2)
        #: with no sign choice. Off by default so `PurePHA` stays faithful.
        #: See `step` for the measurement that motivates it.
        self.select_sign = select_sign
        if self.matrix_free and target_rank >= min(self.krylov_rank, objective.dim):
            raise ValueError(
                f"target_rank ({target_rank}) must be below krylov_rank "
                f"({self.krylov_rank}) for the matrix-free path"
            )
        self.device = device or torch.device("cpu")
        self.steps = math.ceil(q_star / eta)
        self.generator = (
            torch.Generator(device=self.device).manual_seed(seed)
            if seed is not None else None
        )
        self.engine = PHAEngine(beta=beta, potential=self.potential, target_rank=target_rank,
                                generator=self.generator, matrix_free=self.matrix_free,
                                krylov_rank=self.krylov_rank, lanczos_iters=lanczos_iters,
                                renormalize=self.renormalize, use_resolvent=use_resolvent,
                                select_sign=select_sign, device=self.device, dtype=dtype,
                                eigensolver=eigensolver, lanczos_tolerance=lanczos_tolerance,
                                increment=increment, dense_dtype=dense_dtype,
                                record_spectrum=record_spectrum)

    def entropy_diagonal(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """`Lambda''(t, sigma)`, renormalised per Section 5 unless disabled."""
        return self.engine.barrier(t, sigma)

    def modified_hessian(self, t: float, sigma: torch.Tensor) -> torch.Tensor:
        """grad^2 obj(t, sigma) = beta * grad^2 H - diag(V''(t, sigma)). Dense."""
        return self.engine.modified_hessian(self.objective, t, sigma)

    def modified_hessian_operator(self, t: float, sigma: torch.Tensor):
        """The same operator as `modified_hessian`, as `v -> H @ v`."""
        hamiltonian = self.objective.hessian_operator(sigma)
        entropy_diag = self.engine.barrier(t, sigma)
        return lambda v: self.beta * hamiltonian(v) - entropy_diag * v

    def shifted_hessian_operator(self, t: float, sigma: torch.Tensor):
        """The modified Hessian with the barrier's mean removed, and that mean.
        See PHAEngine.shifted_operator."""
        return self.engine.shifted_operator(self.objective, t, sigma)

    def round(self, sigma: torch.Tensor) -> torch.Tensor:
        """Randomized rounding to {+-1}^n, as in Algorithm 2 lines 13-15.

        z_i ~ 2 * Bernoulli((1 + trunc(sigma_i)) / 2) - 1, so a coordinate at
        +0.8 lands on +1 with probability 0.9. Unbiased: E[z_i] = trunc(sigma_i).
        """
        p = (1.0 + torch.clamp(sigma, -1.0, 1.0)) / 2.0
        draws = torch.rand(sigma.shape, device=sigma.device, dtype=sigma.dtype,
                           generator=self.generator)
        return torch.where(draws < p,
                           torch.ones_like(sigma), -torch.ones_like(sigma))

    def step(self, k: int, sigma: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """One iteration of Algorithm 1 from iterate `sigma` at index `k`.

        Split out of `run` so the same loop can be driven externally -- the
        experiment scripts interleave checkpoints and probes between steps.
        """
        n = self.objective.dim
        # Clock runs t = (k+1)*eta so it is strictly positive on the first step;
        # at sigma = 0 the potential is a uniform shift anyway, which leaves the
        # eigenvectors -- and hence the first step -- exactly Subag's.
        t = (k + 1) * self.eta

        u, diagnostics = self.engine.direction(self.objective, sigma, t,
                                               normalize_to=math.sqrt(n))
        increment = math.sqrt(self.eta) * u
        increment = self.engine.choose_sign(self.objective, sigma, increment, diagnostics)
        return sigma + increment, diagnostics

    def initial_iterate(self) -> torch.Tensor:
        """sigma_0 = 0 -- Algorithm 1 builds the solution outward from the origin."""
        return torch.zeros(self.objective.dim, device=self.device, dtype=self.dtype)

    def run(self, record: bool = True,
            on_step: Callable[[int, torch.Tensor], None] | None = None) -> PHAResult:
        """`on_step(k, sigma_{k+1})` fires after every increment, for probes
        that need the iterate itself (e.g. the Hessian spectrum along the path)."""
        n = self.objective.dim
        sigma = self.initial_iterate()
        trace = PHATrace()

        for k in range(self.steps):
            sigma, diagnostics = self.step(k, sigma)
            if on_step is not None:
                on_step(k, sigma)

            if record:
                radius_sq = sigma.dot(sigma).item()
                expected = (k + 1) * self.eta * n
                trace.step.append(k)
                trace.clock.append(diagnostics["clock"])
                trace.energy_density.append(self.objective.value(sigma) / n)
                trace.radius_sq.append(radius_sq)
                trace.radius_error.append(abs(radius_sq - expected) / max(expected, 1e-12))
                trace.lambda_max.append(diagnostics["lambda_max"])
                trace.filter_effective_rank.append(diagnostics["filter_effective_rank"])
                trace.lanczos_iterations.append(diagnostics.get("lanczos_iterations", 0))
                trace.lanczos_converged.append(diagnostics.get("lanczos_converged", True))

        rounded = self.round(sigma)
        return PHAResult(
            sigma=sigma,
            rounded=rounded,
            energy_density=self.objective.value(rounded) / n,
            relaxed_energy_density=self.objective.value(sigma) / n,
            steps=self.steps,
            trace=trace,
        )
