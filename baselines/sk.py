"""
Baselines for the SK model: simulated annealing, greedy search and first-order
ascent on the cube relaxation.

Annealing and greedy search return energies of corners. The ascent methods
return a relaxed point in the solid cube, scored either by the common protocol
(`experiments.common.score`) or by `best_rounding`, the best of 16 draws.
"""

from __future__ import annotations

import math
import time

import torch

from pha.objectives import SKObjective

#: Learning rates searched per instance for Adam. Choosing the best on the score
#: itself is tuning on the test metric, which favours Adam.
ADAM_RATES = (0.003, 0.01, 0.03, 0.1)


def anneal_once(objective: SKObjective, seed: int, t_hi: float = 1.0, t_lo: float = 0.01,
                sweeps: int = 200) -> float:
    """One full anneal on a fixed geometric schedule; the final state's energy."""
    n, A = objective.dim, objective.A_sym
    generator = torch.Generator().manual_seed(seed)
    diagonal = torch.diagonal(A).clone()
    sigma = torch.randint(0, 2, (n,), generator=generator, dtype=A.dtype) * 2 - 1
    field = A @ sigma
    energy = float(sigma @ field)
    for sweep in range(sweeps):
        temperature = t_hi * (t_lo / t_hi) ** (sweep / max(sweeps - 1, 1))
        order = torch.randperm(n, generator=generator)
        draws = torch.rand(n, generator=generator)
        for position in range(n):
            i = int(order[position])
            delta = -4.0 * float(sigma[i]) * float(field[i]) + 4.0 * float(diagonal[i])
            if delta > 0 or float(draws[position]) < math.exp(delta / temperature):
                sigma[i] = -sigma[i]
                field += 2.0 * sigma[i] * A[:, i]
                energy += delta
    return abs(energy) / n


def anneal(objective: SKObjective, seconds: float, seed: int,
           t_hi: float = 1.0, t_lo: float = 0.01, sweeps: int = 200) -> float:
    """Metropolis single-spin-flip SA, restarting until the clock runs out.

    Flipping coordinate i changes `H = sigma^T A_sym sigma` by
    `-4 sigma_i f_i + 4 A_ii` where `f = A_sym @ sigma`, so the local field is
    maintained incrementally -- O(n) per flip rather than O(n^2). The energy is
    accumulated from the same exact increments and carries no drift; a test
    pins it against a fresh evaluation.
    """
    n = objective.dim
    generator = torch.Generator().manual_seed(seed)
    A = objective.A_sym
    diagonal = torch.diagonal(A).clone()
    best = -float("inf")
    deadline = time.time() + seconds

    while time.time() < deadline:
        sigma = (torch.randint(0, 2, (n,), generator=generator,
                               dtype=torch.float64) * 2 - 1)
        field = A @ sigma
        energy = float(sigma @ field)
        for sweep in range(sweeps):
            if time.time() > deadline:
                break
            temperature = t_hi * (t_lo / t_hi) ** (sweep / max(sweeps - 1, 1))
            order = torch.randperm(n, generator=generator)
            draws = torch.rand(n, generator=generator)
            for position in range(n):
                i = int(order[position])
                delta = -4.0 * float(sigma[i]) * float(field[i]) + 4.0 * float(diagonal[i])
                if delta > 0 or float(draws[position]) < math.exp(delta / temperature):
                    sigma[i] = -sigma[i]
                    field += 2.0 * sigma[i] * A[:, i]
                    energy += delta
            best = max(best, abs(energy) / n)
    return best


def greedy(objective: SKObjective, seconds: float, seed: int) -> float:
    """Steepest-ascent single flips with random restarts, same time budget.

    The clock is checked once per restart, not once per flip: the check inside
    the flip loop cost enough to starve the baseline of restarts.
    """
    best = -float("inf")
    deadline = time.time() + seconds
    restart = 0
    while time.time() < deadline:
        # One restart at a time, so the clock is honoured without paying a
        # syscall per flip. Each call runs to a true local optimum.
        best = max(best, abs(objective.greedy_energy_density(
            seed=seed * 100_000 + restart, restarts=1)))
        restart += 1
    return best


def best_rounding(objective: SKObjective, sigma: torch.Tensor,
                  generator: torch.Generator, draws: int = 16) -> float:
    """H/n of the best of `draws` randomised roundings of a relaxed point."""
    best = -float("inf")
    for _ in range(draws):
        p = (1.0 + torch.clamp(sigma, -1.0, 1.0)) / 2.0
        z = torch.where(torch.rand(sigma.shape, generator=generator, dtype=sigma.dtype) < p,
                        torch.ones_like(sigma), -torch.ones_like(sigma))
        best = max(best, abs(objective.value(z)) / objective.dim)
    return best


def random_start(objective: SKObjective, generator: torch.Generator) -> torch.Tensor:
    """Uniform in [-0.01, 0.01]^n."""
    return (torch.rand(objective.dim, generator=generator, dtype=objective.A_sym.dtype) - 0.5) * 0.02


def eigenvector_start(objective: SKObjective) -> torch.Tensor:
    """The top eigenvector of A_sym, scaled to a largest entry of 0.01."""
    top = torch.linalg.eigh(objective.A_sym).eigenvectors[:, -1]
    return top * (0.01 / float(top.abs().max()))


def gradient_ascent(objective: SKObjective, start: torch.Tensor, lr: float = 0.05,
                    max_iters: int = 10_000) -> torch.Tensor:
    """Projected gradient ascent on H over the solid cube, run to a fixed point."""
    A, sigma = objective.A_sym, start
    for _ in range(max_iters):
        nxt = torch.clamp(sigma + lr * 2.0 * (A @ sigma), -1.0, 1.0)
        if float((nxt - sigma).abs().max()) < 1e-9:
            return nxt
        sigma = nxt
    return sigma


def gradient_ascent_from_tiny(objective: SKObjective, start: torch.Tensor, lr: float = 0.05,
                              max_iters: int = 10_000) -> torch.Tensor:
    """`gradient_ascent` that may only stop once a coordinate has reached the wall.

    From a start of size 1e-20 the first steps move less than the usual stopping
    tolerance, so the plain rule would stop at once.
    """
    A, sigma = objective.A_sym, start
    for _ in range(max_iters):
        nxt = torch.clamp(sigma + lr * 2.0 * (A @ sigma), -1.0, 1.0)
        if float(nxt.abs().max()) >= 1.0 and float((nxt - sigma).abs().max()) < 1e-9:
            return nxt
        sigma = nxt
    return sigma


def adam(objective: SKObjective, start: torch.Tensor, lr: float,
         steps: int = 20_000, tol: float = 1e-9) -> torch.Tensor:
    """Adam ascent on H, clamped to the solid cube (betas 0.9, 0.999, eps 1e-8)."""
    A, sigma = objective.A_sym, start
    m, v = torch.zeros_like(sigma), torch.zeros_like(sigma)
    for t in range(1, steps + 1):
        g = 2.0 * (A @ sigma)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        step = lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
        nxt = torch.clamp(sigma + step, -1.0, 1.0)
        if float((nxt - sigma).abs().max()) < tol:
            return nxt
        sigma = nxt
    return sigma
