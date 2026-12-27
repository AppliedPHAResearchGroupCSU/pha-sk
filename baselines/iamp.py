"""Incremental AMP on SK, as a baseline for PHA.

El Alaoui & Montanari, arXiv:2009.11481, eqs (2.10)-(2.15) with their practical
modifications (3.6)-(3.8) and the finite-temperature variant (halt at q*), on the
Parisi tables of `pha.parisi`. H(s) = s^T A_sym s has xi(q) = q^2, so xi'' = 2 and
grad H(m) = 2 A_sym m. The table's Phi lives in x-units, with
d_t Phi = -beta^2 (Phi_xx + F Phi_x^2).

Onsager term, by summation by parts of (2.10)-(2.11) with m_0 = 0:
    dz_t = grad H(m_t) - grad H(m_{t-d}) - xi'' ubar_{t-d} dm_{t-2d}
"""

from __future__ import annotations

import math

import numpy as np
import torch

XI2 = 2.0


def _lookup(solution, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(Phi_x, Phi_xx, F) at clock t and points x, linear in t."""
    times = solution.t
    j = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
    w = min(max((t - times[j]) / (times[j + 1] - times[j]), 0.0), 1.0)
    grid = solution.x
    first = (1 - w) * np.interp(x, grid, solution.dx_phi[j]) + w * np.interp(x, grid, solution.dx_phi[j + 1])
    second = (1 - w) * np.interp(x, grid, solution.dxx_phi[j]) + w * np.interp(x, grid, solution.dxx_phi[j + 1])
    return first, second, float(solution.F[j])


def iamp(A_sym: torch.Tensor, solution, beta: float, steps: int = 200, seed: int = 0,
         memory: int = 5, field_form: bool = True) -> tuple[torch.Tensor, int]:
    """Run IAMP to q*. Returns (m, matrix-vector products spent).

    `memory` is how many past increments (3.6) orthogonalizes against: without it
    the iteration collapses to 68-83% on some instances. `field_form` reads the
    iterate as m_t = Phi_x(t, x_t), which stays inside the cube; False sums the
    increments instead, which overshoots at small n.
    """
    n = A_sym.shape[0]
    device, dtype = A_sym.device, A_sym.dtype
    q_star = float(solution.q_star)
    delta = q_star / steps
    generator = torch.Generator(device=device).manual_seed(seed)
    m = torch.zeros(n, device=device, dtype=dtype)
    x = np.zeros(n)
    previous_gradient = torch.zeros_like(m)
    dm_previous = torch.zeros_like(m)
    dm_before = torch.zeros_like(m)
    ubar = 0.0
    history: list[torch.Tensor] = []
    products = 0

    for k in range(steps):
        t = k * delta
        if k == 0:
            dz = torch.randn(n, device=device, dtype=dtype, generator=generator) * math.sqrt(XI2 * delta)
        else:
            gradient = 2.0 * (A_sym @ m)
            products += 1
            dz = gradient - previous_gradient - XI2 * ubar * dm_before
            previous_gradient = gradient
            if history:
                past = torch.stack(history[-memory:], dim=1)
                dz = dz - past @ torch.linalg.lstsq(past, dz).solution
        dz = dz * (math.sqrt(n * XI2 * delta) / dz.norm())
        history.append(dz)
        del history[:-memory]

        step = dz.cpu().numpy()
        first, second, F = _lookup(solution, t, x)
        u = beta * second
        u_scaled = u / math.sqrt(XI2 * float(np.mean(u * u)))
        x = x + 2.0 * beta ** 2 * F * first * delta + beta * step
        if field_form:
            grown = torch.as_tensor(_lookup(solution, t + delta, x)[0], device=device, dtype=dtype)
        else:
            grown = m + torch.as_tensor(u_scaled, device=device, dtype=dtype) * dz
        grown = grown * (math.sqrt((t + delta) * n) / grown.norm())
        dm = grown - m
        dm_before, dm_previous = dm_previous, dm
        ubar = float(np.mean(u_scaled))
        m = grown
    return m, products
