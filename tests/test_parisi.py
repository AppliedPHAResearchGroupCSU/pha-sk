"""
The Parisi solver, checked against answers known in closed form.

Each check pins a different part: the backward PDE pass against exact 1-RSB
values, the moment formula against a finite difference of the functional, the
optimiser against the replica-symmetric answer at high temperature, and the
device-side lookup against the numpy interpolation it replaced.
"""

import math

import numpy as np
import pytest
import torch
from scipy import integrate

import pha.parisi as parisi
from pha.potential import ParisiPotential


def _setup(beta, edges, substeps=4, dx=0.05, nodes=48):
    x_np = parisi._grid(beta, dx, None)
    x = torch.as_tensor(x_np, dtype=torch.float64)
    z, logw = parisi._gauss_hermite(nodes, torch.float64, "cpu")
    count = len(edges) - 1
    t = np.concatenate([np.linspace(edges[k], edges[k + 1], substeps + 1)[:-1]
                        for k in range(count)] + [[1.0]])
    return x_np, x, z, logw, t, np.diff(t), np.repeat(np.arange(count), substeps)


def _phi00(phis, x_np, dx=0.05):
    origin = torch.zeros(1, dtype=torch.float64)
    return float(parisi._interp(phis[0], float(x_np[0]), dx, origin, slopes=(-1.0, 1.0)))


@pytest.mark.parametrize("beta,m,q", [(3.0, 0.4, 0.8), (10.0, 0.05, 0.99)])
def test_backward_pass_is_exact_on_one_step_rsb(beta, m, q):
    """F = m on [0,q), 1 on [q,1] has Phi(0,0) as a single Gaussian integral.

    This is the check that the Hopf-Cole steps, the log-domain quadrature and
    the cubic interpolation are right, at a beta the old solver could not reach.
    """
    edges = np.unique(np.r_[np.linspace(0, 1, 33), [q]])
    x_np, x, z, logw, t, h, pos = _setup(beta, edges)
    levels = np.where(edges[:-1] < q - 1e-12, m, 1.0)
    got = _phi00(parisi._backward(beta, levels, pos, h, x, 0.05, z, logw), x_np)

    s = math.sqrt(2 * q) * beta
    integrand = lambda u: math.exp(m * (abs(s * u) + math.log1p(math.exp(-2 * abs(s * u))))
                                   - u * u / 2) / math.sqrt(2 * math.pi)
    total, _ = integrate.quad(integrand, -60, 60, limit=500, points=[0])
    exact = math.log(total) / m + beta ** 2 * (1 - q)
    assert got == pytest.approx(exact, abs=1e-4)


def test_moment_formula_is_the_gradient_of_the_functional():
    """dP/dF = beta^2 (E[(d_x Phi)^2] - t), checked by finite differences.

    The forward density pass has no closed form to compare against; this is
    what pins it.
    """
    beta, substeps = 3.0, 4
    edges = np.linspace(0, 1, 17)
    x_np, x, z, logw, t, h, pos = _setup(beta, edges, substeps)
    levels = np.clip((edges[:-1] + edges[1:]) / 2 * 0.8, 0, 1)

    def functional(lev):
        phis = parisi._backward(beta, lev, pos, h, x, 0.05, z, logw)
        return _phi00(phis, x_np) - beta ** 2 * np.sum(lev * (edges[1:] ** 2 - edges[:-1] ** 2) / 2)

    phis = parisi._backward(beta, levels, pos, h, x, 0.05, z, logw)
    moments = parisi._forward(beta, levels, pos, h, x, 0.05, z, logw, phis).numpy()
    for k in (1, 8, 14):
        piece = slice(k * substeps, (k + 1) * substeps + 1)
        formula = beta ** 2 * np.trapezoid(moments[piece] - t[piece], t[piece])
        bump = np.zeros_like(levels)
        bump[k] = 1e-4
        numeric = (functional(levels + bump) - functional(levels - bump)) / 2e-4
        assert formula == pytest.approx(numeric, rel=1e-3, abs=1e-6)


def test_high_temperature_recovers_the_replica_symmetric_answer():
    """For beta small, mu = delta_0, so F = 1 and P = log 2 + beta^2 / 2 exactly."""
    beta = 0.4
    solution = parisi.solve_parisi(beta, pieces=16, iterations=60)
    assert solution.parisi_value * beta == pytest.approx(math.log(2) + beta ** 2 / 2, abs=1e-4)


def test_device_lookup_matches_the_numpy_interpolation_it_replaced(monkeypatch, tmp_path):
    monkeypatch.setenv("PHA_PARISI_CACHE", str(tmp_path))
    parisi.cached_solution.cache_clear()
    potential = ParisiPotential(1.5, pieces=16, iterations=30)
    solved = potential.solution
    sigma = torch.linspace(-1.2, 1.2, 501, dtype=torch.float64)
    for t in (0.05, 0.4, 0.9):
        got = potential.second_derivative(t, sigma)
        index = int(np.argmin(np.abs(solved.t - t)))
        y_of_x = solved.dx_phi[index] + potential.gamma * solved.x
        x_of_y = np.interp(sigma.numpy(), y_of_x, solved.x)
        curvature = np.interp(x_of_y, solved.x, solved.dxx_phi[index])
        expected = 1.0 / np.maximum(curvature + potential.gamma, potential.gamma)
        np.testing.assert_allclose(got.numpy(), expected, rtol=1e-9)
        assert got.dtype == sigma.dtype and got.device == sigma.device


def test_disk_cache_round_trips(monkeypatch, tmp_path):
    monkeypatch.setenv("PHA_PARISI_CACHE", str(tmp_path))
    parisi.cached_solution.cache_clear()
    first = parisi.cached_solution(0.8, pieces=8, substeps=2, iterations=10)
    assert len(list(tmp_path.glob("parisi_*.npz"))) == 1
    parisi.cached_solution.cache_clear()
    second = parisi.cached_solution(0.8, pieces=8, substeps=2, iterations=10)
    assert second.q_star == first.q_star
    np.testing.assert_array_equal(second.dxx_phi, first.dxx_phi)


def test_windowed_potential_matches_the_full_grid_inside_the_window(monkeypatch, tmp_path):
    """Lookups with |sigma| inside the window are bit-identical to the full grid.

    beta = 3's grid only reaches |y| ~ 1.05, so a narrow window (1.02) is used
    here to make the trim actually remove columns.
    """
    monkeypatch.setenv("PHA_PARISI_CACHE", str(tmp_path))
    parisi.cached_solution.cache_clear()
    full = ParisiPotential(3.0, pieces=16, iterations=30, y_window=None)
    windowed = ParisiPotential(3.0, pieces=16, iterations=30, y_window=1.02)
    assert len(windowed.solution.x) < len(full.solution.x)
    sigma = torch.linspace(-1.0, 1.0, 801, dtype=torch.float64)
    for t in (0.05, 0.5, 0.95):
        np.testing.assert_array_equal(windowed.second_derivative(t, sigma).numpy(),
                                      full.second_derivative(t, sigma).numpy())
    assert windowed.q_star == full.q_star
    assert len(list(tmp_path.glob("parisi_*_y1.02_*.npz"))) == 1     # small file cached


def test_windowed_loader_writes_nothing_when_nothing_is_trimmed(monkeypatch, tmp_path):
    monkeypatch.setenv("PHA_PARISI_CACHE", str(tmp_path))
    parisi.cached_solution.cache_clear()
    parisi.windowed_solution(3.0, y_window=4.0, pieces=8, substeps=2, iterations=10)
    assert list(tmp_path.glob("parisi_*_y4_*.npz")) == []
