"""
Solving the Parisi variational problem, to get PHA's actual potential.

Jekel-Sandhu-Shi need `Lambda_gamma`, a regularized Fenchel-Legendre conjugate
in space of the solution to the Parisi PDE (Definition 3.1, eqs 2.2-2.3). The
PDE, Theorem 1.1 eqs (1.5)-(1.6), runs *backwards* from t=1:

    d_t Phi(t,x) = -beta^2 ( d_xx Phi + F_mu(t) (d_x Phi)^2 ),
    Phi(1,x) = log(2 cosh x)

where `F_mu(t) = mu([0,t])` and `mu_beta` minimises the Parisi functional
`P_beta = inf_mu { Phi(0,0) - beta^2 int_0^1 t F_mu(t) dt }`.

The functional is convex in mu with a closed-form gradient,
`dP/dF(t) = beta^2 ( E[(d_x Phi(t, X_t))^2] - t )`, so projected gradient with
an isotonic projection onto the monotone functions in [0,1] converges in a few
dozen iterations.

No numerical Legendre transform is needed. Proposition 2.7 gives

    d_yy Lambda_gamma(t, y) = 1 / ( d_xx Phi(t, x) + gamma )
      where x solves  d_x Phi(t, x) + gamma * x = y

and that map is monotone in x, so it inverts by interpolation on the stored
grid. The result is instance-independent -- it depends on beta and gamma, not on
the disorder -- so it is solved once per beta and cached, in memory and on disk.

How the PDE is solved: exactly, piece by piece, by Hopf-Cole
-------------------------------------------------------------
`F` is taken piecewise constant on `pieces` equal intervals -- the k-RSB
approximation with k = `pieces`, which is the standard discretisation of the
Parisi measure and converges to the full-RSB answer as k grows (the Parisi
functional is continuous in mu). On an interval where `F = m`, the substitution
`u = exp(m Phi)` turns the PDE into the heat equation `d_t u = -beta^2 d_xx u`,
so each step is an exact Gaussian expectation:

    Phi(t, x) = (1/m) log E[ exp(m Phi(t+h, x + beta sqrt(2h) Z)) ]     (m > 0)
    Phi(t, x) =           E[        Phi(t+h, x + beta sqrt(2h) Z)  ]    (m = 0)

and the forward process `dX = 2 beta^2 F d_x Phi dt + sqrt(2) beta dW` is the
Doob h-transform of Brownian motion by the same `u`, so its density moves by

    p(t+h, x') = u(t+h, x') E[ (p/u)(t, x' + beta sqrt(2h) Z) ].

Both expectations are Gauss-Hermite quadrature, evaluated in the log domain.

This replaced an explicit finite-difference scheme, and the reason is beta. An
explicit step is stable only for `dt < dx^2 / (2 beta^2)`, so the step count --
and, because every slice was stored, the memory -- grew as beta^2: ~3.5k steps
at beta=3, 39k at beta=10, 3.9M (63 GB) at beta=100, each re-run 60 times in a
Python loop. It also fixed the space grid at +-40 while `X_t` spreads like
beta sqrt(2), so past beta ~ 25 it was not merely slow but truncated. The
Hopf-Cole step has no stability condition: the number of steps is
`pieces * substeps` at every beta, and the grid is sized to beta.

The old docstring ruled Hopf-Cole out because `exp(Phi) ~ e^|x|` spans ~1e50
over the grid and an FFT convolution loses the values near x=0. That objection
is to evaluating it in linear space. Log-sum-exp over quadrature nodes never
forms `exp(Phi)`, so it does not arise.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@dataclass
class ParisiSolution:
    """The solved Parisi problem at one inverse temperature."""

    beta: float
    t: np.ndarray                 # time grid, 0 -> 1
    x: np.ndarray                 # space grid
    dx_phi: np.ndarray            # d_x Phi on (t, x)
    dxx_phi: np.ndarray           # d_xx Phi on (t, x)
    F: np.ndarray                 # F_mu on the time grid
    phi00: float
    q_star: float
    edges: np.ndarray | None = None   # piece boundaries, when F is piecewise constant
    levels: np.ndarray | None = None  # F on each piece

    def _tF_integral(self) -> float:
        if self.edges is None:
            return float(np.trapezoid(self.t * self.F, self.t))
        e = self.edges
        return float(np.sum(self.levels * (e[1:] ** 2 - e[:-1] ** 2) / 2))

    @property
    def parisi_value(self) -> float:
        """P_beta / beta -- compare against the known 1.07928 under this scaling."""
        return (self.phi00 - self.beta ** 2 * self._tF_integral()) / self.beta

    @property
    def achieved_energy(self) -> float:
        """E(beta) from Theorem 6.12 -- what a correct PHA should reach."""
        if self.edges is not None:
            # G(s) = int_s^1 F is piecewise linear, so trapezoid on the edges is exact.
            e = self.edges
            tail = np.concatenate([np.cumsum((self.levels * np.diff(e))[::-1])[::-1], [0.0]])
            keep = e <= self.q_star + 1e-15
            return 2 * self.beta * float(np.trapezoid(tail[keep], e[keep]))
        mask = self.t <= self.q_star
        inner = [float(np.trapezoid(self.F[self.t >= s], self.t[self.t >= s]))
                 for s in self.t[mask]]
        return 2 * self.beta * float(np.trapezoid(inner, self.t[mask]))


# --------------------------------------------------------------------------
# Quadrature on a uniform grid
# --------------------------------------------------------------------------

def _gauss_hermite(nodes: int, dtype, device):
    """Nodes and log-weights for E[f(Z)], Z ~ N(0, 1)."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    return (torch.as_tensor(z, dtype=dtype, device=device),
            torch.as_tensor(np.log(w), dtype=dtype, device=device))


def _interp(values: torch.Tensor, x0: float, dx: float, at: torch.Tensor,
            slopes: tuple[float, float] | None) -> torch.Tensor:
    """Cubic (Catmull-Rom) interpolation of grid `values` at `at`.

    Cubic, not linear, because the error compounds. Linear interpolation of a
    convex function overestimates it by ~dx^2 Phi''/8 on every Hopf-Cole step,
    always upward, so over a few hundred steps the bias moved the Parisi value
    by 1% and made the answer depend on the step count -- which an exact
    semigroup step should not. Catmull-Rom's error is O(dx^4).

    Outside the grid: extrapolate with the given end slopes (for Phi, whose
    slope tends to -1 and +1), or return -inf (for a log density, which has no
    mass there).
    """
    n = values.shape[-1]
    position = (at - x0) / dx
    index = position.floor().clamp(1, n - 3)
    s = (position - index).clamp(0.0, 1.0)
    i = index.long()
    p0, p1, p2, p3 = values[i - 1], values[i], values[i + 1], values[i + 2]
    inside = p1 + 0.5 * s * ((p2 - p0) + s * ((2 * p0 - 5 * p1 + 4 * p2 - p3)
                                             + s * (3 * (p1 - p2) + p3 - p0)))
    left, right = position < 1, position > n - 2
    if slopes is None:
        return inside.masked_fill((position < 0) | (position > n - 1), -math.inf)
    x_end = x0 + (n - 1) * dx
    inside = torch.where(left, values[0] + slopes[0] * (at - x0), inside)
    return torch.where(right, values[-1] + slopes[1] * (at - x_end), inside)


def _derivatives(phi: torch.Tensor, dx: float):
    grad = torch.empty_like(phi)
    grad[1:-1] = (phi[2:] - phi[:-2]) / (2 * dx)
    grad[0], grad[-1] = -1.0, 1.0                  # Phi ~ |x| far from the origin
    curv = torch.zeros_like(phi)
    curv[1:-1] = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / (dx * dx)
    return grad, curv


# --------------------------------------------------------------------------
# One pass: Phi backward, density forward, for a fixed piecewise-constant F
# --------------------------------------------------------------------------

def _backward(beta, levels, piece_of_step, h, x, dx, z, logw):
    """Phi at every slice, by exact Hopf-Cole steps. Step j spans [t_j, t_j+h_j]."""
    x0 = float(x[0])
    # log 2cosh x without forming cosh, which overflows past |x| = 710 (the
    # grid reaches +-1020 at beta = 100).
    phi = x.abs() + torch.log1p(torch.exp(-2 * x.abs()))
    slices = [None] * (len(h) + 1)
    slices[-1] = phi
    for j in range(len(h) - 1, -1, -1):
        m = float(levels[piece_of_step[j]])
        shifted = x[:, None] + beta * math.sqrt(2 * h[j]) * z[None, :]
        ahead = _interp(phi, x0, dx, shifted, slopes=(-1.0, 1.0))
        if m < 1e-12:
            phi = (ahead * logw.exp()[None, :]).sum(dim=1)
        else:
            phi = torch.logsumexp(m * ahead + logw[None, :], dim=1) / m
        slices[j] = phi
    return slices


def _forward(beta, levels, piece_of_step, h, x, dx, z, logw, phis):
    """E[(d_x Phi(t_j, X_{t_j}))^2] at every slice, by the h-transform density."""
    x0 = float(x[0])
    origin = torch.zeros(1, dtype=x.dtype, device=x.device)
    grads = [_derivatives(p, dx)[0] for p in phis]
    phi00 = _interp(phis[0], x0, dx, origin, slopes=(-1.0, 1.0))[0]

    moments = torch.empty(len(h) + 1, dtype=x.dtype, device=x.device)
    moments[0] = 0.0                       # d_x Phi(0, 0) = 0 by symmetry
    log_p = None
    for j in range(len(h)):
        m = float(levels[piece_of_step[j]])
        sigma = beta * math.sqrt(2 * h[j])
        if log_p is None:
            # X_0 = 0 exactly: the first step's density is the tilted Gaussian.
            log_p = -x * x / (2 * sigma * sigma) + m * (phis[1] - phi00)
        else:
            source = log_p - m * phis[j]
            source = source.clamp(min=float(source.max()) - 700.0)   # e^-700: no mass, but finite
            shifted = x[:, None] + sigma * z[None, :]
            tilted = _interp(source, x0, dx, shifted, slopes=None)
            log_p = m * phis[j + 1] + torch.logsumexp(tilted + logw[None, :], dim=1)
        log_p = log_p - torch.logsumexp(log_p, dim=0) - math.log(dx)
        moments[j + 1] = (log_p.exp() * grads[j + 1] ** 2).sum() * dx
    return moments


# --------------------------------------------------------------------------
# The variational problem
# --------------------------------------------------------------------------

def _grid(beta: float, dx: float, half_width: float | None):
    """Space grid wide enough for X_t, which spreads like beta sqrt(2) plus drift."""
    if half_width is None:
        half_width = max(40.0, 10.0 * beta + 20.0)
    return np.arange(-half_width, half_width + dx / 2, dx)


def _piece_edges(beta: float, pieces: int) -> np.ndarray:
    """Uniform pieces, plus geometric refinement toward t = 1 at large beta.

    At low temperature the Parisi measure has an atom at q* with
    1 - q* ~ 1/beta^2, and F jumps to 1 there. Uniform pieces of width 1/64
    cannot place that jump, and the error enters P multiplied by beta^2 -- at
    beta = 30 it put P/beta at 1.62 against a ground state of 1.079. Halving
    the last interval down to ~0.01/beta^2 resolves it at a cost of
    ~log2(beta^2) extra pieces.
    """
    edges = list(np.linspace(0.0, 1.0, pieces + 1))
    floor = 0.01 / max(beta, 1.0) ** 2
    gap = 1.0 / pieces
    while gap / 2 > floor:
        gap /= 2
        edges.append(1.0 - gap)
    return np.unique(np.array(edges))


def solve_parisi(beta: float, pieces: int = 64, substeps: int = 4,
                 iterations: int = 200, dx: float | None = None,
                 half_width: float | None = None, nodes: int = 32,
                 learning_rate: float = 0.5, tolerance: float = 1e-6,
                 device: str | torch.device = "cpu",
                 initial=None, progress=None) -> ParisiSolution:
    """Minimise the Parisi functional over piecewise-constant monotone F.

    Accelerated projected gradient (FISTA): the functional is convex in mu,
    the gradient on piece k is the average of `E[(d_x Phi)^2] - t` over that
    piece, and the feasible set (monotone, [0,1]) is enforced by width-weighted
    isotonic regression. `initial` maps piece midpoints to a starting F
    (`cached_solution` passes a warm start from a smaller beta); `progress`,
    if given, is called each accepted iteration with (P/beta, step, move, F).

    Cost per iteration is `steps * len(grid) * nodes`; the step count grows
    only as log(beta) and the grid as beta. Runs on any torch device, float64.
    """
    from sklearn.isotonic import IsotonicRegression

    dtype = torch.float64
    if dx is None:
        # Interpolation error compounds per step and grows as dx / sigma_step;
        # sigma_step ~ beta sqrt(2h), so small beta needs a finer grid. With
        # this rule P is within ~1e-5 of exact for F = 1 at every beta >= 0.4.
        dx = float(np.clip(0.04 * beta, 0.02, 0.1))
    x_np = _grid(beta, dx, half_width)
    x = torch.as_tensor(x_np, dtype=dtype, device=device)
    z, logw = _gauss_hermite(nodes, dtype, device)

    edges = _piece_edges(beta, pieces)
    count = len(edges) - 1
    widths = np.diff(edges)
    t = np.concatenate([np.linspace(edges[k], edges[k + 1], substeps + 1)[:-1]
                        for k in range(count)] + [[1.0]])
    h = np.diff(t)
    piece_of_step = np.repeat(np.arange(count), substeps)
    midpoints = (edges[:-1] + edges[1:]) / 2

    origin = torch.zeros(1, dtype=dtype, device=device)

    def value(levels, phis) -> float:
        phi00 = float(_interp(phis[0], float(x_np[0]), dx, origin, slopes=(-1.0, 1.0)))
        return phi00 - beta ** 2 * float(np.sum(levels * (edges[1:] ** 2 - edges[:-1] ** 2) / 2))

    def project(levels):
        # Width-weighted: the Euclidean projection in L2(dt), which is the
        # metric the gradient below is expressed in. Unweighted isotonic
        # regression is the wrong projection once the pieces are unequal.
        return isotonic.fit_transform(midpoints, np.clip(levels, 0.0, 1.0),
                                      sample_weight=widths)

    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    start = midpoints.copy() if initial is None else np.asarray(initial(midpoints), dtype=float)
    levels = project(start)
    phis = _backward(beta, levels, piece_of_step, h, x, dx, z, logw)
    current = value(levels, phis)

    def gradient_at(levels, phis):
        moments = _forward(beta, levels, piece_of_step, h, x, dx, z, logw, phis)
        excess = moments.cpu().numpy() - t
        # dP/dF on piece k, per unit time and less the beta^2: the mean excess.
        return np.array([np.trapezoid(excess[k * substeps:(k + 1) * substeps + 1],
                                      t[k * substeps:(k + 1) * substeps + 1])
                         for k in range(count)]) / widths

    # FISTA: accelerated projected gradient, with backtracking and adaptive
    # restart. A fixed step does not survive a change of beta -- the
    # functional's curvature grows with beta, and the step that converges at
    # beta = 3 oscillates at beta = 10 and stalls above the 1-RSB value -- and
    # plain projected gradient converges only linearly from a cold start at
    # large beta (~0.01 per iteration at beta = 30). The functional is convex,
    # so acceleration gets O(1/k^2), and restarting whenever P rises keeps it
    # monotone in practice.
    step, momentum = learning_rate, 1.0
    previous, quiet = levels, 0
    anchor, anchor_phis = levels, phis
    for _ in range(iterations):
        gradient = gradient_at(anchor, anchor_phis)
        anchor_value = value(anchor, anchor_phis)
        while True:
            trial = project(anchor - step * gradient)
            trial_phis = _backward(beta, trial, piece_of_step, h, x, dx, z, logw)
            trial_value = value(trial, trial_phis)
            # Sufficient decrease against the quadratic model at the anchor.
            diff = trial - anchor
            model = anchor_value + beta ** 2 * float(np.sum(widths * gradient * diff)
                                                     + np.sum(widths * diff * diff) / (2 * step))
            if trial_value <= model + 1e-12 * abs(anchor_value) or step < 1e-10:
                break
            step /= 2
        moved = float(np.max(np.abs(trial - levels)))
        improvement = current - trial_value
        if trial_value > current:                       # adaptive restart
            momentum, anchor, anchor_phis = 1.0, levels, phis
            continue
        previous, levels, phis, current = levels, trial, trial_phis, trial_value
        if progress is not None:
            progress(current / beta, step, moved, levels)
        # Stop on a stalled iterate, or on three consecutive negligible gains --
        # one small gain can be a momentum step that is about to pay off.
        stalled = 0 <= improvement < tolerance * 1e-3 * max(abs(current), 1.0)
        quiet = quiet + 1 if stalled else 0
        if moved < tolerance or quiet >= 3:
            break
        next_momentum = (1 + math.sqrt(1 + 4 * momentum ** 2)) / 2
        anchor = project(levels + ((momentum - 1) / next_momentum) * (levels - previous))
        momentum = next_momentum
        anchor_phis = _backward(beta, anchor, piece_of_step, h, x, dx, z, logw)
        step *= 1.25

    grads, curvs = zip(*(_derivatives(p, dx) for p in phis))
    phi00 = float(_interp(phis[0], float(x_np[0]), dx,
                          torch.zeros(1, dtype=dtype, device=device), slopes=(-1.0, 1.0)))

    # F on the slice grid: slice j takes the level of the step it starts.
    F_on_t = levels[np.append(piece_of_step, count - 1)]
    q_star = _q_star(edges, levels)
    return ParisiSolution(beta=beta, t=t, x=x_np,
                          dx_phi=torch.stack(grads).cpu().numpy(),
                          dxx_phi=torch.stack(curvs).cpu().numpy(),
                          F=F_on_t, phi00=phi00, q_star=q_star,
                          edges=edges, levels=levels)


# --------------------------------------------------------------------------
# Caching: the answer depends only on (beta, discretisation)
# --------------------------------------------------------------------------

def _q_star(edges: np.ndarray, levels: np.ndarray) -> float:
    """Where F reaches 1: the atom of mu_beta (Lopatto) and PHA's target radius.

    "Reaches" means within 1e-3, not exactly. P is nearly flat in F on the
    last tiny pieces, so at beta = 100 the optimiser stops with F = 0.99999
    there; demanding 1 - 1e-9 then reports q* = 1 and misses an atom at
    0.99994 that is plainly in the solution.
    """
    saturated = np.flatnonzero(levels >= 1 - 1e-3)
    return float(edges[saturated[0]]) if saturated.size else 1.0


def _cache_dir() -> Path | None:
    """`PHA_PARISI_CACHE` overrides; `PHA_PARISI_CACHE=` (empty) disables."""
    raw = os.environ.get("PHA_PARISI_CACHE", str(Path.home() / ".cache" / "pha_parisi"))
    return Path(raw) if raw else None


def _cache_key(beta: float, **params) -> str:
    text = repr((round(float(beta), 12), sorted(params.items()), "hopf-cole-v3"))
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _warm_start(beta: float, **params):
    """Initial F for a large beta, from the solution at a smaller one.

    Continuation along beta, using how the Parisi measure scales at low
    temperature: F is O(T) in the bulk and the gap 1 - q* is O(T^2). A cold
    start at F(t) = t is far from that at beta = 30 and plain descent takes
    hundreds of iterations to cover the distance.
    """
    if beta <= 4.0:
        return None
    smaller = max(3.0, beta / 3.0)
    previous = cached_solution(smaller, **params)
    scale = smaller / beta
    bulk = previous.F[previous.t < previous.q_star]
    below_atom = float(bulk.max()) if bulk.size else 1.0
    gap = (1.0 - previous.q_star) * scale ** 2

    def initial(t):
        F = np.interp(np.minimum(t, previous.q_star - 1e-12), previous.t,
                      np.minimum(previous.F, below_atom))
        return np.where(t >= 1.0 - gap, 1.0, np.minimum(1.0, scale * F))
    return initial


@lru_cache(maxsize=8)
def cached_solution(beta: float, pieces: int = 64, substeps: int = 4,
                    iterations: int = 200) -> ParisiSolution:
    """One solve per (beta, discretisation), reused across runs and processes.

    The disk cache is what makes large beta usable on a cluster: solve once in
    a setup job, and every run after that loads it in milliseconds.
    """
    params = dict(pieces=pieces, substeps=substeps, iterations=iterations)
    directory = _cache_dir()
    path = directory / f"parisi_{_cache_key(beta, **params)}.npz" if directory else None
    if path is not None and path.is_file():
        data = np.load(path)
        return ParisiSolution(beta=float(data["beta"]), t=data["t"], x=data["x"],
                              dx_phi=data["dx_phi"], dxx_phi=data["dxx_phi"],
                              F=data["F"], phi00=float(data["phi00"]),
                              q_star=_q_star(data["edges"], data["levels"]),
                              edges=data["edges"], levels=data["levels"])
    solution = solve_parisi(beta, initial=_warm_start(beta, **params), **params)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(partial, beta=solution.beta, t=solution.t, x=solution.x,
                 dx_phi=solution.dx_phi,
                 dxx_phi=solution.dxx_phi,
                 F=solution.F, phi00=solution.phi00, q_star=solution.q_star,
                 edges=solution.edges, levels=solution.levels)
        os.replace(partial, path)            # atomic: concurrent jobs never see half a file
    return solution


def windowed_solution(beta: float, y_window: float = 4.0, gamma: float = 1e-3,
                      pieces: int = 64, substeps: int = 4,
                      iterations: int = 200) -> ParisiSolution:
    """The solution restricted to the x-columns the potential can read.

    The grid spans |x| <= 10 beta + 20 so the PDE is solved correctly, but the
    potential only looks up y = d_x Phi + gamma x at y = sigma_i, and sigma lives
    near the cube (|sigma_i| ~ 1). Keeping the columns with |y| <= y_window on
    some time slice, plus one column of margin, makes every lookup with
    |sigma_i| <= y_window bit-identical; past the window the lookup holds the
    edge value, as it already did at the edge of the full grid. Since
    |y| <= 1 + gamma |x|, the window needs only |x| <~ (y_window - 1) / gamma:
    ~25x fewer columns at beta = 10,000, ~5x at 2,000, none at <= 500 -- and a
    full table was ~5 GB per run at beta = 2,000.

    Saved beside the full solution, so parallel runs load the small file rather
    than each expanding the full one. Not memoised: holding the full arrays in
    `cached_solution`'s LRU cache is what this exists to avoid.
    """
    params = dict(pieces=pieces, substeps=substeps, iterations=iterations)
    directory = _cache_dir()
    tag = f"_y{y_window:g}_g{gamma:g}"
    path = (directory / f"parisi_{_cache_key(beta, **params)}{tag}.npz") if directory else None
    if path is not None and path.is_file():
        data = np.load(path)
        return ParisiSolution(beta=float(data["beta"]), t=data["t"], x=data["x"],
                              dx_phi=data["dx_phi"], dxx_phi=data["dxx_phi"],
                              F=data["F"], phi00=float(data["phi00"]),
                              q_star=_q_star(data["edges"], data["levels"]),
                              edges=data["edges"], levels=data["levels"])
    full = cached_solution.__wrapped__(beta, **params)
    y = full.dx_phi + gamma * full.x[None, :]
    inside = np.flatnonzero((np.abs(y) <= y_window).any(axis=0))
    lo, hi = max(int(inside[0]) - 1, 0), min(int(inside[-1]) + 2, len(full.x))
    trimmed = ParisiSolution(beta=full.beta, t=full.t, x=full.x[lo:hi].copy(),
                             dx_phi=full.dx_phi[:, lo:hi].copy(),
                             dxx_phi=full.dxx_phi[:, lo:hi].copy(),
                             F=full.F, phi00=full.phi00, q_star=full.q_star,
                             edges=full.edges, levels=full.levels)
    del full, y
    if lo == 0 and hi == len(trimmed.x):
        # Nothing trimmed (a small gamma widens the window past the grid):
        # saving would only duplicate the full file -- 2.2 GB at beta = 2,000.
        return trimmed
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(partial, beta=trimmed.beta, t=trimmed.t, x=trimmed.x,
                 dx_phi=trimmed.dx_phi, dxx_phi=trimmed.dxx_phi, F=trimmed.F,
                 phi00=trimmed.phi00, q_star=trimmed.q_star,
                 edges=trimmed.edges, levels=trimmed.levels)
        os.replace(partial, path)
    return trimmed
