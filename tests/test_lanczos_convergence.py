"""The matrix-free eigensolver converges, and its old fixed-count mode still reproduces.

Above PurePHA.DENSE_DIM_LIMIT every PHA step used to run 64 Lanczos
iterations from a random vector and check nothing. Once spins reach the wall
the barrier stretches the modified spectrum to ~1e3-1e4 over top gaps of
0.01-0.5, and the "top eigenvector" each step followed was a mixture of a dozen.
The filter's effective rank and lambda_max are computed from Ritz values, so
neither showed it. These tests hold the Ritz vector against eigh itself, at the
point in the schedule where it used to fail -- and, above target_rank 1, the
whole filtered step against the same filter on eigh's exact top pairs.
"""

import math

import pytest
import torch

from pha import hessian
from pha.engine import PHAEngine
from pha.hessian import LanczosReport, _lanczos_ritz, lanczos_top_eigenpairs
from pha.objectives import SKObjective
from pha.potential import ParisiPotential, RelaxedBinaryEntropy, scaled_gamma
from pha.pure import PurePHA
from pha.spectral import lorentzian_weights, spectral_increment, width_for_target_rank


def _lanczos_ritz_original(hvp, dim, num_iters, device=None, dtype=None, generator=None):
    """pha.hessian._lanczos_ritz as first written: the
    reference the fixed-count mode must reproduce bit for bit."""
    num_iters = max(1, min(dim, num_iters))
    kwargs = {"device": device, "dtype": dtype}

    Q = torch.zeros(dim, num_iters, **kwargs)
    alphas = torch.zeros(num_iters, **kwargs)
    betas = torch.zeros(max(num_iters - 1, 0), **kwargs)

    q0 = torch.randn(dim, generator=generator, **kwargs)
    Q[:, 0] = q0 / q0.norm()

    eps = torch.finfo(Q.dtype).eps
    scale = torch.zeros((), **kwargs)

    m = num_iters
    for i in range(num_iters):
        w = hvp(Q[:, i])
        if i > 0:
            w = w - betas[i - 1] * Q[:, i - 1]
        a = torch.dot(w, Q[:, i])
        alphas[i] = a
        scale = torch.maximum(scale, a.abs())
        w = w - a * Q[:, i]
        w = w - Q[:, :i + 1] @ (Q[:, :i + 1].T @ w)

        if i == num_iters - 1:
            break
        b = w.norm()
        breakdown = max(eps * float(scale) * 10.0, torch.finfo(Q.dtype).tiny)
        if b < breakdown:
            m = i + 1
            break
        betas[i] = b
        Q[:, i + 1] = w / b

    T = torch.diag(alphas[:m])
    if m > 1:
        T = T + torch.diag(betas[:m - 1], 1) + torch.diag(betas[:m - 1], -1)

    if T.device.type == "mps":
        values, vectors_T = torch.linalg.eigh(T.cpu())
        values, vectors_T = values.to(T.device), vectors_T.to(T.device)
    else:
        values, vectors_T = torch.linalg.eigh(T)

    return values, Q[:, :m] @ vectors_T


def _barrier(beta: float):
    """The Parisi potential at `beta` if its solution is on disk, else a stand-in.

    Solving the Parisi PDE at beta = 10 takes minutes, so the test uses it only
    when cached. The stand-in, the entropic surrogate capped at 1/gamma, puts
    wall spins at the same ceiling and stretches the modified spectrum the same
    way (~1e4 here, against ~3e3 for Parisi), which is all these tests need.
    """
    from pha.parisi import _cache_dir, _cache_key
    gamma = scaled_gamma(beta)
    directory = _cache_dir()
    key = _cache_key(beta, pieces=64, substeps=4, iterations=200)
    if directory is not None and any((directory / name).is_file() for name in (
            f"parisi_{key}.npz", f"parisi_{key}_y4_g{gamma:g}.npz")):
        potential = ParisiPotential(beta, gamma=gamma)
        return potential, potential.q_star
    return RelaxedBinaryEntropy(max_curvature=1.0 / gamma), 0.9


def _mid_run(n: int, steps: int, fraction: float, beta: float = 10.0, seed: int = 0):
    """Converged-mode PHA on SK, stopped `fraction` of the way through its schedule.

    Returns (pha, sigma, k): the iterate sigma_k that step k starts from.
    """
    potential, q_star = _barrier(beta)
    pha = PurePHA(SKObjective(n, seed=0), beta=beta, eta=q_star / steps, q_star=q_star,
                  potential=potential, target_rank=1.0, seed=seed, matrix_free=True,
                  select_sign=True, renormalize=True)
    sigma = pha.initial_iterate()
    k = int(fraction * steps)
    for step in range(k):
        sigma, _ = pha.step(step, sigma)
    return pha, sigma, k


def _skipping_start(seed: int, n: int) -> torch.Generator:
    """A generator past the Lanczos start vector a matrix-free step draws first,
    so its next draw is that step's z."""
    generator = torch.Generator().manual_seed(seed)
    torch.randn(n, generator=generator, dtype=torch.float64)
    return generator


def _filtered_step(eigenvalues, eigenvectors, target_rank, sigma, z):
    """The unit increment pha.spectral draws from these eigenpairs with this z."""
    weights = lorentzian_weights(eigenvalues, width_for_target_rank(eigenvalues, target_rank))
    u = eigenvectors @ (weights.sqrt() * (eigenvectors.T @ z))
    direction = sigma / sigma.norm()
    u = u - torch.dot(u, direction) * direction
    return u / u.norm()


# --------------------------------------------------------------------------
# The fix: the top Ritz vector is the top eigenvector.
# --------------------------------------------------------------------------

def test_top_ritz_vector_is_the_top_eigenvector_mid_run():
    """60% through a schedule, with a quarter of the spins at the wall, the
    converged eigensolver's top Ritz vector is eigh's top eigenvector -- and
    the old fixed 64 iterations from a random vector are nowhere near it."""
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    objective, engine, t = pha.objective, pha.engine, (k + 1) * pha.eta

    _, diagnostics = engine.direction(objective, sigma, t)
    _, eigenvectors = torch.linalg.eigh(engine.modified_hessian(objective, t, sigma))
    top = eigenvectors[:, -1]

    assert diagnostics["lanczos_converged"]
    assert abs(torch.dot(engine.last_ritz_vector, top).item()) > 0.95

    old = PHAEngine(beta=engine.beta, potential=engine.potential, target_rank=1.0,
                    generator=torch.Generator().manual_seed(1), matrix_free=True,
                    krylov_rank=16, renormalize=True, eigensolver="fixed")
    _, old_diagnostics = old.direction(objective, sigma, t)
    assert old_diagnostics["lanczos_iterations"] == 64
    assert not old_diagnostics["lanczos_converged"]
    # Measured 0.006-0.43 over the seeds and barriers tried; the bug, pinned.
    assert abs(torch.dot(old.last_ritz_vector, top).item()) < 0.95


def test_dense_and_matrix_free_steps_agree_late_in_the_schedule():
    """At 85% of the schedule the matrix-free step is the dense step, up to the
    dense filter's tail.

    The matrix-free path draws Lanczos's start vector before the increment's z,
    the dense path draws only z, so advancing the dense generator past one start
    vector gives both the same z -- and then the same direction.

    The eigensolver's part is exact: the matrix-free step is the same filter
    applied to eigh's top 16 pairs, to a cosine of 0.99995 or better at every
    seed tried. The rest is the width solver's latitude. At rank 1 the step is
    (z.v1) v1 plus the filter's tail sqrt(w_j) (z.v_j) v_j, and
    `width_for_target_rank` accepts its first bisection midpoint, a fixed
    fraction of the spread of whatever eigenvalues it is given -- all n of them
    on the dense path (a spread of ~3e3), 16 Ritz values on the other -- so here
    the dense filter's effective rank is 1.0098 and the matrix-free one's
    1.0000. How much that tail shows depends on |z.v1|: cosines to the dense step
    ran from 0.79 (|z.v1| = 0.12) to 0.998 (0.98) over twelve seeds. So the draw
    used for the dense comparison has a large top coefficient.
    """
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.85)
    objective, n, t = pha.objective, pha.objective.dim, (k + 1) * pha.eta
    common = dict(beta=pha.beta, potential=pha.potential, target_rank=1.0, renormalize=True)
    eigenvalues, eigenvectors = torch.linalg.eigh(pha.engine.modified_hessian(objective, t, sigma))
    top = eigenvectors[:, -1]

    seed = next(s for s in range(100) if abs(torch.dot(torch.randn(
        n, generator=_skipping_start(s, n), dtype=torch.float64), top).item()) > 0.9)
    free = PHAEngine(generator=torch.Generator().manual_seed(seed), matrix_free=True, **common)
    dense = PHAEngine(generator=_skipping_start(seed, n), matrix_free=False, **common)

    u_free, diagnostics = free.direction(objective, sigma, t)
    u_dense, _ = dense.direction(objective, sigma, t)

    assert diagnostics["spectrum_is_truncated"] and diagnostics["lanczos_converged"]
    z = torch.randn(n, generator=_skipping_start(seed, n), dtype=torch.float64)
    exact = _filtered_step(eigenvalues[-16:], eigenvectors[:, -16:], 1.0, sigma, z)
    assert abs(torch.dot(u_free, exact).item()) > 0.9999
    assert abs(torch.dot(u_free, u_dense).item()) > 0.99

    old = PHAEngine(generator=torch.Generator().manual_seed(seed), matrix_free=True,
                    eigensolver="fixed", **common)
    u_old, _ = old.direction(objective, sigma, t)
    assert abs(torch.dot(u_old, u_dense).item()) < 0.9      # what the parity used to be


def test_stopping_rule_ignores_an_early_ritz_gap():
    """A stretched spectrum spreads the first few Ritz values over thousands, so
    residual over theta_1 - theta_2 looks tiny long before y_1 has converged --
    that test stopped after 4 iterations at overlap 0.03-0.74 when warm-started.
    The rule discounts the second pair's residual and checks nothing before
    `min_iters`, so even a deliberately poor start runs on to the real answer."""
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    engine, objective, t = pha.engine, pha.objective, (k + 1) * pha.eta
    operator, _, _ = engine.shifted_operator(objective, t, sigma)
    _, eigenvectors = torch.linalg.eigh(engine.modified_hessian(objective, t, sigma))
    poor_guess = eigenvectors[:, -2] + 0.5 * eigenvectors[:, -1]

    _, vectors, report = lanczos_top_eigenpairs(
        operator, objective.dim, k=16, dtype=torch.float64, start=poor_guess,
        generator=torch.Generator().manual_seed(0), tolerance=0.1, return_report=True)

    assert report.converged and report.iterations > 16
    assert abs(torch.dot(vectors[:, -1], eigenvectors[:, -1]).item()) > 0.99


def test_rank_4_step_is_the_filter_on_the_exact_top_pairs():
    """Above rank 1 the filter weights several Ritz pairs and solves its width
    from all 16, so a converged top pair is not a converged step. Here every
    pair the filter weights must pass its own gap test, and the step is the same
    filter applied to eigh's top 16 pairs, with the same z, to a cosine of
    0.99999 (1.00000 at every seed tried). The rule as it was -- the top pair
    alone, reported converged all the same -- gave 0.79-0.92 here."""
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    engine, objective, n, t = pha.engine, pha.objective, pha.objective.dim, (k + 1) * pha.eta
    operator, shift, _ = engine.shifted_operator(objective, t, sigma)
    eigenvalues, eigenvectors = torch.linalg.eigh(engine.modified_hessian(objective, t, sigma))

    top_pair_only = []
    for seed in range(3):
        z = torch.randn(n, generator=_skipping_start(seed, n), dtype=torch.float64)
        exact = _filtered_step(eigenvalues[-16:], eigenvectors[:, -16:], 4.0, sigma, z)
        u, diagnostics = spectral_increment(
            operator, orthogonal_to=sigma, target_rank=4.0, dim=n, dtype=torch.float64,
            generator=torch.Generator().manual_seed(seed), normalize_to=1.0,
            spectrum_shift=shift, lanczos_tolerance=0.1)
        assert diagnostics["lanczos_converged"] and diagnostics["lanczos_pairs"] > 4
        assert abs(torch.dot(u, exact).item()) > 0.9999

        values, vectors = lanczos_top_eigenpairs(
            operator, n, k=16, dtype=torch.float64, tolerance=0.1,
            generator=torch.Generator().manual_seed(seed))
        top_pair_only.append(abs(torch.dot(_filtered_step(values, vectors, 4.0, sigma, z),
                                           exact).item()))
    assert min(top_pair_only) < 0.95


def test_above_rank_1_the_first_check_waits_for_the_fixed_count():
    """A top of the spectrum this well separated converges in a few dozen
    iterations. At rank 1 the run stops there; above it the first check waits
    for max(4k, 40) = 64, the count the fixed mode spends, so the converged mode
    never builds a step from a smaller Krylov space than the run it replaced."""
    torch.manual_seed(0)
    dim = 300
    basis, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    spectrum = torch.cat([torch.linspace(-1.0, 0.0, dim - 8, dtype=torch.float64),
                          2.0 + 0.3 * torch.arange(8, dtype=torch.float64)])
    matrix = (basis * spectrum) @ basis.T

    iterations = {}
    for rank in (1.0, 2.0):
        _, diagnostics = spectral_increment(
            lambda v: matrix @ v, target_rank=rank, dim=dim, dtype=torch.float64,
            generator=torch.Generator().manual_seed(0), lanczos_tolerance=0.1)
        assert diagnostics["lanczos_converged"]
        iterations[rank] = diagnostics["lanczos_iterations"]
    assert iterations[1.0] < 64 <= iterations[2.0]


def test_float32_round_off_is_not_reported_as_convergence():
    """A gap float32 cannot resolve ends the run at round-off, and says so.

    The floor used to be 64 machine epsilons times the spectral radius: in
    float32 at a spread of 1e5 that is 0.76, above top gaps of 0.05-0.3, so runs
    stopped after ~90 iterations at overlap 0.30-0.45 reporting converged. At
    4 eps a resolvable gap converges on the gap test (spread 3e4 here, where the
    old floor stopped at overlap 0.85), and an unresolvable one (1e5) stops on
    the floor as `at_roundoff` -- with the top vector still at overlap ~0.97.
    """
    torch.manual_seed(0)
    dim = 600
    basis, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    top = torch.tensor([0.0, -0.05, -0.15, -0.45, -0.65, -1.15], dtype=torch.float64)
    bulk = torch.linspace(-1.35, -9.15, int(0.7 * dim) - top.numel(), dtype=torch.float64)

    for spread, resolvable in ((3e4, True), (1e5, False)):
        wall = torch.linspace(-0.2 * spread, -spread, dim - top.numel() - bulk.numel(),
                              dtype=torch.float64)
        matrix = ((basis * torch.cat([top, bulk, wall])) @ basis.T).float()
        _, vectors, report = lanczos_top_eigenpairs(
            lambda v: matrix @ v, dim, k=16, dtype=torch.float32, tolerance=0.1,
            generator=torch.Generator().manual_seed(1), return_report=True)
        overlap = abs(torch.dot(vectors[:, -1].double(), basis[:, 0]).item())
        assert report.converged == resolvable and report.at_roundoff != resolvable
        assert report.iterations > 150 and overlap > (0.99 if resolvable else 0.9)


# --------------------------------------------------------------------------
# What the eigensolver reports, and the cap.
# --------------------------------------------------------------------------

def test_diagnostics_report_the_solve_and_respect_the_cap():
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    objective, t = pha.objective, (k + 1) * pha.eta
    common = dict(beta=pha.beta, potential=pha.potential, target_rank=1.0, renormalize=True,
                  matrix_free=True)

    capped = PHAEngine(generator=torch.Generator().manual_seed(0), lanczos_iters=40, **common)
    _, diagnostics = capped.direction(objective, sigma, t)
    for key in ("lanczos_iterations", "lanczos_residual", "top_gap", "lanczos_gap",
                "lanczos_pairs", "lanczos_converged", "lanczos_at_roundoff"):
        assert key in diagnostics
    assert "top_ritz_vector" not in diagnostics          # kept by the engine, not logged
    assert diagnostics["lanczos_iterations"] <= 40
    assert not diagnostics["lanczos_converged"]          # 40 is far too few here

    fixed = PHAEngine(generator=torch.Generator().manual_seed(0), lanczos_iters=40,
                      eigensolver="fixed", **common)
    _, diagnostics = fixed.direction(objective, sigma, t)
    assert diagnostics["lanczos_iterations"] == 40

    converged = PHAEngine(generator=torch.Generator().manual_seed(0), **common)
    _, diagnostics = converged.direction(objective, sigma, t)
    assert diagnostics["lanczos_converged"]
    assert 16 <= diagnostics["lanczos_iterations"] < pha.objective.dim
    assert diagnostics["top_gap"] > 0


def test_reported_residual_is_the_true_residual():
    """|beta_m s_m| is ||M y - theta y|| exactly, given full reorthogonalization;
    it costs no Hessian-vector product, which is why the rule can afford it."""
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    engine, objective, t = pha.engine, pha.objective, (k + 1) * pha.eta
    operator, _, _ = engine.shifted_operator(objective, t, sigma)

    for tolerance, num_iters in ((None, 64), (0.1, None)):
        values, vectors, report = lanczos_top_eigenpairs(
            operator, objective.dim, k=16, num_iters=num_iters, dtype=torch.float64,
            generator=torch.Generator().manual_seed(0), tolerance=tolerance,
            return_report=True)
        y = vectors[:, -1]
        true = (operator(y) - values[-1] * y).norm().item()
        assert report.residual == pytest.approx(true, rel=1e-6, abs=1e-9)
        assert report.top_gap == pytest.approx((values[-1] - values[-2]).item())


def test_fixed_mode_reports_whether_its_steps_converged():
    """The old mode's steps are wrong mid-run, and now it says so."""
    pha, sigma, k = _mid_run(n=1000, steps=50, fraction=0.6)
    fixed = PurePHA(pha.objective, beta=pha.beta, eta=pha.eta, q_star=pha.q_star,
                    potential=pha.potential, target_rank=1.0, seed=0, matrix_free=True,
                    select_sign=True, renormalize=True, eigensolver="fixed")
    _, diagnostics = fixed.step(k, sigma)
    assert diagnostics["lanczos_iterations"] == 64
    assert diagnostics["lanczos_converged"] is False


# --------------------------------------------------------------------------
# The warm start: same random stream, sensible resets.
# --------------------------------------------------------------------------

def test_warm_start_draws_what_a_cold_start_draws():
    """The start vector is drawn either way, so every later draw -- the
    increment's z, the final rounding -- stays paired with cold-start runs."""
    torch.manual_seed(0)
    dim = 200
    matrix = torch.randn(dim, dim, dtype=torch.float64)
    matrix = (matrix + matrix.T) / 2
    guess = torch.linalg.eigh(matrix)[1][:, -1]

    states = []
    for start in (None, guess):
        generator = torch.Generator().manual_seed(7)
        spectral_increment(lambda v: matrix @ v, target_rank=1, dim=dim, dtype=torch.float64,
                           generator=generator, lanczos_start=start, lanczos_tolerance=0.1)
        states.append(generator.get_state())
    assert torch.equal(states[0], states[1])


def test_converged_and_fixed_runs_consume_the_same_random_stream():
    """A whole matrix-free run: different eigensolvers, identical draws, so a
    comparison between them is paired step for step and rounding for rounding."""
    objective = SKObjective(600, seed=0)
    common = dict(beta=3.0, eta=0.1, q_star=0.9, target_rank=1, seed=4, matrix_free=True)
    runs = [PurePHA(objective, eigensolver=mode, **common) for mode in ("fixed", "converged")]
    for pha in runs:
        sigma = pha.initial_iterate()
        for k in range(pha.steps):
            sigma, _ = pha.step(k, sigma)
    assert runs[1].engine.last_ritz_vector is not None
    assert torch.equal(runs[0].generator.get_state(), runs[1].generator.get_state())


def test_warm_start_is_dropped_when_the_problem_changes():
    """An engine reused on an objective of another size cannot start from the
    old vector; it starts cold instead of failing."""
    engine = PHAEngine(beta=3.0, potential=RelaxedBinaryEntropy(), target_rank=1.0,
                       generator=torch.Generator().manual_seed(0), matrix_free=True)
    for n in (40, 50):
        objective = SKObjective(n, seed=0)
        sigma = 0.1 * torch.ones(n, dtype=torch.float64)
        u, _ = engine.direction(objective, sigma, 0.3)
        assert u.shape == (n,) and engine.last_ritz_vector.shape == (n,)
    assert engine.lanczos_start(60, torch.device("cpu")) is None
    assert engine.last_ritz_vector is None


def test_warm_start_can_be_switched_off():
    """The converged eigensolver without its warm start: the ablation, and the
    way around the warm start's blind spot (a start that is a non-top eigenvector)."""
    engine = PHAEngine(beta=3.0, potential=RelaxedBinaryEntropy(), target_rank=1.0,
                       generator=torch.Generator().manual_seed(0), matrix_free=True,
                       warm_start=False)
    objective = SKObjective(40, seed=0)
    _, diagnostics = engine.direction(objective, 0.1 * torch.ones(40, dtype=torch.float64), 0.3)
    assert engine.last_ritz_vector is not None and diagnostics["lanczos_converged"]
    assert engine.lanczos_start(40, torch.device("cpu")) is None


def test_the_kept_ritz_vector_does_not_hold_the_basis():
    """The engine keeps the top Ritz vector between steps for the warm start. As
    a column view of the lifted Ritz basis it kept the whole dim x m buffer alive
    -- 5.6 MB behind a 12.8 KB vector at n = 1,600 -- so it keeps a copy."""
    objective = SKObjective(200, seed=0)
    for eigensolver in ("converged", "fixed"):
        engine = PHAEngine(beta=3.0, potential=RelaxedBinaryEntropy(), target_rank=1.0,
                           generator=torch.Generator().manual_seed(0), matrix_free=True,
                           eigensolver=eigensolver)
        engine.direction(objective, 0.1 * torch.ones(200, dtype=torch.float64), 0.3)
        vector = engine.last_ritz_vector
        assert vector.untyped_storage().nbytes() == vector.numel() * vector.element_size()


def test_unknown_eigensolver_is_rejected():
    with pytest.raises(ValueError, match="eigensolver"):
        PHAEngine(beta=1.0, potential=RelaxedBinaryEntropy(), target_rank=1.0,
                  eigensolver="exact")


# --------------------------------------------------------------------------
# The old mode reproduces the original.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_fixed_count_lanczos_is_the_original_routine(dtype):
    torch.manual_seed(0)
    for dim, num_iters in ((80, 64), (300, 64), (40, 40), (10, 64), (2, 2)):
        matrix = torch.randn(dim, dim, dtype=dtype)
        matrix = (matrix + matrix.T) / 2
        old = _lanczos_ritz_original(lambda v: matrix @ v, dim, num_iters, dtype=dtype,
                                    generator=torch.Generator().manual_seed(3))
        new = _lanczos_ritz(lambda v: matrix @ v, dim, num_iters, dtype=dtype,
                            generator=torch.Generator().manual_seed(3))
        assert torch.equal(old[0], new[0]) and torch.equal(old[1], new[1])


def test_fixed_mode_pure_pha_is_the_original_run(monkeypatch):
    """The whole matrix-free step in the old mode -- engine, filter, sign,
    every draw -- against the same run on the original Lanczos, iterate for
    iterate. Any start vector or stopping rule leaking into the old mode, or
    any extra draw, breaks the equality."""
    objective = SKObjective(96, seed=1)
    common = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=2, matrix_free=True,
                  select_sign=True, renormalize=True, eigensolver="fixed")

    def run():
        algorithm = PurePHA(objective, **common)
        sigma, iterates = algorithm.initial_iterate(), []
        for k in range(algorithm.steps):
            sigma, _ = algorithm.step(k, sigma)
            iterates.append(sigma)
        return iterates, algorithm.round(sigma)

    current, current_rounding = run()

    def reference(hvp, dim, num_iters, device=None, dtype=None, generator=None, *,
                  start=None, tolerance=None, **_):
        assert start is None and tolerance is None, "the fixed mode is cold and fixed-length"
        values, vectors = _lanczos_ritz_original(hvp, dim, num_iters, device, dtype, generator)
        return values, vectors, LanczosReport(iterations=num_iters, residual=math.nan,
                                              top_gap=math.nan, gap=math.nan, pairs=1,
                                              converged=False)

    monkeypatch.setattr(hessian, "_lanczos_ritz", reference)
    old, old_rounding = run()

    assert len(current) == len(old)
    assert all(torch.equal(a, b) for a, b in zip(current, old))
    assert torch.equal(current_rounding, old_rounding)
