"""Integrity tests for Pure PHA and the spectral increment.

The SK model is the only place PHA can be checked against a known answer -- it
is the case Jekel-Sandhu-Shi actually prove -- so the validation here is
against the Parisi ground-state density rather than against the algorithm's own
previous output.
"""

import math

import pytest
import torch

from pha.objectives import SKObjective
from pha.pure import PurePHA
from pha.spectral import (
    effective_rank,
    lorentzian_weights,
    spectral_increment,
    width_for_target_rank,
)

# Practical defaults, not the theorem's regime (beta = 10/eps, eta = Theta(e^-beta^2)).
FAST = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=11)


# --------------------------------------------------------------------------
# Structural invariants. These hold exactly and are cheap, so they are the
# first thing to check when a run looks wrong.
# --------------------------------------------------------------------------

def test_radius_schedule_is_exact():
    """||sigma_k||^2 == k * eta * n, by Pythagoras on orthogonal increments.

    Increments are drawn orthogonal to the current iterate and normalized to
    sqrt(n), so the radius is determined, not approximate. Any drift here means
    the orthogonal projection or the normalization has been broken.
    """
    n = 60
    result = PurePHA(SKObjective(n, seed=0), **FAST).run()

    assert result.trace.max_radius_error() < 1e-12, (
        f"radius drifted by {result.trace.max_radius_error():.2e}"
    )
    for k, radius_sq in enumerate(result.trace.radius_sq):
        assert radius_sq == pytest.approx((k + 1) * FAST["eta"] * n, rel=1e-9)


def test_starts_at_the_origin():
    """sigma_0 = 0 -- PHA builds the solution outward (Algorithm 1, line 6)."""
    n = 40
    pha = PurePHA(SKObjective(n, seed=0), **FAST)
    result = pha.run()

    first_radius_sq = result.trace.radius_sq[0]
    assert first_radius_sq == pytest.approx(FAST["eta"] * n, rel=1e-9), (
        "first iterate is not one step from the origin"
    )


def test_clock_advances():
    """`t` runs k*eta, not a constant. A frozen clock is the bug in the old code."""
    result = PurePHA(SKObjective(40, seed=0), **FAST).run()

    assert len(set(result.trace.clock)) == len(result.trace.clock)
    assert result.trace.clock == sorted(result.trace.clock)
    assert result.trace.clock[-1] == pytest.approx(FAST["q_star"], abs=FAST["eta"])


def test_rounding_is_to_the_cube_corners_and_unbiased():
    n = 2000
    pha = PurePHA(SKObjective(4, seed=0), **FAST)
    sigma = torch.full((n,), 0.6, dtype=torch.float64)

    rounded = pha.round(sigma)

    assert set(rounded.unique().tolist()) <= {-1.0, 1.0}
    assert rounded.mean().item() == pytest.approx(0.6, abs=0.05)


# --------------------------------------------------------------------------
# The spectral filter -- the failure mode in #11 was that its width was set
# on a scale that does not survive contact with the actual spectrum.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("target", [1, 2, 5, 20])
def test_filter_hits_its_target_effective_rank(target):
    eigenvalues = torch.linspace(-6.7, 0.17, 300, dtype=torch.float64)
    width = width_for_target_rank(eigenvalues, target)
    got = effective_rank(lorentzian_weights(eigenvalues, width))
    assert got == pytest.approx(target, rel=0.10)


def test_filter_is_invariant_to_spectrum_rescaling():
    """The #11 regression: a filter width tied to an absolute scale, or to the
    spectral range, silently collapses when the spectrum is rescaled."""
    base = torch.linspace(-6.7, 0.17, 300, dtype=torch.float64)
    ranks = []
    for scale in (0.01, 1.0, 100.0):
        eigenvalues = base * scale
        width = width_for_target_rank(eigenvalues, 5)
        ranks.append(effective_rank(lorentzian_weights(eigenvalues, width)))

    for r in ranks:
        assert r == pytest.approx(5, rel=0.10), f"effective ranks across scales: {ranks}"


def test_filter_survives_a_huge_outlier_block():
    """The barrier pins coordinates at the cube wall to one enormous eigenvalue.

    That block moved the SK spectral range from ~6 to ~500,000 mid-run, which
    is what made a range-relative width degenerate into isotropic noise.
    """
    eigenvalues = torch.cat([
        torch.full((140,), -5.0e5, dtype=torch.float64),   # coordinates at the wall
        torch.linspace(0.7, 2.9, 60, dtype=torch.float64),  # the informative part
    ])
    width = width_for_target_rank(eigenvalues, 3)
    assert effective_rank(lorentzian_weights(eigenvalues, width)) == pytest.approx(3, rel=0.15)


def test_increment_is_orthogonal_and_normalized():
    torch.manual_seed(0)
    dim = 50
    hessian = torch.randn(dim, dim, dtype=torch.float64)
    hessian = (hessian + hessian.T) / 2
    sigma = torch.randn(dim, dtype=torch.float64)

    u, _ = spectral_increment(hessian, orthogonal_to=sigma, target_rank=3,
                              normalize_to=math.sqrt(dim))

    assert torch.dot(u, sigma).abs().item() < 1e-8
    assert u.norm().item() == pytest.approx(math.sqrt(dim), rel=1e-9)


def test_target_rank_one_is_the_top_eigenvector():
    """rank 1 should reduce to Subag's deterministic step, up to sign."""
    torch.manual_seed(0)
    dim = 40
    hessian = torch.randn(dim, dim, dtype=torch.float64)
    hessian = (hessian + hessian.T) / 2
    top = torch.linalg.eigh(hessian).eigenvectors[:, -1]

    u, _ = spectral_increment(hessian, target_rank=1, normalize_to=1.0)

    assert torch.dot(u, top).abs().item() == pytest.approx(1.0, abs=0.05)


# --------------------------------------------------------------------------
# Validation against the known answer.
# --------------------------------------------------------------------------

def test_reaches_a_substantial_fraction_of_the_parisi_ground_state():
    """The end-to-end check: PHA must find genuinely low-energy configurations.

    Measured on this implementation, energy density lands at ~0.83-0.95 across
    n = 100..800 against a Parisi ground state of 1.0793, improving with n.
    The bound below is deliberately loose -- it is a regression guard against
    the algorithm degenerating into a random walk (which scores ~0.0), not a
    claim about optimality.

    It does NOT currently beat steepest-ascent local search, and it plateaus at
    ~0.93 rather than converging to 1.0793 as eta shrinks. The most likely
    cause is `RelaxedBinaryEntropy`: the theorem's potential is the
    Fenchel-Legendre dual of the Parisi PDE solution, and the objective is only
    constant along the optimal path for that potential.
    """
    n = 200
    objective = SKObjective(n, seed=0)
    result = PurePHA(objective, beta=3.0, eta=0.02, q_star=0.9,
                     target_rank=1, seed=1).run()

    random_baseline = abs(objective.random_energy_density(seed=2))
    ratio = result.energy_density / SKObjective.GROUND_STATE_DENSITY

    assert result.energy_density > 10 * max(random_baseline, 0.01)
    assert 0.6 < ratio < 1.05, f"energy density {result.energy_density:.4f} (ratio {ratio:.2f})"


def test_energy_improves_over_the_run():
    result = PurePHA(SKObjective(120, seed=0), beta=3.0, eta=0.02,
                     q_star=0.9, target_rank=1, seed=1).run()
    trace = result.trace.energy_density

    early = sum(trace[:5]) / 5
    late = sum(trace[-5:]) / 5
    assert late > early, f"energy did not improve: {early:.3f} -> {late:.3f}"


def test_is_deterministic_given_a_seed():
    objective = SKObjective(60, seed=0)
    a = PurePHA(objective, **FAST).run()
    b = PurePHA(objective, **FAST).run()
    assert a.energy_density == pytest.approx(b.energy_density, rel=1e-12)


def test_rejects_an_eta_larger_than_q_star():
    with pytest.raises(ValueError):
        PurePHA(SKObjective(10, seed=0), eta=2.0, q_star=1.0)


# --------------------------------------------------------------------------
# Matrix-free path. The dense path is exact but O(dim^3) per step and
# O(dim^2) in memory; the operator path is the only one that runs at large
# scale. They must agree where both are affordable.
# --------------------------------------------------------------------------

def test_operator_and_dense_paths_agree():
    """Same filter, same increment statistics, whether H is a matrix or v -> Hv.

    The Lorentzian already suppresses everything far from the top of the
    spectrum, so the eigenpairs Lanczos truncates are ones the dense path would
    have weighted to near zero. Compared on the realized effective rank and the
    top eigenvalue rather than on the sampled vector, since the two paths
    consume the generator differently.
    """
    torch.manual_seed(0)
    dim = 80
    hessian = torch.randn(dim, dim, dtype=torch.float64)
    hessian = (hessian + hessian.T) / 2

    _, dense = spectral_increment(hessian, target_rank=3, normalize_to=1.0)
    _, operator = spectral_increment(
        lambda v: hessian @ v, target_rank=3, normalize_to=1.0,
        dim=dim, krylov_rank=24, dtype=torch.float64,
    )

    assert operator["lambda_max"] == pytest.approx(dense["lambda_max"], rel=1e-6)
    assert operator["filter_effective_rank"] == pytest.approx(
        dense["filter_effective_rank"], rel=0.2)
    assert operator["spectrum_is_truncated"] and not dense["spectrum_is_truncated"]


def test_operator_path_requires_dim():
    with pytest.raises(ValueError, match="dim"):
        spectral_increment(lambda v: v, target_rank=2)


def test_target_rank_must_be_below_krylov_rank():
    """The filter cannot pass more directions than Lanczos returned.

    Asking for an effective rank at or above `krylov_rank` silently degenerates
    into "use every direction we have" -- the isotropic failure mode of #11 in
    new clothing. Fail loudly instead.
    """
    with pytest.raises(ValueError, match="krylov_rank"):
        spectral_increment(lambda v: v, target_rank=16, dim=100, krylov_rank=8)


def test_pure_pha_matrix_free_matches_dense_on_sk():
    """Same SK instance, both paths, comparable energy."""
    objective = SKObjective(120, seed=0)
    common = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=5)

    dense = PurePHA(objective, matrix_free=False, **common).run()
    free = PurePHA(objective, matrix_free=True, krylov_rank=24, **common).run()

    assert dense.trace.max_radius_error() < 1e-12
    assert free.trace.max_radius_error() < 1e-12
    # Different RNG consumption, so not bit-identical -- but the same algorithm
    # on the same landscape should land in the same neighbourhood. Compared
    # before rounding: the rounding draws differ between the paths too, and at
    # n = 120 their spread (sd 0.06 a run over 12 seeds) alone breaks a 0.15
    # tolerance about one seed in twelve. This seed passed on the rounded energy
    # under the old fixed-count Lanczos and fails it under the converged one
    # (0.951 against dense 0.743), with the 12-seed means at 0.870 and 0.852.
    assert free.relaxed_energy_density == pytest.approx(dense.relaxed_energy_density, abs=0.15)


def test_matrix_free_is_the_default_only_for_large_problems():
    assert not PurePHA(SKObjective(60, seed=0)).matrix_free
    assert PurePHA(SKObjective(PurePHA.DENSE_DIM_LIMIT + 1, seed=0)).matrix_free


# --------------------------------------------------------------------------
# Section 5 renormalisation and the Theorem 4.1 resolvent.
# --------------------------------------------------------------------------

def test_renormalisation_makes_the_trace_identity_exact():
    """`2 beta^2 tr_n(D^-2) = 1` is the hypothesis Theorem 4.1 is stated under."""
    from pha.tap import renormalize

    torch.manual_seed(0)
    curvature = torch.rand(400, dtype=torch.float64) * 2 + 0.5
    D, _ = renormalize(curvature, beta=3.0)

    assert float(2 * 3.0 ** 2 * D.pow(-2).mean()) == pytest.approx(1.0, abs=1e-12)


def test_renormalisation_is_a_no_op_when_the_identity_already_holds():
    """The scale factor is sqrt(2 beta^2 E[v^2]) -- the self-consistency
    quantity itself, so a potential that already satisfies it is left alone."""
    from pha.tap import renormalize

    beta = 3.0
    # Choose curvature so that E[v^2] = 1/(2 beta^2) exactly.
    v = torch.full((256,), 1.0 / (2 * beta ** 2) ** 0.5, dtype=torch.float64)
    _, scale = renormalize(1.0 / v, beta)
    assert scale == pytest.approx(1.0, abs=1e-12)


def test_dense_and_matrix_free_paths_share_the_renormalisation():
    """They drifted apart once: only the matrix-free branch was wired, so an
    ablation showed the renormalisation having exactly zero effect at every
    dimension below DENSE_DIM_LIMIT -- which reads as a finding, not a bug."""
    objective = SKObjective(60, seed=0)
    common = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=3)

    off = PurePHA(objective, renormalize=False, **common)
    on = PurePHA(objective, renormalize=True, **common)
    sigma = off.initial_iterate()

    assert not off.matrix_free                      # this is the dense path
    assert not torch.allclose(off.entropy_diagonal(0.05, sigma),
                              on.entropy_diagonal(0.05, sigma))


def test_resolvent_centre_tracks_the_idealised_spectral_edge():
    """Theorem 4.1(1): a~ approximates 2 beta^2 tr_n(D^-1)."""
    from pha.tap import renormalize, resolvent_center_width

    torch.manual_seed(0)
    beta, dim = 3.0, 512
    D, _ = renormalize(torch.rand(dim, dtype=torch.float64) * 2 + 0.5, beta)
    center, width = resolvent_center_width(D, beta, dim)

    edge = float(2 * beta ** 2 * D.pow(-1).mean())
    assert width > 0
    assert 0.3 * edge < center < 1.3 * edge


def test_resolvent_reaches_both_paths():
    """Guards the bug that hit twice: an edit landing on only one branch.

    The dense and matrix-free branches build the increment separately, so a
    flag wired into one and not the other produces an ablation column that is
    identical to its neighbour -- which reads as "this component does nothing"
    rather than "this component never ran".
    """
    objective = SKObjective(60, seed=0)
    common = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=5)

    dense_off = PurePHA(objective, use_resolvent=False, matrix_free=False, **common)
    dense_on = PurePHA(objective, use_resolvent=True, matrix_free=False, **common)
    # The converged eigensolver sends the resolvent to the dense path at this
    # size (PHAEngine.RESOLVENT_DENSE_LIMIT); the fixed one keeps it matrix-free.
    free_off = PurePHA(objective, use_resolvent=False, matrix_free=True,
                       krylov_rank=16, eigensolver="fixed", **common)
    free_on = PurePHA(objective, use_resolvent=True, matrix_free=True,
                      krylov_rank=16, eigensolver="fixed", **common)

    for off, on in ((dense_off, dense_on), (free_off, free_on)):
        sigma = off.initial_iterate()
        a, _ = off.step(0, sigma)
        b, d = on.step(0, sigma)
        assert not torch.allclose(a, b), "the resolvent flag changed nothing"
        assert d["spectrum_is_truncated"] == on.matrix_free


def test_converged_eigensolver_takes_the_resolvent_dense():
    """Theorem 4.1's filter spans ~40-60 directions at simulable n, and the
    matrix-free path keeps 16 Ritz pairs -- it truncated the filter without a
    word. Where the dimension allows it the converged eigensolver goes dense,
    and its step then matches the dense path's exactly."""
    objective = SKObjective(60, seed=0)
    common = dict(beta=3.0, eta=0.05, q_star=0.9, target_rank=1, seed=5, use_resolvent=True)
    free = PurePHA(objective, matrix_free=True, krylov_rank=16, **common)
    dense = PurePHA(objective, matrix_free=False, **common)

    sigma = free.initial_iterate()
    a, diagnostics = free.step(0, sigma)
    b, _ = dense.step(0, sigma)
    assert not diagnostics["spectrum_is_truncated"]
    assert torch.equal(a, b)


def test_select_sign_is_off_by_default_and_changes_the_step():
    """Algorithm 2 line 10 draws u_k ~ N(0, Q_k^2) with no sign choice.

    `select_sign` is a documented deviation, so it must be opt-in, and when it
    is on it must actually pick the better of the two candidates.
    """
    obj = SKObjective(64, seed=0)
    assert PurePHA(obj, beta=2.0, eta=0.1, q_star=0.8).select_sign is False

    pha = PurePHA(obj, beta=2.0, eta=0.1, q_star=0.8, seed=0,
                  matrix_free=False, select_sign=True)
    sigma = pha.initial_iterate()
    for k in range(pha.steps):
        nxt, _ = pha.step(k, sigma)
        increment = nxt - sigma
        assert obj.value(sigma + increment) >= obj.value(sigma - increment)
        sigma = nxt


def test_resolvent_implies_renormalisation():
    """Theorem 4.1 defines a~/b~ only for D with 2 beta^2 tr(D^-2) = 1.

    Section 5's renormalisation is what establishes that hypothesis, so asking
    for the resolvent filter without it is not a configuration of the
    algorithm -- the constructor must couple them rather than allow it.
    """
    obj = SKObjective(64, seed=0)
    pha = PurePHA(obj, beta=2.0, eta=0.1, q_star=0.8,
                  renormalize=False, use_resolvent=True)
    assert pha.renormalize is True


def test_barrier_spread_is_logged_and_zero_at_the_origin():
    """At sigma = 0 every coordinate sees the same Lambda'', so the potential is a
    uniform shift and cannot steer the step: spread exactly zero. Once the
    iterate moves the coordinates differ and the spread is positive."""
    pha = PurePHA(SKObjective(40, seed=0), **FAST)
    sigma = pha.initial_iterate()
    sigma, first = pha.step(0, sigma)
    assert first["barrier_std"] == pytest.approx(0.0, abs=1e-12)
    assert first["barrier_spread_ratio"] == pytest.approx(0.0, abs=1e-12)
    _, later = pha.step(1, sigma)
    for key in ("barrier_mean", "barrier_std", "barrier_min", "barrier_max", "barrier_spread_ratio"):
        assert math.isfinite(later[key])
    assert later["barrier_std"] > 0
    assert later["barrier_min"] <= later["barrier_mean"] <= later["barrier_max"]


# --------------------------------------------------------------------------
# The random-direction control: everything but the direction is PHA's.
# --------------------------------------------------------------------------

class _NoHessian:
    """An objective whose curvature must never be asked for."""

    def __init__(self, inner):
        self.inner, self.dim = inner, inner.dim

    def value(self, sigma):
        return self.inner.value(sigma)

    def hessian(self, sigma):
        raise AssertionError("the random control computed a Hessian")

    def hessian_operator(self, sigma):
        raise AssertionError("the random control computed a Hessian-vector product")


def test_random_increment_keeps_the_schedule_and_spends_no_curvature():
    """increment="random" draws an isotropic step, projected off sigma and
    scaled like the spectral one, so the radius schedule stays exact and no
    Hessian is touched; the sign choice still applies."""
    n, k_steps = 60, 6
    objective = _NoHessian(SKObjective(n, seed=0))
    pha = PurePHA(objective, **FAST, increment="random", select_sign=True)
    sigma = pha.initial_iterate()
    for k in range(k_steps):
        new, diagnostics = pha.step(k, sigma)
        step = new - sigma
        assert diagnostics["increment"] == "random"
        assert step.norm().item() == pytest.approx(math.sqrt(FAST["eta"] * n), rel=1e-9)
        if k > 0:
            assert abs(torch.dot(step, sigma).item()) < 1e-9 * step.norm().item() * sigma.norm().item()
        assert objective.value(new) >= objective.value(sigma - step) - 1e-12   # the better sign
        sigma = new
    assert (sigma @ sigma).item() == pytest.approx(k_steps * FAST["eta"] * n, rel=1e-9)


def test_random_increment_is_not_the_spectral_step():
    """Same state and seed, different direction: the control replaces the step."""
    n = 60
    spectral = PurePHA(SKObjective(n, seed=0), **FAST)
    control = PurePHA(SKObjective(n, seed=0), **FAST, increment="random")
    sigma = spectral.initial_iterate()
    a, _ = spectral.step(0, sigma)
    b, _ = control.step(0, sigma)
    cosine = abs(torch.dot(a, b).item()) / (a.norm().item() * b.norm().item())
    assert cosine < 0.5


def test_unknown_increment_is_rejected():
    with pytest.raises(ValueError, match="increment"):
        PurePHA(SKObjective(20, seed=0), **FAST, increment="isotropic")
