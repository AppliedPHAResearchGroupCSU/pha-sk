"""
Lanczos for the top of the modified Hessian's spectrum, matrix-free.

PHA steps along the top eigenvectors of beta * Hess H - diag(barrier). Above a
few hundred spins they are computed from Hessian-vector products alone, and the
barrier stretches the spectrum enough that a fixed iteration count is not safe:
see `_lanczos_ritz` for the stopping rule and the measurements behind it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import functools
import math

import torch


#: The converged eigensolver's stopping rule (see `_lanczos_ritz` for why these
#: values): every Ritz pair the step's filter weights must have a residual
#: within this fraction of the gaps to its neighbours...
LANCZOS_GAP_TOLERANCE = 0.1
#: ...or have reached round-off against the spectral scale -- this, or four
#: machine epsilons of the operator's dtype, whichever is larger -- past which
#: no gap can be resolved. A stop there is reported as `at_roundoff`, not as
#: converged.
LANCZOS_SCALE_TOLERANCE = 1e-10
#: No convergence check before this many iterations.
LANCZOS_MIN_ITERS = 16
#: Iterations between convergence checks.
LANCZOS_CHECK_EVERY = 4
#: The iteration cap when stopping on convergence and no cap is given. On SK at
#: beta = 20, n = 1,600, K = 200 the rule needed 256-260 iterations a step on
#: average over three runs and 688 at most; at 8 matched mid-run states it
#: needed 322 on average at n = 1,600 and 417 at 3,200 (checked every m/8, which
#: overshoots by ~6%). Lanczos needs ~sqrt(spread / gap) iterations and SK's
#: top gaps shrink like n^(-2/3), so n^(1/3) -- 1.26x per doubling, against the
#: 1.30x measured -- puts the worst steps near 1,760 at n = 25,600. Above
#: target_rank 1 more pairs must converge, which costs more: on 14 SK states at
#: n = 1,600, 335 iterations at rank 1, 478 at rank 2 and 538 at rank 4 (884 at
#: most). Some steps at n = 25,600 do reach the cap. Past the cap
#: `lanczos_converged` reports False; the basis grows as it fills, so the cap
#: costs memory only on the steps that need it.
LANCZOS_CONVERGED_CAP = 2048
#: Weight of the cold-start vector kept in a warm start.
LANCZOS_START_MIX = 1e-2


@dataclass(frozen=True)
class LanczosReport:
    """What one Lanczos run did, from quantities it computes anyway.

    For a Ritz pair (theta, y = Q s) of the m-step tridiagonal T,
    ||M y - theta y|| = |beta_m s_m|: the norm of the next Lanczos vector times
    the last entry of the pair's eigenvector of T. So the residual costs no
    Hessian-vector product, and with a fully reorthogonalized basis it is the
    true residual down to round-off. Below that the estimate keeps falling while
    the true residual does not -- in float32, at a spread of 1e4, it read 3.1e-4
    against a true 3.7e-3 -- which is why a stop at round-off is reported as
    such rather than as converged.

    The rule tests the pairs the step's filter weights (`pairs` of them, the top
    pair alone at target_rank 1), and `residual`, `gap` and `converged` cover all
    of them. `top_gap` is theta_1 - theta_2 whichever pairs were tested.
    """

    iterations: int           # Lanczos steps taken, one Hessian-vector product each
    residual: float           # the largest ||M y_j - theta_j y_j|| over the tested pairs
    top_gap: float            # theta_1 - theta_2; nan when there is one Ritz value
    gap: float                # the smallest Ritz gap beside a tested pair
    pairs: int                # how many top Ritz pairs the rule tested
    converged: bool           # every tested pair passed its gap test
    #: Stopped with a tested pair at round-off and no gap to certify it against:
    #: as converged as the dtype allows, which is not the same thing.
    at_roundoff: bool = False


def _tridiagonal(alphas: torch.Tensor, betas: torch.Tensor, m: int) -> torch.Tensor:
    T = torch.diag(alphas[:m])
    if m > 1:
        T = T + torch.diag(betas[:m - 1], 1) + torch.diag(betas[:m - 1], -1)
    return T


@functools.lru_cache(maxsize=1)
def _eigh_tridiagonal():
    """scipy's tridiagonal eigensolver, or None without scipy (scikit-learn brings it)."""
    try:
        from scipy.linalg import eigh_tridiagonal
    except ImportError:
        return None
    return eigh_tridiagonal


def _top_ritz(alphas: torch.Tensor, betas: torch.Tensor, m: int,
              count: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The top `count` eigenpairs of the m-step tridiagonal, and its spectral radius.

    Values ascending, T's eigenvectors as columns, both in float64 on the CPU
    whatever the operator's dtype and device (MPS has no float64, hence the
    CPU). A float32 eigh of a tridiagonal this ill-scaled costs accuracy the
    basis has: at a spread of 1e5, gap 0.05 and 300 iterations, the float32
    eigh's top Ritz vector overlapped the top eigenvector 0.9555 and a float64
    eigh of the same T 0.9992.

    The check needs only the top few pairs, so it does not pay for a full
    eigendecomposition. torch.linalg.eigh of the whole T took ~0.05 s at
    m = 1,024 and ~0.6 s at 2,048 -- enough that checks had to thin out to every
    m/8 iterations, overshooting the stop by 6% of the Hessian-vector products
    on SK at n = 1,600 -- where bisection and inverse iteration
    (scipy.linalg.eigh_tridiagonal) find the top 17 pairs in ~5 and ~10 ms.
    """
    d = alphas[:m].cpu().double()
    e = betas[:max(m - 1, 0)].cpu().double()
    count = max(1, min(count, m))
    solve = _eigh_tridiagonal()
    if solve is None or m == 1 or not bool(torch.isfinite(d).all() and torch.isfinite(e).all()):
        values, vectors = torch.linalg.eigh(_tridiagonal(d, e, m))
        radius = max(abs(values[0].item()), abs(values[-1].item()))
        return values[-count:], vectors[:, -count:], radius
    diagonal, off = d.numpy(), e.numpy()
    values, vectors = solve(diagonal, off, select="i", select_range=(m - count, m - 1))
    bottom = values[0] if count == m else solve(diagonal, off, eigvals_only=True, select="i",
                                                select_range=(0, 0))[0]
    radius = max(abs(float(bottom)), abs(float(values[-1])))
    return torch.from_numpy(values), torch.from_numpy(vectors), radius


def _ritz_report(values: torch.Tensor, vectors_T: torch.Tensor, next_beta: float,
                 iterations: int, tolerance: float, floor: float, radius: float, *,
                 keep: int | None = None,
                 weights: Callable[[torch.Tensor], torch.Tensor] | None = None,
                 exhausted: bool = False) -> LanczosReport:
    """Which top Ritz pairs the stopping rule tests, and how they stand against it.

    `values` (ascending) and `vectors_T` are the top Ritz pairs of T: the `keep`
    the caller keeps and the next one down, the lowest kept pair's neighbour.
    `weights` maps the kept Ritz values to the step's filter weights, and the
    top pair and every pair with sqrt(w_j) at least `tolerance` of the largest
    are tested; without it, or with `keep=None`, the top pair alone is.
    `exhausted` says the Krylov space is invariant and `values` hold all of
    T's, so nothing lies below them.
    """
    theta = values.flip(0).tolist()                                    # top first
    residuals = (abs(next_beta) * vectors_T[-1].abs()).flip(0).tolist()  # |beta_m s_m|
    count = len(theta)
    kept = 1 if keep is None else max(1, min(keep, count))
    tested = {0}
    if weights is not None and kept > 1:
        # A pair's amplitude in the step is sqrt(w_j); one below `tolerance` of
        # the largest stays within tolerance even when its Ritz vector is wrong.
        w = weights(values[-kept:]).flip(0).tolist()
        largest = max(w)
        if math.isfinite(largest) and largest > 0:
            tested |= {j for j, x in enumerate(w) if x >= tolerance ** 2 * largest}

    # Ritz values closer than round-off cannot be told apart, so they are tested
    # as one cluster: the largest residual among them against the gaps outside.
    tie = floor * radius
    clusters = [[0]]
    for j in range(1, count):
        if theta[j - 1] - theta[j] <= tie:
            clusters[-1].append(j)
        else:
            clusters.append([j])

    worst, nearest, passed, settled = 0.0, math.inf, True, True
    for c, members in enumerate(clusters):
        if tested.isdisjoint(members):
            continue
        r = max(residuals[j] for j in members)
        up = down = math.inf
        if c > 0:                    # some eigenvalue lies within r of each Ritz value
            above = clusters[c - 1]
            up = theta[above[-1]] - theta[members[0]]
            nearest = min(nearest, up)
            up -= max(residuals[j] for j in above)
        if c + 1 < len(clusters):
            below = clusters[c + 1]
            down = theta[members[-1]] - theta[below[0]]
            nearest = min(nearest, down)
            down -= max(residuals[j] for j in below)
        elif not exhausted:
            down = -math.inf         # nothing computed below it to measure against
        ok = r <= tolerance * min(up, down)
        passed = passed and ok
        settled = settled and (ok or r <= tie)
        worst = max(worst, r)
    return LanczosReport(iterations=iterations, residual=worst,
                         top_gap=theta[0] - theta[1] if count > 1 else math.nan,
                         gap=nearest if math.isfinite(nearest) else math.nan,
                         pairs=len(tested), converged=passed,
                         at_roundoff=settled and not passed)


def _start_vector(start: torch.Tensor, cold: torch.Tensor, mix: float) -> torch.Tensor:
    """The warm start, with `mix` of the cold-start vector kept in it."""
    if start.numel() != cold.numel():
        raise ValueError(f"start has {start.numel()} entries, the operator {cold.numel()}")
    warm = start.detach().reshape(-1)
    if warm.device != cold.device or warm.dtype != cold.dtype:
        warm = warm.cpu().to(cold.dtype).to(cold.device)      # via the CPU: MPS has no float64
    norm = warm.norm()
    if not bool(torch.isfinite(norm)) or float(norm) == 0.0:
        return cold
    mixed = warm / norm + mix * cold
    return mixed / mixed.norm()


def _lanczos_ritz(
    hvp: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    num_iters: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
    *,
    start: torch.Tensor | None = None,
    start_mix: float = LANCZOS_START_MIX,
    tolerance: float | None = None,
    scale_tolerance: float = LANCZOS_SCALE_TOLERANCE,
    min_iters: int = LANCZOS_MIN_ITERS,
    check_every: int = LANCZOS_CHECK_EVERY,
    keep: int | None = None,
    weights: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, LanczosReport]:
    """Lanczos tridiagonalization with full reorthogonalization.

    Returns `(ritz_values, ritz_vectors, report)` with values ascending and
    vectors lifted back into the full `dim`-dimensional space. This is the
    shared core: the extremal eigenvalues and the top-k eigenpairs are both
    slices of it. `report` (a `LanczosReport`) says how many iterations ran and
    how well the pairs that matter converged. `keep` is how many top pairs the
    caller keeps; with a `tolerance` only those are returned.

    Plain Lanczos loses orthogonality after a handful of steps and starts
    reporting duplicate Ritz values; the Krylov bases here are small enough that
    reorthogonalizing against the whole basis costs nothing next to the
    Hessian-vector products.

    With `tolerance=None` and no `start` this is the original routine, bit for
    bit: exactly `num_iters` iterations from a random vector, nothing checked
    (the report is computed alongside and changes nothing). That is not enough
    for the spectra PHA produces. Once spins reach the wall, the barrier spreads
    the modified Hessian over ~1e3-1e4 while the top gaps are 0.01-0.5, and 64
    iterations from a random vector returned a "top eigenvector" spread over
    2-14 eigenvectors, 0.5-1.5 below lambda_1.

    **Stopping on convergence** (`tolerance` set; `num_iters` becomes a cap).
    At target_rank 1 the run checks the top Ritz pair (theta_1, y_1) and stops
    once

        ||M y_1 - theta_1 y_1||  <=  tolerance * (theta_1 - theta_2 - r_2),

    with r_2 the second pair's residual. By the sin-theta theorem the angle
    between y_1 and the top eigenvector is at most the residual over the gap to
    the rest of the spectrum, so 0.1 keeps the overlap above 0.995 -- given the
    gap. The Ritz gap theta_1 - theta_2 alone does not give it: theta_2 creeps up
    to lambda_2 from below, and early on the Ritz values are strewn across the
    whole stretched spectrum, so theta_1 - theta_2 can be hundreds while the true
    gap is 0.1. Residual over Ritz gap, warm-started, stopped after 4 iterations
    at overlap 0.08-0.74 in 7 of 7 mid-run SK states (n = 1,600, beta = 20).
    Subtracting r_2 -- some eigenvalue lies within r_2 of theta_2 -- and not
    checking before `min_iters` removes those: over 24 states of an exact-
    eigenvector SK trajectory (dense path, n = 1,600, beta = 20, K = 200, every
    8th step), started cold or from the previous step's top eigenvector, the
    rule never stopped below overlap 0.9996. It stopped after 283 iterations on
    average from a cold start (596 at most) and 262 warm-started, where overlap
    0.99 is first reached at 192 and 184: the price of a rule that cannot see
    the true gap. (Those checks thinned out to every m/8 iterations; checked
    every 4, as now, the same rule stops ~6% sooner.) Each looser variant tried -- factor 0.3, no r_2, a first check
    at 8 -- stopped at least once at overlap 0.05-0.94: early, on an inflated
    Ritz gap, or on a top pair 0.01 from the next.

    **Above target_rank 1 the top pair is not enough.** The filter then weights
    several pairs, and solves its width from all the kept Ritz values, so a rule
    that certifies the top pair alone builds most of the step from unconverged
    mixtures and still reports it converged. Against the same filter on eigh's
    exact top 16 pairs, with the same z, that rule's steps had mean cosines of
    0.94 (target_rank 2) and 0.89 (target_rank 4) over 14 dense-trajectory SK
    states (n = 1,600, beta = 20; worst states 0.86 and 0.76).
    `weights` -- the step's own filter, applied to the kept Ritz values at each
    check -- says which pairs matter: the top pair and every pair whose
    amplitude in the step, sqrt(w_j), is at least `tolerance` of the largest,
    since a pair below that stays within tolerance even if its Ritz vector is
    wrong. Each must pass the same test against its own neighbours,

        r_j  <=  tolerance * min(theta_{j-1} - theta_j - r_{j-1},
                                 theta_j - theta_{j+1} - r_{j+1}),

    with Ritz values closer than round-off tested as one cluster. On the same
    SK states that took 478 iterations at target_rank 2 (828 at most) and 538
    at target_rank 4 (884), for mean cosines of 0.997 and 0.9993 (worst states
    0.991 and 0.995).
    At target_rank 1 nothing changes: the top pair alone is tested.

    The pairs are chosen from the current Ritz values, and pairs still climbing
    toward the top of the spectrum can join them later. So above rank 1 the
    caller holds off the first check (`min_iters`; pha.spectral uses
    max(4k, 40)), and the converged mode never stops before the fixed count it
    replaced. On a synthetic spectrum of eight eigenvalues 0.3 apart above a
    dense bulk, the rule unchecked stopped at 32 iterations with 8 pairs tested
    and a mean cosine of 0.97 at target_rank 4; held to 64 it ran to 124, all
    16 pairs tested, at 1.000. Pairs below the cut are never tested, and their
    Ritz values still enter the solved width, so where the kept pairs end
    inside a dense bulk the step can differ from the exact-pairs filter by a
    few percent (mean cosines 0.985-0.998 at target_rank 2 on such spectra,
    tops 0.1-1.0 apart) -- the same order as the truncation to `keep` pairs,
    which no stopping rule can see.

    A pair whose residual reaches round-off -- `scale_tolerance` against the
    spectral radius, or four machine epsilons, whichever is larger -- stops the
    run too, since iterating further cannot resolve its gap, but is reported as
    `at_roundoff`, not as converged. (The floor was 64 eps: in float32 that is
    7.6e-6 times the spectral radius, which at a spread of 1e5 sat above gaps
    of 0.05-0.3 and stopped runs at overlap 0.30-0.45 reported converged.)
    Checks come every `check_every` iterations and test the top pair first,
    which takes only the top two pairs of T by bisection and inverse iteration
    (`_top_ritz`): ~0.3 ms at m = 400, so they need not thin out as m grows.
    Only once the top pair passes does a check go on to the pairs the filter
    weights, which takes the top keep + 1 pairs of T (~2-5 ms at m = 700-1,000)
    and so runs at most every m/32 iterations, overshooting the stop by at
    most 3%. The basis grows as it fills, so a generous cap costs memory only
    when the iterations are spent. Only the kept pairs are lifted into the full
    space, in the operator's dtype, from a float64 eigensolve of T.

    **Warm start** (`start`). The run can start from a guess -- the previous PHA
    step's top Ritz vector -- instead of a random vector. The random vector is
    drawn anyway, so the generator advances exactly as on a cold start and every
    later draw (the increment's z, the final rounding) stays paired with cold-start
    runs. It is also mixed in at weight `start_mix`: that keeps every eigenvector
    represented in the start, and stops the run breaking down at once when the
    guess is already an eigenvector. Its size hardly matters: with 0.01, 0.1 and
    0.3 the trajectory above first reached overlap 0.99 after 184, 185 and 187
    iterations on average.

    The rule cannot see an eigenvalue the Krylov space has not reached yet, so a
    start that is itself an eigenvector of M -- but not the top one -- can stop
    there: started on the second eigenvector of a 500-dimensional test matrix
    with a stretched spectrum, it stopped on it after 16-20 iterations, where a
    cold start found the top in 78-97. PHA's start is the previous operator's
    top Ritz vector, and that step moved the barrier on exactly this vector's
    support, so it is not an eigenvector of the new operator: in seven mid-run
    SK states the top pair's residual four iterations in was still 2.6-38,
    against top gaps of 0.08-0.49, and over the 24 warm-started states above the
    rule never stopped below overlap 0.9996. `PHAEngine.warm_start = False`
    starts cold where that argument does not hold.
    """
    num_iters = max(1, min(dim, num_iters))
    kwargs = {"device": device, "dtype": dtype}
    stop_early = tolerance is not None
    # With `weights` the rule tests the kept pairs the filter weights, which
    # takes the top keep + 1 pairs of T; without, the top pair and its neighbour.
    checked = 2 if keep is None or weights is None else keep + 1

    Q = torch.zeros(dim, min(num_iters, 64) if stop_early else num_iters, **kwargs)
    alphas = torch.zeros(num_iters, **kwargs)
    betas = torch.zeros(num_iters, **kwargs)

    q0 = torch.randn(dim, generator=generator, **kwargs)
    first = q0 / q0.norm()
    if start is not None:
        first = _start_vector(start, first, start_mix)
    Q[:, 0] = first

    # Breakdown has to be judged relative to the operator's own scale, not
    # against a fixed constant. An entropic barrier of 1/t makes the modified
    # Hessian ~ -25000 I on a problem whose loss curvature is O(1); in float32
    # the round-off floor on a matrix that size is ~3e-3, so an absolute 1e-10
    # test never fires. Lanczos then keeps extending a basis built entirely out
    # of round-off, and the Ritz values blow up -- measured at a spread of
    # 1.3e9 after 128 iterations where the true spread was 0.14.
    eps = torch.finfo(Q.dtype).eps
    scale = torch.zeros((), **kwargs)
    floor = max(scale_tolerance, 4 * eps)
    rule = LANCZOS_GAP_TOLERANCE if tolerance is None else tolerance

    def solve(size: int, count: int, exhausted: bool = False):
        values, vectors_T, radius = _top_ritz(alphas, betas, size, count)
        report = _ritz_report(values, vectors_T, float(betas[size - 1]), size, rule, floor,
                              radius, keep=keep, weights=weights if count > 2 else None,
                              exhausted=exhausted and values.numel() == size)
        return values, vectors_T, report

    m, exhausted = num_iters, False
    next_check, next_full = max(min_iters, 2), 0
    for i in range(num_iters):
        w = hvp(Q[:, i])
        if i > 0:
            w = w - betas[i - 1] * Q[:, i - 1]
        a = torch.dot(w, Q[:, i])
        alphas[i] = a
        scale = torch.maximum(scale, a.abs())
        w = w - a * Q[:, i]
        w = w - Q[:, :i + 1] @ (Q[:, :i + 1].T @ w)      # full reorthogonalization
        b = w.norm()
        betas[i] = b                     # beta_m: each Ritz pair's residual is beta_m |s_m|

        if i == num_iters - 1:
            break
        breakdown = max(eps * float(scale) * 10.0, torch.finfo(Q.dtype).tiny)
        if b < breakdown:                                 # Krylov space exhausted
            m, exhausted = i + 1, True
            break
        if stop_early and i + 1 >= next_check:
            next_check = i + 1 + check_every
            # The top pair first: every pair set the rule tests includes it,
            # and its test needs only the top two pairs of T.
            report = solve(i + 1, 2)[2]
            settled = report.converged or report.at_roundoff
            if settled and checked > 2:
                settled = i + 1 >= next_full
                if settled:
                    next_full = i + 1 + max(check_every, (i + 1) // 32)
                    report = solve(i + 1, checked)[2]
                    settled = report.converged or report.at_roundoff
            if settled:
                m = i + 1
                break
        if i + 1 == Q.shape[1]:
            Q = torch.cat([Q, Q.new_zeros(dim, min(num_iters, 2 * Q.shape[1]) - Q.shape[1])], 1)
        Q[:, i + 1] = w / b

    if stop_early:
        values, vectors_T, report = solve(m, m if keep is None else keep + 1, exhausted)
        if keep is not None:
            values, vectors_T = values[-keep:], vectors_T[:, -keep:]
        vectors_T = vectors_T.to(Q.dtype).to(Q.device)
        return values.to(Q.dtype).to(Q.device), Q[:, :m] @ vectors_T, report

    # T is num_iters x num_iters -- tiny -- so eigh on CPU is cheap either way,
    # and eigh is not implemented for MPS.
    T = _tridiagonal(alphas, betas, m)

    if T.device.type == "mps":
        values, vectors_T = torch.linalg.eigh(T.cpu())
        values, vectors_T = values.to(T.device), vectors_T.to(T.device)
    else:
        values, vectors_T = torch.linalg.eigh(T)

    report = solve(m, checked, exhausted)[2]
    return values, Q[:, :m] @ vectors_T, report           # lift to the full space


def lanczos_top_eigenpairs(
    hvp: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    k: int = 20,
    num_iters: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
    start: torch.Tensor | None = None,
    tolerance: float | None = None,
    return_report: bool = False,
    weights: Callable[[torch.Tensor], torch.Tensor] | None = None,
    min_iters: int = LANCZOS_MIN_ITERS,
):
    """Top-k eigenpairs of a symmetric operator, values ascending.

    Never materializes the operator. A dense Hessian at `dim` in the tens of
    thousands needs an O(dim^3) eigendecomposition every step and
    simply does not run. This needs `num_iters` Hessian-vector products and an
    eigendecomposition of a `num_iters x num_iters` tridiagonal.

    With `tolerance=None`, `num_iters` defaults to `max(4k, 40)`, capped at
    `dim`, and all of it is spent. That modest multiple of `k` assumes the top of
    the spectrum converges fast, which a barrier-stretched spectrum breaks; with
    a `tolerance` the run stops once the pairs that matter have converged (see
    `_lanczos_ritz`) and `num_iters` is only the cap, by default
    `LANCZOS_CONVERGED_CAP`. Which pairs matter is `weights`'s to say -- the
    caller's filter, mapping the k Ritz values to its weights -- and without it
    the top pair alone does. `min_iters` holds off the first check; `start`
    warm-starts the Krylov space.

    Returns `(values, vectors)`, plus the `LanczosReport` with `return_report`.
    """
    if not num_iters:
        num_iters = max(4 * k, 40) if tolerance is None else max(LANCZOS_CONVERGED_CAP, 4 * k)
    values, vectors, report = _lanczos_ritz(hvp, dim, num_iters, device, dtype, generator,
                                            start=start, tolerance=tolerance, keep=k,
                                            weights=weights, min_iters=min_iters)
    k = min(k, values.numel())
    if return_report:
        return values[-k:], vectors[:, -k:], report
    return values[-k:], vectors[:, -k:]
