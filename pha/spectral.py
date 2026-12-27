"""
The randomized spectral increment: u ~ N(0, Q^2).

Jekel-Sandhu-Shi build the covariance as a resolvent of the modified Hessian
(Algorithm 2, line 9):

    Q_k^2 = 2*beta*b_tilde*n^delta * Pi_perp [ b_tilde^2 + (a_tilde - H)^2 ]^-1 Pi_perp

which, read in the eigenbasis of H, is a **Lorentzian** window centred at
`a_tilde` with half-width `b_tilde`, restricted to the orthogonal complement of
the current iterate. Two departures from the paper, both deliberate:

  * `a_tilde` and `b_tilde` come from a free-probability analysis of the limiting
    spectrum. We centre on the empirical top eigenvalue and solve for the width
    that passes a requested number of directions -- see `width_for_target_rank`
    for why the width must never be specified as an absolute number or as a
    fraction of the spectral range. Both of those fail, in opposite directions.

  * The `2*beta*b_tilde*n^delta` prefactor is dropped in favour of normalising
    the increment to ||u|| = sqrt(n). That makes the radius schedule exact
    rather than approximate -- see `pha.pure` for why.

The increment can be drawn from a dense Hessian or from a matrix-free operator.
The dense path runs a full eigendecomposition and is right for small problems
like the SK model, where `n` is a few hundred and the Hessian is constant. The
operator path takes the top-k eigenpairs by Lanczos and is what makes n in the
tens of thousands feasible.

The two paths draw the same increment only under two conditions. The Ritz
pairs the operator path keeps must have converged, which a fixed iteration
count does not ensure: the barrier stretches the spectrum until 64 iterations
leave the "top eigenvector" a mixture of a dozen.
`lanczos_tolerance` runs Lanczos until every pair the filter weights has
converged instead. And both paths must use the same filter width, which they do
not. `width_for_target_rank` accepts its first bisection midpoint whenever that
is within 5% of the target rank, and that midpoint is a fixed fraction
(sqrt(1e-11), ~3.2e-6) of the spread of whatever eigenvalues it is given: all n
on the dense path, a spread of ~3e3 once spins reach the wall, against the 16
kept Ritz values' ~10 on the operator path. At rank 1 on SK (n = 1,000,
beta = 10, three mid-run states) that gave the dense filter a width of
0.009-0.011 and a tail of 5-8% of the step's norm on v2...vn, and the operator
path a width of 2-4e-5 and no tail at all. So the Lorentzian's suppression of
the far spectrum does not make the paths agree by itself: given the same z, the
converged operator step matches the same filter on eigh's top 16 pairs to a
cosine of 0.99995, and differs from the dense step by that tail. The width rule
predates the eigensolver fix, and whether the tail accounts for the dense
path's remaining lead over the operator path is untested.
"""

from __future__ import annotations

from typing import Callable

import torch

from pha.hessian import LANCZOS_MIN_ITERS, lanczos_top_eigenpairs

#: Symmetric linear operator `v -> H @ v`, for the matrix-free path.
HessianOperator = Callable[[torch.Tensor], torch.Tensor]


def lorentzian_weights(
    eigenvalues: torch.Tensor,
    width: float,
    centre: float | None = None,
) -> torch.Tensor:
    """Filter weights in (0, 1], peaking at `centre` (default: top of spectrum).

    w_i = b^2 / (b^2 + (a - lambda_i)^2), for absolute half-width b. Lorentzian
    rather than Gaussian to match the resolvent form of Q^2; the heavier tail
    keeps a little weight on the bulk instead of cutting it to zero.

    `width` is absolute on purpose -- callers get it from
    `width_for_target_rank`, never by guessing a scale.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    a = eigenvalues.max() if centre is None else torch.as_tensor(
        centre, dtype=eigenvalues.dtype, device=eigenvalues.device)
    b2 = width ** 2
    return b2 / (b2 + (a - eigenvalues) ** 2)


def effective_rank(weights: torch.Tensor) -> float:
    """Participation ratio of the filter: how many directions it really passes.

    (sum w)^2 / sum w^2. Equals 1 for a single eigenvector and D for a flat
    filter, so it is the diagnostic for the two degenerate regimes: one
    direction, or all of them.
    """
    s1, s2 = weights.sum(), (weights ** 2).sum()
    return (s1 ** 2 / s2.clamp(min=1e-30)).item()


def width_for_target_rank(
    eigenvalues: torch.Tensor,
    target_rank: float,
    tolerance: float = 0.05,
    max_iterations: int = 60,
) -> float:
    """Find the Lorentzian half-width whose filter passes `target_rank` directions.

    Specifying the width as a fraction of the spectral range is not safe: the
    entropic barrier produces a block of near-identical huge-magnitude
    eigenvalues once coordinates reach the wall of the cube, and on the SK model
    that block moved the spectral range from ~6 to ~500,000. A width defined as
    a fraction of *that* range is enormous relative to the Hamiltonian's own
    scale, the filter goes flat, and the increment degenerates into isotropic
    noise -- the algorithm becomes a random walk. Measured: effective rank
    jumping from ~3 to 188 mid-run, energy stalling at a third of the ground
    state.

    Effective rank is monotone in the width, so a bisection on log-width pins
    the quantity we actually care about and is immune to whatever the spectrum
    does elsewhere.
    """
    dim = eigenvalues.numel()
    target = min(max(float(target_rank), 1.0), float(dim))

    spread = (eigenvalues.max() - eigenvalues.min()).clamp(min=1e-12).item()
    lo, hi = spread * 1e-12, spread * 10.0

    def rank_at(width: float) -> float:
        return effective_rank(lorentzian_weights(eigenvalues, width))

    if rank_at(hi) < target:      # even the widest filter is too narrow
        return hi

    for _ in range(max_iterations):
        mid = (lo * hi) ** 0.5    # geometric midpoint
        r = rank_at(mid)
        if abs(r - target) <= tolerance * target:
            return mid
        if r < target:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def spectral_increment(
    hessian: torch.Tensor | HessianOperator,
    orthogonal_to: torch.Tensor | None = None,
    target_rank: float = 4.0,
    generator: torch.Generator | None = None,
    normalize_to: float | None = None,
    dim: int | None = None,
    krylov_rank: int | None = None,
    lanczos_iters: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    spectrum_shift: float = 0.0,
    resolvent: tuple[float, float] | None = None,
    lanczos_start: torch.Tensor | None = None,
    lanczos_tolerance: float | None = None,
    return_spectrum: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Draw u ~ N(0, Q^2) for the smoothed top-of-spectrum projector Q.

    Args:
        hessian: either a dense symmetric matrix, or a callable `v -> H @ v`.
            The operator form requires `dim`; everything else is optional.
        orthogonal_to: if given, the increment is projected off this vector
            (the paper's Pi_perp). This is what makes the radius schedule exact.
        target_rank: how many directions the filter should pass, as an effective
            rank. 1 reduces to a single top eigenvector (Subag's deterministic
            step); large values approach isotropic noise. The width is solved
            for, never specified absolutely -- see `width_for_target_rank`.
        normalize_to: if given, rescale so ||u|| equals this.
        resolvent: `(a~, b~)` from Theorem 4.1. When given, the filter is the
            paper's resolvent Lorentzian centred at `a~` with half-width `b~`,
            rather than one centred on the empirical top eigenvalue with its
            width solved for `target_rank`. The heuristic is a reasonable
            stand-in; this is the object the theorem is about.
        spectrum_shift: a constant the caller already added to the operator's
            diagonal, subtracted back from the reported eigenvalues. Shifting by
            a constant leaves eigenvectors untouched and moves every eigenvalue
            by that amount, so it costs nothing and can rescue conditioning: the
            entropic barrier makes the modified Hessian ~ -1/t I, and at
            t = 4e-5 that is -25000 against landscape curvature of O(0.1). In float32
            the signal then sits below the round-off floor and Lanczos returns
            noise. Shifting it out first restores three usable digits.
        dim: problem dimension. Required for the operator form.
        krylov_rank: operator form only -- how many top eigenpairs to extract.
            Defaults to `max(4 * target_rank, 16)`. Must exceed `target_rank`:
            the filter can only pass directions Lanczos actually returned, so
            asking for an effective rank at or above `krylov_rank` silently
            degenerates into "use everything we have", which is isotropic noise.
        lanczos_iters: operator form only -- Hessian-vector products to spend,
            or with `lanczos_tolerance` the most to spend.
        lanczos_start: operator form only -- a warm start for the Krylov space,
            typically the previous step's top Ritz vector (`top_ritz_vector`
            below). It does not change what the generator draws.
        lanczos_tolerance: operator form only -- stop Lanczos once every Ritz
            pair this filter weights has a residual below this fraction of the
            gaps to its neighbours: the top pair at target_rank 1, each pair
            whose amplitude sqrt(w_j) is at least this fraction of the largest
            above it (see `pha.hessian._lanczos_ritz`). Above rank 1 the first
            check waits for max(4 * krylov_rank, 40) iterations, the fixed
            mode's count. None spends all of `lanczos_iters`.

        return_spectrum: put the eigenvalues this call computed in the diagnostics
            as `eigenvalues` (ascending, a detached float64 tensor on the CPU, with
            `spectrum_shift` added back so they are the operator's own). The whole
            spectrum on the dense path; on the operator path only the top
            `krylov_rank` Ritz values -- `spectrum_is_truncated` says which.
            Off by default: it is a tensor in a dict that is otherwise scalars.

    Returns:
        (u, diagnostics). Diagnostics carry the spectrum edges and the filter's
        realized effective rank, which is the invariant to assert on: it is what
        distinguishes a working projector from isotropic noise.
        `lambda_min` is the bottom of whatever spectrum was computed, so on the
        operator path it is the bottom of the *top-k slice*, not of the full
        spectrum -- `spectrum_is_truncated` records which.

        Both of those come from the Ritz values, so neither says whether the
        Ritz vectors converged: an unconverged "top eigenvector" spread over a
        dozen eigenvectors still reports an effective rank of 1.00. The operator path therefore also reports `lanczos_iterations`;
        `lanczos_pairs`, how many top pairs the stopping rule tested;
        `lanczos_residual` and `lanczos_gap`, the largest residual
        ||M y_j - theta_j y_j|| and smallest Ritz gap among them;
        `top_gap` (theta1 - theta2); `lanczos_converged`, whether every tested
        pair passed; and `lanczos_at_roundoff`, whether the run stopped instead
        on a gap the dtype cannot resolve. These are computed in the fixed mode
        too, where nothing acts on them. It hands back the top Ritz vector as
        `top_ritz_vector` (a tensor, unlike every other entry) for the next step
        to warm-start from. `top_gap` is reported on the dense path too, where
        it is exact.
    """
    truncated = not isinstance(hessian, torch.Tensor)

    if truncated:
        if dim is None:
            raise ValueError("`dim` is required when `hessian` is an operator")
        rank = krylov_rank if krylov_rank is not None else max(int(4 * target_rank), 16)
        rank = min(rank, dim)
        if target_rank >= rank:
            raise ValueError(
                f"target_rank ({target_rank}) must be below krylov_rank ({rank}); "
                "the filter cannot pass more directions than Lanczos returned"
            )
        def filter_weights(values: torch.Tensor) -> torch.Tensor:
            """This step's own filter, at the Ritz values Lanczos has so far."""
            if resolvent is not None:
                from pha.tap import resolvent_weights
                return resolvent_weights(values - spectrum_shift, *resolvent)
            return lorentzian_weights(values, width_for_target_rank(values, target_rank))

        # At rank 1 the step is the top eigenvector, and the convergence rule
        # tests the top Ritz pair. Above it the rule tests every pair the filter
        # weights, recomputed at each check, and the first check waits for the
        # fixed count the converged mode replaced (see pha.hessian._lanczos_ritz).
        several = resolvent is not None or target_rank > 1
        eigenvalues, eigenvectors, report = lanczos_top_eigenpairs(
            hessian, dim, k=rank, num_iters=lanczos_iters,
            device=device, dtype=dtype, generator=generator,
            start=lanczos_start, tolerance=lanczos_tolerance, return_report=True,
            weights=filter_weights if several else None,
            min_iters=max(4 * rank, 40) if several else LANCZOS_MIN_ITERS,
        )
    else:
        dim = hessian.shape[0]
        device, dtype = hessian.device, hessian.dtype
        # eigh is not implemented for MPS; the decomposition is the bottleneck
        # anyway, so run it on CPU and move the result back.
        if hessian.device.type == "mps":
            eigenvalues, eigenvectors = torch.linalg.eigh(hessian.cpu())
            eigenvalues = eigenvalues.to(device)
            eigenvectors = eigenvectors.to(device)
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(hessian)

    if resolvent is not None:
        from pha.tap import resolvent_weights
        center, width = resolvent
        # a~/b~ are stated for the unshifted spectrum, so undo the change of
        # origin before comparing against them.
        weights = resolvent_weights(eigenvalues - spectrum_shift, center, width)
    else:
        width = width_for_target_rank(eigenvalues, target_rank)
        weights = lorentzian_weights(eigenvalues, width)

    # u = V diag(sqrt(w)) V^T z is a sample from N(0, Q^2) with
    # Q = V diag(sqrt(w)) V^T. On the operator path V has only `rank` columns,
    # so this is the same draw restricted to the subspace Lanczos recovered.
    z = torch.randn(dim, device=device, dtype=dtype, generator=generator)
    u = eigenvectors @ (weights.sqrt() * (eigenvectors.T @ z))

    if orthogonal_to is not None:
        norm = orthogonal_to.norm()
        if norm > 1e-12:
            direction = orthogonal_to / norm
            u = u - torch.dot(u, direction) * direction

    if normalize_to is not None:
        u_norm = u.norm()
        if u_norm > 1e-12:
            u = u * (normalize_to / u_norm)

    diagnostics = {
        "lambda_min": eigenvalues.min().item() - spectrum_shift,
        "lambda_max": eigenvalues.max().item() - spectrum_shift,
        "filter_effective_rank": effective_rank(weights),
        "filter_width": width,
        "spectrum_is_truncated": truncated,
        "n_eigenpairs": eigenvalues.numel(),
        "dim": dim,
    }
    if return_spectrum:
        diagnostics["eigenvalues"] = (eigenvalues.detach().double() - spectrum_shift).cpu()
    if truncated:
        diagnostics.update(lanczos_iterations=report.iterations,
                           lanczos_residual=report.residual, top_gap=report.top_gap,
                           lanczos_gap=report.gap, lanczos_pairs=report.pairs,
                           lanczos_converged=report.converged,
                           lanczos_at_roundoff=report.at_roundoff,
                           top_ritz_vector=eigenvectors[:, -1])
    else:
        diagnostics["top_gap"] = ((eigenvalues[-1] - eigenvalues[-2]).item()
                                  if eigenvalues.numel() > 1 else float("nan"))
    return u, diagnostics
