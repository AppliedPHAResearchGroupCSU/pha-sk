"""
The paper's actual covariance construction: §5's renormalisation, and the
resolvent centre and width from Theorem 4.1.

Two departures from a naive reading of Algorithm 1 live here, and both matter.

**The renormalisation.** §5 does not use `diag(Lambda'')` directly. It uses

    D(t, sigma) := ( (2 beta^2 / n) sum_j Lambda''(t, sigma_j)^-2 )^(1/2)
                   * diag[ Lambda''(t, sigma_j) ]

"Note that by construction 2 beta^2 tr_n(D(t,sigma)^-2) = 1."

That constant is not decoration. Theorem 4.1 is stated *only* for diagonal
matrices satisfying `2 beta^2 tr(D^-2) = 1`, and §4 explains why: it is the
condition under which the top of the modified Hessian's spectrum sits at zero,
which is the entire reason `obj` stays approximately constant along the path.
The paper is explicit that the identity holds only approximately at the
algorithm's iterates and that it is made exact "by a multiplicative
renormalization of the diagonal matrix".

Note what the scale factor is: `c = sqrt(2 beta^2 * mean(v^2))` with
`v = 1/Lambda''` -- the self-consistency quantity itself. When the potential is
right and the iterate is typical, `c = 1` and this does nothing. When it is
not, `c` corrects it per-iterate. So the renormalisation is what enforces at
the actual iterate what `pha.potential.self_consistency` only checks in
expectation.

**The filter.** Algorithm 2 line 9 builds the covariance as a resolvent,

    Q^2 = 2 beta n^delta Pi_perp b~ ( b~^2 + (a~ - 2 beta A_sym + D)^2 )^-1 Pi_perp

which, read in the eigenbasis, is a Lorentzian centred at `a~` with half-width
`b~`. Both come from free probability rather than from the empirical spectrum:

    b = beta n^-delta,   g(z) = tr_n((z + D)^-1),   z~ = i b + 2 beta^2 g(i b)
    a~ = Re z~,          b~ = Im z~

so they are computable from the diagonal alone, at no cost. This replaces
centring on the empirical top eigenvalue and solving the width for a target
rank -- a reasonable heuristic, but not the object the theorem is about.
"""

from __future__ import annotations

import torch

#: Theorem 4.1 requires delta in (0, 1/17].
DEFAULT_DELTA = 1.0 / 17.0


def renormalize(curvature: torch.Tensor, beta: float) -> tuple[torch.Tensor, float]:
    """§5's `D(t, sigma)`, and the scale factor applied.

    Returns `(D, c)` with `2 beta^2 tr_n(D^-2) == 1` by construction. `c` is
    `sqrt(2 beta^2 E[v^2])`, so `c == 1` exactly when the self-consistency
    identity already holds at this iterate.
    """
    v_squared = curvature.double().pow(-2).mean()
    scale = float((2 * beta ** 2 * v_squared).sqrt())
    return curvature * scale, scale


def resolvent_center_width(diagonal: torch.Tensor, beta: float, dim: int,
                           delta: float = DEFAULT_DELTA) -> tuple[float, float]:
    """`(a~, b~)` from Theorem 4.1, the Lorentzian's centre and half-width.

        b = beta * n^-delta
        g(z) = tr_n((z + D)^-1)          (normalised trace)
        z~ = i b + 2 beta^2 g(i b)

    Theorem 4.1(1) also says `a~` approximates `2 beta^2 tr_n(D^-1)`, the top of
    the idealised spectrum -- so this centres the filter on where the spectral
    edge *should* be rather than on where the empirical maximum happens to land.
    """
    b = beta * dim ** (-delta)
    d = diagonal.double()
    # tr_n((ib + D)^-1), accumulated in real arithmetic to avoid a complex dtype.
    denominator = b * b + d * d
    real = (d / denominator).mean()
    imaginary = (-b / denominator).mean()
    z_real = float(2 * beta ** 2 * real)
    z_imag = float(b + 2 * beta ** 2 * imaginary)
    # b~ is a width, so take its magnitude; the sign convention only tracks
    # which half-plane the resolvent was evaluated in.
    return z_real, abs(z_imag)


def resolvent_weights(eigenvalues: torch.Tensor, center: float,
                      width: float) -> torch.Tensor:
    """`b~ / (b~^2 + (a~ - lambda)^2)`, normalised to peak at 1.

    This is the Lorentzian the resolvent form produces. Scaling it to a maximum
    of 1 changes nothing that matters: the increment is renormalised downstream,
    so only the shape enters.
    """
    width = max(abs(width), 1e-12)
    weights = width ** 2 / (width ** 2 + (center - eigenvalues) ** 2)
    return weights / weights.max().clamp(min=1e-30)
