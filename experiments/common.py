"""Shared pieces of the experiments: scoring, the walk, and result rows.

Scoring follows the paper's common protocol: the final iterate is truncated to
the cube and rounded by the paper's randomised rounding with 256 draws, and the
draws are shared by every arm of an instance (one uniform matrix per instance,
seeded by the instance number), so arm differences are not rounding noise.
Each row also carries best-of-16 (the first 16 of the same draws), sign
rounding, the relaxed energy and the squared radius.

The step loop is written out here instead of calling PurePHA.step so the experiments
can switch the two departures PurePHA hard-wires:
  * clock: "right" reads the potential at (k+1)eta as PurePHA does (D7 on);
    "left" reads it at k*eta as published.
  * length: step length sqrt(rho * eta * n). rho = 1 is the rescaling (D6),
    under which the walk ends at squared radius q*; rho < 1 stops it at
    rho * q*, which is what the paper's own covariance scale does at finite n.
With clock="right" and rho=1 the loop is PurePHA.step line for line.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time

import torch

from pha.objectives import SKObjective
from pha.potential import ParisiPotential, scaled_gamma
from pha.pure import PurePHA

GS = SKObjective.GROUND_STATE_DENSITY          # 1.0793 per spin
FIXED_GAMMA = 1e-3

# Step counts of the paper's grid: ceil(50 beta^2 q*) up to beta 5, held there above.
K_GRID = {2.0: 162, 3.0: 412, 5.0: 1210, 10.0: 1210, 50.0: 1210}


def commit() -> str:
    """This checkout's commit, with "-dirty" if it has uncommitted changes."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=here, text=True,
                              capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_POTENTIALS: dict[tuple, ParisiPotential] = {}


def potential(beta: float, gamma: str | float = "fixed", pieces: int = 64) -> ParisiPotential:
    g = FIXED_GAMMA if gamma == "fixed" else scaled_gamma(beta) if gamma == "scaled" else float(gamma)
    key = (beta, g, pieces)
    if key not in _POTENTIALS:
        _POTENTIALS[key] = ParisiPotential(beta, gamma=g, pieces=pieces)
    return _POTENTIALS[key]


def potential_from_solution(beta: float, gamma: float, solution) -> ParisiPotential:
    """A ParisiPotential around a solution solved with non-default settings.

    Mirrors ParisiPotential.__init__ for the full grid (y_window=None), so the
    oracle check can refine dx and the quadrature, which the constructor does not expose.
    """
    pot = ParisiPotential.__new__(ParisiPotential)
    pot.beta, pot.gamma = beta, gamma
    pot.solution = solution
    pot.q_star = solution.q_star
    pot._y = solution.dx_phi + gamma * solution.x[None, :]
    pot._curvature = solution.dxx_phi
    pot._tables = {}
    return pot


def shared_uniforms(n: int, instance: int, draws: int = 256, dev=None) -> torch.Tensor:
    g = torch.Generator().manual_seed(1_000_003 * (instance + 1))
    u = torch.rand((draws, n), generator=g, dtype=torch.float64)
    return u.to(dev) if dev is not None else u


def score(obj: SKObjective, sigma: torch.Tensor, uniforms: torch.Tensor) -> dict:
    """The common protocol, plus the secondary columns."""
    n = obj.dim
    sigma = sigma.to(torch.float64)
    p = (1.0 + torch.clamp(sigma, -1.0, 1.0)) / 2.0
    z = torch.where(uniforms.to(sigma.device) < p[None, :], 1.0, -1.0).to(sigma.dtype)
    A = obj.A_sym.to(sigma.dtype)
    energies = ((z @ A) * z).sum(dim=1).abs() / n          # H(z)/n per draw
    signs = torch.where(sigma >= 0, 1.0, -1.0).to(sigma.dtype)
    return {
        "energy": float(energies.mean()),                   # common protocol
        "energy_se_draws": float(energies.std() / math.sqrt(len(energies))),
        "energy_best16": float(energies[:16].max()),         # best of 16 draws
        "energy_sign": abs(float(signs @ (A @ signs))) / n,
        "energy_relaxed": float(sigma @ (A @ sigma)) / n,
        "radius2": float(sigma @ sigma) / n,
        "outside_cube": float((sigma.abs() > 1).double().mean()),
    }


def make_pha(obj, beta, pot, *, resolvent=False, select_sign=True, renormalize=True,
             seed=0, eigensolver="converged", matrix_free=None, krylov_rank=None, K=None):
    q_star = pot.q_star
    K = K if K is not None else K_GRID[beta]
    return PurePHA(obj, beta=beta, eta=q_star / K, q_star=q_star, potential=pot,
                   target_rank=1.0, seed=seed, device=obj.A.device,
                   matrix_free=matrix_free, krylov_rank=krylov_rank,
                   renormalize=renormalize, use_resolvent=resolvent,
                   select_sign=select_sign, eigensolver=eigensolver)


def walk(pha: PurePHA, *, clock: str = "right", rho: float = 1.0, trace_every: int = 0):
    """Run the walk; returns (sigma, seconds, per-step diagnostics summary, trace)."""
    obj, n = pha.objective, pha.objective.dim
    sigma = pha.initial_iterate()
    lanczos, converged, trace = [], [], []
    started = time.time()
    for k in range(pha.steps):
        t = (k + 1) * pha.eta if clock == "right" else k * pha.eta
        u, diag = pha.engine.direction(obj, sigma, t, normalize_to=math.sqrt(n))
        increment = math.sqrt(rho * pha.eta) * u
        increment = pha.engine.choose_sign(obj, sigma, increment, diag)
        sigma = sigma + increment
        if "lanczos_iterations" in diag:
            lanczos.append(diag["lanczos_iterations"])
            converged.append(bool(diag["lanczos_converged"]))
        if trace_every and (k % trace_every == 0 or k == pha.steps - 1):
            trace.append({"step": k + 1, "t": t, "radius2": float(sigma @ sigma) / n,
                          "energy_relaxed": obj.value(sigma) / n,
                          "filter_rank": diag.get("filter_effective_rank")})
    if sigma.is_cuda:
        torch.cuda.synchronize()
    seconds = time.time() - started
    info = {"steps": pha.steps, "eta": pha.eta, "q_star": pha.q_star, "seconds": seconds,
            "lanczos_mean": (sum(lanczos) / len(lanczos)) if lanczos else None,
            "lanczos_max": max(lanczos) if lanczos else None,
            "lanczos_converged": sum(converged) / len(converged) if converged else None}
    return sigma, info, trace


def write_row(path: str, row: dict) -> None:
    row = {"commit": commit(), **row}
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
          flush=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def done_keys(path: str) -> set:
    """Keys already in an output file, so a rerun skips finished rows."""
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
                if "error" not in row:              # errored rows run again
                    keys.add(row["key"])
            except (ValueError, KeyError):
                pass
    return keys
