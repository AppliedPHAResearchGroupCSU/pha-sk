"""Run the paper's experiments. One spec is one row of output.

    python -m experiments.run --suite grid --workers 8 --out out/grid.jsonl
    python -m experiments.run --out out/one.jsonl grid:2:1000:0:best

Suites are listed in `experiments/suites.py`. A spec already in the output file
is skipped, so an interrupted run can be started again. Rows are scored by the
common protocol (`experiments/common.py`).

  grid:BETA:N:I:ARM         the SK grid. ARM: best (our best arm), rank1 (random-sign
                            arm), resolvent (filter arm: the published step in our
                            code, not the paper's theory-only build), anneal, spectral
  scale:N:I                 scaling in n (beta 20, K 200, scaled gamma, best arm)
  walk:BETA:N:I:ARM:G:K     one walk with a chosen floor G (fixed, scaled) and K steps
  base:SERIES:BETA:N:I      PHA beside annealing at 200 / 2,000 / 20,000 sweeps,
                            annealing given PHA's seconds, and IAMP. SERIES "s20"
                            uses the scale setting, "grid" the grid's
  first:BETA:N:I:K          PHA beside Adam and gradient ascent, from random starts
                            and from the top eigenvector; best of 16 roundings
  fact:BETA:N:I:D3:D4:D5    departures on (1) or off (0): D3 rank-1 step, D4 sign
                            kept, D5 renormalised (always on with the filter)
  rho:BETA:N:I:RHO          D6: best arm with the walk stopped at RHO * q*
  clock:BETA:N:I:ARM:SIDE   D7: potential read at (k+1)eta ("right") or k*eta ("left")
  sampler:BETA:N:I:KIND     D8: resolvent step from the dense eigendecomposition
                            ("dense") or from R Lanczos pairs ("lanczosR")
  oracle:BETA:P:DX:Q        solve the Parisi problem with P pieces, DX times the
                            default grid step and Q quadrature nodes
  owalk:BETA:N:I:P:DX:Q     the best arm on that saved solution
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from baselines import sk
from baselines.iamp import iamp
from experiments import common as pc
from experiments.suites import SUITES
from pha.objectives import SKObjective


ARMS = {  # (resolvent, select_sign, renormalize)
    "resolvent": (True, False, True),
    "rank1": (False, False, False),
    "best": (False, True, True),
}


def _instance(n, i, dev):
    obj = SKObjective(n, seed=i, device=dev)
    return obj, pc.shared_uniforms(n, i, dev=dev)


def _pha_row(obj, uni, beta, pot, arm, i, *, K=None, clock="right", rho=1.0,
             force_operator=False, **kw):
    resolvent, sign, renorm = ARMS[arm] if isinstance(arm, str) else arm
    pha = pc.make_pha(obj, beta, pot, resolvent=resolvent, select_sign=sign,
                      renormalize=renorm, seed=i * 1000, K=K, **kw)
    if force_operator:
        # The engine keeps the resolvent step dense up to RESOLVENT_DENSE_LIMIT
        # (2,048) whatever matrix_free says; lift that for the D8 comparison.
        pha.engine.RESOLVENT_DENSE_LIMIT = 0
        assert pha.engine.uses_matrix_free(obj.dim)
    sigma, info, _ = pc.walk(pha, clock=clock, rho=rho)
    return {**pc.score(obj, sigma, uni), **info}


def scale(n, i):
    beta, K = 20.0, 200
    obj, uni = _instance(n, i, pc.device())
    pot = pc.potential(beta, "scaled")
    return {"beta": beta, "n": n, "instance": i, "arm": "best", "gamma": "scaled",
            **_pha_row(obj, uni, beta, pot, "best", i, K=K)}


def base(series, beta, n, i):
    dev = pc.device()
    obj, uni = _instance(n, i, dev)
    if series == "s20":
        beta, K, pot = 20.0, 200, pc.potential(20.0, "scaled")
    else:
        K, pot = pc.K_GRID[beta], pc.potential(beta, "fixed")
    pha = _pha_row(obj, uni, beta, pot, "best", i, K=K)
    row = {"series": series, "beta": beta, "n": n, "instance": i,
           "pha": pha, "pha_matvecs": pha["steps"] * ((pha["lanczos_mean"] or 1) + 2)}
    # Same matrix either way (drawn on the CPU); reuse it on a CPU node, where a
    # second copy at n = 25,600 would cost another ~16 GB.
    cpu = obj if obj.A.device.type == "cpu" else SKObjective(n, seed=i)
    ladder = [200, 2000] + ([20000] if n <= 6400 else [])
    row["anneal"] = []
    for sweeps in ladder:
        started = time.time()
        e = sk.anneal_once(cpu, seed=i, sweeps=sweeps)
        row["anneal"].append({"sweeps": sweeps, "energy": e, "seconds": time.time() - started})
    started = time.time()
    row["anneal_matched"] = {"energy": sk.anneal(cpu, seconds=pha["seconds"], seed=i),
                             "seconds_given": pha["seconds"], "seconds": time.time() - started}
    from pha.parisi import cached_solution
    solution = cached_solution(beta)
    started = time.time()
    m, matvecs = iamp(obj.A_sym, solution, beta, steps=200, seed=i)
    row["iamp"] = {**pc.score(obj, m, uni), "matvecs": matvecs, "seconds": time.time() - started}
    return row


def grid(beta, n, i, arm):
    dev = pc.device()
    obj, uni = _instance(n, i, dev)
    row = {"beta": beta, "n": n, "instance": i, "arm": arm}
    if arm == "anneal":
        started = time.time()
        row.update(energy=sk.anneal_once(SKObjective(n, seed=i), seed=i), seconds=time.time() - started)
    elif arm == "spectral":
        v = torch.linalg.eigh(obj.A_sym.double().cpu()).eigenvectors[:, -1].to(dev)
        s = torch.where(v >= 0, 1.0, -1.0).double()
        row.update(energy=abs(float(s @ (obj.A_sym.double() @ s))) / n)
    else:
        row.update(_pha_row(obj, uni, beta, pc.potential(beta, "fixed"), arm, i))
    return row


def walk_run(beta, n, i, arm, gamma, K):
    obj, uni = _instance(n, i, pc.device())
    pot = pc.potential(beta, gamma)
    return {"beta": beta, "n": n, "instance": i, "arm": arm, "gamma": gamma, "gamma_value": pot.gamma,
            **_pha_row(obj, uni, beta, pot, arm, i, K=K)}


def first(beta, n, i, K):
    """First-order methods, scored as the best of 16 roundings (percent of 1.0793)."""
    obj = SKObjective(n, seed=i)
    seed, pct = i * 1000, 100.0 / pc.GS
    row = {"beta": beta, "n": n, "instance": i, "K": K, "scoring": "best of 16, % of 1.0793"}

    def rounded(ascend, start):
        """`start` draws from the generator the roundings then continue."""
        g = torch.Generator().manual_seed(seed)
        return pct * sk.best_rounding(obj, ascend(start(g)), g)

    uniform = lambda g: sk.random_start(obj, g)                                  # noqa: E731
    top = sk.eigenvector_start(obj)
    row["gradient_ascent"] = rounded(lambda s: sk.gradient_ascent(obj, s), uniform)
    row["gradient_ascent_tiny"] = rounded(lambda s: sk.gradient_ascent_from_tiny(obj, s),
                                          lambda g: uniform(g) * 1e-20)
    row["gradient_ascent_eigenvector"] = rounded(lambda s: sk.gradient_ascent(obj, s), lambda g: top)
    by_rate = {lr: rounded(lambda s: sk.adam(obj, s, lr), uniform) for lr in sk.ADAM_RATES}
    row["adam"], row["adam_by_rate"] = max(by_rate.values()), by_rate
    row["adam_eigenvector"] = max(rounded(lambda s: sk.adam(obj, s, lr), lambda g: top)
                                  for lr in sk.ADAM_RATES)
    row["anneal"] = pct * sk.anneal_once(obj, seed)
    if K:
        # PHA with the scaled floor, then Adam restarted for as long as PHA took.
        pha = _pha_row(obj, pc.shared_uniforms(n, i), beta, pc.potential(beta, "scaled"), "best", i, K=K)
        row["pha"], row["pha_common"], row["pha_seconds"] = pct * pha["energy_best16"], pha["energy"], pha["seconds"]
        g, lr = torch.Generator().manual_seed(seed + 7), max(by_rate, key=by_rate.get)
        best, restarts, deadline = row["adam"], 0, time.time() + pha["seconds"]
        while time.time() < deadline:
            best = max(best, pct * sk.best_rounding(obj, sk.adam(obj, sk.random_start(obj, g), lr), g))
            restarts += 1
        row["adam_restarted"], row["adam_restarts"] = best, restarts
    return row


def fact(beta, n, i, d3, d4, d5):
    resolvent = not d3
    arm = (resolvent, bool(d4), bool(d5) or resolvent)
    obj, uni = _instance(n, i, pc.device())
    return {"beta": beta, "n": n, "instance": i, "D3": d3, "D4": d4,
            "D5": int(arm[2]), "D5_forced": resolvent and not d5,
            **_pha_row(obj, uni, beta, pc.potential(beta, "fixed"), arm, i)}


def rho_run(beta, n, i, rho):
    obj, uni = _instance(n, i, pc.device())
    return {"beta": beta, "n": n, "instance": i, "arm": "best", "rho": rho,
            **_pha_row(obj, uni, beta, pc.potential(beta, "fixed"), "best", i, rho=rho)}


def clock_run(beta, n, i, arm, side):
    obj, uni = _instance(n, i, pc.device())
    return {"test": "D7", "beta": beta, "n": n, "instance": i, "arm": arm,
            "clock": side,
            **_pha_row(obj, uni, beta, pc.potential(beta, "fixed"), arm, i, clock=side)}


def sampler_run(beta, n, i, kind):
    obj, uni = _instance(n, i, pc.device())
    kw = ({"matrix_free": False} if kind == "dense"
          else {"matrix_free": True, "force_operator": True,
                "krylov_rank": int(kind.removeprefix("lanczos"))})
    return {"test": "D8", "beta": beta, "n": n, "instance": i, "arm": "resolvent",
            "sampler": kind,
            **_pha_row(obj, uni, beta, pc.potential(beta, "fixed"), "resolvent", i, **kw)}


def _oracle_path(out, beta, pieces, dxf, nodes):
    return os.path.join(os.path.dirname(os.path.abspath(out)),
                        f"oracle_b{beta:g}_p{pieces}_dx{dxf:g}_q{nodes}.pkl")


def oracle(out, beta, pieces, dxf, nodes):
    from pha.parisi import solve_parisi
    dx = float(np.clip(0.04 * beta, 0.02, 0.1)) * dxf
    started = time.time()
    sol = solve_parisi(beta, pieces=pieces, dx=dx, nodes=nodes, device=pc.device())
    seconds = time.time() - started
    with open(_oracle_path(out, beta, pieces, dxf, nodes), "wb") as fh:
        pickle.dump(sol, fh)
    return {"beta": beta, "pieces": pieces, "dx": dx, "dx_factor": dxf, "nodes": nodes,
            "P_over_beta": sol.parisi_value, "q_star": sol.q_star,
            "E_beta": sol.achieved_energy, "seconds": seconds}


def owalk(out, beta, n, i, pieces, dxf, nodes):
    with open(_oracle_path(out, beta, pieces, dxf, nodes), "rb") as fh:
        sol = pickle.load(fh)
    pot = pc.potential_from_solution(beta, pc.FIXED_GAMMA, sol)
    obj, uni = _instance(n, i, pc.device())
    return {"beta": beta, "n": n, "instance": i, "arm": "best", "pieces": pieces,
            "dx_factor": dxf, "nodes": nodes, "q_star": sol.q_star,
            **_pha_row(obj, uni, beta, pot, "best", i)}


def run(out, spec):
    f = spec.split(":")
    kind, a = f[0], f[1:]
    if kind == "scale":
        return scale(int(a[0]), int(a[1]))
    if kind == "base":
        return base(a[0], float(a[1]), int(a[2]), int(a[3]))
    if kind == "grid":
        return grid(float(a[0]), int(a[1]), int(a[2]), a[3])
    if kind == "walk":
        return walk_run(float(a[0]), int(a[1]), int(a[2]), a[3], a[4], int(a[5]))
    if kind == "first":
        return first(float(a[0]), int(a[1]), int(a[2]), int(a[3]))
    if kind == "fact":
        return fact(float(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    if kind == "rho":
        return rho_run(float(a[0]), int(a[1]), int(a[2]), float(a[3]))
    if kind == "clock":
        return clock_run(float(a[0]), int(a[1]), int(a[2]), a[3], a[4])
    if kind == "sampler":
        return sampler_run(float(a[0]), int(a[1]), int(a[2]), a[3])
    if kind == "oracle":
        return oracle(out, float(a[0]), int(a[1]), float(a[2]), int(a[3]))
    if kind == "owalk":
        return owalk(out, float(a[0]), int(a[1]), int(a[2]), int(a[3]), float(a[4]), int(a[5]))
    raise ValueError(f"unknown spec {spec!r}")


def attempt(out, spec, threads):
    if threads:
        torch.set_num_threads(threads)
    try:
        row = run(out, spec)
    except Exception as error:                          # one bad spec must not stop the rest
        row = {"error": f"{type(error).__name__}: {error}"}
    return {"key": spec, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", nargs="*")
    parser.add_argument("--suite", choices=sorted(SUITES))
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1, help="processes; each holds one instance")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per process (0: default)")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # The oracle suite solves first and then walks on each solution, so stages run in order.
    for stage in ([args.specs] if args.specs else []) + (SUITES[args.suite] if args.suite else []):
        done = pc.done_keys(args.out)
        todo = [spec for spec in stage if spec not in done]
        if args.workers == 1:
            for spec in todo:
                pc.write_row(args.out, attempt(args.out, spec, args.threads))
            continue
        with ProcessPoolExecutor(args.workers) as pool:
            for future in as_completed([pool.submit(attempt, args.out, spec, args.threads)
                                        for spec in todo]):
                pc.write_row(args.out, future.result())


if __name__ == "__main__":
    main()
