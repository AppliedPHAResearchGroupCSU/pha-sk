# Potential Hessian Ascent on the Sherrington–Kirkpatrick model

A working implementation of Potential Hessian Ascent (PHA), the algorithm of
Jekel, Sandhu and Shi ([arXiv:2408.02360](https://arxiv.org/abs/2408.02360)),
with the experiments of our implementation paper.

**This is our best implementation, not the theory-only build.** The paper compares
two separate programs, and only the first is here:

| Program | What it is | In this repository |
|---|---|---|
| Our implementation | Developed with experiments steering each change. The subject of the paper | Yes |
| Theory-only build | The published algorithm as written, coded by AI agents from the literature alone, without access to our code. A reference for comparison | No |

The model is H(σ) = Σᵢⱼ Aᵢⱼσᵢσⱼ over σ ∈ {±1}ⁿ, with independent N(0, 1/n)
entries, maximized. Energies are H/n; the ground state is 1.0793 as n → ∞.

## Install

Python 3.11 to 3.13. `requirements.txt` pins the versions the recorded runs used.

    pip install -r requirements.txt
    python -m pytest

No data is downloaded: every instance is generated from its seed.

## Run one instance

```python
import torch
from pha.objectives import SKObjective
from pha.potential import ParisiPotential
from pha.pure import PurePHA

beta, steps = 5.0, 1210
objective = SKObjective(500, seed=0)
potential = ParisiPotential(beta)          # solves the Parisi problem once, then caches it
pha = PurePHA(objective, beta=beta, eta=potential.q_star / steps, q_star=potential.q_star,
              potential=potential, target_rank=1.0, select_sign=True, renormalize=True, seed=0)
print(pha.run().energy_density)
```

Pass a `ParisiPotential` explicitly. Without one, `PurePHA` falls back to
`RelaxedBinaryEntropy`, a surrogate that is not the potential of the theorem and
is kept only as the control for departure D12.

The first run at each β solves the Parisi problem on the CPU, from seconds at
β = 3 to several minutes at β = 10 and above. Solutions are cached in
`~/.cache/pha_parisi`; set `PHA_PARISI_CACHE` to move it.

## Layout

| Path | Contents |
|---|---|
| `pha/pure.py` | The algorithm: radius schedule, clock, rounding |
| `pha/engine.py`, `pha/spectral.py` | One step: modified Hessian, filter, sign rule |
| `pha/hessian.py` | Lanczos with a convergence test, for large n |
| `pha/parisi.py`, `pha/potential.py` | Parisi solver and the barrier built from it |
| `pha/tap.py` | Renormalisation and the resolvent filter's centre and width |
| `baselines/` | Simulated annealing, greedy search, gradient ascent, Adam, incremental AMP |
| `experiments/` | The paper's experiments and the common scoring protocol |
| `results/` | Recorded rows, one JSON object per line |

## Arms

The example above runs the best arm. The other two are settings of the same
code, kept for comparison. The filter arm uses the published step inside our
implementation; it is not the theory-only build.

| Name in the paper | Key in `results/` | Step | `PurePHA` arguments |
|---|---|---|---|
| **Best arm** | `best` | Top eigenvector, better sign kept, renormalised barrier | `target_rank=1, select_sign=True, renormalize=True` |
| Random-sign arm | `rank1` | Top eigenvector, random sign | `target_rank=1` |
| Filter arm | `resolvent` | Published resolvent filter, step length rescaled (D6) | `use_resolvent=True, renormalize=True` |

## Departures from the published algorithm

Labels are the paper's. "Published" is the setting closest to the paper.

| | Departure | Where | Published |
|---|---|---|---|
| D1 | Step count | `eta` in `PurePHA` | not reachable at feasible n |
| D3 | Rank-1 step | `target_rank=1` | `use_resolvent=True` |
| D4 | Better sign kept | `select_sign=True` | `False` |
| D5 | Renormalised barrier | `renormalize=True` | forced on with the filter |
| D6 | Step rescaled to √(ηn) | `experiments.common.walk(rho=...)` | — |
| D7 | Potential read at (k+1)η | `experiments.common.walk(clock=...)` | `"left"` |
| D8 | Eigendecomposition or Lanczos sampler | `matrix_free` | — |
| D9 | Lanczos run to convergence | `eigensolver="converged"` | not specified |
| D10 | Barrier floor scaled with β | `gamma` in `ParisiPotential` | — |
| D12 | Surrogate potential (retired) | `RelaxedBinaryEntropy` | — |

## Reproduce the experiments

    python -m experiments.run --suite grid --workers 8 --threads 2 --out out/grid.jsonl
    python -m experiments.tables out/grid.jsonl

| Suite | What it runs | Rows |
|---|---|---|
| `grid` | Three PHA arms, one anneal and the top eigenvector's sign; β = 2 to 10, n = 200 to 2,000 | 650 |
| `departures` | D3 to D8 switched one by one and in combination | 960 |
| `scaling` | β = 20, n = 400 to 25,600; needs a GPU with 20 GB at the largest size | 25 |
| `baselines` | PHA beside annealing at several budgets and incremental AMP | 65 |
| `first-order` | PHA beside Adam and gradient ascent, random and eigenvector starts | 10 |
| `oracle` | The Parisi solver at finer grids, then a walk on each solution | 198 |

An interrupted run continues where it stopped. `python -m experiments.run --help`
lists the format of a single spec.

`results/grid.jsonl` and `results/departures.jsonl` are the complete outputs of
the first two suites. Their `commit` field names a revision of our development
repository; the functions that produced them are unchanged here.

Scoring: the final iterate is clipped to the cube and rounded at random 256
times, with the same draws for every method on an instance. `energy` is the mean.

At these sizes one simulated anneal scores higher than all three PHA arms on
every instance of the grid, and was faster in 388 of the 390 comparisons.

The paper's comparison with the theory-only build is not reproduced here, because
that program is not part of this repository.

## AI use

We used Claude Opus 5.6 to adapt this public repository from our body of work.

## License

MIT + No Capture License (MITNC-1.1)
<br><\br>
SPDX-License-Identifier: LicenseRef-MITNC-1.1
<br><\br>
MITNC. See `LICENSE`.
