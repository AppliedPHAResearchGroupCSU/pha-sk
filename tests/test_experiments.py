"""The experiment code: scoring, the switchable walk, baselines and recorded rows."""

import json
import math
from pathlib import Path

import pytest
import torch

from baselines import sk
from baselines.iamp import iamp
from experiments import common, run
from experiments.suites import SUITES
from pha.objectives import SKObjective

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _recorded(key):
    for line in open(RESULTS / "grid.jsonl"):
        row = json.loads(line)
        if row["key"] == key:
            return row
    raise KeyError(key)


def _flip_energy(objective, sigma):
    return objective.value(sigma) / objective.dim


def test_the_walk_is_pure_pha_step_by_step():
    obj, pot = SKObjective(60, seed=0), common.potential(2.0)
    a, b = (common.make_pha(obj, 2.0, pot, seed=3, K=20) for _ in range(2))
    sigma, info, _ = common.walk(a)
    expected = b.initial_iterate()
    for k in range(b.steps):
        expected, _ = b.step(k, expected)
    assert torch.equal(sigma, expected)
    assert float(sigma @ sigma) / 60 == pytest.approx(pot.q_star, rel=1e-6)


def test_stopping_radius_scales_the_walk():
    obj, pot = SKObjective(60, seed=0), common.potential(2.0)
    sigma, _, _ = common.walk(common.make_pha(obj, 2.0, pot, K=20), rho=0.6)
    assert float(sigma @ sigma) / 60 == pytest.approx(0.6 * pot.q_star, rel=1e-6)


def test_score_of_a_corner_is_its_energy():
    obj = SKObjective(50, seed=1)
    corner = torch.where(torch.arange(50) % 2 == 0, 1.0, -1.0).double()
    out = common.score(obj, corner, common.shared_uniforms(50, 1))
    assert out["energy"] == pytest.approx(abs(_flip_energy(obj, corner)))
    assert out["radius2"] == 1.0 and out["outside_cube"] == 0.0


def test_a_grid_cell_reproduces_the_recorded_rows():
    """n = 200, beta = 2, instance 0. The eigenvector and annealing rows are
    deterministic; the walks go through eigendecompositions that differ between
    BLAS builds, so they are held to 0.02."""
    for arm in ("spectral", "anneal", "resolvent", "rank1", "best"):
        key = f"grid:2:200:0:{arm}"
        exact = arm in ("spectral", "anneal")
        assert run.run("unused", key)["energy"] == pytest.approx(
            _recorded(key)["energy"], abs=1e-9 if exact else 0.02), arm


def test_first_order_baselines_end_near_corners_and_beat_a_random_one():
    obj = SKObjective(120, seed=0)
    row = run.first(10.0, 120, 0, 0)
    assert min(v for k, v in row.items() if k.startswith(("adam", "gradient")) and k != "adam_by_rate") > 70
    end = sk.gradient_ascent(obj, sk.eigenvector_start(obj))
    assert float((end.abs() > 0.99).double().mean()) > 0.9


def test_iamp_reaches_a_reasonable_energy():
    from pha.parisi import cached_solution
    obj = SKObjective(300, seed=0)
    m, products = iamp(obj.A_sym, cached_solution(2.0), 2.0, steps=60)
    assert products == 59 and math.isfinite(float(m.sum()))
    assert common.score(obj, m, common.shared_uniforms(300, 0))["energy"] > 0.7


def test_every_suite_spec_is_unique_and_every_recorded_key_is_in_a_suite():
    for stages in SUITES.values():
        specs = [s for stage in stages for s in stage]
        assert len(specs) == len(set(specs))
    for suite in ("grid", "departures"):
        keys = {json.loads(line)["key"] for line in open(RESULTS / f"{suite}.jsonl")}
        assert keys == set(SUITES[suite][0])
