"""The barrier floor must let the barrier out-curve the landscape at every beta."""

import math

import pytest

from pha.potential import FIXED_GAMMA, ParisiPotential, default_gamma, resolve_gamma, scaled_gamma


@pytest.mark.parametrize("beta", [5.0, 100.0, 2000.0])
def test_scaled_gamma_keeps_the_cap_100x_above_the_landscape(beta):
    assert 1.0 / scaled_gamma(beta) == pytest.approx(100 * beta * 2 * math.sqrt(2))


@pytest.mark.parametrize("beta", [0.5, 2.0, 3.5, 3.6, 10.0, 500.0])
def test_default_gamma_is_the_smaller_floor(beta):
    assert default_gamma(beta) == min(FIXED_GAMMA, scaled_gamma(beta))


def test_resolve_gamma_reads_names_and_numbers():
    assert resolve_gamma("auto", 50.0) == default_gamma(50.0)
    assert resolve_gamma("scaled", 2.0) == scaled_gamma(2.0) > FIXED_GAMMA
    assert resolve_gamma("1e-4", 50.0) == 1e-4


def test_potential_defaults_to_default_gamma():
    small = dict(pieces=16, iterations=30)
    assert ParisiPotential(3.0, **small).gamma == 1e-3
    assert ParisiPotential(5.0, **small).gamma == pytest.approx(scaled_gamma(5.0))
