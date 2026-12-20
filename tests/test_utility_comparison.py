import numpy as np
import pytest

from src.diagnostics import utility_comparison


def test_certainty_equivalent_of_a_sure_amount_is_the_amount():
    for gamma in (1.0, 2.0, 5.0, 10.0):
        assert utility_comparison.certainty_equivalent(np.full(10, 3e6), gamma) == pytest.approx(3e6, rel=1e-12)


def test_certainty_equivalent_formula_limit_and_ordering():
    w = np.array([1e6, 2e6, 4e6])
    assert utility_comparison.certainty_equivalent(w, 2.0) == pytest.approx(1 / np.mean(1 / w), rel=1e-12)
    assert utility_comparison.certainty_equivalent(w, 1.0) == pytest.approx(2e6, rel=1e-12)
    assert utility_comparison.certainty_equivalent(w, 1.0 + 1e-7) == pytest.approx(2e6, rel=1e-6)
    ces = [utility_comparison.certainty_equivalent(w, g) for g in utility_comparison.GAMMA_GRID]
    assert all(a > b for a, b in zip(ces, ces[1:])) and ces[-1] > w.min()
    with pytest.raises(ValueError):
        utility_comparison.certainty_equivalent(np.array([1.0, 0.0]), 2.0)


def test_cvar_and_shortfall():
    w = np.arange(1, 101, dtype=float)
    assert utility_comparison.cvar(w) == pytest.approx(3.0)
    assert utility_comparison.shortfall(w, 10.5) == pytest.approx(0.10)


def test_crossover_finds_the_first_gamma_where_the_safer_strategy_leads():
    risky = np.array([0.8, 5.0]) * 1e6
    safe = np.array([1.5, 2.5]) * 1e6
    gamma, stays = utility_comparison.crossover(safe, risky)
    assert gamma == 1.5 and stays
    assert np.isnan(utility_comparison.crossover(risky * 0.5, risky)[0])
