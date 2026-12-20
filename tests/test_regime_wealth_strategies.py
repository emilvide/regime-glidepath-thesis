import numpy as np
import pandas as pd
import pytest

from src import data, portfolio, simulate_strategies
from src import regime_wealth_strategies as rs


@pytest.fixture(scope="module")
def glidepath():
    return simulate_strategies.split_glidepath(data.load_model_glidepath(), 0.5)


def test_fraction_weights_equal_tilted_weights(glidepath):
    fractions = np.array([-1.0, -0.37, 0.0, 1 / 3, 0.81, 1.0])
    for delta_max in (0.05, 0.30):
        assert rs.check_fraction_weights(glidepath.loc[[25, 45, 52, 66]], fractions, delta_max) == 24


def test_fraction_weights_reproduce_the_tilt_states(glidepath):
    ages = np.repeat([25, 40, 60, 66], 12)

    states = [portfolio.TILT_DOWN, portfolio.NO_TILT, portfolio.TILT_UP, portfolio.TILT_UP_THIRD,
              portfolio.TILT_DOWN_THIRD]
    mine = rs.fraction_weights(glidepath, ages, portfolio.STATE_SIGN[states], 0.20)
    theirs = portfolio.tilt_state_weights(glidepath, ages, 0.20)
    for key in ("weights", "achieved", "capped"):
        assert np.array_equal(mine[key], theirs[key][:, states])


def test_private_fraction_weights_reproduce_the_private_states():
    e2 = portfolio.private_equity_weight()
    ages = np.repeat([25, 50, 66], 12)
    mine = rs.private_fraction_weights(e2, ages, portfolio.STATE_SIGN)
    theirs = portfolio.private_state_weights(e2, ages, thirds=True)
    for key in ("weights", "achieved", "capped"):
        assert np.array_equal(mine[key], theirs[key])


def test_levels_put_the_zero_tilt_at_no_tilt():
    for f in ([0.5, -1.0, 0.0, 0.5], [-1.0, -1 / 3, 1 / 3, 1.0], [0.0, 0.0], [0.2, 0.7]):
        levels = rs.levels(f)
        assert levels[portfolio.NO_TILT] == 0
        states = rs.level_states(levels, f)
        assert np.array_equal(levels[states], np.asarray(f, dtype=float))
        assert (states[np.asarray(f) == 0] == portfolio.NO_TILT).all()


def _spells(key, values):
    key = np.asarray(key, dtype=float)
    starts = np.concatenate(([0], np.flatnonzero(key[1:] != key[:-1]) + 1))
    ends = np.concatenate((starts[1:], [len(key)]))
    return sorted((key[a], tuple(values[a:b])) for a, b in zip(starts, ends))


@pytest.mark.parametrize("key", [[0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1],
                                 [0, 1 / 3, 1 / 3, 1, 2 / 3, 0, 0, 1, 1 / 3, 2 / 3, 2 / 3, 0]])
def test_shuffle_blocks_moves_whole_spells(key):
    values = np.arange(len(key), dtype=float) / 10
    rng = np.random.default_rng(1)
    for _ in range(20):
        out = rs.shuffle_blocks(key, values, rng)

        lookup = {v: k for k, v in zip(key, values)}
        new_key = np.array([lookup[v] for v in out])
        assert _spells(new_key, out) == _spells(key, values)
        assert np.array_equal(np.sort(out), np.sort(values))


def test_band_of():
    assert rs.band_of("A") == rs.band_of("A2") == 0.0
    assert rs.band_of("C_k3") == rs.band_of("D") == 0.05
    assert rs.band_of("C2_k3") == rs.band_of("C2") == portfolio.PRIVATE_BAND
    assert rs.private_name("C_conf") == "C2_conf"


def test_mv_fractions_scale_the_larger_ratio_to_one():
    table = pd.DataFrame({"version": ["a", "a", "b", "b"], "state": [0, 1, 0, 1], "ratio": [4.0, -2.0, 1.0, -3.0]})
    assert rs.mv_fractions(table)["fraction"].tolist() == [1.0, -0.5, 1 / 3, -1.0]


def test_calendar_fractions_lag_one_month():
    tilt = pd.Series([0.5, -1.0, 0.25], index=pd.date_range("2000-08-01", periods=3, freq="MS"))
    dates = pd.date_range("2000-09-01", periods=3, freq="MS")
    assert rs.calendar_fractions(tilt, dates).tolist() == [0.5, -1.0, 0.25]
    assert rs.calendar_fractions(tilt, pd.date_range("2000-08-01", periods=1, freq="MS")).tolist() == [0.0]
