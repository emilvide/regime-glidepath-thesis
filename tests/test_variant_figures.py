import os

import numpy as np
import pandas as pd
import pytest

from src import variant_figures, simulate_strategies, model_variants


def test_stressed_episodes_keep_runs_of_at_least_two_months():
    signal = [0, 1, 0, 1, 1, 0, 1, 1, 1, np.nan, 1]
    assert variant_figures.stressed_episodes(signal) == [(3, 5), (6, 9)]
    assert variant_figures.stressed_episodes(signal, min_months=1) == [(1, 2), (3, 5), (6, 9), (10, 11)]
    assert variant_figures.stressed_episodes([0, 0, np.nan]) == []


def _samples(signals: dict[int, list[int]]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"path_id": p, "strategy": "C", "delta_max": 0.05, "rebal_freq": "monthly",
                                    "month": np.arange(len(s)), "signal_label": s}) for p, s in signals.items()])


def _runs(wealth: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"path_id": list(wealth), "strategy": "A", "rebal_freq": "monthly", "split": "50/50",
                         "hedge": simulate_strategies.BASE["hedge"], "alternatives": "listed", "terminal_wealth": list(wealth.values())})


def test_illustrative_path_is_the_closest_to_the_median_with_two_episodes():
    samples = _samples({1: [1, 1, 0, 0, 0, 0], 2: [1, 1, 0, 1, 1, 0], 3: [1, 1, 0, 1, 1, 0]})
    runs = _runs({1: 100.0, 2: 103.0, 3: 98.5, 4: 99.0, 5: 101.0})
    assert variant_figures.illustrative_path(samples, runs) == 3
    with pytest.raises(ValueError):
        variant_figures.illustrative_path(_samples({1: [1, 1, 0, 0]}), runs)


def test_cap_binds_first_at_the_room_to_raise_equities_at_25():
    assert variant_figures.cap_threshold() == pytest.approx(0.205, abs=0.005)
    assert variant_figures.cap_threshold() > variant_figures.INSTITUTIONAL_MAX


def test_band_curves_are_zero_at_no_band_and_paired_against_a():
    a = pd.DataFrame({"sharpe": [0.2, 0.4], "terminal_wealth": [1.0, 3.0], "max_drawdown": [-0.5, -0.4],
                      "worst_12m_drawdown_final20y": [-0.3, -0.1]})
    shift = pd.DataFrame({"sharpe": [0.1, 0.1], "terminal_wealth": [2.0, -1.0], "max_drawdown": [0.2, 0.0],
                          "worst_12m_drawdown_final20y": [0.05, 0.0]})
    paths = {("A", 0.0): a, **{("C", d): a + shift * d for d in variant_figures.DELTA_MAX}}
    curves = variant_figures.band_curves(paths, "C")
    assert (curves.loc[0.0] == 0).all()
    np.testing.assert_allclose(curves.loc[0.10], [0.01, 0.05, 0.01, 0.0025])


def test_label_set_restores_the_variant():
    before = os.environ.get(model_variants.VARIANT_ENV)
    with variant_figures.label_set("jump_macro_lambda20"):
        assert model_variants.current() == "jump_macro_lambda20"
    with variant_figures.label_set("hmm_returns"):
        assert model_variants.results_dir() == model_variants.VARIANTS_ROOT / "hmm_returns"
    assert os.environ.get(model_variants.VARIANT_ENV) == before
