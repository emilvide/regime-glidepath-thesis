import numpy as np
import pandas as pd
import pytest

from src import bootstrap, build_data, data, placebo_reorderings, portfolio, simulate_strategies, simulate_two_asset, model_variants
from src.diagnostics import crash_reentry_rules as fc

S, C, N = portfolio.STRESSED, portfolio.CALM, np.nan
TABLES = fc.TABLES


def _table(name: str, **kwargs) -> pd.DataFrame:
    path = TABLES / name
    if not path.exists():
        pytest.skip(f"{name} not computed yet (python -m src.diagnostics.crash_reentry_rules)")
    return pd.read_csv(path, **kwargs)


def test_reentry_exits_as_now_and_reenters_on_a_positive_trailing_return():
    signals = np.array([N, C, S, S, S, S, C, S, S])
    positive = np.array([N, 1, 1, 0, 1, 0, 1, 0, 0])

    np.testing.assert_array_equal(portfolio.reentry_signals(signals, positive), [N, C, S, S, C, C, C, S, S])

    np.testing.assert_array_equal(portfolio.reentry_signals(np.array([S, S, S]), np.array([N, N, 1])), [S, S, C])

    rows = np.stack([signals, signals[::-1]])
    out = portfolio.reentry_signals(rows, positive)
    np.testing.assert_array_equal(out[0], portfolio.reentry_signals(signals, positive))
    np.testing.assert_array_equal(out[1], portfolio.reentry_signals(signals[::-1], positive))

    np.testing.assert_array_equal(portfolio.reentry_signals(signals, np.zeros(9)), signals)


def test_trailing_positive_uses_the_months_before():
    r = np.array([0.01, -0.02, 0.005, 0.03, -0.01])
    np.testing.assert_array_equal(portfolio.trailing_positive(r, 1), [N, 1, 0, 1, 1])
    np.testing.assert_array_equal(portfolio.trailing_positive(r, 3), [N, N, N, 0, 1])
    momentum = portfolio.momentum_signals(r)
    np.testing.assert_array_equal(portfolio.trailing_positive(r, 3)[3:], (momentum[3:] > 0).astype(float))


def test_the_reentry_variants_change_c_only_by_reentering(monkeypatch):
    monkeypatch.setenv(model_variants.VARIANT_ENV, "jump_lambda20")
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.DESIGN_TEST_TRAINING_START)
    base = simulate_strategies.setup(10)
    for k in model_variants.REENTRY_MONTHS:
        monkeypatch.setenv(model_variants.VARIANT_ENV, f"jump_lambda20_reentry{k}m")
        ctx = simulate_strategies.setup(10)
        for s in ("A", "B"):
            np.testing.assert_array_equal(ctx["states"][s], base["states"][s])
        c, b = ctx["states"]["C"], base["states"]["C"]
        assert ((c == b) | ((b == portfolio.TILT_DOWN) & (c == portfolio.TILT_UP))).all()
        assert (c != b).any()
        np.testing.assert_array_equal(ctx["series"]["signal_reentry"],
                                      portfolio.trailing_positive(ctx["hedged"]["GDDUWI"], k))


def test_trend_stress_is_reevaluated_every_month():
    signals = np.array([N, C, S, S, S, S, C, S, S])
    positive = np.array([N, 1, 1, 0, 1, 0, 1, 0, N])

    np.testing.assert_array_equal(portfolio.trend_stress_signals(signals, positive), [N, C, C, S, C, S, C, S, S])

    out = portfolio.trend_stress_signals(signals, positive) == S
    assert (signals[out] == S).all()
    rows = np.stack([signals, signals[::-1]])
    np.testing.assert_array_equal(portfolio.trend_stress_signals(rows, positive)[1],
                                  portfolio.trend_stress_signals(signals[::-1], positive))
    np.testing.assert_array_equal(portfolio.trend_stress_signals(signals, np.zeros(9)), signals)


def test_the_trend_stress_variants_change_c_only_by_staying_in(monkeypatch):
    monkeypatch.setenv(model_variants.VARIANT_ENV, "jump_lambda20")
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.DESIGN_TEST_TRAINING_START)
    base = simulate_strategies.setup(10)
    for k in model_variants.TREND_STRESS_MONTHS:
        name = f"jump_lambda20_trendstress{k}m"
        assert model_variants.trend_stress(name) == k and model_variants.reentry(name) is None and not model_variants.original_rule(name)
        monkeypatch.setenv(model_variants.VARIANT_ENV, name)
        ctx = simulate_strategies.setup(10)
        for s in ("A", "B"):
            np.testing.assert_array_equal(ctx["states"][s], base["states"][s])
        c, b = ctx["states"]["C"], base["states"]["C"]
        assert ((c == b) | ((b == portfolio.TILT_DOWN) & (c == portfolio.TILT_UP))).all()
        positive = portfolio.trailing_positive(ctx["hedged"]["GDDUWI"], k)
        np.testing.assert_array_equal(ctx["series"]["signal_reentry"], positive)
        expected = portfolio.trend_stress_signals(ctx["series"]["signal_c"], positive)
        np.testing.assert_array_equal(portfolio.c_states(ctx["series"]["signal_c"], ctx["series"]),
                                      portfolio.strategy_c_states(expected))


def test_followup_versions_reproduce_part3_and_never_leave_more():
    training = _table("followup_training.csv", dtype={"episode": str}).set_index(["version", "episode"])
    for episode in ("1973-74", "1987", "1998"):
        current = training.loc[("current", episode), "months_in_equities"]
        for version in fc.FOLLOWUP_VERSIONS:
            assert training.loc[(version, episode), "months_in_equities"] >= current
    walk = _table("followup_walk_forward.csv").set_index("version")
    part3 = _table("walk_forward.csv").set_index("version")
    for version in ("current", "reentry1m", "reentry3m"):
        assert walk.loc[version, "sharpe"] == pytest.approx(part3.loc[version, "sharpe"], abs=1e-6)
    assert walk.loc[list(fc.FOLLOWUP_VERSIONS), "mean_equity_weight"].min() >= walk.loc["current", "mean_equity_weight"]


def test_the_followup_decision_is_reproduced_from_the_stored_tables():
    stored = _table("followup_decision.csv")
    _table("followup_walk_forward.csv")
    pd.testing.assert_frame_equal(fc.followup_decide(), stored, check_dtype=False)


def test_the_followup_crisis_table_has_every_version_and_one_reference():
    table = _table("followup_crisis_returns.csv")
    assert set(table["variant"]) == set(fc.FOLLOWUP_CRISIS_VARIANTS)
    assert set(table["year"]) == set(fc.FOLLOWUP_CRISIS_YEARS)
    for strategy in ("A", "A2"):
        assert table[table["strategy"] == strategy].groupby("year")["return"].nunique().max() == 1
    part3 = _table("crisis_returns.csv")
    part3 = part3[part3["costs"] == "gross"].merge(table, on=["variant", "strategy", "year"])
    assert len(part3) and np.allclose(part3["return_x"], part3["return_y"], atol=1e-6)


def test_scaled_states_follow_the_stressed_share():
    states = portfolio.scaled_states([0, 1 / 3, 2 / 3, 1, N])
    np.testing.assert_array_equal(states, [portfolio.TILT_UP, portfolio.TILT_UP_THIRD, portfolio.TILT_DOWN_THIRD,
                                           portfolio.TILT_DOWN, portfolio.NO_TILT])
    np.testing.assert_allclose(portfolio.STATE_SIGN[states], [1, 1 / 3, -1 / 3, -1, 0])
    with pytest.raises(ValueError):
        portfolio.scaled_states([0.5])


    assert list(portfolio.strategy_c_states([0.0, 1.0], "cash", scaled=True)) == [portfolio.TILT_UP,
                                                                                 portfolio.TILT_DOWN_CASH]
    fifths = portfolio.strategy_c_states([0.0, 0.2, 0.6, 0.8, 1.0], "cash", scaled=True)
    assert list(fifths) == [portfolio.TILT_UP, portfolio.TILT_UP_3_5, portfolio.TILT_DOWN_1_5_CASH,
                            portfolio.TILT_DOWN_3_5_CASH, portfolio.TILT_DOWN_CASH]
    np.testing.assert_allclose(portfolio.STATE_SIGN[fifths], [1, 0.6, -0.2, -0.6, -1])
    with pytest.raises(ValueError):
        portfolio.strategy_c_states([0.5], "cash", scaled=True)


def test_third_states_tilt_a_third_of_the_band():
    glidepath = data.load_model_glidepath()
    for age in (25, 50, 66):
        b = glidepath.loc[age]
        for state, sign in ((portfolio.TILT_UP_THIRD, 1), (portfolio.TILT_DOWN_THIRD, -1)):
            w, achieved = portfolio.state_weights(b, state, 0.05)
            assert achieved == pytest.approx(sign * 0.05 / 3)
            pd.testing.assert_series_equal(w, portfolio.tilted_weights(b, sign * 0.05 / 3))
    e2 = portfolio.private_equity_weight()
    ages = np.array([25, 50, 66])
    table = portfolio.private_state_weights(e2, ages, thirds=True)
    assert table["weights"].shape == (3, portfolio.N_STATES, 2)
    base = e2.loc[ages].to_numpy()
    np.testing.assert_allclose(table["weights"][:, portfolio.TILT_UP_THIRD, 0], np.minimum(base + 1 / 3, 1))
    np.testing.assert_allclose(table["weights"][:, portfolio.TILT_DOWN_THIRD, 0], np.maximum(base - 1 / 3, 0))
    np.testing.assert_allclose(table["weights"][:, :3], portfolio.private_state_weights(e2, ages)["weights"])


def test_ensemble_labels_are_the_mean_of_the_members():
    path = model_variants.labels_path(model_variants.ENSEMBLE)
    if not path.exists():
        pytest.skip("ensemble labels not written yet")
    stored = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    pd.testing.assert_frame_equal(stored, fc.ensemble_labels(), check_dtype=False, atol=1e-9)
    members = stored[[f"label_{m}" for m in model_variants.ENSEMBLE_MEMBERS]]
    np.testing.assert_allclose(stored["stressed_share"], members.mean(axis=1))


def test_placebo_of_more_than_two_values_keeps_the_spells():
    rng = np.random.default_rng(1)
    values = np.array([0, 0, 1 / 3, 2 / 3, 1, 1, 2 / 3, 1 / 3, 0, 1, 1, 1, 2 / 3, 0, 0, 1 / 3] * 4)
    kinds, lengths = placebo_reorderings.spells(values)
    for _ in range(50):
        out = placebo_reorderings.shuffle_spells(values, rng)
        k, l = placebo_reorderings.spells(out)
        assert sorted(zip(k, l)) == sorted(zip(kinds, lengths))
        assert len(out) == len(values)

    two = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1], dtype=float)
    a, b = placebo_reorderings.shuffle_spells(two, np.random.default_rng(5)), placebo_reorderings.shuffle_spells(two, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_inflation_states_send_the_stressed_tilt_to_cash_when_high():
    equity = np.array([C, S, S, N, C])
    high = np.array([1, 1, 0, 1, N])
    for destination in model_variants.INFLATION_FLAGS:
        np.testing.assert_array_equal(portfolio.strategy_c_states(equity, destination, inflation_signals=high),
                                      [portfolio.TILT_UP, portfolio.TILT_DOWN_CASH, portfolio.TILT_DOWN,
                                       portfolio.NO_TILT, portfolio.TILT_UP])


def test_inflation_uses_only_published_cpi():
    inflation = data.load_inflation()
    cpi = build_data.read_fred(build_data.CPI)
    cpi.index = cpi.index.to_period("M").to_timestamp()
    for month in ("1974-06", "1981-01", "1994-07", "2022-06"):
        t = pd.Timestamp(f"{month}-01")
        prev, year_before = t - pd.DateOffset(months=1), t - pd.DateOffset(months=13)
        assert inflation.at[t, "inflation_yoy"] == pytest.approx(cpi[prev] / cpi[year_before] - 1, abs=1e-8)
        assert inflation.at[t, "high_3pct"] == (cpi[prev] / cpi[year_before] - 1 > 0.03)
        earlier = inflation.at[t - pd.DateOffset(months=12), "inflation_yoy"]
        assert inflation.at[t, "high_rising"] == (inflation.at[t, "inflation_yoy"] > earlier)

    assert inflation.at[pd.Timestamp("2025-11-01"), "cpi_month"] == "2025-09"
    assert np.isnan(inflation.at[pd.Timestamp("2025-10-01"), "CPI"])


def test_inflation_variants_change_c_only_into_cash(monkeypatch):
    monkeypatch.setenv(model_variants.VARIANT_ENV, "jump_lambda20")
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.DESIGN_TEST_TRAINING_START)
    base = simulate_strategies.setup(10)
    for name in ("jump_lambda20_inflation3pct", "jump_lambda20_inflationrising"):
        monkeypatch.setenv(model_variants.VARIANT_ENV, name)
        ctx = simulate_strategies.setup(10)
        c, b = ctx["states"]["C"], base["states"]["C"]
        assert ((c == b) | ((b == portfolio.TILT_DOWN) & (c == portfolio.TILT_DOWN_CASH))).all()
        hist, _ = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        assert hist.shape[1] == 3


def test_frequency_signals_respect_the_timing():
    dates = pd.bdate_range("2001-01-29", "2001-02-16")
    labels = pd.Series(np.arange(len(dates)) % 2, index=dates, dtype=float)
    daily = fc.frequency_signals(labels, dates, "daily")
    np.testing.assert_array_equal(daily[2:], labels.to_numpy()[:-2])
    assert np.isnan(daily[:2]).all()
    weekly = fc.frequency_signals(labels, dates, "weekly")
    for d, v in zip(dates, weekly):
        previous_friday = d - pd.Timedelta(days=d.dayofweek + 3)
        expected = labels.loc[:previous_friday]
        assert (np.isnan(v) and expected.empty) or v == expected.iloc[-1]
    monthly = fc.frequency_signals(labels, dates, "monthly")
    assert (monthly[dates.month == 2] == labels.loc["2001-01-31"]).all()


def test_private_daily_returns_compound_to_the_monthly_ones():
    daily = data.load_private_daily().iloc[1:]
    monthly = portfolio.private_asset_returns(design=model_variants.PRE_DESIGN)
    compounded = (1 + daily[["GDDUWI_DKK_ret", "LEATTREU_ret"]]).groupby(daily.index.to_period("M")).prod() - 1
    compounded.index = compounded.index.to_timestamp()
    np.testing.assert_allclose(compounded["GDDUWI_DKK_ret"], monthly.loc[compounded.index, "GDDUWI"], atol=1e-8)
    np.testing.assert_allclose(compounded["LEATTREU_ret"], monthly.loc[compounded.index, "LEATTREU"], atol=1e-8)
    assert daily.index[0] == pd.Timestamp("2001-01-02")


def test_exit_and_reentry_measure_the_spell_after_the_trough():
    months = pd.date_range("1987-08-01", periods=8, freq="MS")
    level = pd.Series([10, 9, 7, 6, 8, 9, 10, 11], index=months, dtype=float)
    late = pd.Series([1, 1, 1, 0, 0, 1, 1, 1], index=months, dtype=float)
    row = fc.exit_reentry(late, level, "1987-10", "1987-12")
    assert row["trough"] == "1987-11-01" and row["exit"] == "1987-11-01" and row["reentry_lag"] == 2
    never = pd.Series(1.0, index=months)
    assert fc.exit_reentry(never, level, "1987-10", "1987-12")["reentry_lag"] == 0


def test_the_decision_is_reproduced_from_the_stored_tables():
    stored = _table("decision.csv")
    _table("walk_forward.csv")
    pd.testing.assert_frame_equal(fc.decide(), stored, check_dtype=False)


def test_the_walk_forward_current_strategy_is_the_2022_proxy():
    table = _table("walk_forward.csv").set_index("version")
    part2 = pd.read_csv(fc.lim.TABLES / "walk_forward.csv").set_index(["base", "version"]).loc[
        ("jump_lambda20", "bonds")]
    for metric in ("ann_return", "ann_vol", "sharpe", "max_drawdown"):
        assert table.loc["current", metric] == pytest.approx(part2[metric], abs=1e-6)


def test_gate_a_b_a2_b2_identical_to_the_base():
    names = model_variants.PART3_VARIANTS + model_variants.PART3_FOLLOWUP_VARIANTS
    if not all((model_variants.subdir("placebo", n) / "placebo.csv").exists() for n in names):
        pytest.skip("the Part 3 variants have not been run through phases 6 to 8")
    fc.gate()


def test_the_crisis_table_has_every_variant_and_one_reference():
    table = _table("crisis_returns.csv")
    gross = table[table["costs"] == "gross"]
    assert set(gross["variant"]) == {fc.BASE, *model_variants.PART3_VARIANTS}
    for strategy in ("A", "A2"):
        assert gross[gross["strategy"] == strategy].groupby("year")["return"].nunique().max() == 1
    actual = table[table["costs"] != "gross"]
    assert set(actual["strategy"]) == {"A2", "C2 monthly", "C2 weekly", "C2 daily"}
