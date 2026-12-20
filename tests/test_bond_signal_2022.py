import numpy as np
import pandas as pd
import pytest

from src import bootstrap, build_data, data, placebo_reorderings, portfolio, regime, simulate_strategies, simulate_two_asset, model_variants
from src.diagnostics import bond_signal_2022 as lim

S, C = portfolio.STRESSED, portfolio.CALM


@pytest.fixture(scope="module")
def glidepath():
    return data.load_model_glidepath()


def test_strategy_c_states_follow_the_decision_table():
    equity = np.array([C, C, S, S, np.nan, np.nan])
    bond = np.array([C, S, C, S, C, S])
    assert list(portfolio.strategy_c_states(equity)) == [portfolio.TILT_UP] * 2 + [portfolio.TILT_DOWN] * 2 + [
        portfolio.NO_TILT] * 2
    assert list(portfolio.strategy_c_states(equity, "cash")) == [portfolio.TILT_UP] * 2 + [
        portfolio.TILT_DOWN_CASH] * 2 + [portfolio.NO_TILT] * 2
    assert list(portfolio.strategy_c_states(equity, "bond_signal", bond)) == [
        portfolio.TILT_UP, portfolio.TILT_UP_GOVT_FIRST, portfolio.TILT_DOWN, portfolio.TILT_DOWN_CASH,
        portfolio.NO_TILT, portfolio.NO_TILT]

    assert list(portfolio.strategy_c_states(np.array([S]), "bond_signal", np.array([np.nan]))) == [portfolio.TILT_DOWN]
    rows = portfolio.strategy_c_states(np.array([[S, C], [C, S]]), "bond_signal", np.array([S, S]))
    np.testing.assert_array_equal(rows, [[portfolio.TILT_DOWN_CASH, portfolio.TILT_UP_GOVT_FIRST],
                                         [portfolio.TILT_UP_GOVT_FIRST, portfolio.TILT_DOWN_CASH]])
    with pytest.raises(ValueError):
        portfolio.strategy_c_states(equity, "short_bonds")


@pytest.mark.parametrize("age", [25, 45, 66, 67])
@pytest.mark.parametrize("delta_max", [0.025, 0.05, 0.10, 0.30])
def test_state_weights_of_the_new_states(glidepath, age, delta_max):
    b = glidepath.loc[age]
    credit, govt, equity = (list(t) for t in (portfolio.CREDIT_TICKERS, portfolio.GOVT_TICKERS, portfolio.EQUITY_TICKERS))
    for state in (portfolio.TILT_DOWN, portfolio.NO_TILT, portfolio.TILT_UP):
        w, achieved = portfolio.state_weights(b, state, delta_max)
        expected = portfolio.achievable_delta(b, (state - portfolio.NO_TILT) * delta_max)
        assert achieved == expected
        pd.testing.assert_series_equal(w, portfolio.tilted_weights(b, expected))
    cash, d = portfolio.state_weights(b, portfolio.TILT_DOWN_CASH, delta_max)
    assert d == portfolio.achievable_delta(b, -delta_max)
    assert cash.sum() == pytest.approx(b.sum(), abs=1e-12)
    assert cash[equity].sum() == pytest.approx(b[equity].sum() + d, abs=1e-12)
    assert cash[portfolio.LOAN_TICKER] == pytest.approx(b[portfolio.LOAN_TICKER] - d, abs=1e-15)
    pd.testing.assert_series_equal(cash[credit + govt], b[credit + govt])
    up, d = portfolio.state_weights(b, portfolio.TILT_UP_GOVT_FIRST, delta_max)
    assert d == portfolio.achievable_delta(b, delta_max) and up.sum() == pytest.approx(b.sum(), abs=1e-12)
    from_govt = min(d, b[govt].sum())
    assert b[govt].sum() - up[govt].sum() == pytest.approx(from_govt, abs=1e-12)
    assert b[credit].sum() - up[credit].sum() == pytest.approx(d - from_govt, abs=1e-12)
    assert (up[govt] >= -1e-15).all() and (up[credit] >= -1e-15).all()
    assert up[portfolio.LOAN_TICKER] == b[portfolio.LOAN_TICKER]


def test_tilt_state_tables_keep_the_first_three_states(glidepath):
    ages = np.arange(25, 68)
    table = portfolio.tilt_state_weights(glidepath, ages, 0.05)
    assert table["weights"].shape == (len(ages), portfolio.N_STATES, glidepath.shape[1])
    for i, age in enumerate(ages):
        for state in range(3):
            np.testing.assert_array_equal(table["weights"][i, state],
                                          portfolio.tilted_weights(glidepath.loc[age], (state - 1) * 0.05).to_numpy())
    np.testing.assert_array_equal(table["achieved"][:, portfolio.TILT_DOWN_CASH], table["achieved"][:, portfolio.TILT_DOWN])
    np.testing.assert_array_equal(table["achieved"][:, portfolio.TILT_UP_GOVT_FIRST], table["achieved"][:, portfolio.TILT_UP])


def test_private_cash_states():
    e2 = portfolio.private_equity_weight()
    ages = np.arange(25, 68)
    two = portfolio.private_state_weights(e2, ages)
    three = portfolio.private_state_weights(e2, ages, cash=True)
    assert two["weights"].shape == (len(ages), 3, 2) and three["weights"].shape == (len(ages), portfolio.N_STATES, 3)
    np.testing.assert_array_equal(three["weights"][:, :3, :2], two["weights"])
    np.testing.assert_array_equal(three["weights"][:, :4, 2], 0.0)
    np.testing.assert_array_equal(three["weights"][:, portfolio.TILT_UP_GOVT_FIRST], three["weights"][:, portfolio.TILT_UP])
    np.testing.assert_array_equal(three["weights"][:, portfolio.TILT_DOWN_CASH], [[0.0, 0.0, 1.0]] * len(ages))
    np.testing.assert_allclose(three["weights"].sum(axis=2), 1.0, atol=1e-15)
    rates = data.load_rates()
    returns = portfolio.private_asset_returns(data.load_returns_unhedged(), rates["usd_dkk"], rates["cibor_md"])
    assert list(returns.columns) == [*portfolio.private_columns(), portfolio.PRIVATE_CASH]
    pd.testing.assert_series_equal(returns[portfolio.PRIVATE_CASH], rates["cibor_md"].reindex(returns.index),
                                   check_names=False)


def test_bond_series_is_the_treasury_return_over_t_bills():
    excess = regime.bond_series()
    tr = data.load_training_spx_total_return()
    assert excess.index.isin(tr.index).all() and not excess.isna().any()
    ust = build_data.treasury_10y_returns(data.load_training_daily_market_series()["DGS10"]).dropna()

    days = excess.index[(excess.index > "1994-03-01") & (excess.index < "1994-03-10")]
    for prev, day in zip(days[:-1], days[1:]):
        if prev in ust.index and day in ust.index and ust.index.get_loc(day) == ust.index.get_loc(prev) + 1:
            rf = tr.at[day, "spx_tr_ret"] - tr.at[day, "spx_tr_excess_ret"]
            assert excess[day] == pytest.approx(ust[day] - rf, abs=1e-14)
    yearly = (1 + excess.loc["1994"]).prod() - 1
    assert -0.15 < yearly < -0.08


def test_a_bond_model_orders_its_states_by_the_treasury_excess_return():
    spec = lim.bond_spec("1985-09")
    features, ret = regime.load_inputs(spec)
    features, ret = features.loc["1980":"1986-12"], ret.loc["1980":"1986-12"]
    result = regime.run_spec(spec, features, ret, n_init=2, jump_penalty=20.0)
    means = result.summary["refits"][0]["state_mean_return"]
    assert means[0] > means[1] and result.summary["spec"]["label_asset"] == "bond"
    assert ret.name == "ust10_ret"


def test_the_bond_signal_travels_with_its_calendar_month():
    hedged, rates = data.load_returns_hedged(), data.load_rates()
    labels = portfolio.load_labels(model_variants.labels_path("jump_lambda20"))
    bond = pd.Series(np.arange(len(hedged) + 1) % 2, index=pd.date_range("2000-09-01", periods=len(hedged) + 1,
                                                                         freq="MS"), dtype=float)
    series = bootstrap.calendar_month_series(hedged, rates, labels, bond)
    np.testing.assert_array_equal(series["signal_bond"], bond.iloc[:-1].to_numpy())
    np.testing.assert_array_equal(series["bond_label"], bond.iloc[1:].to_numpy())
    assert "signal_bond" not in bootstrap.calendar_month_series(hedged, rates, labels)


def test_derived_variants_keep_a_and_b_and_change_c_only_when_stressed(monkeypatch):
    if not model_variants.bond_labels_path("jump_lambda20_bondsignal").exists():
        pytest.skip("bond model not fitted yet (python -m src.diagnostics.bond_signal_2022 bond)")
    monkeypatch.setenv(model_variants.VARIANT_ENV, "jump_lambda20")
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.DESIGN_TEST_TRAINING_START)
    base = simulate_strategies.setup(20)
    for suffix in ("cash", "bondsignal"):
        monkeypatch.setenv(model_variants.VARIANT_ENV, f"jump_lambda20_{suffix}")
        ctx = simulate_strategies.setup(20)
        np.testing.assert_array_equal(ctx["indices"], base["indices"])
        for s in ("A", "B"):
            np.testing.assert_array_equal(ctx["states"][s], base["states"][s])
        c, b = ctx["states"]["C"], base["states"]["C"]
        np.testing.assert_array_equal(portfolio.STATE_SIGN[c], portfolio.STATE_SIGN[b])
        assert ((c == b) | (c >= portfolio.TILT_UP_GOVT_FIRST)).all()
        if suffix == "cash":
            assert set(np.unique(c)) <= {portfolio.NO_TILT, portfolio.TILT_UP, portfolio.TILT_DOWN_CASH}
        hist, _ = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        assert hist.shape[1] == 3


def test_placebo_states_keep_the_real_bond_signal():
    rng = np.random.default_rng(0)
    signal = np.array([C, C, S, S, S, C, C, S, C, C], dtype=float)
    bond = np.array([S, C, S, C, S, C, S, C, S, C], dtype=float)
    placebos = placebo_reorderings.placebo_signals(signal, 5, rng)
    states = placebo_reorderings.signal_states("C", placebos, "bond_signal", bond)
    expected = np.stack([portfolio.strategy_c_states(p, "bond_signal", bond) for p in placebos])
    np.testing.assert_array_equal(states, expected)
    np.testing.assert_array_equal(placebo_reorderings.signal_states("C", signal), portfolio.strategy_c_states(signal))


def test_the_proxy_follows_the_previous_months_labels_and_charges_switches():
    months = pd.date_range("1990-01-01", periods=4, freq="MS")
    returns = pd.DataFrame({"spx": [0.01, 0.02, 0.03, 0.04], "ust10": [0.1, 0.2, 0.3, 0.4],
                            "tbill": [0.001, 0.002, 0.003, 0.004]}, index=months)
    eq = pd.Series([C, S, S, C], index=months - pd.DateOffset(months=1), dtype=float)
    bond = pd.Series([C, C, S, S], index=months - pd.DateOffset(months=1), dtype=float)
    for destination, held in (("bonds", ["spx", "ust10", "ust10", "spx"]), ("cash", ["spx", "tbill", "tbill", "spx"]),
                              ("bond_signal", ["spx", "ust10", "tbill", "spx"])):
        p = lim.proxy_returns(eq, bond, destination, months, returns)
        assert list(p["held"]) == held
        switch = np.array([False] + [a != b for a, b in zip(held[:-1], held[1:])])
        expected = np.array([returns.at[m, h] for m, h in zip(months, held)]) - lim.SWITCH_COST * switch
        np.testing.assert_allclose(p["r"], expected, rtol=0, atol=1e-15)


def test_annual_returns_are_compounded_from_our_series():
    annual = lim.compounded(lim.daily_returns(), "Y")
    tr = data.load_training_spx_total_return()["SPX_TR"]
    assert annual.at[1994, "spx"] == pytest.approx(tr.loc["1994"].iloc[-1] / tr.loc["1993"].iloc[-1] - 1, abs=1e-6)
    assert annual.at[1994, "ust10"] == pytest.approx(-0.072, abs=0.01)
    assert 0.10 < annual.at[1981, "tbill"] < 0.16


def _table(name):
    path = lim.TABLES / name
    if not path.exists():
        pytest.skip(f"{name} not produced yet (python -m src.diagnostics.bond_signal_2022)")
    return pd.read_csv(path)


def test_decision_applies_the_rule_to_the_stored_checks():
    stored = _table("decision.csv")
    _table("walk_forward.csv")
    pd.testing.assert_frame_equal(lim.decide(), stored, check_dtype=False)
    assert stored["proposed_fix"].nunique() == 1


def test_the_bond_model_reproduces_the_training_check():
    checked = _table("training_labels.csv").set_index("Date")
    for lam in model_variants.BOND_LAMBDAS:
        path = model_variants.bond_model_dir(lam) / "labels" / "labels_monthly.csv"
        if not path.exists():
            pytest.skip("bond model not fitted yet")
        monthly = pd.read_csv(path, index_col="Date")["label"]
        np.testing.assert_array_equal(monthly.loc[checked.index].to_numpy(), checked[f"lambda{lam:g}"].to_numpy())


def test_gate_a_b_a2_b2_identical_to_the_base_variants():
    if not all((model_variants.subdir("placebo", n) / "placebo.csv").exists() for n in model_variants.DERIVED_VARIANTS):
        pytest.skip("the derived variants have not been run through phases 6 to 8")
    lim.gate()


def test_the_2022_table_has_every_variant_and_one_reference():
    table = _table("returns_2008_2020_2022.csv")
    assert set(table["variant"]) == set(model_variants.DERIVED_BASES) | set(model_variants.DERIVED_VARIANTS)
    assert set(table["year"]) == set(lim.YEARS)
    for strategy in ("A", "A2"):
        assert table[table["strategy"] == strategy].groupby("year")["return"].nunique().max() == 1
