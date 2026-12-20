import numpy as np
import pandas as pd
import pytest

from src import bootstrap, data, portfolio, model_variants


@pytest.fixture(scope="module")
def glidepath():
    return data.load_model_glidepath()


def _govt(weights):
    return weights[list(portfolio.GOVT_TICKERS)]


@pytest.mark.parametrize("age", [25, 40, 52, 55, 66, 67])
@pytest.mark.parametrize("delta", [-0.20, -0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10, 0.20])
def test_tilted_weights_sum_to_one(glidepath, age, delta):


    benchmark_weights = glidepath.loc[age]
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    assert weights.sum() == pytest.approx(benchmark_weights.sum(), abs=1e-9)
    assert weights.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("age", [25, 40, 52, 55, 66, 67])
@pytest.mark.parametrize("delta", [-0.20, -0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10, 0.20])
def test_tilted_weights_never_move_alternatives(glidepath, age, delta):
    benchmark_weights = glidepath.loc[age]
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    pd.testing.assert_series_equal(
        weights[list(portfolio.ALT_TICKERS)],
        benchmark_weights[list(portfolio.ALT_TICKERS)],
    )


def test_tilted_weights_moves_equity_by_delta(glidepath):
    benchmark_weights = glidepath.loc[55]
    delta = 0.05
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    b_eq = benchmark_weights[list(portfolio.EQUITY_TICKERS)].sum()
    w_eq = weights[list(portfolio.EQUITY_TICKERS)].sum()
    assert w_eq - b_eq == pytest.approx(delta, abs=1e-9)


def _credit(weights):
    return weights[list(portfolio.CREDIT_TICKERS)]


@pytest.mark.parametrize("age", [25, 40, 52, 55, 66, 67])
@pytest.mark.parametrize("delta", [-0.20, -0.10, -0.05, -0.025])
def test_a_negative_tilt_goes_into_government_and_mortgage_pro_rata(glidepath, age, delta):
    benchmark_weights = glidepath.loc[age]
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    pd.testing.assert_series_equal(_credit(weights), _credit(benchmark_weights))
    assert _govt(weights).sum() - _govt(benchmark_weights).sum() == pytest.approx(-delta, abs=1e-12)
    np.testing.assert_allclose(_govt(weights) / _govt(benchmark_weights),
                               1 - delta / _govt(benchmark_weights).sum(), rtol=1e-12)


def test_a_positive_tilt_is_funded_from_government_and_mortgage_first(glidepath):

    benchmark_weights = glidepath.loc[55]
    for delta in (0.025, 0.05, 0.10):
        assert delta < _govt(benchmark_weights).sum()
        weights = portfolio.tilted_weights(benchmark_weights, delta)
        pd.testing.assert_series_equal(_credit(weights), _credit(benchmark_weights))
        assert _govt(weights).sum() - _govt(benchmark_weights).sum() == pytest.approx(-delta, abs=1e-12)


def test_a_positive_tilt_beyond_government_takes_the_rest_from_credit_pro_rata(glidepath):
    benchmark_weights = glidepath.loc[25]
    b_govt = _govt(benchmark_weights).sum()
    delta = 0.05
    assert delta > b_govt
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    assert _govt(weights).sum() == pytest.approx(0.0, abs=1e-15)
    rest = delta - b_govt
    assert _credit(benchmark_weights).sum() - _credit(weights).sum() == pytest.approx(rest, abs=1e-12)
    np.testing.assert_allclose(_credit(weights) / _credit(benchmark_weights),
                               1 - rest / _credit(benchmark_weights).sum(), rtol=1e-12)
    assert weights.sum() == pytest.approx(benchmark_weights.sum(), abs=1e-12)


def test_credit_first_offsets_credit_before_government(glidepath):


    benchmark_weights = glidepath.loc[55]
    for delta in (0.025, 0.05, 0.10, -0.025, -0.05, -0.10):
        weights = portfolio.tilted_weights(benchmark_weights, delta, credit_first=True)
        pd.testing.assert_series_equal(_govt(weights), _govt(benchmark_weights))


def test_credit_first_spills_into_government_when_credit_insufficient(glidepath):
    benchmark_weights = glidepath.loc[25]
    b_credit = benchmark_weights[list(portfolio.CREDIT_TICKERS)].sum()
    delta = b_credit + 0.02
    weights = portfolio.tilted_weights(benchmark_weights, delta, credit_first=True)
    assert weights[list(portfolio.CREDIT_TICKERS)].sum() == pytest.approx(0.0, abs=1e-9)
    assert weights.sum() == pytest.approx(benchmark_weights.sum(), abs=1e-9)
    assert _govt(weights).sum() < _govt(benchmark_weights).sum()


def test_govt_first_is_the_current_rule_for_a_tilt_up(glidepath):
    for age in (25, 55, 66):
        benchmark_weights = glidepath.loc[age]
        for delta in (0.025, 0.05, 0.20):
            pd.testing.assert_series_equal(
                portfolio.tilted_weights(benchmark_weights, delta, govt_first=True, credit_first=True),
                portfolio.tilted_weights(benchmark_weights, delta))


def test_the_design_sets_the_mechanics():
    active, design = model_variants.current(), model_variants.design_setting()
    try:
        model_variants.use("jump_lambda20")
        model_variants.use_design(model_variants.CURRENT_DESIGN)
        assert not portfolio.design_credit_first()
        assert portfolio.design_credit_first("jump_lambda20_cash")
        assert not portfolio.design_credit_first("shu_val3")
        model_variants.use_design(model_variants.PRE_DESIGN)
        assert portfolio.design_credit_first()
    finally:
        model_variants.use(active)
        model_variants.use_design(design)


@pytest.mark.parametrize("delta", [-0.10, 0.05, 0.30])
def test_tilted_weights_keep_the_loan(delta):
    benchmark_weights = data.load_model_glidepath().loc[25]
    weights = portfolio.tilted_weights(benchmark_weights, delta)
    assert weights[portfolio.LOAN_TICKER] == benchmark_weights[portfolio.LOAN_TICKER]


def test_loan_costs_cibor():
    weights = pd.Series({"GDDUWI": 1.1, "NYKRINDX": 0.0, "LEATTREU": 0.0, portfolio.LOAN_TICKER: -0.1})
    returns_row = pd.Series({"GDDUWI": 0.02, "NYKRINDX": 0.01, "LEATTREU": 0.01})
    r = portfolio.portfolio_month_return(weights, returns_row, cibor_md=0.003)
    assert r == pytest.approx(1.1 * 0.02 - 0.1 * 0.003, abs=1e-15)


def test_strategies_default_to_the_model_glidepath():
    model = data.load_model_glidepath()
    for simulate in (portfolio.simulate_strategy_a, portfolio.simulate_strategy_b):
        default = simulate(age=55, year=2025)
        explicit = simulate(age=55, year=2025, glidepath=model)
        assert default["monthly_returns"] == explicit["monthly_returns"]


def test_model_glidepath_return_is_holdings_plus_loan_cost():
    weights = data.load_model_glidepath().loc[25]
    returns = data.load_returns_hedged()
    date = returns.index[-1]
    cibor_md = data.load_rates().loc[date, "cibor_md"]
    row = returns.loc[date]
    expected = sum(weights[t] * row[t] for t in weights.index if t != portfolio.LOAN_TICKER)
    expected += weights[portfolio.LOAN_TICKER] * cibor_md
    assert portfolio.portfolio_month_return(weights, row, cibor_md) == pytest.approx(expected, abs=1e-15)


def test_strategy_a_over_a_partial_year_compounds_only_those_months():
    full = portfolio.simulate_strategy_a(age=55, year=2025)
    ytd = portfolio.simulate_strategy_a(age=55, year=2025, months=8)
    assert ytd["monthly_returns"] == full["monthly_returns"][:8]
    assert ytd["annual_return"] == pytest.approx(np.prod([1 + r for r in full["monthly_returns"][:8]]) - 1)


def test_strategy_b_delta_sign_matches_trailing_return():
    returns = data.load_returns_hedged()
    gdduwi = returns[portfolio.EQUITY_MOMENTUM_TICKER]
    date = returns.index[100]
    r3 = portfolio.trailing_return(gdduwi, date, months=3)
    delta = portfolio.strategy_b_delta(gdduwi, date, delta_max=0.05)
    assert np.sign(delta) == np.sign(r3)
    assert abs(delta) == pytest.approx(0.05)


def test_trailing_return_excludes_current_month():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    series = pd.Series([0.01, 0.02, 0.03, 100.0], index=dates)


    r3 = portfolio.trailing_return(series, dates[-1], months=3)
    expected = (1.01 * 1.02 * 1.03) - 1
    assert r3 == pytest.approx(expected)


def test_simulate_strategy_b_records_turnover_without_applying_cost():
    result = portfolio.simulate_strategy_b(age=55, year=2025, delta_max=0.05)
    assert len(result["turnover"]) == 12
    assert all(t >= 0 for t in result["turnover"])


    assert result["end_value"] > 0


def test_simulate_strategy_b_end_weights_sum_to_one():
    result = portfolio.simulate_strategy_b(age=55, year=2025, delta_max=0.05)
    assert result["end_weights"].sum() == pytest.approx(1.0, abs=1e-5)


FULL_YEARS = range(2001, 2026)
GATE_AGES = [25, 40, 50, 55, 60, 66, 67]


@pytest.fixture(scope="module")
def labels():
    return portfolio.load_labels()


@pytest.fixture(scope="module")
def returns():
    return data.load_returns_hedged()


@pytest.fixture(scope="module")
def cibor(returns):
    return data.load_rates().loc[returns.index, "cibor_md"].to_numpy()


def _ages_from_50(n_months):


    return np.minimum(50 + np.arange(n_months) // 12, 67)


def _strategy_a_by_hand(returns_frame, cibor_md, ages, glidepath, contributions):


    monthly, value = [], 1.0
    for i, (_, row) in enumerate(returns_frame.iterrows()):
        r = portfolio.portfolio_month_return(glidepath.loc[ages[i]], row, cibor_md[i])
        monthly.append(r)
        value = value * (1 + r) + contributions.loc[ages[i], "pension_pr_maaned"]
    return np.array(monthly), value


def _bootstrapped(returns, labels, cibor, n_paths, seed):

    out = bootstrap.generate_signal_paths(returns, data.load_rates(), labels, n_paths=n_paths, seed=seed)
    np.testing.assert_array_equal(out["cibor_md"], cibor[out["indices"]])
    for p in range(n_paths):
        yield pd.DataFrame(out["returns"][p], columns=returns.columns), out["cibor_md"][p], out["signal_c"][p]


def test_load_labels_reads_the_preferred_specification(labels, returns):
    assert set(labels.dropna().unique()) <= {portfolio.CALM, portfolio.STRESSED}
    assert not labels.reindex(returns.index).isna().any()


def test_strategy_c_deltas_map_calm_stressed_and_missing():
    deltas = portfolio.strategy_c_deltas([0, 1, np.nan, 0.0, 1.0], delta_max=0.05)
    np.testing.assert_array_equal(deltas, [0.05, -0.05, 0.0, 0.05, -0.05])


def test_label_for_month_t_sets_the_allocation_for_t_plus_1(returns):
    dates = returns.index[returns.index.year == 2008]
    labels = pd.Series(float(portfolio.CALM), index=pd.date_range("2007-01-01", "2009-12-01", freq="MS"))
    labels[pd.Timestamp("2008-03-01")] = portfolio.STRESSED
    labels = labels.drop(pd.Timestamp("2008-05-01"))
    deltas = portfolio.strategy_c_deltas(portfolio.signal_labels(labels, dates), delta_max=0.05)
    expected = np.full(12, 0.05)
    expected[3] = -0.05
    expected[5] = 0.0
    np.testing.assert_array_equal(deltas, expected)


def test_strategy_b_deltas_match_strategy_b_delta(returns):
    gdduwi = returns[portfolio.EQUITY_MOMENTUM_TICKER]
    deltas = portfolio.strategy_b_deltas(portfolio.momentum_signals(gdduwi), delta_max=0.05)
    assert (deltas[:3] == 0).all()
    for m in range(3, len(returns)):
        assert deltas[m] == portfolio.strategy_b_delta(gdduwi, returns.index[m], delta_max=0.05)


@pytest.mark.parametrize("age", GATE_AGES)
def test_gate_strategy_c_at_zero_delta_max_is_strategy_a_by_year(age, labels):
    for year in FULL_YEARS:
        a = portfolio.simulate_strategy_a(age=age, year=year)
        c = portfolio.simulate_strategy_c(age=age, year=year, delta_max=0.0, labels=labels)
        assert c["monthly_returns"] == a["monthly_returns"]
        assert c["annual_return"] == a["annual_return"]
        assert c["end_value"] == a["end_value"]
        assert c["turnover"] == [0.0] * 12


def test_gate_strategy_c_at_zero_delta_max_is_strategy_a_historical_window(returns, cibor, labels, glidepath):
    contributions = data.load_pensionsbidrag()
    ages = _ages_from_50(len(returns))
    deltas = portfolio.strategy_c_deltas(portfolio.signal_labels(labels, returns.index), delta_max=0.0)
    c = portfolio.simulate_path(returns, cibor, ages, deltas, glidepath, contributions)
    a_returns, a_value = _strategy_a_by_hand(returns, cibor, ages, glidepath, contributions)
    np.testing.assert_array_equal(c["pretax_returns"], a_returns)
    assert c["end_value"] == _after_pal(a_returns, ages, contributions, returns.index)
    untaxed = portfolio.simulate_path(returns, cibor, ages, deltas, glidepath, contributions, pal_rate=0.0)
    assert untaxed["end_value"] == a_value


def test_gate_strategy_c_at_zero_delta_max_is_strategy_a_bootstrapped(returns, cibor, labels, glidepath):
    contributions = data.load_pensionsbidrag()
    ages = np.repeat(np.arange(25, 67), 12)
    for path, path_cibor, signals in _bootstrapped(returns, labels, cibor, n_paths=5, seed=0):
        deltas = portfolio.strategy_c_deltas(signals, delta_max=0.0)
        c = portfolio.simulate_path(path, path_cibor, ages, deltas, glidepath, contributions, pal_rate=0.0)
        a_returns, a_value = _strategy_a_by_hand(path, path_cibor, ages, glidepath, contributions)
        np.testing.assert_array_equal(c["monthly_returns"], a_returns)
        assert c["end_value"] == a_value


def _after_pal(monthly, ages, contributions, dates) -> float:
    paid_in = contributions.loc[np.asarray(ages), "pension_pr_maaned"].to_numpy(dtype=float)
    return portfolio.pal_accumulate(np.asarray(monthly), paid_in, 1.0, portfolio.calendar_year_ends(dates))["end_value"]


def _assert_strategy_c_weights(result, ages, glidepath, delta_max):
    weights = result["weights"]
    benchmark = glidepath.loc[ages].set_index(weights.index)
    equity = list(portfolio.EQUITY_TICKERS)
    fixed = list(portfolio.ALT_TICKERS) + [portfolio.LOAN_TICKER]

    np.testing.assert_allclose(weights.sum(axis=1), benchmark.sum(axis=1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-5)
    pd.testing.assert_frame_equal(weights[fixed], benchmark[fixed])

    tilt = (weights[equity].sum(axis=1) - benchmark[equity].sum(axis=1)).to_numpy()
    np.testing.assert_allclose(np.abs(tilt), delta_max, rtol=0, atol=1e-12)


def test_strategy_c_weights_historical_window(returns, cibor, labels, glidepath):
    ages = _ages_from_50(len(returns))
    deltas = portfolio.strategy_c_deltas(portfolio.signal_labels(labels, returns.index), delta_max=0.05)
    result = portfolio.simulate_path(returns, cibor, ages, deltas, glidepath)
    _assert_strategy_c_weights(result, ages, glidepath, delta_max=0.05)


def test_strategy_c_weights_bootstrapped(returns, cibor, labels, glidepath):
    ages = np.repeat(np.arange(25, 67), 12)
    for path, path_cibor, signals in _bootstrapped(returns, labels, cibor, n_paths=3, seed=1):
        deltas = portfolio.strategy_c_deltas(signals, delta_max=0.05)
        result = portfolio.simulate_path(path, path_cibor, ages, deltas, glidepath)


        _assert_strategy_c_weights(result, ages, glidepath, delta_max=0.05)


def test_strategy_c_turnover_is_recorded_as_in_strategy_b(labels):


    result = portfolio.simulate_strategy_c(age=55, year=2008, delta_max=0.05, labels=labels)
    deltas = np.array(result["deltas"])
    expected = np.abs(np.diff(np.concatenate([[0.0], deltas])))
    np.testing.assert_allclose(result["turnover"], expected, rtol=0, atol=1e-12)


def test_strategy_c_label_file_is_a_parameter(labels):
    other = model_variants.labels_path("jump_macro_lambda20")
    from_file = portfolio.simulate_strategy_c(age=55, year=2022, labels_path=other)
    from_series = portfolio.simulate_strategy_c(age=55, year=2022, labels=portfolio.load_labels(other))
    assert from_file["monthly_returns"] == from_series["monthly_returns"]
    default = portfolio.simulate_strategy_c(age=55, year=2022)
    explicit = portfolio.simulate_strategy_c(age=55, year=2022, labels=labels)
    assert default["monthly_returns"] == explicit["monthly_returns"]


@pytest.mark.parametrize("age", [25, 40, 55, 66, 67])
def test_tilt_limits_are_credit_plus_govt_up_and_tradable_equity_down(glidepath, age):
    b = glidepath.loc[age]
    up, down = portfolio.tilt_limits(b)
    assert up == pytest.approx(b[list(portfolio.CREDIT_TICKERS)].sum() + _govt(b).sum())
    assert down == pytest.approx(b[list(portfolio.EQUITY_TICKERS)].sum())
    assert up > 0.10 and down > 0.10


@pytest.mark.parametrize("age", [25, 66])
@pytest.mark.parametrize("delta", [-0.30, -0.20, 0.20, 0.30])
def test_capped_wide_tilts_never_short_or_borrow(glidepath, age, delta):
    b = glidepath.loc[age]
    achieved = portfolio.achievable_delta(b, delta)
    up, down = portfolio.tilt_limits(b)
    assert achieved == (min(delta, up) if delta > 0 else max(delta, -down))
    w = portfolio.tilted_weights(b, achieved)
    tradable = list(portfolio.EQUITY_TICKERS + portfolio.CREDIT_TICKERS + portfolio.GOVT_TICKERS)
    assert (w[tradable] >= -1e-15).all()
    assert w[portfolio.LOAN_TICKER] == b[portfolio.LOAN_TICKER]
    pd.testing.assert_series_equal(w[list(portfolio.ALT_TICKERS)], b[list(portfolio.ALT_TICKERS)])
    assert w.sum() == pytest.approx(b.sum(), abs=1e-12)


def test_age_25_cannot_tilt_up_by_25pp(glidepath):

    b = glidepath.loc[25]
    assert portfolio.achievable_delta(b, 0.20) == 0.20
    assert portfolio.achievable_delta(b, 0.25) == pytest.approx(0.2051, abs=0.0005)
    assert portfolio.achievable_delta(b, -0.20) == -0.20


def test_simulate_path_records_the_achieved_tilt(returns, cibor, labels, glidepath):
    ages = _ages_from_50(len(returns))
    signals = portfolio.signal_labels(labels, returns.index)
    small = portfolio.simulate_path(returns, cibor, ages, portfolio.strategy_c_deltas(signals, 0.10), glidepath)
    np.testing.assert_array_equal(small["achieved_deltas"], small["deltas"])
    wide = portfolio.simulate_path(returns, cibor, np.full(len(returns), 25),
                                   portfolio.strategy_c_deltas(signals, 0.30), glidepath)
    up, _ = portfolio.tilt_limits(glidepath.loc[25])
    np.testing.assert_allclose(wide["achieved_deltas"], np.where(wide["deltas"] > 0, up, -0.30))


def test_pal_at_rate_zero_is_the_untaxed_accumulation_exactly():
    rng = np.random.default_rng(1)
    monthly = rng.normal(0.005, 0.04, (7, 36))
    contributions = rng.uniform(1000, 2000, 36)
    value = np.zeros(7)
    for m in range(36):
        value = value * (1 + monthly[:, m]) + contributions[m]
    taxed = portfolio.pal_accumulate(monthly, contributions, rate=0.0)
    assert np.array_equal(taxed["end_value"], value)
    assert np.array_equal(taxed["monthly"], monthly)
    assert not taxed["tax"].any()


def test_pal_taxes_each_year_and_carries_a_loss_forward():

    monthly = np.zeros((1, 36))
    monthly[0, [0, 12, 24]] = (0.10, -0.10, 0.20)
    taxed = portfolio.pal_accumulate(monthly, np.zeros(36), initial_value=100.0, rate=0.153)
    tax = taxed["tax"][0]
    v1 = 110 - 0.153 * 10
    assert tax[11] == pytest.approx(0.153 * 10)
    assert tax[23] == 0
    credit = 0.153 * 0.10 * v1
    v2 = v1 * 0.9
    assert tax[35] == pytest.approx(0.153 * 0.20 * v2 - credit)
    assert taxed["end_value"][0] == pytest.approx(v2 * 1.2 - (0.153 * 0.20 * v2 - credit))
    assert taxed["tax_paid"][0] == pytest.approx(tax.sum())
    assert taxed["credit_unused"][0] == pytest.approx(0)

    assert taxed["monthly"][0, 11] == pytest.approx(0.0 - 0.153 * 10 / 110)


def test_pal_credit_larger_than_the_tax_is_carried_on_and_left_unused():
    monthly = np.zeros((1, 24))
    monthly[0, [0, 12]] = (-0.30, 0.05)
    taxed = portfolio.pal_accumulate(monthly, np.zeros(24), initial_value=100.0, rate=0.153)
    assert not taxed["tax"].any()
    assert taxed["credit_unused"][0] == pytest.approx(0.153 * 30 - 0.153 * 0.05 * 70)


def test_pal_tax_base_is_the_return_in_dkk_not_the_contributions():
    monthly = np.full((1, 12), 0.01)
    contributions = np.full(12, 500.0)
    taxed = portfolio.pal_accumulate(monthly, contributions, initial_value=1000.0, rate=0.153)
    value, gain = 1000.0, 0.0
    for m in range(12):
        gain += value * 0.01
        value = value * 1.01 + (0 if m == 11 else 500.0)
    assert taxed["tax"][0, 11] == pytest.approx(0.153 * gain)


def test_simulate_paths_settles_pal_at_every_twelfth_month(returns, cibor, labels, glidepath):
    hist = returns.assign(**{portfolio.LOAN_TICKER: cibor})[list(glidepath.columns)].to_numpy(dtype=float)
    indices = bootstrap.sample_month_indices(len(hist), n_paths=5, seed=3)
    ages = 25 + np.arange(indices.shape[1]) // 12
    table = portfolio.tilt_state_weights(glidepath, ages, 0.05)
    states = np.full(indices.shape, portfolio.NO_TILT)
    sim = portfolio.simulate_paths(hist, indices, table["weights"], states, np.full(indices.shape[1], 1000.0),
                                   record=True)
    paid = sim["tax"] != 0
    assert not paid[:, (np.arange(indices.shape[1]) + 1) % 12 != 0].any()
    assert (sim["tax_paid"] > 0).all()
    again = portfolio.pal_accumulate(sim["pretax_returns"], np.full(indices.shape[1], 1000.0))
    assert np.array_equal(again["end_value"], sim["end_value"])


def test_calendar_year_ends_are_decembers_and_the_last_month():
    dates = pd.date_range("2000-10-01", "2002-03-01", freq="MS")
    ends = portfolio.calendar_year_ends(dates)
    assert list(dates[ends].strftime("%Y-%m")) == ["2000-12", "2001-12", "2002-03"]


def test_real_wealth_equals_the_real_contributions_when_returns_equal_inflation_and_there_is_no_pal(monkeypatch):


    rng = np.random.default_rng(1)
    inflation = rng.normal(0.0015, 0.004, size=40)
    indices = rng.integers(0, 40, size=(3, 120))
    contributions = rng.uniform(1000, 5000, size=120)
    level = portfolio.price_levels(inflation, indices)
    nominal = inflation[indices]
    out = portfolio.pal_accumulate(nominal, contributions, rate=0.0, price_level=level)
    assert np.allclose(out["end_value"], contributions.sum(), rtol=1e-12)
    assert np.allclose(out["wealth"], np.cumsum(contributions)[None, :], rtol=1e-12)

    monkeypatch.setattr(portfolio, "PAL_RATE", 0.0)
    weights = np.ones((120, 3, 1))
    sim = portfolio.simulate_paths(inflation[:, None], indices, weights, np.zeros((3, 120), dtype=int), contributions,
                                   inflation=inflation)
    assert np.allclose(sim["end_value"], contributions.sum(), rtol=1e-12)
    assert np.allclose(sim["price_level"], level)


def test_without_inflation_the_accumulation_is_nominal_as_before():
    rng = np.random.default_rng(2)
    monthly = rng.normal(0.005, 0.03, size=(4, 60))
    contributions = np.full(60, 1000.0)
    a = portfolio.pal_accumulate(monthly, contributions)
    b = portfolio.pal_accumulate(monthly, contributions, price_level=np.ones((4, 60)))
    for key in ("end_value", "wealth", "tax", "tax_paid", "credit_unused", "monthly"):
        assert np.allclose(a[key], b[key], rtol=0, atol=1e-12)
