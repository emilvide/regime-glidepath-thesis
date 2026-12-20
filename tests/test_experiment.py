import numpy as np
import pandas as pd
import pytest

from src import bootstrap, data, portfolio, simulate_strategies

N_PATHS = 6


@pytest.fixture(scope="module")
def ctx():
    return simulate_strategies.setup(N_PATHS, seed=3)


@pytest.fixture(scope="module")
def runs(ctx):
    return simulate_strategies.run_grid(ctx)


def _hist(ctx, hedge=1.0, alternatives="listed"):
    return simulate_strategies.asset_returns(hedge, alternatives, ctx["hedged"], ctx["unhedged"], ctx["rates"],
                                        ctx["glidepath"].columns)


def _deltas(ctx, strategy, p, delta_max):
    states = ctx["states"][strategy][p]
    return (states - portfolio.NO_TILT) * delta_max


def _grown_contributions():

    contributions = data.load_pensionsbidrag().copy()
    growth = (1 + simulate_strategies.WAGE_GROWTH) ** (contributions.index - simulate_strategies.START_AGE)
    contributions["pension_pr_maaned"] = contributions["pension_pr_maaned"] * growth
    return contributions


def test_contributions_grow_one_percent_a_year_from_age_25(ctx):
    base = data.load_pensionsbidrag()["pension_pr_maaned"]
    contributions, ages = ctx["contributions"], ctx["ages"]
    assert simulate_strategies.WAGE_GROWTH == 0.01
    assert contributions[0] == base[25]
    np.testing.assert_allclose(contributions[ages == 26], base[26] * 1.01, rtol=1e-15)
    np.testing.assert_allclose(contributions[-1], base[66] * 1.01 ** 41, rtol=1e-15)
    flat = simulate_strategies.contribution_path(data.load_pensionsbidrag(), ages, 0.0)
    np.testing.assert_array_equal(flat, base.loc[ages].to_numpy())


@pytest.mark.parametrize("strategy,delta_max", [("A", 0.0), ("B", 0.05), ("C", 0.05), ("C", 0.10)])
def test_vectorised_monthly_paths_match_simulate_path(ctx, strategy, delta_max, monkeypatch):
    monkeypatch.setattr(portfolio, "PAL_RATE", 0.0)
    glidepath = ctx["glidepath"]
    contributions = _grown_contributions()
    table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)
    sim = portfolio.simulate_paths(_hist(ctx), ctx["indices"], table["weights"], ctx["states"][strategy],
                                   ctx["contributions"])
    for p in range(N_PATHS):
        rows = ctx["indices"][p]
        path = pd.DataFrame(ctx["hedged"].to_numpy()[rows], columns=ctx["hedged"].columns)
        ref = portfolio.simulate_path(path, ctx["series"]["cibor_md"][rows], ctx["ages"],
                                      _deltas(ctx, strategy, p, delta_max), glidepath, contributions,
                                      initial_value=0.0)
        np.testing.assert_allclose(sim["monthly_returns"][p], ref["monthly_returns"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(sim["turnover"][p], ref["turnover"], rtol=0, atol=1e-14)
        assert sim["end_value"][p] == pytest.approx(ref["end_value"], rel=1e-12)


def test_signals_and_loan_cost_come_from_the_drawn_calendar_months(ctx):
    rows = ctx["indices"]
    np.testing.assert_array_equal(ctx["cibor_paths"], ctx["rates"].loc[ctx["hedged"].index, "cibor_md"].to_numpy()[rows])
    np.testing.assert_array_equal(_hist(ctx)[rows][..., -1], ctx["cibor_paths"])
    expected_c = portfolio.tilt_states(portfolio.strategy_c_deltas(ctx["series"]["signal_c"], 1.0))[rows]
    np.testing.assert_array_equal(ctx["states"]["C"], expected_c)
    expected_b = portfolio.tilt_states(portfolio.strategy_b_deltas(ctx["series"]["signal_b"], 1.0))[rows]
    np.testing.assert_array_equal(ctx["states"]["B"], expected_b)


def _annual_by_hand(hist, rows, weights, states, contributions):

    value, monthly, turnover = 0.0, [], []
    previous = weights[0, portfolio.NO_TILT]
    for m, k in enumerate(rows):
        if m % 12 == 0:
            held = weights[m, states[m]].copy()
            turnover.append(0.5 * np.abs(held - previous).sum())
            previous = held
        else:
            turnover.append(0.0)
        rp = float(held @ hist[k])
        monthly.append(rp)
        value = value * (1 + rp) + contributions[m]
        held = held * (1 + hist[k]) / (1 + rp)
    return np.array(monthly), np.array(turnover), value


def test_annual_rebalancing_drifts_between_birthdays(ctx, monkeypatch):
    monkeypatch.setattr(portfolio, "PAL_RATE", 0.0)
    hist = _hist(ctx)
    table = portfolio.tilt_state_weights(ctx["glidepath"], ctx["ages"], 0.05)
    sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], ctx["states"]["C"],
                                   ctx["contributions"], rebalance_every=12)
    for p in range(N_PATHS):
        monthly, turnover, value = _annual_by_hand(hist, ctx["indices"][p], table["weights"],
                                                   ctx["states"]["C"][p], ctx["contributions"])
        np.testing.assert_allclose(sim["monthly_returns"][p], monthly, rtol=0, atol=1e-13)
        np.testing.assert_allclose(sim["turnover"][p], turnover, rtol=0, atol=1e-14)
        assert sim["end_value"][p] == pytest.approx(value, rel=1e-11)

        np.testing.assert_array_equal(sim["held_states"][p], np.repeat(ctx["states"]["C"][p, ::12], 12))


def test_runs_have_one_row_per_key_and_the_specified_columns(runs):
    key = ["path_id", "strategy", "delta_max", "rebal_freq", "split", "hedge", "alternatives"]
    metrics = ["terminal_wealth", "ann_return", "ann_vol", "sharpe_gross", "max_drawdown", "avg_annual_turnover",
               "worst_12m_drawdown_final20y", "months_to_retirement_at_worst", "achieved_delta_mean",
               "share_capped", "pal_tax_paid", "pal_credit_unused"]
    assert list(runs.columns) == key + metrics
    assert not runs.duplicated(key).any()
    n_grid = len(simulate_strategies.REBALANCING) * len(simulate_strategies.SPLITS) * len(simulate_strategies.HEDGES) * len(
        simulate_strategies.ALTERNATIVES)
    assert len(runs) == N_PATHS * n_grid * (1 + 2 * len(simulate_strategies.DELTA_MAX))
    assert not runs[metrics].isna().any().any()


def test_gate_no_capping_in_the_institutional_range_and_capping_at_wide_bands(runs):
    institutional = runs["delta_max"] <= 0.10
    assert (runs.loc[institutional, "share_capped"] == 0).all()
    wide = runs[(runs["delta_max"] == 0.30) & runs["strategy"].isin(["B", "C"])]
    assert (wide["share_capped"] > 0).any()
    a = runs[runs["strategy"] == "A"]
    assert (a["achieved_delta_mean"] == 0).all() and (a["avg_annual_turnover"] < 0.05).all()


def test_achieved_tilt_equals_the_band_when_uncapped(runs):
    c = runs[(runs["strategy"] == "C") & (runs["delta_max"] <= 0.10)]
    np.testing.assert_allclose(c["achieved_delta_mean"], c["delta_max"], rtol=0, atol=1e-12)


def test_worst_window_lies_in_the_final_20_years(runs):
    assert runs["months_to_retirement_at_worst"].between(0, 240 - 12).all()


def test_split_moves_g_between_leattreu_and_nykrindx(ctx):
    glidepath = ctx["glidepath"]
    split = simulate_strategies.split_glidepath(glidepath, 0.3)
    g = glidepath[list(portfolio.GOVT_TICKERS)].sum(axis=1)
    np.testing.assert_allclose(split["LEATTREU"], 0.3 * g)
    np.testing.assert_allclose(split[list(portfolio.GOVT_TICKERS)].sum(axis=1), g)
    pd.testing.assert_frame_equal(simulate_strategies.split_glidepath(glidepath, 0.5), glidepath)


def test_hedge_and_alternatives_variants_change_only_their_assets(ctx):
    base = _hist(ctx)
    columns = list(ctx["glidepath"].columns)

    equity = [columns.index(t) for t in (*portfolio.EQUITY_TICKERS, "LG30TRUU")]
    alts = [columns.index(t) for t in portfolio.ALT_TICKERS]
    hedged75 = _hist(ctx, hedge=0.75)
    others = [i for i in range(len(columns)) if i not in equity]
    np.testing.assert_array_equal(hedged75[:, others], base[:, others])

    assert (hedged75[:, equity] != base[:, equity]).all()
    fx = ctx["rates"]["usd_dkk"]
    gdduwi = columns.index("GDDUWI")
    dkk = (1 + ctx["unhedged"]["GDDUWI"].iloc[0]) * fx.iloc[1] / fx.iloc[0] - 1
    assert hedged75[0, gdduwi] == pytest.approx(0.75 * base[0, gdduwi] + 0.25 * dkk, abs=1e-15)
    smoothed = _hist(ctx, alternatives="smoothed")
    rest = [i for i in range(len(columns)) if i not in alts]
    np.testing.assert_array_equal(smoothed[:, rest], base[:, rest])
    np.testing.assert_allclose(smoothed[11:, alts],
                               pd.DataFrame(base[:, alts]).rolling(12).mean().to_numpy()[11:], atol=1e-15)


def test_strategies_share_paths(runs):

    counts = runs.groupby(["strategy", "delta_max"], observed=True)["path_id"].nunique()
    assert (counts == N_PATHS).all()


def test_median_paths_and_sample_series(ctx, runs):
    ids = simulate_strategies.median_paths(runs, n=3)
    assert len(ids) == 3
    samples = simulate_strategies.sample_paths(ctx, ids)
    one = samples[(samples["strategy"] == "C") & (samples["delta_max"] == 0.05)
                  & (samples["rebal_freq"] == "monthly") & (samples["path_id"] == ids[0])]
    assert len(one) == bootstrap.HORIZON_MONTHS
    np.testing.assert_allclose(one["equity_weight"] - one["benchmark_equity_weight"], one["delta_achieved"],
                               atol=1e-12)
    row = runs[(runs["strategy"] == "C") & (runs["delta_max"] == 0.05) & (runs["rebal_freq"] == "monthly")
               & (runs["split"] == "50/50") & (runs["hedge"] == simulate_strategies.BASE["hedge"])
               & (runs["alternatives"] == "listed") & (runs["path_id"] == ids[0])]
    assert one["wealth"].iloc[-1] == pytest.approx(row["terminal_wealth"].iloc[0], rel=1e-12)
