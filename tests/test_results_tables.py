import numpy as np
import pandas as pd
import pytest

from src import results_tables, portfolio, simulate_strategies, simulate_two_asset

N_PATHS = 6


@pytest.fixture(scope="module")
def ctx():
    return simulate_strategies.setup(N_PATHS, seed=3)


@pytest.fixture(scope="module")
def runs(ctx):
    return simulate_strategies.run_grid(ctx)


@pytest.fixture(scope="module")
def runs_private(ctx):
    return simulate_two_asset.run_private(ctx)


@pytest.fixture(scope="module")
def results(ctx, runs, runs_private):

    return results_tables.path_results(ctx, runs, runs_private)


@pytest.fixture(scope="module")
def tables(results):
    return results_tables.build_tables(results)


def test_gross_check_rejects_runs_that_differ(ctx, results, runs):
    tampered = runs.copy()
    row = tampered.index[(tampered["strategy"] == "C") & (tampered["delta_max"] == 0.05)
                         & (tampered["split"] == "50/50") & (tampered["hedge"] == 1.0)
                         & (tampered["alternatives"] == "listed")][0]
    tampered.loc[row, "terminal_wealth"] *= 1.0001
    with pytest.raises(AssertionError):
        results_tables.check_gross(results, tampered, {"split": "50/50", "hedge": 1.0, "alternatives": "listed"})


def test_sortino_on_a_known_series():
    monthly = np.array([[0.02, -0.01, 0.03, -0.02]])
    cibor = np.full_like(monthly, 0.001)
    excess = monthly - cibor
    downside = np.sqrt(((-0.011) ** 2 + (-0.021) ** 2) / 4) * np.sqrt(12)
    assert results_tables.sortino(monthly, cibor)[0] == pytest.approx(12 * excess.mean() / downside, rel=1e-12)


def test_net_returns_carry_a_constant_drag_of_turnover_times_cost(ctx, monkeypatch):


    monkeypatch.setattr(portfolio, "PAL_RATE", 0.0)
    for (strategy, delta, freq), sim, achieved, capped in results_tables.institutional_sims(ctx):
        if freq != "monthly" or delta not in (0.0, 0.05):
            continue
        gross = results_tables.path_table(sim, achieved, capped, ctx, 0)
        excess_vol = (sim["pretax_returns"] - ctx["cibor_paths"]).std(axis=1, ddof=1) * np.sqrt(12)
        for tc_bp in results_tables.TC_BP:
            net = results_tables.path_table(sim, achieved, capped, ctx, tc_bp)
            cost = gross["avg_annual_turnover"] * tc_bp / 1e4
            pd.testing.assert_series_equal(net["ann_vol"], gross["ann_vol"], rtol=1e-10)
            pd.testing.assert_series_equal(net["avg_annual_turnover"], gross["avg_annual_turnover"])
            np.testing.assert_allclose(net["sharpe"], gross["sharpe"] - cost / excess_vol, rtol=1e-10)
            assert (net["terminal_wealth"] <= gross["terminal_wealth"]).all()

            assert (np.abs(gross["ann_return"] - net["ann_return"] - cost) <= 0.2 * cost + 1e-12).all()


def test_costs_reduce_the_taxed_return(results):

    for strategy in ("A", "B", "C", "A2", "B2", "C2"):
        gross = results_tables.base(results, strategy, results_tables.GROSS_BP)
        for tc_bp in results_tables.TC_BP:
            net = results_tables.base(results, strategy, tc_bp)
            cost = gross["avg_annual_turnover"] * tc_bp / 1e4
            pd.testing.assert_series_equal(net["avg_annual_turnover"], gross["avg_annual_turnover"])
            assert (net["terminal_wealth"] <= gross["terminal_wealth"]).all()
            assert (net["pal_tax_paid"] <= gross["pal_tax_paid"] + 1e-6).all()
            drop = gross["ann_return"] - net["ann_return"]
            assert (drop >= 0.5 * cost - 1e-12).all() and (drop <= 1.2 * cost + 1e-12).all()


def test_net_terminal_wealth_matches_compounding_with_the_drag_in_the_returns(monkeypatch):
    monkeypatch.setattr(portfolio, "PAL_RATE", 0.0)
    n_months = 252
    sim = {"pretax_returns": np.full((2, n_months), 0.01), "turnover": np.zeros((2, n_months))}
    sim["turnover"][:, ::12] = [[0.25], [0.5]]
    small = {"contributions": np.full(n_months, 100.0), "cibor_paths": np.zeros((2, n_months))}
    table = results_tables.path_table(sim, np.zeros((2, n_months)), np.zeros((2, n_months), dtype=bool), small, 100)
    for p, turnover in enumerate((0.25, 0.5)):
        assert table["avg_annual_turnover"].iloc[p] == pytest.approx(turnover)
        r = 0.01 - turnover * 0.01 / 12
        expected = sum(100 * (1 + r) ** k for k in range(n_months))
        assert table["terminal_wealth"].iloc[p] == pytest.approx(expected, rel=1e-12)


def test_gate_strategy_a_net_is_close_to_gross(results):
    results_tables.check_strategy_a_costs(results)
    gross = results_tables.base(results, "A", results_tables.GROSS_BP)
    net = results_tables.base(results, "A", max(results_tables.TC_BP))
    assert (gross["avg_annual_turnover"] < 0.05).all()
    np.testing.assert_allclose(net["terminal_wealth"], gross["terminal_wealth"], rtol=0.005)


def test_paired_results_are_differences_per_path(results, tables):
    paired = tables["paired.csv"][0].set_index(["comparison", "tc_bp", "metric"])
    for a, b in results_tables.PAIRS:
        for tc_bp in results_tables.REPORT_BP:
            diff = results_tables.base(results, a, tc_bp)["terminal_wealth"] - results_tables.base(results, b, tc_bp)["terminal_wealth"]
            row = paired.loc[(f"{a} - {b}", tc_bp, "terminal_wealth")]
            assert row["median"] == pytest.approx(np.median(diff), rel=1e-12)
            assert row["share_above_zero"] == pytest.approx((diff > 0).mean())
    assert {"mean", "median", "share_above_zero"} <= set(paired.columns)
    assert not any("t_stat" in c for c in paired.columns)


def test_gross_and_net_are_both_present(tables):

    assert results_tables.TC_BP == (10, 20) and results_tables.NET_BP == 10
    for name in ("headline.csv", "paired.csv", "retirement_timing.csv", "band_sensitivity.csv",
                 "timing_decomposition.csv", "costs.csv", "private_investor.csv"):
        assert set(tables[name][0]["tc_bp"]) == set(results_tables.TC_BP), name


def test_headline_has_wealth_and_risk_metrics(tables):
    headline = tables["headline.csv"][0]
    assert list(headline["strategy"].unique()) == ["A", "B", "C"]
    for col in ("median_terminal_wealth", "p5_terminal_wealth", "p95_terminal_wealth", "mean_sharpe",
                "mean_sortino", "mean_ann_vol", "mean_max_drawdown", "mean_worst_12m_drawdown_final20y",
                "mean_avg_annual_turnover"):
        assert headline[col].notna().all(), col


def test_retirement_bins_cover_every_path_once(results, tables):
    timing = tables["retirement_timing.csv"][0]
    counts = timing[(timing["comparison"] == "C - A") & (timing["tc_bp"] == results_tables.NET_BP)
                    & (timing["metric"] == "terminal_wealth")]
    assert list(counts["years_to_retirement"]) == ["0-5", "5-10", "10-15", "15-20"]
    assert counts["n_paths"].sum() == N_PATHS
    months = results_tables.base(results, "A", results_tables.GROSS_BP)["months_to_retirement_at_worst"]
    bins = results_tables.timing_bins(results)
    assert (bins[months < 60] == "0-5").all() and (bins[months >= 180] == "15-20").all()


def test_band_sensitivity_is_zero_at_no_band_and_capped_only_at_wide_bands(tables):
    band = tables["band_sensitivity.csv"][0]
    zero = band[band["delta_max"] == 0]
    assert (zero[["sharpe_improvement", "median_wealth_improvement", "wealth_diff_mean"]] == 0).all().all()
    assert (band.loc[band["delta_max"] <= 0.10, "mean_share_capped"] == 0).all()
    assert (band.loc[band["delta_max"] == 0.30, "mean_share_capped"] > 0).all()
    assert len(band) == 2 * (1 + len(simulate_strategies.DELTA_MAX)) * len(results_tables.REPORT_BP)


def test_private_investor_has_levels_and_the_three_comparisons(tables):
    private = tables["private_investor.csv"][0]
    assert set(private.loc[private["section"] == "levels", "item"]) == {"A2", "B2", "C2"}
    assert set(private.loc[private["section"] == "paired", "item"]) == {
        "C2 - A2", "B2 - A2", "C2 - A (two products)"}
    risk = private[(private["section"] == "levels") & (private["statistic"] == "mean")]
    assert {"max_drawdown", "worst_12m_drawdown_final20y", "ann_vol", "sortino"} <= set(risk["metric"])


def test_matched_strategy_holds_the_mean_tilt_by_age(ctx, results):
    for strategy in ("B", "C", "B2", "C2"):
        tilt = results["tilt"][strategy]
        matched = results_tables.base(results, f"{strategy}_matched", 0)
        np.testing.assert_allclose(matched["achieved_delta_mean"], np.abs(tilt.loc[ctx["ages"]]).mean(), rtol=1e-12)

    e2 = portfolio.private_equity_weight()
    c2 = results["tilt"]["C2"]
    assert c2.loc[25] < c2.loc[66] and (e2.loc[c2.index] + c2).between(0, 1).all()


def test_timing_decomposition_adds_up(tables):
    table = tables["timing_decomposition.csv"][0].set_index(["strategy", "tc_bp", "metric", "component"]).sort_index()
    for strategy, tc_bp, metric in {k[:3] for k in table.index}:
        parts = table.loc[(strategy, tc_bp, metric)]["mean"]
        assert parts["total"] == pytest.approx(parts["exposure"] + parts["timing"], rel=1e-9, abs=1e-9)


def test_files_carry_the_notes_and_read_back(tmp_path, tables):
    for name, (table, notes) in tables.items():
        path = tmp_path / name
        results_tables.write_table(table, path, notes)
        text = path.read_text(encoding="utf-8")
        if name in ("paired.csv", "retirement_timing.csv", "private_investor.csv", "timing_decomposition.csv",
                    "band_sensitivity.csv"):
            assert "no t-statistics are reported" in text, name
        back = results_tables.read_table(path)
        assert back.shape == table.shape and list(back.columns) == list(table.columns)
