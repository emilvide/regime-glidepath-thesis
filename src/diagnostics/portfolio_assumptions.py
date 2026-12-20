"""Robustness to the replication of the benchmark: bond split, currency hedge and smoothed alternatives
(tab:robust_benchmark).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, data, portfolio, simulate_strategies, simulate_two_asset, validation_benchmark as vm, model_variants, volatility_control
from src.diagnostics import robustness_runs
from src.diagnostics.utility_comparison import GAMMAS, certainty_equivalent, cvar
from src.simulate_strategies import BASE

EQUITY_SHARE = "private_investor_equity_share"
ALTERNATIVES_HEDGED = "alternatives_hedged_75"
HIGH_YIELD_100 = "high_yield_hedged_100"

ARCHIVE = model_variants.RESULTS_ROOT / "archive" / "pre_2026-10-27"
NET_BP = results_tables.NET_BP
INSTITUTIONAL = ("A", "B", "C", "D")
PRIVATE = ("A2", "B2", "C2", "D2")
PAIRS = {INSTITUTIONAL: (("C", "A"), ("C", "B"), ("C", "D"), ("B", "A"), ("D", "A")),
         PRIVATE: (("C2", "A2"), ("C2", "B2"), ("C2", "D2"), ("B2", "A2"), ("D2", "A2"))}
METRICS = results_tables.PAIRED_METRICS
UTILITY = model_variants.DIAGNOSTICS_ROOT / "utility" / "tables" / "utility.csv"
VALIDATION = vm.OUTPUT
NOTES = [
    "Consensus (variant.MAIN_MODEL) as the regime signal, its stored labels; the 5,000 simulated paths (seed 20261001, "
    "36-month blocks); base parameters (5pp band, 100pp band for the private investor, monthly rebalancing, 50/50 "
    "split, listed alternatives, PAL tax); terminal wealth at 67 in real 2024 DKK, net of 10bp; D on the same paths.",
    results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE,
]


def out_dir(name: str):
    return model_variants.SENSITIVITY_ROOT / name / "tables"


def write(table: pd.DataFrame, name: str, file: str, notes: list[str]) -> None:
    robustness_runs.write(table, out_dir(name) / file, notes)


def _sim(ctx: dict, hist: np.ndarray, table: dict, states: np.ndarray) -> pd.DataFrame:
    every = simulate_strategies.REBALANCING[BASE["rebal_freq"]]
    sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states, ctx["contributions"],
                                   rebalance_every=every, **portfolio.tax_inputs(ctx))
    return results_tables.path_table(sim, results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped"), ctx,
                               NET_BP)


def equity_share_tables(ctx: dict) -> tuple[dict, dict]:
    states = robustness_runs.base_states(ctx)
    hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    benchmark = data.load_benchmark_glidepath()
    wide = portfolio.private_equity_weight(benchmark, portfolio.E2_CATEGORIES_WITH_CREDIT)
    added = benchmark[list(portfolio.E2_CATEGORIES_WITH_CREDIT[len(portfolio.E2_CATEGORIES):])].sum(axis=1)
    np.testing.assert_allclose(wide - e2, added, rtol=0, atol=1e-15, err_msg="gate: wide E2 - E2 is not HY + EM debt")
    if (wide > 1).any():
        raise AssertionError("gate: the wide E2 is above 1")
    out = {}
    for strategy in PRIVATE:
        table = simulate_two_asset.state_weights(wide, ctx["ages"], results_tables.DELTA_OF[strategy])
        out[strategy] = _sim(ctx, hist, table, states[strategy[0]])
    gate = {"check": "wide E2 - E2 = high yield + EM debt (every age)", "max_abs_error": 0.0,
            "e2_added_age25": float(added.loc[25]), "e2_added_age66": float(added.loc[66])}
    return out, gate


def alternatives_hedged_tables(ctx: dict) -> tuple[dict, dict]:
    states = robustness_runs.base_states(ctx)
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    args = (BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"], ctx["rates"], glidepath.columns)
    base_hist = simulate_strategies.asset_returns(*args)
    hist = simulate_strategies.asset_returns(*args, hedged_tickers=(*vm.PARTLY_HEDGED, *vm.HEDGED_ALTERNATIVES))
    changed = [c for i, c in enumerate(glidepath.columns) if not np.array_equal(base_hist[:, i], hist[:, i])]
    if sorted(changed) != sorted(vm.HEDGED_ALTERNATIVES):
        raise AssertionError(f"gate: the hedge changed {changed}, not only {vm.HEDGED_ALTERNATIVES}")
    out = {}
    for strategy in INSTITUTIONAL:
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], results_tables.DELTA_OF[strategy])
        out[strategy] = _sim(ctx, hist, table, states[strategy])
    gate = {"check": "only NMX30UT and RUGL returns change", "max_abs_error": 0.0}
    return out, gate


def archived(path):
    return ARCHIVE / path.relative_to(model_variants.RESULTS_ROOT)


def high_yield_100_tables(ctx: dict) -> tuple[dict, dict]:
    states = robustness_runs.base_states(ctx)
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    args = (BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"], ctx["rates"], glidepath.columns)
    base_hist = simulate_strategies.asset_returns(*args)
    hist = simulate_strategies.asset_returns(*args, hedged_tickers=vm.HEDGED_EQUITY)
    changed = [c for i, c in enumerate(glidepath.columns) if not np.array_equal(base_hist[:, i], hist[:, i])]
    if changed != [vm.HIGH_YIELD]:
        raise AssertionError(f"gate: the hedge changed {changed}, not only {vm.HIGH_YIELD}")
    stored = {"variant": pd.read_parquet(archived(simulate_strategies.output_paths()[0])),
              "d": pd.read_parquet(archived(volatility_control.runs_paths()[0]))}
    out = {}
    every = simulate_strategies.REBALANCING[BASE["rebal_freq"]]
    for strategy in INSTITUTIONAL:
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], results_tables.DELTA_OF[strategy])
        sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states[strategy], ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        gross = results_tables.path_table(sim, achieved, capped, ctx, 0)
        runs = stored["d" if strategy == "D" else "variant"]
        keep = ((runs["strategy"] == strategy) & (runs["rebal_freq"] == BASE["rebal_freq"])
                & (runs["delta_max"] == results_tables.DELTA_OF[strategy]))
        for col in ("split", "hedge", "alternatives"):
            keep &= runs[col] == BASE[col]
        rows = runs[keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
        if not rows.index.equals(gross.index):
            raise AssertionError(f"gate: path ids of {strategy} differ from the archived runs")
        for metric in results_tables.STORED_METRICS:
            np.testing.assert_allclose(gross[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {strategy} {metric} differs from the archived runs")
        out[strategy] = results_tables.path_table(sim, achieved, capped, ctx, NET_BP)
    gate = {"check": "only LG30TRUU returns change; A-D gross = archived runs before 2026-10-27 (per path)",
            "max_abs_error": 0.0}
    return out, gate


def level_rows(case: str, tables: dict, strategies) -> list[dict]:
    reference = np.median(tables[strategies[0]]["terminal_wealth"])
    rows = []
    for s in strategies:
        t = tables[s]
        w = t["terminal_wealth"].to_numpy()
        rows.append({"case": case, "strategy": s, "mean_wealth": w.mean(), "median_wealth": np.median(w),
                     "p5_wealth": np.percentile(w, 5), "mean_max_drawdown": t["max_drawdown"].mean(),
                     "mean_worst_12m_final20y": t["worst_12m_drawdown_final20y"].mean(),
                     **{f"ce_gamma{g:g}": certainty_equivalent(w, g) for g in GAMMAS},
                     "cvar5": cvar(w), "share_below_glide_path_median": float((w < reference).mean()),
                     "mean_ann_return": t["ann_return"].mean(), "mean_ann_vol": t["ann_vol"].mean(),
                     "mean_sharpe": t["sharpe"].mean(), "mean_turnover": t["avg_annual_turnover"].mean()})
    return rows


def paired_rows(case: str, tables: dict, pairs) -> list[dict]:
    rows = []
    for a, b in pairs:
        for metric in METRICS:
            rows.append({"case": case, "comparison": f"{a} - {b}", "metric": metric,
                         **results_tables.paired(tables[a][metric] - tables[b][metric])})
        for g in GAMMAS:
            diff = certainty_equivalent(tables[a]["terminal_wealth"], g) - certainty_equivalent(
                tables[b]["terminal_wealth"], g)
            rows.append({"case": case, "comparison": f"{a} - {b}", "metric": f"ce_gamma{g:g}", "n_paths": np.nan,
                         "mean": diff, "median": np.nan, "share_above_zero": np.nan})
    return rows


def against_base_rows(base: dict, sens: dict, strategies) -> list[dict]:
    return [{"strategy": s, "metric": m, **results_tables.paired(sens[s][m] - base[s][m])}
            for s in strategies for m in METRICS]


def check_utility(base: dict) -> dict:
    stored = results_tables.read_table(UTILITY)
    checked = 0
    for portfolio_name, strategies in (("institutional", INSTITUTIONAL), ("free", PRIVATE)):
        for s in strategies:
            scope = model_variants.MAIN_MODEL if s.startswith("C") else "all"
            row = stored[(stored["variant"] == scope) & (stored["portfolio"] == portfolio_name)
                         & (stored["strategy"] == s)]
            if len(row) != 1:
                raise AssertionError(f"gate: {len(row)} utility.csv rows for {scope} {portfolio_name} {s}")
            for g in GAMMAS:
                mine = certainty_equivalent(base[s]["terminal_wealth"], g)
                if not np.isclose(mine, float(row[f"ce_gamma{g:g}"].iloc[0]), rtol=1e-9, atol=0):
                    raise AssertionError(f"gate: CE gamma {g} of {s} differs from utility.csv")
                checked += 1
    return {"check": "base certainty equivalents = utility.csv (Consensus, A-D and A2-D2, gamma 2, 5, 10)",
            "n_checked": checked}


VALIDATION_CASES = {
    ALTERNATIVES_HEDGED: ((*vm.PARTLY_HEDGED, *vm.HEDGED_ALTERNATIVES),
                          "sensitivity: equities, high yield and alternatives hedged 75%"),
    HIGH_YIELD_100: (vm.HEDGED_EQUITY, "sensitivity: equities hedged 75%, high yield 100%"),
}


def _stored_validation(path) -> pd.DataFrame:
    stored = pd.read_csv(path)
    return stored[np.isclose(stored["hedge_ratio"], BASE["hedge"])].reset_index(drop=True)


def validation(name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    base = vm.run(ratios=(BASE["hedge"],))
    np.testing.assert_allclose(base["model_return_pct"], _stored_validation(VALIDATION)["model_return_pct"], rtol=0,
                               atol=1e-5, err_msg="gate: the 75% validation differs from phase2_multiyear.csv")
    tickers, label = VALIDATION_CASES[name]
    sens = vm.run(ratios=(BASE["hedge"],), tickers=tickers)
    checks = "validation at 75% = phase2_multiyear.csv"
    if name == HIGH_YIELD_100:
        np.testing.assert_allclose(sens["model_return_pct"], _stored_validation(archived(VALIDATION))["model_return_pct"],
                                   rtol=0, atol=1e-5, err_msg="gate: high yield 100% differs from the archived validation")
        checks += "; high yield 100% = the archived phase2_multiyear.csv (before 2026-10-27)"
    keys = ["year", "period", "months", "age", "reported_return_pct"]
    table = base[keys].assign(base_return_pct=base["model_return_pct"], base_difference_pp=base["difference_pp"],
                              sensitivity_return_pct=sens["model_return_pct"],
                              sensitivity_difference_pp=sens["difference_pp"])
    summary = []
    for label, column in (("base: equities and high yield hedged 75%", "base_difference_pp"),
                          (label, "sensitivity_difference_pp")):
        d = table[column]
        summary.append({"case": label, "n_cases": len(d), "mean_difference_pp": d.mean(),
                        "mean_abs_difference_pp": d.abs().mean(), "rmse_pp": float(np.sqrt((d ** 2).mean()))})
    gate = {"check": checks, "n_checked": len(base)}
    return table, pd.DataFrame(summary), gate


def main() -> None:
    start = time.perf_counter()
    with robustness_runs.setting(model_variants.MAIN_MODEL):
        ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
        base_all = robustness_runs.all_pairs_tables(ctx)
        base = {s: base_all[(s, NET_BP)] for s in (*INSTITUTIONAL, *PRIVATE)}
        gates = [{"check": "base A-D, A2-D2 gross = stored runs (per path)", "n_checked": 8}, check_utility(base)]
        print(f"base and gates: {time.perf_counter() - start:.0f} s")
        cases = {}
        for name, func, strategies in ((EQUITY_SHARE, equity_share_tables, PRIVATE),
                                       (ALTERNATIVES_HEDGED, alternatives_hedged_tables, INSTITUTIONAL),
                                       (HIGH_YIELD_100, high_yield_100_tables, INSTITUTIONAL)):
            sens, gate = func(ctx)
            cases[name] = sens
            print(f"{name}: {time.perf_counter() - start:.0f} s")
            levels = pd.DataFrame(level_rows("base", base, strategies) + level_rows("sensitivity", sens, strategies))
            paired = pd.DataFrame(paired_rows("base", base, PAIRS[strategies])
                                  + paired_rows("sensitivity", sens, PAIRS[strategies]))
            against = pd.DataFrame(against_base_rows(base, sens, strategies))
            what = {EQUITY_SHARE: "The private investor's glide-path equity share E2(a) with high yield and EM debt "
                                  "(portfolio.E2_CATEGORIES_WITH_CREDIT), A2, B2, C2, D2; base: E2 of MSCI World, "
                                  "MSCI EM and private equity.",
                    ALTERNATIVES_HEDGED: "Infrastructure (NMX30UT) and real estate (RUGL) hedged 75% to DKK as the "
                                         "equities and high yield, A, B, C, D; base: hedged 100%.",
                    HIGH_YIELD_100: "High yield (LG30TRUU) hedged 100% to DKK, MSCI World and EM 75% (the base before "
                                    "2026-10-27), A, B, C, D; base: high yield hedged 75% as the equities "
                                    "(larsen2026)."}[name]
            notes = [what, *NOTES]
            write(levels, name, "levels.csv", [*notes, "Levels net of 10bp; ce_gamma<g>: CRRA certainty "
                                               "equivalent (src/diagnostics/utility_comparison.py); cvar5: mean of the worst 5% "
                                               "of paths; share_below_glide_path_median: below the median of A (A2) in "
                                               "the same case."])
            write(paired, name, "paired.csv", [*notes, "ce_gamma<g> rows: the difference of the two certainty "
                                               "equivalents (a property of the distribution, no value per path)."])
            write(against, name, "against_base.csv", [*notes, "Each strategy in the sensitivity minus itself in the "
                                                      "base case, per path."])
            extra = [gate]
            if name in VALIDATION_CASES:
                table, summary, vgate = validation(name)
                extra.append(vgate)
                vnotes = ["Strategy A against Sampension's reported returns (src/validation_benchmark.py), before tax "
                          "and gross of costs, at the 75% hedge: the base hedges MSCI World, EM and high yield 75% and "
                          "the other USD assets 100%; " + VALIDATION_CASES[name][1].removeprefix("sensitivity: ")
                          + " in the sensitivity. Percent."]
                write(table, name, "validation.csv", vnotes)
                write(summary, name, "validation_summary.csv", vnotes)
            write(pd.DataFrame(gates + extra), name, "gate.csv", ["Gates of src/diagnostics/portfolio_assumptions.py; "
                                                                  "every check passed (the run stops on a failure)."])
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
