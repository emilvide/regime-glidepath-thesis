"""Summary tables from the simulated paths: levels, paired differences between strategies and the split of the gain
into exposure and timing (tab:wealth, tab:returns_risk, tab:strategies_results, tab:models_pension).
"""

from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src import portfolio, simulate_strategies, simulate_two_asset, model_variants
from src.simulate_strategies import BASE, DELTA_MAX, REBALANCING

NET_BP = 10
SENSITIVITY_BP = 20
TC_BP = (NET_BP, SENSITIVITY_BP)
REPORT_BP = TC_BP
GROSS_BP = 0
COMPUTED_BP = (GROSS_BP, *TC_BP)
PAIRS = (("C", "A"), ("B", "A"), ("C", "B"))
PRIVATE_PAIRS = (("C2", "A2"), ("B2", "A2"), ("C2", "A"))
PAIRED_METRICS = ("terminal_wealth", "max_drawdown", "worst_12m_drawdown_final20y")
LEVELS = (
    ("terminal_wealth", "median"), ("terminal_wealth", "p5"), ("terminal_wealth", "p95"),
    ("ann_return", "mean"), ("ann_vol", "mean"), ("sharpe", "mean"), ("sortino", "mean"),
    ("avg_annual_turnover", "mean"), ("max_drawdown", "mean"), ("worst_12m_drawdown_final20y", "mean"),
    ("pal_tax_paid", "mean"),
)
STATISTICS = {
    "mean": np.mean, "median": np.median,
    "p5": lambda x: np.percentile(x, 5), "p95": lambda x: np.percentile(x, 95),
}
TIMING_BINS = (0, 60, 120, 180, 240)
DECOMPOSITION = (("B", "A"), ("C", "A"), ("B2", "A2"), ("C2", "A2"))
DELTA_OF = {"A": 0.0, "B": BASE["delta_max"], "C": BASE["delta_max"], "D": BASE["delta_max"],
            "A2": 0.0, "B2": portfolio.PRIVATE_BAND, "C2": portfolio.PRIVATE_BAND, "D2": portfolio.PRIVATE_BAND,

            "B_rel": BASE["delta_max"], "B2_rel": portfolio.PRIVATE_BAND}


STORED_METRICS = ("terminal_wealth", "ann_return", "ann_vol", "max_drawdown", "avg_annual_turnover",
                  "worst_12m_drawdown_final20y", "months_to_retirement_at_worst", "achieved_delta_mean",
                  "share_capped")
TAX_METRICS = ("pal_tax_paid", "pal_credit_unused")

BASE_NOTE = ("Base parameters: delta_max 5pp (B2 and C2: the 100pp band), monthly rebalancing, 50/50 "
             "split, 75% of MSCI World, EM and high yield hedged to DKK (the private investor unhedged), listed alternatives, the "
             "CIBOR loan at 10% of the equity base (MSCI World, MSCI EM, high yield, EM debt, listed private equity), "
             "PAL tax of 15.3% on each year's return with losses carried forward; 1% real wage growth; wealth in 2024 "
             "DKK, after tax.")
COST_NOTE = ("Net of tc (tc_bp 10, the base; 20, the sensitivity): avg_annual_turnover * tc a year, deducted as "
             "avg_annual_turnover * tc / 12 from every monthly pre-tax return of the path, then the PAL tax settled "
             "on the net returns, and every metric recomputed.")
PAIRED_NOTE = ("Paired differences are computed per path, then aggregated as mean, median and share of paths "
               "above zero. Bootstrap paths are not independent samples (all are drawn from the same 311 "
               "historical months), so no t-statistics are reported as significance tests "
               ".")
DRAWDOWN_NOTE = "Drawdowns are negative returns: a positive difference means a shallower drawdown."


def accumulate(monthly: np.ndarray, contributions) -> np.ndarray:
    return portfolio.pal_accumulate(monthly, contributions)["end_value"]


def sortino(monthly: np.ndarray, cibor: np.ndarray) -> np.ndarray:
    excess = monthly - cibor
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean(axis=1)) * np.sqrt(12)
    return 12 * excess.mean(axis=1) / downside


def path_table(sim: dict, achieved: np.ndarray, capped: np.ndarray, ctx: dict, tc_bp: float) -> pd.DataFrame:
    turnover = sim["turnover"]
    years = turnover.shape[1] / 12
    drag = turnover.sum(axis=1) / years * tc_bp / 1e4 / 12
    taxed = portfolio.pal_accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"],
                                     sim.get("initial_value", 0.0), sim.get("tax_year_end"),
                                     price_level=sim.get("price_level"))
    monthly = taxed["monthly"]
    metrics = simulate_strategies.path_metrics(monthly, ctx["cibor_paths"], turnover, taxed["end_value"], achieved, capped,
                                          taxed["tax_paid"], taxed["credit_unused"])
    metrics["sortino"] = sortino(monthly, ctx["cibor_paths"])
    table = pd.DataFrame(metrics).rename(columns={"sharpe_gross": "sharpe"})
    return table.rename_axis("path_id")


def held(table: dict, sim: dict, key: str) -> np.ndarray:
    return table[key][np.arange(sim["held_states"].shape[1]), sim["held_states"]]


def institutional_sims(ctx: dict, tilted=simulate_strategies.TILTED):
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    for (rebal_freq, every), (strategy, delta_max, states) in product(
        REBALANCING.items(), list(simulate_strategies.strategy_runs(ctx["states"], tilted))
    ):
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)
        sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states, ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        yield (strategy, delta_max, rebal_freq), sim, held(table, sim, "achieved"), held(table, sim, "capped")


def private_sims(ctx: dict, tilted=simulate_two_asset.TILTED):
    hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    for (rebal_freq, every), (strategy, delta_max, source) in product(
        REBALANCING.items(), list(simulate_two_asset.private_runs(tilted=tilted))
    ):
        table = simulate_two_asset.state_weights(e2, ctx["ages"], delta_max)
        sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], ctx["states"][source],
                                       ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
        yield (strategy, delta_max, rebal_freq), sim, held(table, sim, "achieved"), held(table, sim, "capped")


def tilt_by_age(achieved: np.ndarray, ages) -> pd.Series:
    return pd.Series(achieved.mean(axis=0)).groupby(np.asarray(ages)).mean()


def matched_sim(ctx: dict, strategy: str, tilt: pd.Series):
    ages = ctx["ages"]
    if strategy in ("B", "C", "D", "B_rel"):
        glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
        hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                            ctx["rates"], glidepath.columns)
        rows = {}
        risk = portfolio.risk_tilt()
        for age, delta in tilt.items():
            achieved = portfolio.achievable_delta(glidepath.loc[age], delta, risk)
            if achieved != delta:
                raise AssertionError(f"matched tilt for {strategy} at age {age} is capped")
            rows[age] = portfolio.tilted_weights(glidepath.loc[age], delta,
                                                 credit_first=portfolio.design_credit_first(), risk=risk).to_numpy()
        weights = np.stack([rows[a] for a in ages])
    else:
        hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        equity = e2.loc[ages].to_numpy() + tilt.loc[ages].to_numpy()
        if (equity < 0).any() or (equity > 1).any():
            raise AssertionError(f"matched equity weight for {strategy} outside [0, 1]")
        columns = [equity, 1 - equity] + [np.zeros_like(equity)] * (hist.shape[1] - 2)
        weights = np.stack(columns, axis=1)
    table = np.repeat(weights[:, None, :], 3, axis=1)
    states = np.full_like(ctx["states"]["A"], portfolio.NO_TILT)
    sim = portfolio.simulate_paths(hist, ctx["indices"], table, states, ctx["contributions"],
                                   rebalance_every=REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
    achieved = np.broadcast_to(tilt.loc[ages].to_numpy(), sim["monthly_returns"].shape)
    return sim, achieved, np.zeros_like(achieved, dtype=bool)


def check_gross(results: dict, runs: pd.DataFrame, grid: dict) -> None:
    keep = np.ones(len(runs), dtype=bool)
    for col, value in grid.items():
        keep &= (runs[col] == value).to_numpy()
    stored = runs[keep].rename(columns={"sharpe_gross": "sharpe"})
    for (strategy, delta_max, rebal_freq), rows in stored.groupby(["strategy", "delta_max", "rebal_freq"],
                                                                   observed=True):
        mine = results[(strategy, delta_max, rebal_freq, 0)]
        rows = rows.set_index("path_id").sort_index()
        if not rows.index.equals(mine.index):
            raise AssertionError(f"gate: path ids differ for {strategy} {delta_max} {rebal_freq}")
        for metric in STORED_METRICS + tuple(m for m in TAX_METRICS if m in rows):
            np.testing.assert_allclose(mine[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {metric} for {strategy} {delta_max} {rebal_freq}")


def path_results(ctx: dict, runs: pd.DataFrame, runs_private: pd.DataFrame) -> dict:
    results = {}
    for sims in (institutional_sims(ctx), private_sims(ctx)):
        for key, sim, achieved, capped in sims:
            for tc_bp in COMPUTED_BP:
                results[(*key, tc_bp)] = path_table(sim, achieved, capped, ctx, tc_bp)
            record_tilt(results, key, achieved, ctx["ages"])
    check_gross(results, runs, {k: BASE[k] for k in ("split", "hedge", "alternatives")})
    check_gross(results, runs_private, simulate_two_asset.PRIVATE_GRID)
    add_matched(results, ctx, [s for s, _ in DECOMPOSITION])
    return results


def record_tilt(results: dict, key: tuple, achieved: np.ndarray, ages) -> None:
    strategy, delta_max, rebal_freq = key
    if strategy in DELTA_OF and delta_max == DELTA_OF[strategy] and rebal_freq == BASE["rebal_freq"]:
        results.setdefault("tilt", {})[strategy] = tilt_by_age(achieved, ages)
        results.setdefault("negative", {})[strategy] = float((achieved < 0).mean())


def add_matched(results: dict, ctx: dict, strategies) -> None:
    for strategy in strategies:
        sim, achieved, capped = matched_sim(ctx, strategy, results["tilt"][strategy])
        for tc_bp in COMPUTED_BP:
            results[(f"{strategy}_matched", DELTA_OF[strategy], BASE["rebal_freq"], tc_bp)] = path_table(
                sim, achieved, capped, ctx, tc_bp)


def base(results: dict, strategy: str, tc_bp: float, rebal_freq: str = BASE["rebal_freq"]) -> pd.DataFrame:
    name = strategy.removesuffix("_matched")
    return results[(strategy, DELTA_OF[name], rebal_freq, tc_bp)]


def levels(table: pd.DataFrame) -> dict[str, float]:
    return {f"{stat}_{metric}": STATISTICS[stat](table[metric].to_numpy()) for metric, stat in LEVELS}


def paired(diff) -> dict[str, float]:
    diff = np.asarray(diff)
    if len(diff) == 0:
        return {"n_paths": 0, "mean": np.nan, "median": np.nan, "share_above_zero": np.nan}
    return {"n_paths": len(diff), "mean": diff.mean(), "median": np.median(diff),
            "share_above_zero": (diff > 0).mean()}


def headline(results: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"strategy": s, "delta_max": DELTA_OF[s], "tc_bp": tc, **levels(base(results, s, tc))}
        for s, tc in product(("A", "B", "C"), REPORT_BP)
    ])


def costs(results: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"strategy": s, "delta_max": DELTA_OF[s], "rebal_freq": freq, "tc_bp": tc,
         **levels(base(results, s, tc, freq))}
        for freq, s, tc in product(REBALANCING, ("A", "B", "C", "A2", "B2", "C2"), TC_BP)
    ])


def paired_table(results: dict, pairs=PAIRS, tcs=REPORT_BP) -> pd.DataFrame:
    rows = []
    for (a, b), tc, metric in product(pairs, tcs, PAIRED_METRICS):
        diff = base(results, a, tc)[metric] - base(results, b, tc)[metric]
        rows.append({"comparison": f"{a} - {b}", "tc_bp": tc, "metric": metric, **paired(diff)})
    return pd.DataFrame(rows)


def timing_bins(results: dict) -> pd.Series:
    months = base(results, "A", GROSS_BP)["months_to_retirement_at_worst"]
    labels = [f"{lo // 12}-{hi // 12}" for lo, hi in zip(TIMING_BINS[:-1], TIMING_BINS[1:])]
    bins = pd.cut(months, TIMING_BINS, right=False, labels=labels)
    if bins.isna().any():
        raise ValueError("months_to_retirement_at_worst outside the final 20 years")
    return bins


def retirement_timing(results: dict) -> pd.DataFrame:
    bins = timing_bins(results)
    rows = []
    for (a, b), tc, metric in product(PAIRS, REPORT_BP, PAIRED_METRICS):
        diff = base(results, a, tc)[metric] - base(results, b, tc)[metric]
        for label in bins.cat.categories:
            rows.append({"comparison": f"{a} - {b}", "tc_bp": tc, "years_to_retirement": label,
                         "metric": metric, **paired(diff[bins == label])})
    return pd.DataFrame(rows)


def band_sensitivity(results: dict, tilted=simulate_strategies.TILTED) -> pd.DataFrame:
    rows = []
    freq = BASE["rebal_freq"]
    for strategy, delta_max, tc in product(tilted, (0.0, *DELTA_MAX), REPORT_BP):
        a = results[("A", 0.0, freq, tc)]
        s = a if delta_max == 0 else results[(strategy, delta_max, freq, tc)]
        diff = paired(s["terminal_wealth"] - a["terminal_wealth"])
        rows.append({
            "strategy": strategy, "delta_max": delta_max, "tc_bp": tc,
            "mean_achieved_delta": s["achieved_delta_mean"].mean(), "mean_share_capped": s["share_capped"].mean(),
            "mean_sharpe": s["sharpe"].mean(), "sharpe_improvement": s["sharpe"].mean() - a["sharpe"].mean(),
            "median_terminal_wealth": s["terminal_wealth"].median(),
            "median_wealth_improvement": s["terminal_wealth"].median() - a["terminal_wealth"].median(),
            "wealth_diff_mean": diff["mean"], "wealth_diff_median": diff["median"],
            "wealth_diff_share_above_zero": diff["share_above_zero"],
        })
    return pd.DataFrame(rows)


def private_investor(results: dict) -> pd.DataFrame:
    rows = []
    for s, tc in product(("A2", "B2", "C2"), TC_BP):
        table = base(results, s, tc)
        rows += [{"section": "levels", "item": s, "tc_bp": tc, "metric": metric, "statistic": stat,
                  "value": STATISTICS[stat](table[metric].to_numpy())} for metric, stat in LEVELS]
    pairs = paired_table(results, PRIVATE_PAIRS, TC_BP)
    pairs["comparison"] = pairs["comparison"].replace({"C2 - A": "C2 - A (two products)"})
    for _, row in pairs.iterrows():
        rows += [{"section": "paired", "item": row["comparison"], "tc_bp": row["tc_bp"], "metric": row["metric"],
                  "statistic": stat, "value": row[stat]} for stat in ("mean", "median", "share_above_zero")]
    return pd.DataFrame(rows)


def timing_decomposition(results: dict, decomposition=DECOMPOSITION) -> pd.DataFrame:
    rows = []
    for (s, ref), tc, metric in product(decomposition, REPORT_BP, PAIRED_METRICS):
        strategy, matched, reference = (base(results, x, tc)[metric] for x in (s, f"{s}_matched", ref))
        for component, diff, label in (("total", strategy - reference, f"{s} - {ref}"),
                                       ("exposure", matched - reference, f"{s}_matched - {ref}"),
                                       ("timing", strategy - matched, f"{s} - {s}_matched")):
            rows.append({"strategy": s, "mean_tilt": results["tilt"][s].mean(),
                         "share_negative_tilt": results["negative"][s], "component": component,
                         "comparison": label, "tc_bp": tc, "metric": metric, **paired(diff)})
    return pd.DataFrame(rows)


TIMING_NOTE = ("S_matched is a static strategy holding, at each age, S's mean achieved tilt at that age (over all "
               "paths and the 12 months of the age), on the same paths. total = S - reference = exposure "
               "(S_matched - reference) + timing (S - S_matched). mean_tilt is S's mean achieved tilt over all "
               "path months; share_negative_tilt the share of path months with a negative achieved tilt.")


def build_tables(results: dict) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    paired_notes = [BASE_NOTE, COST_NOTE, PAIRED_NOTE, DRAWDOWN_NOTE]
    return {
        "headline.csv": (headline(results), [
            BASE_NOTE, COST_NOTE, f"Rows at tc_bp {NET_BP} (the base) and {SENSITIVITY_BP} (the sensitivity).",
            "Percentiles of terminal wealth across paths; every other column is a mean over paths."]),
        "paired.csv": (paired_table(results), paired_notes),
        "retirement_timing.csv": (retirement_timing(results), paired_notes + [
            "Paths are grouped by Strategy A's months_to_retirement_at_worst gross of costs (the end of its worst "
            "12-month window in the final 20 years), in five-year bins: years_to_retirement 0-5 is 0 to 59 "
            "months."]),
        "costs.csv": (costs(results), [
            BASE_NOTE.replace("monthly rebalancing", "monthly or annual rebalancing (rebal_freq)"), COST_NOTE]),
        "band_sensitivity.csv": (band_sensitivity(results), [
            BASE_NOTE.replace("delta_max 5pp (B2 and C2: the 100pp band)", "delta_max 0 to 30pp"), COST_NOTE,
            PAIRED_NOTE,
            "Improvements are B or C minus A at the same tc: mean Sharpe, median terminal wealth, and the "
            "paired terminal wealth differences (wealth_diff_*). At delta_max 0, B and C equal A exactly.",
            "mean_achieved_delta: mean over paths of the mean absolute achieved tilt; mean_share_capped: mean "
            "share of months whose tilt was capped."]),
        "private_investor.csv": (private_investor(results), paired_notes + [
            "Levels: median, p5 and p95 of terminal wealth across paths, means over paths otherwise.",
            "C2 - A compares two products (a do-it-yourself investor against staying in Sampension), not the "
            "strategy; both at the same tc."]),
        "timing_decomposition.csv": (timing_decomposition(results), paired_notes + [TIMING_NOTE]),
    }


def write_table(table: pd.DataFrame, path: Path, notes: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=False, float_format="%.10g")


def read_table(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def check_strategy_a_costs(results: dict, tolerance: float = 0.005) -> None:
    gross = base(results, "A", GROSS_BP)["terminal_wealth"].median()
    net = base(results, "A", max(TC_BP))["terminal_wealth"].median()
    if abs(net / gross - 1) > tolerance:
        raise AssertionError(f"gate: Strategy A net median wealth {net:,.0f} vs gross {gross:,.0f}")


def formatted(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for col in out.columns:
        if col.endswith("terminal_wealth"):
            out[col] = out[col].map(lambda v: f"{v / 1e6:.2f}m")
        elif col.endswith(("ann_return", "ann_vol", "max_drawdown", "final20y")):
            out[col] = out[col].map(lambda v: f"{v:.2%}")
        elif col.endswith(("sharpe", "sortino", "turnover")):
            out[col] = out[col].map(lambda v: f"{v:.3f}")
        elif col == "delta_max":
            out[col] = out[col].map(lambda v: f"{v * 100:g}pp")
    return out.rename(columns=lambda c: c.replace("terminal_wealth", "tw").replace("_drawdown", "_dd")
                      .replace("avg_annual_", ""))


def main() -> None:
    start = time.perf_counter()
    runs = pd.read_parquet(simulate_strategies.output_paths()[0])
    runs_private = pd.read_parquet(simulate_two_asset.output_path())
    model_variants.check_tagged(runs, "runs.parquet")
    model_variants.check_tagged(runs_private, "runs_private.parquet")
    ctx = simulate_strategies.setup(runs["path_id"].nunique())
    results = path_results(ctx, runs, runs_private)
    check_strategy_a_costs(results)
    tables = build_tables(results)
    out = model_variants.subdir("tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, (table, notes) in tables.items():
        write_table(model_variants.tag(table), out / name, notes)
    print(f"{len(tables)} tables in {time.perf_counter() - start:.1f} s\n")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("headline.csv")
        print(formatted(tables["headline.csv"][0]).to_string(index=False))
        cost = tables["costs.csv"][0]
        cost = cost[(cost["tc_bp"] == NET_BP) & (cost["rebal_freq"] == BASE["rebal_freq"])]
        print(f"\ncosts.csv at {NET_BP}bp, monthly rebalancing")
        print(formatted(cost.drop(columns="rebal_freq")).to_string(index=False))


if __name__ == "__main__":
    model_variants.parse_cli()
    main()
