"""The strategies on the actual returns of October 2000 to August 2026 (fig:historical_path).

A saver aged 41 in October 2000 with DKK 1 and no contributions, after PAL tax and net of trading costs.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, placebo_reorderings, placebo_net_of_costs as pcb, portfolio, model_variants
from src.simulate_strategies import BASE, REBALANCING, WINDOW

OUT = model_variants.ROOT / "results" / "diagnostics" / "historical_path_age42" / "tables"
AGES = (42, 50)
STRATEGIES = ("A", "B", "C", "D")
NAMES = {"A": "Benchmark", "B": "Momentum", "C": "Consensus", "D": "Volatility control"}
TC = (results_tables.GROSS_BP, results_tables.NET_BP)
FINAL_MONTHS = 240


EPISODES = (("Dot-com crash", "2000-10", "2003-05"), ("Rise 2003-07", "2003-06", "2007-08"),
            ("Financial crisis", "2007-09", "2009-07"), ("COVID", "2020-04", "2020-08"))


def context(start_age: int, months: int | None = None) -> dict:
    ctx = placebo_reorderings.historical_context()
    n = len(ctx["hedged"])
    ctx["ages"] = np.minimum(start_age + np.arange(n) // 12, ctx["glidepath"].index.max())
    if months is not None:
        ctx = {**ctx, "ages": ctx["ages"][:months], "indices": ctx["indices"][:, :months],
               "contributions": ctx["contributions"][:months], "cibor_paths": ctx["cibor_paths"][:, :months],
               "tax_year_end": portfolio.calendar_year_ends(ctx["hedged"].index[:months])}
    return ctx


def months_to_67(start_age: int) -> int:
    return 12 * (67 - start_age)


def run(ctx: dict, states: np.ndarray, tc_bp: float) -> np.ndarray:
    hist, weights = placebo_reorderings.strategy_inputs(ctx, "institutional", ctx["ages"])
    idx = ctx["indices"]
    sim = portfolio.simulate_paths(hist, np.tile(idx, (len(states), 1)), weights, states[:, idx[0]],
                                   ctx["contributions"], rebalance_every=REBALANCING[BASE["rebal_freq"]],
                                   **portfolio.tax_inputs(ctx))
    turnover = sim["turnover"]
    drag = turnover.sum(axis=1) / (turnover.shape[1] / 12) * tc_bp / 1e4 / 12
    taxed = portfolio.pal_accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"],
                                     sim["initial_value"], sim["tax_year_end"], price_level=sim["price_level"])
    return taxed["monthly"]


def path_measures(monthly: np.ndarray) -> dict:
    log = np.concatenate([[0.0], np.cumsum(np.log1p(monthly))])
    index = np.exp(log)
    drawdown = index / np.maximum.accumulate(index) - 1
    first = max(len(monthly) - FINAL_MONTHS, 0)
    starts = np.arange(first, len(monthly) - WINDOW + 1)
    return {"value": index[-1], "ann_return": np.exp(log[-1] / (len(monthly) / 12)) - 1,
            "max_drawdown": drawdown.min(),
            "worst_12m_final20y": (np.exp(log[starts + WINDOW] - log[starts]) - 1).min(),
            "final_window_months": len(monthly) - first}


def tilt_spells(states: np.ndarray, dates: pd.DatetimeIndex, sign: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    down = np.sign(portfolio.STATE_SIGN[states]) == sign
    edges = np.flatnonzero(np.diff(np.concatenate(([0], down.astype(int), [0]))))
    return [(dates[a], dates[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def main() -> None:
    start = time.perf_counter()
    real, fake = pcb.signals()
    pcb.use_signal_variant()
    dates = placebo_reorderings.historical_context()["hedged"].index
    n = len(dates)
    stacked = np.vstack([real[s] for s in STRATEGIES])
    measures, episodes, path_rows = [], [], []
    down = tilt_spells(real["C"], dates, -1)
    print("C tilted down:", ", ".join(f"{a:%Y-%m}–{b:%Y-%m} ({(b.year - a.year) * 12 + b.month - a.month + 1})"
                                      for a, b in down))
    spell_2022 = [(a, b) for a, b in down if a.year == 2022 or (a.year == 2021 and b.year >= 2022)]
    if len(spell_2022) != 1:
        raise AssertionError(f"C's 2022 tilt-down spell: {spell_2022}")
    a22, b22 = spell_2022[0]
    episode_dates = (*EPISODES, ("2022", f"{a22:%Y-%m}", f"{b22:%Y-%m}"))
    for age in AGES:
        m67 = months_to_67(age)
        for tc in TC:
            whole = run(context(age), stacked, tc)
            cut = run(context(age, m67), stacked, tc)
            for k, s in enumerate(STRATEGIES):
                m, w = path_measures(cut[k]), path_measures(whole[k])
                measures.append({"start_age": age, "month_turns_67": f"{dates[m67]:%Y-%m}", "tc_bp": tc,
                                 "strategy": s, "name": NAMES[s], "value_at_67": m["value"],
                                 "ann_return_to_67": m["ann_return"], "max_drawdown_to_67": m["max_drawdown"],
                                 "worst_12m_drawdown_final20y": m["worst_12m_final20y"],
                                 "final_window_months": m["final_window_months"],
                                 "value_2026_08": w["value"], "ann_return_2000_2026": w["ann_return"]})
            value = pd.DataFrame(np.cumprod(1 + whole, axis=1).T, index=dates, columns=list(STRATEGIES))
            before = value.shift(1).fillna(1.0)
            for name, a, b in episode_dates:
                a, b = pd.Timestamp(a), pd.Timestamp(b) + pd.offsets.MonthEnd(0)
                rows = (value.index >= a) & (value.index <= b)
                v0, v1 = before[rows].iloc[0], value[rows].iloc[-1]
                ret = v1 / v0 - 1
                i0 = int(np.flatnonzero(rows)[0])
                i1 = int(np.flatnonzero(rows)[-1])
                episodes.append({"start_age": age, "tc_bp": tc, "episode": name, "first_month": f"{a:%Y-%m}",
                                 "last_month": f"{b:%Y-%m}", "months": int(rows.sum()),
                                 "age_first_month": age + i0 // 12, "age_last_month": age + i1 // 12,
                                 "after_67": bool(i0 >= months_to_67(age)),
                                 "return_A": ret["A"], "return_C": ret["C"],
                                 "gain_pp_return_difference": 100 * (ret["C"] - ret["A"]),
                                 "gain_pct_relative_value": 100 * ((1 + ret["C"]) / (1 + ret["A"]) - 1),
                                 "gain_pp_relative_value_change": 100 * (v1["C"] / v1["A"] - v0["C"] / v0["A"])})
            if tc == results_tables.GROSS_BP:
                for s in STRATEGIES:
                    path_rows.append(pd.DataFrame({"start_age": age, "month": dates.strftime("%Y-%m"),
                                                   "age": context(age)["ages"], "strategy": s,
                                                   "value": value[s].to_numpy(),
                                                   "tilt": portfolio.STATE_SIGN[real[s]]}))
    print(f"measures and episodes in {time.perf_counter() - start:.0f} s", flush=True)


    rows = []
    for age in AGES:
        versions = {"historical": context(age), "historical67": context(age, months_to_67(age))}
        for version, ctx in versions.items():
            for tc in TC:
                ref = run(ctx, real["A"][None, :], tc)[0]
                ref_m = version_metrics(ref, version)
                for s in ("C", "B", "D"):
                    real_m = version_metrics(run(ctx, real[s][None, :], tc)[0], version)
                    values = {k: np.empty(placebo_reorderings.N_PLACEBO) for k in real_m}
                    for lo in range(0, placebo_reorderings.N_PLACEBO, 50):
                        monthly = run(ctx, fake[s][lo:lo + 50], tc)
                        for i, row in enumerate(monthly):
                            for k, v in version_metrics(row, version).items():
                                values[k][lo + i] = v
                    for k, v in values.items():
                        rows.append({"start_age": age, "version": version, "strategy": s, "tc_bp": tc, "metric": k,
                                     "real": real_m[k], "reference_value": ref_m[k], "placebo_mean": v.mean(),
                                     "placebo_p5": np.percentile(v, 5), "placebo_p95": np.percentile(v, 95),
                                     "percentile_rank": placebo_reorderings.percentile_rank(real_m[k], v), "n_placebo": len(v)})
            print(f"placebo, age {age}, {version}: {time.perf_counter() - start:.0f} s", flush=True)
    ranks = pd.DataFrame(rows)
    gate(ranks)

    OUT.mkdir(parents=True, exist_ok=True)
    common = ("(src/diagnostics/historical_path.py): the historical path of section 6.3 for a "
              "saver aged 42 in 2000-10 (67 in 2025-10) next to the current saver aged 50 (67 in 2017-10). DKK 1 in "
              "2000-10, no contributions, 5pp band, monthly rebalancing, base parameters, after the PAL tax (settled "
              "at each calendar year end and the window's last month), the age-67 allocation after 67. tc_bp 0: "
              "before trading costs (as the note of fig:historical_path); 10: net of 10bp (the base case).")
    results_tables.write_table(pd.DataFrame(measures), OUT / "measures.csv", [
        common,
        "value_at_67, ann_return_to_67, max_drawdown_to_67: the window from 2000-10 to the month before 67 (2025-09 "
        "or 2017-09), the PAL tax settled at its end. worst_12m_drawdown_final20y: the lowest compounded 12-month "
        "return within the final 20 years before 67 (final_window_months; the age-50 saver has only 17 years, so "
        "its whole window). value_2026_08, ann_return_2000_2026: the whole window 2000-10 to 2026-08 (section "
        "6.3's DKK 3.15 and 3.42 for the age-50 saver)."])
    results_tables.write_table(pd.DataFrame(episodes), OUT / "episodes.csv", [
        common,
        "Episodes of section 6.3 with the months its text gives (2022: C's tilt-down spell of 2022). return_A, "
        "return_C: compounded after-tax returns over the episode. gain_pp_return_difference: C's minus A's return, "
        "percentage points; gain_pct_relative_value: C's value relative to A's at the end against the start, %; "
        "gain_pp_relative_value_change: the change in C's value relative to A's (the lower panel of the figure), "
        "points of the start krone. age_first_month, age_last_month: the saver's age; after_67: the episode "
        "starts after the saver turns 67."])
    results_tables.write_table(ranks, OUT / "placebo.csv", [
        common,
        "Placebo test as src/placebo_net_of_costs.py, same draws (1,000 reorderings of each strategy's own calm "
        "and stressed spells; C and B: consensus_5's placebos, seed 8020261; D: volatility control's, seed "
        "8020263), against A. historical: the whole window 2000-10 to 2026-08, annual return, maximum drawdown "
        "and worst 12-month drawdown over the window; historical67: the value of the krone at 67 (window cut at "
        "the month before 67). percentile_rank: percent of placebos below the real value, ties counted half; all "
        "metrics higher-is-better. Gate: the age-50 rows equal results/robustness/placebo_20261208/placebo/"
        "placebo.csv."])
    pd.concat(path_rows).to_csv(OUT / "path.csv", index=False, float_format="%.10g")
    print(pd.DataFrame(measures).round(4).to_string(index=False))
    print(pd.DataFrame(episodes).round(3).to_string(index=False))
    print(ranks.pivot_table(index=["tc_bp", "strategy"], columns=["version", "metric", "start_age"],
                            values="percentile_rank").round(1).to_string())
    print(f"done in {time.perf_counter() - start:.0f} s")


def version_metrics(monthly: np.ndarray, version: str) -> dict:
    m = path_measures(monthly)
    if version == "historical67":
        return {"wealth_at_67": m["value"]}
    log = np.concatenate([[0.0], np.cumsum(np.log1p(monthly))])
    worst = (np.exp(log[WINDOW:] - log[:-WINDOW]) - 1).min()
    return {"ann_return": m["ann_return"], "max_drawdown": m["max_drawdown"], "worst_12m_drawdown": worst}


def gate(ranks: pd.DataFrame) -> None:
    stored = results_tables.read_table(model_variants.ROOT / "results/robustness/placebo_20261208/placebo/placebo.csv")
    stored = stored[stored["version"].isin(["historical", "historical67"])]
    mine = ranks[ranks["start_age"] == 50]
    merged = mine.merge(stored, on=["version", "strategy", "tc_bp", "metric"], suffixes=("", "_stored"))
    if len(merged) != len(mine) or len(mine) != 3 * 2 * 4:
        raise AssertionError(f"gate: {len(merged)} matched rows of {len(mine)}")
    for col in ("real", "reference_value", "placebo_mean", "percentile_rank"):
        if not np.allclose(merged[col], merged[f"{col}_stored"], rtol=1e-8, atol=1e-10):
            bad = merged[~np.isclose(merged[col], merged[f"{col}_stored"], rtol=1e-8, atol=1e-10)]
            raise AssertionError(f"gate: age 50 {col} differs from the stored placebo.csv\n"
                                 f"{bad[['version', 'strategy', 'tc_bp', 'metric', col, col + '_stored']]}")
    print("gate: the age-50 placebo rows reproduce results/robustness/placebo_20261208/placebo/placebo.csv")


if __name__ == "__main__":
    main()
