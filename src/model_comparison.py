"""The main results of every regime model side by side.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, placebo_reorderings, portfolio, simulate_strategies, shu_monthly_lambda, model_variants, volatility_control
from src.diagnostics import total_return_features
from src.simulate_strategies import BASE


VARIANTS = tuple(n for n in model_variants.VARIANTS if n not in model_variants.DESIGN_TEST_VARIANTS)

SENSITIVITY_STARTS = (model_variants.SENSITIVITY_TRAINING_START,)
PRICE_LABELS_START = "1970-01"
COMPARED_START = model_variants.SENSITIVITY_TRAINING_START
LABEL_MONTHS = (shu_monthly_lambda.MONTHLY_START, shu_monthly_lambda.MONTHLY_END)
STRATEGIES = ("A", "B", "C", "A2", "B2", "C2")
LEVELS = (("terminal_wealth", "median"), ("terminal_wealth", "p5"), ("sharpe", "mean"),
          ("max_drawdown", "mean"), ("worst_12m_drawdown_final20y", "mean"), ("avg_annual_turnover", "mean"))
PAIRS = (("C", "A"), ("C", "B"), ("C2", "A2"), ("C2", "B2"))


CONTROL_STRATEGIES = ("D", "D2")
CONTROL_PAIRS = volatility_control.CONTROL_PAIRS
PAIRED_STATISTICS = ("mean", "median", "share_above_zero")
NET_BP = results_tables.NET_BP
OUT = model_variants.COMPARISON_ROOT / "tables" / "variant_comparison.csv"
PRICE_LABELS = total_return_features.PRICE_LABELS

SHARE_ROWS = ("share_at_0", "share_at_1")


def column_name(name: str, start: str | None = None) -> str:
    return name if start is None else f"{name}_training{pd.Period(start, 'M').year}"


COLUMNS = (tuple((n, n, None) for n in VARIANTS)
           + tuple((column_name(n, s), n, s) for s in SENSITIVITY_STARTS for n in model_variants.TRAINING_START_VARIANTS))


def _read(kind: str, name: str) -> pd.DataFrame:
    path = model_variants.subdir(kind) / name
    table = results_tables.read_table(path)
    model_variants.check_tagged(table, path.relative_to(model_variants.ROOT).as_posix())
    return table


def private_paths() -> dict[str, pd.DataFrame]:
    runs = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])
    ctx = simulate_strategies.setup(runs["path_id"].nunique())
    out = {}
    for (strategy, _, rebal_freq), sim, achieved, capped in results_tables.private_sims(ctx):
        if rebal_freq == BASE["rebal_freq"]:
            out[strategy] = results_tables.path_table(sim, achieved, capped, ctx, NET_BP)
    return out


def paired_stats(diff: pd.Series) -> dict[str, float]:
    return {k: v for k, v in results_tables.paired(diff).items() if k in PAIRED_STATISTICS}


def label_window(labels: pd.Series) -> pd.Series:
    first, last = (pd.Period(m, "M") for m in LABEL_MONTHS)
    out = labels.loc[first.start_time:last.start_time]
    if out.isna().any() or len(out) != (last - first).n + 1:
        raise ValueError(f"labels missing in {LABEL_MONTHS[0]} to {LABEL_MONTHS[1]}")
    return (len(model_variants.members()) * out).round().astype(int) if model_variants.scaled() else out.astype(int)


def changed_from_price(labels: pd.Series) -> float:
    if model_variants.standalone() or model_variants.scaled() or model_variants.training_start() != PRICE_LABELS_START:
        return float("nan")
    if model_variants.threshold() is not None:
        name = model_variants.current()
        version = f"{model_variants.ALL_THREE_FORMER if name == model_variants.ALL_THREE else name}_price"
        if version in model_variants.PHASE_R_VARIANTS:
            price = portfolio.load_labels(model_variants.labels_path(version))
        else:
            members = pd.read_csv(PRICE_LABELS, parse_dates=["Date"], index_col="Date")[list(model_variants.counted())]
            price = (members.sum(axis=1) >= model_variants.threshold()).astype(int)
        return float((label_window(price) != labels).mean())
    price = pd.read_csv(PRICE_LABELS, parse_dates=["Date"], index_col="Date")[model_variants.base()]
    return float((label_window(price) != labels).mean())


def changed_from_1963(labels: pd.Series) -> float:
    name = model_variants.current()
    if name not in model_variants.TRAINING_START_VARIANTS or model_variants.training_start() == COMPARED_START:
        return float("nan")
    path = model_variants.subdir("labels", name, COMPARED_START) / "labels_monthly.csv"

    other = (pd.read_csv(path, index_col="Date", parse_dates=True)["stressed_share"] if model_variants.scaled()
             else portfolio.load_labels(path))
    return float((label_window(other) != labels).mean())


def variant_rows() -> list[dict]:
    if model_variants.standalone():
        model, lam = "jump (jumpmodels)", "chosen monthly"
    elif model_variants.scaled():
        model, lam = "jump (ensemble)", ", ".join(f"{model_variants.jump_penalty(m):g}" for m in model_variants.members())
    elif model_variants.threshold() is not None:
        model = f"jump (ensemble, {model_variants.threshold()} of {len(model_variants.counted())})"
        lam = ", ".join(f"{model_variants.jump_penalty(m):g}" for m in model_variants.counted())
    else:
        model = "jump" if model_variants.jump_penalty() is not None else "hmm"
        lam = "none" if model_variants.jump_penalty() is None else f"{model_variants.jump_penalty():g}"
    start = model_variants.training_start() or "none (rolling)"
    reentry = "none" if model_variants.reentry() is None else f"{model_variants.reentry()}-month return"
    trend = "none" if model_variants.trend_stress() is None else f"{model_variants.trend_stress()}-month return"
    selection = shu_monthly_lambda.VALIDATION_VERSIONS.get(model_variants.base())
    validation = "none" if selection is None else f"{selection[0]} years, {selection[1]}"
    rows = [{"section": "variant", "item": "", "metric": metric, "statistic": "", "value": value}
            for metric, value in (("label_spec", model_variants.label_spec()), ("model", model), ("lambda", lam),
                                  ("design", model_variants.design()), ("training_start", start), ("destination", model_variants.destination()), ("reentry", reentry),
                                  ("tilt", "scaled" if model_variants.scaled() else "binary"), ("trend_stress", trend),
                                  ("validation", validation))]

    labels = label_window(portfolio.load_labels())
    spells = shu_monthly_lambda.spell_stats(labels)
    n = len(model_variants.members()) if model_variants.scaled() else 1
    stressed = labels.mean() / n if model_variants.scaled() else spells["bear_share"]
    rows += [{"section": "labels", "item": "", "metric": metric, "statistic": "", "value": value}
             for metric, value in (("mean_spell_months", spells["mean_spell_months"]),
                                   ("switches_per_year", spells["switches_per_year"]),
                                   ("stressed_share", stressed),
                                   ("changed_from_price", changed_from_price(labels)),
                                   ("changed_from_1963", changed_from_1963(labels)))]
    units = labels
    rows += [{"section": "labels", "item": "", "metric": metric, "statistic": "", "value": float((units == k).mean())}
             for k, metric in zip((0, n), SHARE_ROWS)]
    rows += [{"section": "labels", "item": "", "metric": f"share_at_{k}_of_{n}", "statistic": "",
              "value": float((units == k).mean())} for k in range(1, n)]
    rows.append({"section": "labels", "item": "", "metric": "members_agree", "statistic": "",
                 "value": float(units.isin([0, n]).mean()) if model_variants.scaled() else float("nan")})

    costs = _read("tables", "costs.csv")
    costs = costs[(costs["tc_bp"] == NET_BP) & (costs["rebal_freq"] == BASE["rebal_freq"])].set_index("strategy")
    for strategy, (metric, stat) in [(s, l) for s in STRATEGIES for l in LEVELS]:
        rows.append({"section": "levels", "item": strategy, "metric": metric, "statistic": stat,
                     "value": costs.loc[strategy, f"{stat}_{metric}"]})
    control_costs = control_levels()
    for strategy, (metric, stat) in [(s, l) for s in CONTROL_STRATEGIES for l in LEVELS]:
        rows.append({"section": "levels", "item": strategy, "metric": metric, "statistic": stat,
                     "value": control_costs.loc[strategy, f"{stat}_{metric}"]})

    paired = _read("tables", "paired.csv")
    paired = paired[paired["tc_bp"] == NET_BP].set_index(["comparison", "metric"])
    private = _read("tables", "private_investor.csv")
    private = private[(private["section"] == "paired") & (private["tc_bp"] == NET_BP)]
    private = private.set_index(["item", "metric", "statistic"])["value"]
    simulated = private_paths()
    for strategy, (metric, stat) in [(s, l) for s in ("A2", "B2", "C2") for l in LEVELS]:
        mine = results_tables.STATISTICS[stat](simulated[strategy][metric].to_numpy())
        if not np.isclose(mine, costs.loc[strategy, f"{stat}_{metric}"], rtol=1e-8, atol=1e-12):
            raise AssertionError(f"gate: simulated {strategy} {stat} {metric} differs from costs.csv")
    for (a, b), metric in [(p, m) for p in PAIRS for m in results_tables.PAIRED_METRICS]:
        name = f"{a} - {b}"
        if (a, b) == ("C2", "B2"):
            stats = paired_stats(simulated[a][metric] - simulated[b][metric])
        elif (a, b) == ("C2", "A2"):
            stats = {s: private[(name, metric, s)] for s in PAIRED_STATISTICS}
            check = paired_stats(simulated[a][metric] - simulated[b][metric])
            if not np.allclose(list(check.values()), list(stats.values()), rtol=1e-8, atol=1e-12):
                raise AssertionError(f"gate: simulated {name} {metric} differs from private_investor.csv")
        else:
            stats = {s: paired.loc[(name, metric), s] for s in PAIRED_STATISTICS}
        rows += [{"section": "paired", "item": name, "metric": metric, "statistic": s, "value": v}
                 for s, v in stats.items()]
    control = volatility_control.read_control()
    control = control[control["tc_bp"] == NET_BP].set_index(["comparison", "metric"])
    for (a, b), metric in [(p, m) for p in CONTROL_PAIRS for m in results_tables.PAIRED_METRICS]:
        rows += [{"section": "paired", "item": f"{a} - {b}", "metric": metric, "statistic": s,
                  "value": control.loc[(f"{a} - {b}", metric), s]} for s in PAIRED_STATISTICS]

    ranks = _read("placebo", "placebo.csv").set_index(["version", "strategy", "metric"])["percentile_rank"]
    for version, metrics in placebo_reorderings.METRICS.items():
        for strategy, metric in [(s, m) for s in placebo_reorderings.STRATEGIES for m in metrics]:
            rows.append({"section": f"placebo_{version}", "item": strategy, "metric": metric,
                         "statistic": "percentile_rank", "value": ranks.get((version, strategy, metric), np.nan)})
    for row in rows:
        if isinstance(row["value"], (float, np.floating)):
            row["value"] = float(f"{row['value']:.10g}")
    return rows


def control_levels() -> pd.DataFrame:
    path = volatility_control.subdir("tables", model_variants.design()) / "costs.csv"
    costs = results_tables.read_table(path)
    volatility_control.check_tagged(costs, path.name)
    return costs[(costs["tc_bp"] == NET_BP) & (costs["rebal_freq"] == BASE["rebal_freq"])].set_index("strategy")


def use(name: str, start: str | None) -> None:
    model_variants.use(name)
    model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START if start is None else start)
    model_variants.use_design(model_variants.CURRENT_DESIGN)
    model_variants.use_sensitivity_design(model_variants.CURRENT_DESIGN)


def build() -> pd.DataFrame:
    keys = ["section", "item", "metric", "statistic"]
    columns, boot_columns = [], []
    for column, name, start in COLUMNS:
        use(name, start)
        columns.append(pd.DataFrame(variant_rows()).set_index(keys)["value"].rename(column).astype(object))
        if name in placebo_reorderings.bootstrap_variants():
            boot_columns.append(column)
    table = pd.concat(columns, axis=1)

    optional = [k for k in table.index if k[0] == "placebo_bootstrap" or k[2] in ("changed_from_price",
                                                                                  "changed_from_1963",
                                                                                  "members_agree")
                or (k[2].startswith("share_at_") and "_of_" in k[2])]
    if table.drop(index=optional).isna().any().any():
        raise ValueError("a row is missing from one of the variants")
    boot = table.loc[[k for k in optional if k[0] == "placebo_bootstrap"], boot_columns]
    if boot.isna().any().any():
        raise ValueError("bootstrap placebo ranks missing for a variant in placebo.bootstrap_variants()")
    return table.reset_index()


def column_names() -> list[str]:
    return [c for c, _, _ in COLUMNS]


def read_numeric(table: pd.DataFrame) -> pd.DataFrame:
    out = table[table["section"] != "variant"].copy()
    out[column_names()] = out[column_names()].apply(pd.to_numeric)
    return out


def notes() -> list[str]:
    described = []
    for name in VARIANTS:
        use(name, None)
        where = f"{name}: {model_variants.results_dir().relative_to(model_variants.ROOT).as_posix()}/, "
        if model_variants.standalone():
            years, rule = shu_monthly_lambda.VALIDATION_VERSIONS[model_variants.base()]
            described.append(where + "labels of the Shu, Yu and Mulvey (2024) rolling lambda selection (src/shu_monthly_lambda.py), "
                             f"lambda chosen monthly on a {years}-year validation window"
                             + (" with the one-standard-error rule" if rule == "one_se" else ""))
        elif model_variants.jump_penalty() is None:
            described.append(where + f"labels of {model_variants.label_spec()}, stressed when the filtered P(stressed) > 0.5")
        else:
            described.append(where + f"labels of {model_variants.label_spec()} at the fixed lambda {model_variants.jump_penalty():g}")
        if model_variants.scaled():
            described[-1] = (where + "the stressed share of " + ", ".join(model_variants.members()) +
                             " (mean of their monthly labels), with the scaled tilt delta_max * (1 - 2s)")
        elif model_variants.threshold() is not None:
            described[-1] = (where + f"{model_variants.label_spec()}: stressed when {model_variants.threshold()} of "
                             + ", ".join(model_variants.counted()) + " are, with the binary tilt ("
                             + model_variants.FORMER_NAMES.get(name, name) + ")")
        elif model_variants.reentry() is not None:
            described[-1] += (f", the labels of {model_variants.base()} with the re-entry rule on the trailing "
                              f"{model_variants.reentry()}-month GDDUWI return")
        elif model_variants.trend_stress() is not None:
            described[-1] += (f", the labels of {model_variants.base()} with the corrected re-entry rule: in a stressed "
                              f"month out of equities only when the trailing {model_variants.trend_stress()}-month GDDUWI "
                              "return is not positive")
        elif model_variants.inflation_flag() is not None:
            described[-1] += (f", the labels of {model_variants.base()} with the stressed tilt to cash when US CPI "
                              f"inflation is high ({model_variants.inflation_flag()}), else to bonds")
        elif model_variants.destination() != "bonds":
            described[-1] += (f", the labels of {model_variants.base()} with the stressed tilt to cash" if
                              model_variants.destination() == "cash" else
                              f", the labels of {model_variants.base()} with the decision table of the bond signal "
                              f"({model_variants.BOND_SPEC} at lambda {model_variants.BOND_LAMBDA:g})")
    sensitivity = ", ".join(f"{column_name(n, s)} ({model_variants.results_dir(n, s).relative_to(model_variants.ROOT).as_posix()}/)"
                            for s in SENSITIVITY_STARTS for n in model_variants.TRAINING_START_VARIANTS)
    return [
        "Main results of every variant (src/model_comparison.py), every regime analysis on the S&P 500 "
        "total return series (build_data.EQUITY_RETURNS). Variants: " + "; ".join(described) + ".",
        f"Training start: {model_variants.DEFAULT_TRAINING_START} for the variants fitted on a fixed training period ("
        + ", ".join(model_variants.TRAINING_START_VARIANTS) + f") and the design tests (the 2022 fix and Part 3 with its "
        f"follow-ups, {model_variants.DESIGN_TEST_TRAINING_START}), for consistency with Shu, Yu and Mulvey (2024); shu "
        "and its versions use rolling windows (row training_start). The same variants with the 1963 training start, "
        "a sensitivity, are the columns " + sensitivity + ".",
        "Design (row design; variant.design): "
        "current, the other side of a tilt in government and mortgage bonds (credit only for the "
        "rest of a tilt up) and the private investor in MSCI World and world government bonds (SBWGU), both "
        "unhedged in DKK, for "
        + ", ".join(model_variants.DESIGN_VARIANTS) + " at the 1970 start; every other column (the design tests, shu's "
        "validation window versions and the 1963 columns) is pre_tilt_and_bonds, the design before (credit "
        "first; LEATTREU), not rerun, with D's and D2's levels in that design (results/sensitivity/"
        "pre_tilt_and_bonds/strategy_d/). The pre_tilt_and_bonds results of the rerun variants are in "
        "results/sensitivity/pre_tilt_and_bonds/<variant>/, and their results with the private investor's SBWGU "
        "hedged with the USD carry in results/sensitivity/private_investor_bonds_carry_hedged/<variant>/.",
        "Base parameters: B and C at delta_max 5pp, B2 and C2 at the 100pp band; monthly rebalancing, 50/50 "
        "split, 75% hedge of equities and high yield, listed alternatives, PAL tax; 1% real wage growth; wealth in 2024 DKK. levels and paired are "
        f"net of {NET_BP}bp (avg_annual_turnover * tc a year, deducted monthly, metrics recomputed).",
        "levels: median and p5 of terminal wealth across paths, means over paths otherwise (costs.csv). paired: "
        "difference per path, then mean, median and share of paths above zero (paired.csv, private_investor.csv; "
        "C2 - B2 simulated again on the simulated paths). Drawdowns are negative returns, so a positive difference "
        "is a shallower drawdown. Bootstrap paths are not independent samples; no t-statistics.",
        "Strategy D, the volatility control (src/volatility_control.py): out of equities "
        "by delta_max after a month whose realised volatility of the daily S&P 500 total return is above its "
        "expanding median from 1970-01, into equities otherwise; D2 switches fully. It does not depend on the "
        "regime model, so its levels (items D and D2) are the same in every column; C - D and C2 - D2 are the "
        "variant's tables/control_d.csv, per path on the same simulated paths.",
        "placebo_historical, placebo_bootstrap: percentile rank of the real strategy among 1,000 placebo "
        "reorderings of its own signal (placebo.csv; gross of costs). placebo_bootstrap only for "
        + ", ".join(placebo_reorderings.BOOTSTRAP_VARIANTS) + " (in the pre_tilt_and_bonds design, before 2026-10-07: "
        + ", ".join(placebo_reorderings.BOOTSTRAP_VARIANTS_PRE) + "; with the 1963 start: "
        + ", ".join(column_name(n, model_variants.SENSITIVITY_TRAINING_START) if n in model_variants.TRAINING_START_VARIANTS
                    else n for n in placebo_reorderings.BOOTSTRAP_VARIANTS_1963) + ").",
        f"labels: the monthly labels behind Strategy C, {LABEL_MONTHS[0]} to {LABEL_MONTHS[1]}: mean spell length "
        "in months, switches per year (switches / (months / 12)), share of stressed (bear) months, and "
        "changed_from_price, the share of months whose label differs from the same specification and lambda on "
        "the price-based equity features and price excess return (results/diagnostics/total_return/"
        "price_labels_monthly.csv, fitted from 1970-01); empty for shu and its versions, always on total return, "
        "and for the 1963 training start (the price features start in 1969); changed_from_1963, the share of months "
        "whose label (the ensemble: stressed share) differs from the same variant with the 1963 training start "
        "(results/sensitivity/training_1963/), empty for the others. The ensemble: spells "
        "are runs of equal stressed share, stressed_share is its mean, and changed_from_price is empty. A re-entry "
        "variant's labels are its base's (the rule acts on them in the strategy). share_at_0 to share_at_1: the share of "
        "months at each stressed share, 0, 1/3, 2/3 and 1 (a binary variant's labels only at 0 and 1); "
        "members_agree: the share of months in which the ensemble's three members have the same label (empty for "
        "the other variants).",
        "variant: destination, reentry (months of trailing return of the re-entry rule), tilt (binary, or scaled "
        "for the ensemble) and trend_stress (months of trailing return of the corrected re-entry rule) describe "
        "Strategy C's rule. validation: "
        "the validation window and rule of the lambda selection behind shu's labels (best: the highest Sharpe ratio; "
        "one_se: the largest lambda within one standard error of the best, Lo (2002); Alternative "
        "selection: Shu, Yu and Mulvey (2024), Validation window); none for the variants without it.",
    ]


def main() -> None:
    start = time.perf_counter()
    active, active_start = model_variants.current(), model_variants.training_start_setting()
    try:
        table = build()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        results_tables.write_table(table, OUT, notes())
    finally:
        model_variants.use(active)
        model_variants.use_training_start(active_start)
    print(f"{OUT.relative_to(model_variants.ROOT)} in {time.perf_counter() - start:.1f} s")
    shown = table[~((table["section"] == "paired") & (table["statistic"] == "median"))]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(shown.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))


if __name__ == "__main__":
    main()
