"""Runs the placebo reorderings on all 5,000 paths, net of trading costs (the draws used by placebo_all_measures).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import results_tables, bootstrap, placebo_reorderings, portfolio, simulate_strategies, model_variants, volatility_control
from src.simulate_strategies import BASE, REBALANCING

OUT = model_variants.ROBUSTNESS_ROOT / "placebo_20261208"
SIGNAL_VARIANT = "consensus_5"
TC = (results_tables.GROSS_BP, results_tables.NET_BP)
N_PATHS = simulate_strategies.N_PATHS
STORED_PATHS = placebo_reorderings.N_PATHS
MONTHS_TO_67 = 12 * (67 - placebo_reorderings.HIST_START_AGE)
CHUNK = 4
BLOCK = 50
STORED = {"C": model_variants.ROOT / "results/variants/consensus_5/placebo",
          "B": model_variants.ROOT / "results/variants/consensus_5/placebo",
          "D": volatility_control.ROOT_DIR / "placebo"}
METRICS = {"bootstrap": ("terminal_wealth", "max_drawdown", "worst_12m_drawdown_final20y"),
           "historical": ("ann_return", "max_drawdown", "worst_12m_drawdown"),
           "historical67": ("wealth_at_67",)}


def use_signal_variant() -> None:
    model_variants.use(SIGNAL_VARIANT)
    model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
    model_variants.use_design(model_variants.CURRENT_DESIGN)


def signals() -> tuple[dict, dict]:
    """The real tilt states of each strategy and 1,000 placebo reorderings of the tilting strategies' signals."""
    use_signal_variant()
    hist_ctx = placebo_reorderings.historical_context()
    series = bootstrap.calendar_month_series(hist_ctx["hedged"], hist_ctx["rates"], portfolio.load_labels(),
                                             **portfolio.rule_inputs())
    draws = placebo_reorderings.draw_placebos(hist_ctx, series)
    rule = {"destination": model_variants.destination(), "bond_signals": series.get("signal_bond"), "series": series}
    fake = {s: placebo_reorderings.signal_states(s, d, **rule) for s, d in draws.items()}
    real = {"A": np.full(len(hist_ctx["hedged"]), portfolio.NO_TILT),
            **{s: placebo_reorderings.signal_states(s, series[placebo_reorderings.SIGNAL_KEY[s]], **rule) for s in ("B", "C")}}

    dates = hist_ctx["hedged"].index
    signal_d = portfolio.signal_labels(volatility_control.load_signal(), dates)
    to_states = lambda s: portfolio.tilt_states(portfolio.strategy_c_deltas(s, 1.0))
    real["D"] = to_states(signal_d)
    fake["D"] = to_states(placebo_reorderings.placebo_signals(signal_d, placebo_reorderings.N_PLACEBO,
                                                  np.random.default_rng(volatility_control.PLACEBO_SEED)))
    return real, fake


_CONTEXTS: dict = {}


def context(version: str):
    """The simulation inputs (paths, returns, target weights), built once per process."""
    if version not in _CONTEXTS:
        use_signal_variant()
        if version == "bootstrap":
            ctx = simulate_strategies.setup(N_PATHS)
        else:
            ctx = placebo_reorderings.historical_context()
            if version == "historical67":
                n = MONTHS_TO_67
                ctx = {**ctx, "ages": ctx["ages"][:n], "indices": ctx["indices"][:, :n],
                       "contributions": ctx["contributions"][:n], "cibor_paths": ctx["cibor_paths"][:, :n],
                       "tax_year_end": portfolio.calendar_year_ends(ctx["hedged"].index[:n])}
        hist, weights = placebo_reorderings.strategy_inputs(ctx, "institutional", ctx["ages"])
        _CONTEXTS[version] = (ctx, hist, weights)
    return _CONTEXTS[version]


def worst_12m(log_index: np.ndarray) -> np.ndarray:
    """The lowest compounded 12-month return over a path."""
    w = simulate_strategies.WINDOW
    return (np.exp(log_index[:, w:] - log_index[:, :-w]) - 1).min(axis=1)


def net_metrics(sim: dict, ctx: dict, cibor: np.ndarray, tc_bp: float, version: str) -> dict[str, np.ndarray]:
    """The measures of each path net of trading costs, with the PAL tax settled on the net returns."""
    turnover = sim["turnover"]
    drag = turnover.sum(axis=1) / (turnover.shape[1] / 12) * tc_bp / 1e4 / 12
    taxed = portfolio.pal_accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"], sim["initial_value"],
                                     sim["tax_year_end"], price_level=sim["price_level"])
    if version == "historical67":
        return {"wealth_at_67": taxed["end_value"]}
    zeros = np.zeros_like(turnover)
    m = simulate_strategies.path_metrics(taxed["monthly"], cibor, turnover, taxed["end_value"], zeros, zeros.astype(bool))
    if version == "historical":
        log_index = np.concatenate([np.zeros((len(turnover), 1)), np.cumsum(np.log1p(taxed["monthly"]), axis=1)],
                                   axis=1)
        m["worst_12m_drawdown"] = worst_12m(log_index)
    return {k: m[k] for k in METRICS[version]}


def evaluate(job: tuple) -> tuple[tuple, dict]:
    """Means over the paths of every measure, for the real signal and for each placebo."""
    key, version, states = job
    ctx, hist, weights = context(version)
    indices = ctx["indices"]
    n_paths = len(indices)
    subsets = (N_PATHS, STORED_PATHS) if version == "bootstrap" else (1,)
    out = {(tc, n, k): np.empty(len(states)) for tc in TC for n in subsets for k in METRICS[version]}
    for lo in range(0, len(states), CHUNK):
        block = states[lo:lo + CHUNK]
        k = len(block)
        sim = portfolio.simulate_paths(hist, np.tile(indices, (k, 1)), weights,
                                       block[:, indices].reshape(-1, indices.shape[1]), ctx["contributions"],
                                       rebalance_every=REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
        cibor = np.tile(ctx["cibor_paths"], (k, 1))
        for tc in TC:
            for metric, values in net_metrics(sim, ctx, cibor, tc, version).items():
                values = values.reshape(k, n_paths)
                for n in subsets:
                    out[(tc, n, metric)][lo:lo + k] = values[:, :n].mean(axis=1)
    return key, out


def check_real(values: dict) -> list[str]:
    pairs = results_tables.read_table(model_variants.ROOT / "results/variants/consensus_5/tables/paired_all.csv")
    d_pairs = results_tables.read_table(volatility_control.ROOT_DIR / "tables" / "paired.csv")
    lines = []
    for strategy, table in (("C", pairs), ("B", pairs), ("D", d_pairs)):
        for metric in METRICS["bootstrap"]:
            row = table[(table["comparison"] == f"{strategy} - A") & (table["tc_bp"] == results_tables.NET_BP)
                        & (table["metric"] == metric)]
            mine = values[("real", strategy)][(results_tables.NET_BP, N_PATHS, metric)] - \
                values[("real", "A")][(results_tables.NET_BP, N_PATHS, metric)]
            if len(row) != 1 or not np.isclose(mine, float(row["mean"].iloc[0]), rtol=1e-9, atol=1e-12):
                raise AssertionError(f"gate: {strategy} - A {metric} {mine} against the stored "
                                     f"{row['mean'].tolist()}")
            lines.append(f"{strategy} - A {metric}: {mine:.6g} (stored {float(row['mean'].iloc[0]):.6g})")
    return lines


def stored_comparison(rows: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    out = []
    for strategy, folder in STORED.items():
        table = results_tables.read_table(folder / "placebo.csv")
        stored_draws = pd.read_csv(folder / "placebo_draws.csv")
        for version, metric in (("historical", "ann_return"), ("historical", "max_drawdown"),
                                ("bootstrap", "terminal_wealth"), ("bootstrap", "worst_12m_drawdown_final20y")):
            n = STORED_PATHS if version == "bootstrap" else 1
            old = table[(table["version"] == version) & (table["strategy"] == strategy) & (table["metric"] == metric)]
            new = rows[(rows["version"] == version) & (rows["strategy"] == strategy) & (rows["metric"] == metric)
                       & (rows["tc_bp"] == results_tables.GROSS_BP) & (rows["n_paths"] == n)]
            old_v = stored_draws[(stored_draws["version"] == version) & (stored_draws["strategy"] == strategy)
                                 & (stored_draws["metric"] == metric)].sort_values("placebo")["value"].to_numpy()
            new_v = draws[(draws["version"] == version) & (draws["strategy"] == strategy) & (draws["metric"] == metric)
                          & (draws["tc_bp"] == results_tables.GROSS_BP) & (draws["n_paths"] == n)
                          ].sort_values("placebo")["value"].to_numpy()
            out.append({"version": version, "strategy": strategy, "metric": metric,
                        "stored_real": float(old["real"].iloc[0]), "real": float(new["real"].iloc[0]),
                        "stored_rank": float(old["percentile_rank"].iloc[0]),
                        "rank": float(new["percentile_rank"].iloc[0]),
                        "max_rel_diff_placebos": float(np.max(np.abs(new_v / old_v - 1))) if len(old_v) == len(new_v)
                        else float("nan")})
    return pd.DataFrame(out)


NOTES = [
    "Placebo test on the current base (src/placebo_net_of_costs.py): src/placebo_reorderings.py's method and draws "
    "(1,000 reorderings of each strategy's own calm and stressed spells; C and B: consensus_5's placebos, seed 8020261; "
    "D: volatility control's, seed 8020263), the institutional strategies at the 5pp band against A.",
    "Base parameters: 5pp band, monthly rebalancing, 50/50 split, 75% hedge of equities and high yield, listed "
    "alternatives, PAL tax; tc_bp 10 (the base case) and 0 (gross, as the stored results).",
    "bootstrap: the simulated paths (seed 20261001), the mean over n_paths paths (5,000; 1,000 = the stored results' "
    "paths) of terminal wealth at 67 (2024 DKK), the maximum drawdown and the worst 12-month drawdown in the final 20 "
    "years. historical: 2000-10 to 2026-08, a saver aged 50 in 2000-10 with DKK 1 (age-67 allocation from 2017-10), "
    "annualised return, maximum drawdown and worst 12-month drawdown over the whole window; historical67: the value "
    "of the krone at the end of 2017-09, at 67 (the window cut there, the PAL tax settled at its end).",
    "percentile_rank: percent of the placebos below the real value, ties counted half; all metrics higher-is-better "
    "(drawdowns are negative returns). Gate: the real C, B and D minus A at 10bp on 5,000 paths reproduce the stored "
    "paired_all.csv (consensus_5) and paired.csv (strategy_d) means.",
]


def main() -> None:
    start = time.perf_counter()
    real, fake = signals()
    use_signal_variant()
    jobs = [(("real", s), v, real[s][None, :]) for v in METRICS for s in ("A", "B", "C", "D")]
    for v in METRICS:
        for s in ("B", "C", "D"):
            jobs += [((s, lo), v, fake[s][lo:lo + BLOCK]) for lo in range(0, placebo_reorderings.N_PLACEBO, BLOCK)]
    jobs.sort(key=lambda j: j[1] != "bootstrap")
    values: dict = {}
    with ProcessPoolExecutor(model_variants.workers(6)) as pool:
        for i, ((key, version), result) in enumerate(
                zip([(j[0], j[1]) for j in jobs], pool.map(evaluate, jobs))):
            for k, v in result[1].items():
                if key[0] == "real":
                    values.setdefault(key, {})[k] = v[0]
                else:
                    values.setdefault((key[0], version), {}).setdefault(k, np.empty(placebo_reorderings.N_PLACEBO))[
                        key[1]:key[1] + len(v)] = v
            if (i + 1) % 20 == 0:
                print(f"{i + 1} of {len(jobs)} jobs, {time.perf_counter() - start:.0f} s", flush=True)
    gate = check_real(values)
    rows, draws = [], []
    for version in METRICS:
        for strategy in ("C", "B", "D"):
            for (tc, n, metric), v in values[(strategy, version)].items():
                r, a = values[("real", strategy)][(tc, n, metric)], values[("real", "A")][(tc, n, metric)]
                rows.append({"version": version, "strategy": strategy, "reference": "A", "tc_bp": tc,
                             "n_paths": n if version == "bootstrap" else 1, "metric": metric,
                             "signal_source": "strategy_d" if strategy == "D" else SIGNAL_VARIANT,
                             "real": r, "reference_value": a, "placebo_mean": v.mean(),
                             "placebo_p5": np.percentile(v, 5), "placebo_p95": np.percentile(v, 95),
                             "percentile_rank": placebo_reorderings.percentile_rank(r, v), "n_placebo": len(v)})
                draws.append(pd.DataFrame({"version": version, "strategy": strategy, "tc_bp": tc,
                                           "n_paths": n if version == "bootstrap" else 1, "metric": metric,
                                           "placebo": np.arange(len(v)), "value": v}))
    table, all_draws = pd.DataFrame(rows), pd.concat(draws, ignore_index=True)
    compare = stored_comparison(table, all_draws)
    (OUT / "placebo").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, OUT / "placebo" / "placebo.csv", NOTES)
    all_draws.to_csv(OUT / "placebo" / "placebo_draws.csv", index=False, float_format="%.10g")
    results_tables.write_table(compare, OUT / "tables" / "stored_comparison.csv", [
        "The gross values that the stored placebo results hold (results/variants/consensus_5/placebo/, "
        "results/control/strategy_d/placebo/, 2026-10-27), there (stored_*) and recomputed here; max_rel_diff_placebos: "
        "the largest relative difference of a placebo's value."])
    print("\n".join(gate))
    print(f"placebo.csv in {time.perf_counter() - start:.0f} s")
    print(compare.round(6).to_string(index=False))
    main_rows = table[(table["tc_bp"] == results_tables.NET_BP) & (table["n_paths"].isin([1, N_PATHS]))]
    print(main_rows.pivot_table(index="strategy", columns=["version", "metric"], values="percentile_rank",
                                sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
