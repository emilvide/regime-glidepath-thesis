"""The placebo test of tab:placebo: Consensus against 1,000 reorderings of its own calm and stressed spells, on
wealth at retirement, annual return, volatility, Sharpe ratio and maximum drawdown.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import results_tables, placebo_reorderings, portfolio, model_variants
from src import placebo_net_of_costs as base
from src.simulate_strategies import BASE, REBALANCING

OUT = model_variants.ROBUSTNESS_ROOT / "placebo_20261215"
STORED = model_variants.ROBUSTNESS_ROOT / "placebo_20261208" / "placebo"
LEVELS = model_variants.ROOT / "results/variants/consensus_5/tables/levels_all.csv"
TC = results_tables.NET_BP
N_PATHS = base.N_PATHS
VERSION = "bootstrap"
METRICS = ("terminal_wealth", "ann_return", "ann_vol", "sharpe_gross", "max_drawdown", "worst_12m_drawdown_final20y")
STORED_METRICS = base.METRICS[VERSION]
LOWER_IS_BETTER = {"ann_vol"}
STRATEGIES = ("C", "B", "D")

TABLE_6 = {"A": (6.97, 13.77, 0.468), "C": (7.23, 13.65, 0.487), "B": (7.22, 13.62, 0.488), "D": (6.89, 13.34, 0.472)}

TRIAL = model_variants.ROOT / "thesis" / "figures_test"
TRIAL_NAME = "tab_6_placebo_all_metrics_trial"
TRIAL_ROWS = (("terminal_wealth", "Wealth at 67"), ("ann_return", "Annual return"), ("ann_vol", "Volatility"),
              ("sharpe_gross", "Sharpe ratio"), ("max_drawdown", "Max drawdown"))
TRIAL_COLS = (("C", "Consensus"), ("B", "Momentum"), ("D", "Volatility control"))


def evaluate(job: tuple) -> tuple[tuple, dict]:
    """Means over the 5,000 paths of every measure, net of 10 basis points, for the real signal and each placebo."""
    key, states = job
    ctx, hist, weights = base.context(VERSION)
    indices = ctx["indices"]
    n_paths = len(indices)
    out = {m: np.empty(len(states)) for m in METRICS}
    for lo in range(0, len(states), base.CHUNK):
        block = states[lo:lo + base.CHUNK]
        k = len(block)
        sim = portfolio.simulate_paths(hist, np.tile(indices, (k, 1)), weights,
                                       block[:, indices].reshape(-1, indices.shape[1]), ctx["contributions"],
                                       rebalance_every=REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
        cibor = np.tile(ctx["cibor_paths"], (k, 1))
        metrics = all_metrics(sim, ctx, cibor)
        for m in METRICS:
            out[m][lo:lo + k] = metrics[m].reshape(k, n_paths)[:, :N_PATHS].mean(axis=1)
    return key, out


def all_metrics(sim: dict, ctx: dict, cibor: np.ndarray) -> dict[str, np.ndarray]:
    """The measures of tab:placebo: wealth, annual return, volatility, Sharpe ratio and maximum drawdown."""
    saved = base.METRICS[VERSION]
    base.METRICS[VERSION] = METRICS
    try:
        return base.net_metrics(sim, ctx, cibor, TC, VERSION)
    finally:
        base.METRICS[VERSION] = saved


def rank(metric: str, real: float, draws: np.ndarray) -> float:
    if metric in LOWER_IS_BETTER:
        return placebo_reorderings.percentile_rank(-real, -draws)
    return placebo_reorderings.percentile_rank(real, draws)


def gate_stored(rows: pd.DataFrame, draws: dict) -> list[dict]:
    stored = results_tables.read_table(STORED / "placebo.csv")
    stored = stored[(stored["version"] == VERSION) & (stored["tc_bp"] == TC) & (stored["n_paths"] == N_PATHS)]
    stored_draws = None
    if (STORED / "placebo_draws.csv").exists():
        stored_draws = pd.read_csv(STORED / "placebo_draws.csv")
        stored_draws = stored_draws[(stored_draws["version"] == VERSION) & (stored_draws["tc_bp"] == TC)
                                    & (stored_draws["n_paths"] == N_PATHS)]
    out, failures = [], []
    for s in STRATEGIES:
        for m in STORED_METRICS:
            old = stored[(stored["strategy"] == s) & (stored["metric"] == m)]
            new = rows[(rows["strategy"] == s) & (rows["metric"] == m)]
            if len(old) != 1 or len(new) != 1:
                raise AssertionError(f"gate 1: {s} {m} not found once")
            old, new = old.iloc[0], new.iloc[0]
            line = {"gate": "stored placebo_20261208", "strategy": s, "metric": m,
                    "stored_rank": float(old["percentile_rank"]), "rank": float(new["percentile_rank"]),
                    "stored_placebo_mean": float(old["placebo_mean"]), "placebo_mean": float(new["placebo_mean"]),
                    "stored_real": float(old["real"]), "real": float(new["real"])}
            ok = (line["stored_rank"] == line["rank"]
                  and np.isclose(line["placebo_mean"], line["stored_placebo_mean"], rtol=1e-9, atol=0)
                  and np.isclose(line["real"], line["stored_real"], rtol=1e-9, atol=0))
            if stored_draws is not None:
                v = stored_draws[(stored_draws["strategy"] == s) & (stored_draws["metric"] == m)].sort_values(
                    "placebo")["value"].to_numpy()
                line["max_rel_diff_placebos"] = float(np.max(np.abs(draws[(s, m)] / v - 1)))
                ok = ok and len(v) == placebo_reorderings.N_PLACEBO and line["max_rel_diff_placebos"] < 1e-9
            line["ok"] = bool(ok)
            if not ok:
                failures.append(line)
            out.append(line)
    if failures:
        raise AssertionError("gate 1 (the stored run) failed:\n" + pd.DataFrame(failures).to_string())
    return out


def gate_levels(real: dict) -> list[dict]:
    """Check that the real strategies reproduce the main results before the placebos are compared with them."""
    levels = results_tables.read_table(LEVELS)
    levels = levels[levels["tc_bp"] == TC]
    out, failures = [], []
    for s in ("A", *STRATEGIES):
        row = levels[levels["strategy"] == s]
        if len(row) != 1:
            raise AssertionError(f"gate 3: {s} not found once in {LEVELS}")
        for (m, col), shown, scale, d in zip((("ann_return", "mean_ann_return"), ("ann_vol", "mean_ann_vol"),
                                             ("sharpe_gross", "mean_sharpe")), TABLE_6[s], (100, 100, 1), (2, 2, 3)):
            mine, stored = real[s][m], float(row[col].iloc[0])
            ok = bool(np.isclose(mine, stored, rtol=1e-9, atol=0) and round(mine * scale, d) == shown)
            line = {"gate": "levels_all.csv and tab:strategies_results", "strategy": s, "metric": m, "real": mine,
                    "stored_real": stored, "tab_strategies_results": shown, "ok": ok}
            if not ok:
                failures.append(line)
            out.append(line)
    if failures:
        raise AssertionError("gate 3 (levels) failed:\n" + pd.DataFrame(failures).to_string())
    return out


NOTES = [
    "Placebo test with the rows of tab:significance (src/placebo_all_measures.py): the draws, paths and "
    "settings of results/robustness/placebo_20261208/ (src/placebo_net_of_costs.py): 1,000 reorderings of each "
    "strategy's own calm and stressed spells (C and B: consensus_5's placebos, seed 8020261; D: volatility control's, "
    "seed 8020263); the simulated paths (seed 20261001, 5,000 paths); 5pp band, monthly rebalancing, 50/50 split, 75% "
    "hedge of equities and high yield, listed alternatives, PAL tax; net of 10bp of trading costs.",
    "Metrics as tab:measures, computed on each path and averaged over the 5,000 paths: terminal_wealth (wealth at 67, "
    "2024 DKK), ann_return (compounded), ann_vol (annualised), sharpe_gross (against one-month CIBOR), max_drawdown, "
    "worst_12m_drawdown_final20y. real: the strategy's own signal; reference_value: A.",
    "percentile_rank: percent of the placebos the strategy beats, ties counted half; better = higher, except ann_vol "
    "(lower is better). Gates: tables/gate.csv (the stored run's ranks and placebo means for wealth, maximum drawdown "
    "and the worst 12 months; levels_all.csv and tab:strategies_results for the annual return, volatility and Sharpe "
    "ratio).",
]


def run() -> None:
    """Run the placebo test: Consensus against 1,000 reorderings of its own spells, with one-sided p-values."""
    start = time.perf_counter()
    real_states, fake = base.signals()
    base.use_signal_variant()
    jobs = [(("real", s), real_states[s][None, :]) for s in ("A", *STRATEGIES)]
    for s in STRATEGIES:
        jobs += [((s, lo), fake[s][lo:lo + base.BLOCK]) for lo in range(0, placebo_reorderings.N_PLACEBO, base.BLOCK)]
    print(f"{len(jobs)} jobs started", flush=True)
    real, draws = {}, {}
    with ProcessPoolExecutor(model_variants.workers(6)) as pool:
        for i, (key, result) in enumerate(pool.map(evaluate, jobs)):
            for m, v in result.items():
                if key[0] == "real":
                    real.setdefault(key[1], {})[m] = float(v[0])
                else:
                    draws.setdefault((key[0], m), np.empty(placebo_reorderings.N_PLACEBO))[key[1]:key[1] + len(v)] = v
            if (i + 1) % 10 == 0:
                print(f"{i + 1} of {len(jobs)} jobs, {time.perf_counter() - start:.0f} s", flush=True)

    rows = pd.DataFrame([
        {"version": VERSION, "strategy": s, "reference": "A", "tc_bp": TC, "n_paths": N_PATHS, "metric": m,
         "better": "lower" if m in LOWER_IS_BETTER else "higher",
         "signal_source": "strategy_d" if s == "D" else base.SIGNAL_VARIANT, "real": real[s][m],
         "reference_value": real["A"][m], "placebo_mean": draws[(s, m)].mean(),
         "placebo_p5": np.percentile(draws[(s, m)], 5), "placebo_p95": np.percentile(draws[(s, m)], 95),
         "percentile_rank": rank(m, real[s][m], draws[(s, m)]), "n_placebo": placebo_reorderings.N_PLACEBO}
        for s in STRATEGIES for m in METRICS])
    gate = gate_stored(rows, draws)

    gate_2 = base.check_real({("real", s): {(TC, N_PATHS, m): real[s][m] for m in STORED_METRICS}
                              for s in ("A", *STRATEGIES)})
    gate += [{"gate": "paired_all.csv / paired.csv", "metric": line, "ok": True} for line in gate_2]
    gate += gate_levels(real)

    (OUT / "placebo").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    results_tables.write_table(rows, OUT / "placebo" / "placebo.csv", NOTES)
    pd.concat([pd.DataFrame({"version": VERSION, "strategy": s, "tc_bp": TC, "n_paths": N_PATHS, "metric": m,
                             "placebo": np.arange(placebo_reorderings.N_PLACEBO), "value": draws[(s, m)]})
               for s in STRATEGIES for m in METRICS], ignore_index=True).to_csv(
        OUT / "placebo" / "placebo_draws.csv", index=False, float_format="%.10g")
    results_tables.write_table(pd.DataFrame(gate), OUT / "tables" / "gate.csv", [
        "Gates of src/placebo_all_measures.py: 1. the ranks (exactly), the placebo means, the real values "
        "and every placebo's value (relative 1e-9) of results/robustness/placebo_20261208/placebo/ (bootstrap, 10bp, "
        "5,000 paths); 2. the real C, B, D minus A against consensus_5's paired_all.csv and strategy_d's paired.csv; "
        "3. the real annual return, volatility and Sharpe ratio against consensus_5's levels_all.csv (relative 1e-9) "
        "and, rounded, tab:strategies_results."])
    print(pd.DataFrame(gate).to_string(index=False))
    print(rows.pivot_table(index="metric", columns="strategy", values="percentile_rank", sort=False).round(1)
          .to_string())
    print(f"done in {time.perf_counter() - start:.0f} s")


def trial() -> None:
    table = results_tables.read_table(OUT / "placebo" / "placebo.csv")
    rows, tex = [], []
    for metric, label in TRIAL_ROWS:
        row, cells = {"row": label, "metric": metric}, []
        for code, name in TRIAL_COLS:
            hit = table[(table["strategy"] == code) & (table["metric"] == metric)]
            if len(hit) != 1 or int(hit["n_placebo"].iloc[0]) != placebo_reorderings.N_PLACEBO:
                raise ValueError(f"{code} {metric} not found once with 1,000 placebos")
            r = float(hit["percentile_rank"].iloc[0])
            row[name] = r
            row[f"{name}: real"], row[f"{name}: placebo mean"] = float(hit["real"].iloc[0]), float(
                hit["placebo_mean"].iloc[0])
            cells.append(rf"\num{{{r:.1f}}}")
        rows.append(row)
        tex.append(f"    {label} & " + " & ".join(cells) + r" \\")
    df = pd.DataFrame(rows)
    df["source"] = (OUT / "placebo" / "placebo.csv").relative_to(model_variants.ROOT).as_posix()
    TRIAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRIAL / f"{TRIAL_NAME}.csv", index=False)
    lines = [f"% (src/placebo_all_measures.py): not referenced by the LaTeX files.",
             r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Share of placebo timings each strategy beats, 5,000 simulated paths from 2000--2026 "
             r"returns}",
             r"  \label{tab:placebo}", r"  \small", r"  \sptablestyle",
             r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X*{3}{R{30mm}}@{}}", r"    \sptoprule",
             r"    \sphead{Placebo draws beaten, \%} & " + " & ".join(rf"\sphead{{{n}}}" for _, n in TRIAL_COLS)
             + r" \\", r"    \spmidrule", *tex, r"    \bottomrule", r"  \end{tabularx}",
             r"  \exhibitnote{Note: Share of 1,000 placebo timings that do worse than the strategy's own signal, ties "
             r"counted half; a placebo keeps the strategy's calm and stressed spells but reorders them at random; "
             r"volatility: a lower value counts as better. Mean over the paths. $\pm5$pp band, after PAL tax and net "
             r"of 10 basis points of trading costs. Source: our calculations.}",
             r"\end{table}", ""]
    (TRIAL / f"{TRIAL_NAME}.tex").write_text("\n".join(lines), encoding="utf-8")
    shown = df[["row"] + [n for _, n in TRIAL_COLS]].rename(columns={"row": "Placebo draws beaten, %"})
    shown[[n for _, n in TRIAL_COLS]] = shown[[n for _, n in TRIAL_COLS]].map(lambda x: f"{x:.1f}")
    from src.robustness_model_choice import preview

    preview(shown, TRIAL / f"{TRIAL_NAME}.png", f"{TRIAL_NAME} (preview)")
    print(shown.to_string(index=False))
    print(f"thesis/figures_test/{TRIAL_NAME}.{{tex,csv,png}}")


if __name__ == "__main__":
    {"run": run, "trial": trial}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
