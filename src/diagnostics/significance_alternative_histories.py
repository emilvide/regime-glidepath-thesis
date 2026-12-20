"""The test on alternative histories (tab:significance).

Draws 5,000 alternative histories of 311 months from October 2000 to August 2026 in blocks of 36 months, runs the
simulation of 1,000 working lives on each, and computes one-sided p-values: the share of histories in which Consensus
does not do better than the benchmark, momentum or volatility control on wealth at retirement, annual return,
volatility, Sharpe ratio and maximum drawdown. The signals are kept from history, as in the main simulation.

    python -m src.diagnostics.significance_alternative_histories run
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import bootstrap, model_variants, portfolio, results_tables
from src import placebo_all_measures as pam
from src import placebo_net_of_costs as base
from src.simulate_strategies import BASE, REBALANCING

OUT = model_variants.ROBUSTNESS_ROOT / "history_bootstrap_20261218"
N_HISTORIES = 5_000
N_PATHS = 1_000
SEED = 20261218
TC = results_tables.NET_BP
STRATEGIES = ("A", "B", "C", "D")
OTHERS = ("A", "B", "D")
METRICS = ("terminal_wealth", "ann_return", "ann_vol", "sharpe_gross", "max_drawdown", "worst_12m_drawdown_final20y")
LOWER_IS_BETTER = {"ann_vol"}
CHUNK = 25

_STATE: dict = {}


def _state() -> dict:
    """The simulation inputs and the real tilt states of each strategy, built once per process."""
    if not _STATE:
        real, _ = base.signals()
        base.use_signal_variant()
        ctx, hist, weights = base.context("bootstrap")
        _STATE.update(ctx=ctx, hist=hist, weights=weights, states=real,
                      cibor=ctx["series"]["cibor_md"], n_obs=len(ctx["hedged"]))
    return _STATE


def history_indices(rng: np.random.Generator, n_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """One alternative history (311 months drawn in 36-month blocks) and the 1,000 working lives simulated from it."""
    history = bootstrap.sample_month_indices(n_obs, n_paths=1, horizon_months=n_obs,
                                             seed=int(rng.integers(2**63)))[0]
    positions = bootstrap.sample_month_indices(n_obs, n_paths=N_PATHS, seed=int(rng.integers(2**63)))
    return history, history[positions]


def simulate(indices: np.ndarray) -> dict[str, dict[str, float]]:
    """Means over the paths of every measure for each strategy on the given months."""
    st = _state()
    ctx = {**st["ctx"], "indices": indices, "cibor_paths": st["cibor"][indices]}
    out = {}
    for s in STRATEGIES:
        sim = portfolio.simulate_paths(st["hist"], indices, st["weights"], st["states"][s][indices],
                                       ctx["contributions"], rebalance_every=REBALANCING[BASE["rebal_freq"]],
                                       **portfolio.tax_inputs(ctx))
        m = pam.all_metrics(sim, ctx, ctx["cibor_paths"])
        out[s] = {k: float(np.mean(m[k])) for k in METRICS}
    return out


def evaluate(job: tuple[int, int]) -> list[dict]:
    """Run a range of histories; each history has its own seed, so the result does not depend on how the work is split."""
    lo, hi = job
    n_obs = _state()["n_obs"]
    rows = []
    for h in range(lo, hi):
        rng = np.random.default_rng([SEED, h])
        _, indices = history_indices(rng, n_obs)
        res = simulate(indices)
        rows.append({"history": h, **{f"{s}_{m}": res[s][m] for s in STRATEGIES for m in METRICS}})
    return rows


def pvalues(histories: pd.DataFrame, real: dict) -> pd.DataFrame:
    """One-sided p-values: the share of histories in which Consensus does not do better than the other strategy."""
    rows = []
    for x in OTHERS:
        for m in METRICS:
            diff = histories[f"C_{m}"] - histories[f"{x}_{m}"]
            not_better = (diff >= 0) if m in LOWER_IS_BETTER else (diff <= 0)
            rows.append({"comparison": f"C - {x}", "metric": m, "better": "lower" if m in LOWER_IS_BETTER else "higher",
                         "main_difference": real["C"][m] - real[x][m], "histories_mean_difference": diff.mean(),
                         "p_value": not_better.mean(), "n_histories": len(histories), "n_paths": N_PATHS})
    return pd.DataFrame(rows)


def real_main() -> dict:
    """The strategies on the main 5,000 paths, for the differences in tab:significance and a check against the main
    results."""
    st = _state()
    return simulate(st["ctx"]["indices"])


NOTES = [
    f"Test on alternative histories, src/diagnostics/significance_alternative_histories.py: {N_HISTORIES:,} alternative histories of 311 months "
    "drawn in 36-month blocks from October 2000 to August 2026, each with 1,000 simulated working lives in 36-month "
    "blocks; A, B, C and D at the base parameters (5pp band, monthly rebalancing, PAL tax, 10bp), signals kept from "
    "history. main_difference: C minus X on the main 5,000 paths; p_value: one-sided, the share of histories in which "
    "C does not do better than X (difference <= 0, for ann_vol >= 0).",
]


def run(n_histories: int = N_HISTORIES, write: bool = True) -> None:
    """Run the test on alternative histories and write the p-values."""
    start = time.perf_counter()
    real = real_main()
    gate = pam.gate_levels(real)
    print(pd.DataFrame(gate).to_string(index=False), flush=True)
    jobs = [(lo, min(lo + CHUNK, n_histories)) for lo in range(0, n_histories, CHUNK)]
    rows = []
    with ProcessPoolExecutor(model_variants.workers()) as pool:
        for i, part in enumerate(pool.map(evaluate, jobs)):
            rows += part
            print(f"{len(rows)} of {n_histories} histories, {time.perf_counter() - start:.0f} s", flush=True)
    histories = pd.DataFrame(rows).sort_values("history")
    table = pvalues(histories, real)
    print(table.round(4).to_string(index=False))
    if write:
        (OUT / "tables").mkdir(parents=True, exist_ok=True)
        histories.to_csv(OUT / "histories.csv", index=False, float_format="%.10g")
        results_tables.write_table(table, OUT / "tables" / "pvalues.csv", NOTES)
        results_tables.write_table(pd.DataFrame(gate), OUT / "tables" / "gate.csv",
                             ["Gate of src/diagnostics/significance_alternative_histories.py: the real A, B, C and D on the main 5,000 paths against "
                              "consensus_5's levels_all.csv (relative 1e-9) and, rounded, tab:strategies_results."])
    print(f"done in {time.perf_counter() - start:.0f} s")


def time_histories(n: int) -> None:
    start = time.perf_counter()
    _state()
    print(f"setup {time.perf_counter() - start:.0f} s", flush=True)
    t = time.perf_counter()
    rows = evaluate((0, n))
    per = (time.perf_counter() - t) / n
    print(pd.DataFrame(rows).T.to_string())
    print(f"{per:.1f} s per history on one core; {N_HISTORIES} histories on {model_variants.workers()} workers: "
          f"about {per * N_HISTORIES / model_variants.workers() / 3600:.1f} h")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "time":
        time_histories(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    else:
        run()
