"""The strategies for a two-asset portfolio of equities and bonds. Not reported in the thesis.
"""

from __future__ import annotations

import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src import portfolio, simulate_strategies, model_variants
from src.simulate_strategies import BASE, REBALANCING, ROOT, SPLITS, WAGE_GROWTH

RUNS_PRIVATE = "runs_private"


STRATEGIES = {"A2": "A", "B2": "B", "C2": "C", "D2": "D", "B2_rel": "B2_rel"}
TILTED = ("B2", "C2")
PRIVATE_GRID = {"split": "100/0", "hedge": 0.0, "alternatives": "none"}


def uses_cash() -> bool:
    return model_variants.destination() != "bonds"


def state_weights(e2: pd.Series, ages, band: float = portfolio.PRIVATE_BAND) -> dict[str, np.ndarray]:
    return portfolio.private_state_weights(e2, ages, band, cash=uses_cash(), thirds=model_variants.scaled())


def private_inputs(ctx: dict, cash: bool = False) -> tuple[np.ndarray, pd.Series]:
    cibor = ctx["rates"]["cibor_md"] if cash else None
    returns = portfolio.private_asset_returns(ctx["unhedged"], ctx["rates"]["usd_dkk"], cibor)
    hist = returns.to_numpy(dtype=float)
    if np.isnan(hist).any():
        raise ValueError("NaN in private investor returns")
    return hist, portfolio.private_equity_weight()


def private_runs(band: float = portfolio.PRIVATE_BAND, tilted=TILTED):
    yield "A2", 0.0, STRATEGIES["A2"]
    for strategy in tilted:
        yield strategy, band, STRATEGIES[strategy]


def run_private(ctx: dict, band: float = portfolio.PRIVATE_BAND, tilted=TILTED) -> pd.DataFrame:
    indices = ctx["indices"]
    n_paths, n_months = indices.shape
    months = np.arange(n_months)
    hist, e2 = private_inputs(ctx, uses_cash())
    frames = []
    for (rebal_freq, every), (strategy, delta_max, source) in product(REBALANCING.items(), list(private_runs(band, tilted))):
        table = state_weights(e2, ctx["ages"], delta_max)
        sim = portfolio.simulate_paths(hist, indices, table["weights"], ctx["states"][source],
                                       ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
        achieved = table["achieved"][months, sim["held_states"]]
        capped = table["capped"][months, sim["held_states"]]
        metrics = simulate_strategies.path_metrics(sim["monthly_returns"], ctx["cibor_paths"], sim["turnover"],
                                              sim["end_value"], achieved, capped, sim["tax_paid"],
                                              sim["pal_credit_unused"])
        frames.append(pd.DataFrame({
            "path_id": np.arange(n_paths, dtype=np.int32), "strategy": strategy, "delta_max": delta_max,
            "rebal_freq": rebal_freq, **PRIVATE_GRID, **metrics,
        }))
    runs = pd.concat(frames, ignore_index=True)
    for col in ("strategy", "rebal_freq", "split", "alternatives"):
        runs[col] = runs[col].astype("category")
    runs["months_to_retirement_at_worst"] = runs["months_to_retirement_at_worst"].astype(np.int32)
    return runs


def base_strategy_a(ctx: dict) -> np.ndarray:
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    table = portfolio.tilt_state_weights(glidepath, ctx["ages"], 0.0)
    sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], ctx["states"]["A"], ctx["contributions"],
                                   rebalance_every=REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
    return sim["end_value"]


def check_paths_match(ctx: dict, runs: pd.DataFrame) -> None:
    stored = runs[(runs["strategy"] == "A") & (runs["rebal_freq"] == BASE["rebal_freq"])
                  & (runs["split"] == BASE["split"]) & (runs["hedge"] == BASE["hedge"])
                  & (runs["alternatives"] == BASE["alternatives"])].set_index("path_id")["terminal_wealth"]
    expected = np.arange(len(ctx["indices"]))
    if not np.array_equal(np.sort(stored.index.to_numpy()), expected):
        raise AssertionError("gate: path ids differ from the simulation")
    if not np.array_equal(stored.loc[expected].to_numpy(), base_strategy_a(ctx)):
        raise AssertionError("gate: the paths differ from the simulation (Strategy A terminal wealth does not match)")


def output_path(wage_growth: float = WAGE_GROWTH) -> Path:
    return simulate_strategies.out_dir() / f"{RUNS_PRIVATE}{simulate_strategies.wage_suffix(wage_growth)}.parquet"


def main(n_paths: int = simulate_strategies.N_PATHS, wage_growth: float = WAGE_GROWTH) -> None:
    start = time.perf_counter()
    ctx = simulate_strategies.setup(n_paths, wage_growth=wage_growth)
    phase7, _ = simulate_strategies.output_paths(wage_growth)
    check_paths_match(ctx, pd.read_parquet(phase7))
    runs = run_private(ctx)
    out = output_path(wage_growth)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_variants.tag(runs).to_parquet(out, index=False)
    elapsed = time.perf_counter() - start
    print(f"{n_paths} paths, {len(runs):,} runs: {elapsed:.1f} s")
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-paths", type=int, default=simulate_strategies.N_PATHS)
    parser.add_argument("--wage-growth", type=float, default=WAGE_GROWTH)
    args = parser.parse_args(model_variants.parse_cli())
    main(args.n_paths, args.wage_growth)
