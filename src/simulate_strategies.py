"""Simulates the strategies on the 5,000 bootstrapped working lives (section 6.1.2).

The saver contributes from age 25 to 67; wealth is after PAL tax and in real 2024 DKK. Also runs the settings
used in the robustness tests (band, rebalancing, bond split, hedge ratio and smoothed alternatives).

    python -m src.simulate_strategies
"""

from __future__ import annotations

import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src import bootstrap, data, portfolio, model_variants
from src.validation_benchmark import PARTLY_HEDGED, hedge_ratio_returns
from src.validation_smoothed_alternatives import smoothed_returns

ROOT = Path(__file__).resolve().parent.parent
RUNS = "runs"
SAMPLE = "sample_paths"

N_PATHS = 5000
SEED = 20261001
START_AGE = 25
WAGE_GROWTH = 0.01
SAMPLE_PATHS = 20

DELTA_MAX = (0.025, 0.05, 0.10, 0.20, 0.30)
INSTITUTIONAL_MAX = 0.10
REBALANCING = {"monthly": 1, "annual": 12}
SPLITS = {"30/70": 0.3, "50/50": 0.5, "70/30": 0.7}
HEDGES = (1.0, 0.75)
ALTERNATIVES = ("listed", "smoothed")


BASE = {"delta_max": 0.05, "rebal_freq": "monthly", "split": "50/50", "hedge": 0.75, "alternatives": "listed"}


TILTED = ("B", "C")

FINAL_YEARS_MONTHS = 240
WINDOW = 12


def split_glidepath(glidepath: pd.DataFrame, leatreu_share: float) -> pd.DataFrame:
    """The benchmark with the government and mortgage bonds split between the two indices (50/50 in the base case)."""
    out = glidepath.copy()
    g = glidepath[list(portfolio.GOVT_TICKERS)].sum(axis=1)
    out["LEATTREU"] = leatreu_share * g
    out["NYKRINDX"] = (1 - leatreu_share) * g
    return out


def asset_returns(hedge: float, alternatives: str, hedged: pd.DataFrame, unhedged: pd.DataFrame,
                  rates: pd.DataFrame, columns, hedged_tickers=PARTLY_HEDGED) -> np.ndarray:
    """Monthly index returns in DKK, hedged at the given ratio, with the loan's CIBOR rate."""
    returns = hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], hedge, hedged_tickers)
    if alternatives == "smoothed":
        returns = smoothed_returns(returns, min_periods=1)
    returns = returns.assign(**{data.LOAN_TICKER: rates.loc[returns.index, "cibor_md"]})
    out = returns[list(columns)].to_numpy(dtype=float)
    if np.isnan(out).any():
        raise ValueError(f"NaN in asset returns for hedge {hedge}, alternatives {alternatives}")
    return out


def path_metrics(monthly: np.ndarray, cibor: np.ndarray, turnover: np.ndarray, end_value: np.ndarray,
                 achieved: np.ndarray, capped: np.ndarray, tax_paid: np.ndarray | None = None,
                 credit_unused: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The measures of each path: wealth at retirement, annual return, volatility, Sharpe ratio, drawdowns and trading
    volume (tab:measures)."""
    n_months = monthly.shape[1]
    years = n_months / 12
    log_index = np.concatenate([np.zeros((len(monthly), 1)), np.cumsum(np.log1p(monthly), axis=1)], axis=1)
    index = np.exp(log_index)
    drawdown = index / np.maximum.accumulate(index, axis=1) - 1
    ann_vol = monthly.std(axis=1, ddof=1) * np.sqrt(12)

    starts = np.arange(n_months - FINAL_YEARS_MONTHS, n_months - WINDOW + 1)
    window_returns = np.exp(log_index[:, starts + WINDOW] - log_index[:, starts]) - 1
    worst = window_returns.argmin(axis=1)
    return {
        "terminal_wealth": end_value,
        "ann_return": np.exp(log_index[:, -1] / years) - 1,
        "ann_vol": ann_vol,
        "sharpe_gross": 12 * (monthly - cibor).mean(axis=1) / ((monthly - cibor).std(axis=1, ddof=1) * np.sqrt(12)),
        "max_drawdown": drawdown.min(axis=1),
        "avg_annual_turnover": turnover.sum(axis=1) / years,
        "worst_12m_drawdown_final20y": window_returns[np.arange(len(monthly)), worst],
        "months_to_retirement_at_worst": n_months - (starts[worst] + WINDOW),
        "achieved_delta_mean": np.abs(achieved).mean(axis=1),
        "share_capped": capped.mean(axis=1),
        **({} if tax_paid is None else {"pal_tax_paid": tax_paid}),
        **({} if credit_unused is None else {"pal_credit_unused": credit_unused}),
    }


def strategy_runs(states_by_strategy: dict[str, np.ndarray], tilted=TILTED):
    """The runs at one setting: the benchmark and each tilting strategy at each band."""
    yield "A", 0.0, states_by_strategy["A"]
    for strategy in tilted:
        for delta_max in DELTA_MAX:
            yield strategy, delta_max, states_by_strategy[strategy]


def contribution_path(contributions: pd.DataFrame, ages, wage_growth: float = WAGE_GROWTH) -> np.ndarray:
    """The saver's monthly contribution at each age, grown by real wage growth (section 4.3)."""
    ages = np.asarray(ages)
    base = contributions.loc[ages, "pension_pr_maaned"].to_numpy(dtype=float)
    return base * (1 + wage_growth) ** (ages - START_AGE)


def setup(n_paths: int, seed: int | None = None, wage_growth: float = WAGE_GROWTH) -> dict:
    """Everything the runs share: the 5,000 simulated paths, the saver's ages, the contributions and the tilt states
    of each strategy."""
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    glidepath = data.load_model_glidepath()
    contributions = data.load_pensionsbidrag()
    labels = portfolio.load_labels()

    seed = (model_variants.bootstrap_seed() or SEED) if seed is None else seed
    indices = bootstrap.sample_month_indices(len(hedged), n_paths=n_paths, seed=seed,
                                             block_length=model_variants.block_length() or bootstrap.BLOCK_LENGTH)
    n_months = indices.shape[1]
    ages = START_AGE + np.arange(n_months) // 12
    series = bootstrap.calendar_month_series(hedged, rates, labels, **portfolio.rule_inputs())
    hist_states = {
        "A": np.full(len(hedged), portfolio.NO_TILT),
        "B": portfolio.tilt_states(portfolio.strategy_b_deltas(series["signal_b"], 1.0)),
        "C": portfolio.c_states(series["signal_c"], series),
    }
    return {
        "hedged": hedged, "unhedged": unhedged, "rates": rates, "glidepath": glidepath,
        "indices": indices, "ages": ages, "series": series,
        "contributions": contribution_path(contributions, ages, wage_growth),
        "states": {k: v[indices] for k, v in hist_states.items()},
        "cibor_paths": series["cibor_md"][indices],


        "inflation": data.load_cpi_dk().reindex(hedged.index)["inflation_dk"].to_numpy(dtype=float),
    }


def run_grid(ctx: dict, tilted=TILTED) -> pd.DataFrame:
    """Simulate every strategy on every path and return one row of measures per path and strategy."""
    indices, ages = ctx["indices"], ctx["ages"]
    n_paths = len(indices)
    columns = ctx["glidepath"].columns
    tables = {
        split: {d: portfolio.tilt_state_weights(split_glidepath(ctx["glidepath"], share), ages, d)
                for d in (0.0, *DELTA_MAX)}
        for split, share in SPLITS.items()
    }
    frames = []
    for hedge, alternatives in product(HEDGES, ALTERNATIVES):
        hist = asset_returns(hedge, alternatives, ctx["hedged"], ctx["unhedged"], ctx["rates"], columns)
        for split in SPLITS:
            for (rebal_freq, every), (strategy, delta_max, states) in product(
                REBALANCING.items(), list(strategy_runs(ctx["states"], tilted))
            ):
                table = tables[split][delta_max]
                sim = portfolio.simulate_paths(hist, indices, table["weights"], states,
                                               ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
                months = np.arange(indices.shape[1])
                achieved = table["achieved"][months, sim["held_states"]]
                capped = table["capped"][months, sim["held_states"]]
                metrics = path_metrics(sim["monthly_returns"], ctx["cibor_paths"], sim["turnover"],
                                       sim["end_value"], achieved, capped, sim["tax_paid"], sim["pal_credit_unused"])
                frames.append(pd.DataFrame({
                    "path_id": np.arange(n_paths, dtype=np.int32), "strategy": strategy,
                    "delta_max": delta_max, "rebal_freq": rebal_freq, "split": split, "hedge": hedge,
                    "alternatives": alternatives, **metrics,
                }))
    runs = pd.concat(frames, ignore_index=True)
    for col in ("strategy", "rebal_freq", "split", "alternatives"):
        runs[col] = runs[col].astype("category")
    runs["months_to_retirement_at_worst"] = runs["months_to_retirement_at_worst"].astype(np.int32)
    institutional = runs["delta_max"] <= INSTITUTIONAL_MAX

    if portfolio.risk_tilt() is None and (runs.loc[institutional, "share_capped"] != 0).any():
        raise AssertionError("gate: the tilt is capped at a delta_max of 10pp or less")
    return runs


def median_paths(runs: pd.DataFrame, n: int = SAMPLE_PATHS) -> np.ndarray:
    base = runs[(runs["strategy"] == "A") & (runs["rebal_freq"] == BASE["rebal_freq"])
                & (runs["split"] == BASE["split"]) & (runs["hedge"] == BASE["hedge"])
                & (runs["alternatives"] == BASE["alternatives"])].set_index("path_id")["terminal_wealth"]
    distance = (base - base.median()).abs().sort_values(kind="stable")
    return np.sort(distance.index[:n].to_numpy())


def sample_paths(ctx: dict, path_ids: np.ndarray) -> pd.DataFrame:
    glidepath = split_glidepath(ctx["glidepath"], SPLITS[BASE["split"]])
    columns = glidepath.columns
    hist = asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"], ctx["rates"],
                         columns)
    indices = ctx["indices"][path_ids]
    n_months = indices.shape[1]
    months = np.arange(n_months)
    equity = [columns.get_loc(t) for t in portfolio.EQUITY_TICKERS]
    benchmark_equity = glidepath.loc[ctx["ages"], list(portfolio.EQUITY_TICKERS)].sum(axis=1).to_numpy()
    dates = ctx["hedged"].index
    series = ctx["series"]
    frames = []
    for (rebal_freq, every), (strategy, delta_max, states) in product(
        REBALANCING.items(), list(strategy_runs(ctx["states"]))
    ):
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)
        sim = portfolio.simulate_paths(hist, indices, table["weights"], states[path_ids], ctx["contributions"],
                                       rebalance_every=every, record=True, **portfolio.tax_inputs(ctx))
        held = sim["held_states"]
        requested = portfolio.STATE_SIGN[held] * delta_max
        for p, path_id in enumerate(path_ids):
            frames.append(pd.DataFrame({
                "path_id": np.int32(path_id), "strategy": strategy, "delta_max": delta_max,
                "rebal_freq": rebal_freq, "month": months.astype(np.int16), "age": ctx["ages"].astype(np.int16),
                "calendar_month": dates[indices[p]],
                "wealth": sim["wealth"][p], "monthly_return": sim["monthly_returns"][p],
                "pretax_return": sim["pretax_returns"][p], "pal_tax": sim["tax"][p],
                "equity_weight": sim["weights"][p][:, equity].sum(axis=1),
                "benchmark_equity_weight": benchmark_equity,
                "regime": series["label"][indices[p]], "signal_label": series["signal_c"][indices[p]],
                "delta_requested": requested[p], "delta_achieved": table["achieved"][months, held[p]],
                "turnover": sim["turnover"][p],
            }))
    out = pd.concat(frames, ignore_index=True)
    for col in ("strategy", "rebal_freq"):
        out[col] = out[col].astype("category")
    return out


def out_dir() -> Path:
    return model_variants.subdir("simulation")


def wage_suffix(wage_growth: float = WAGE_GROWTH) -> str:
    return "" if wage_growth == WAGE_GROWTH else f"_wage{wage_growth * 100:g}"


def output_paths(wage_growth: float = WAGE_GROWTH) -> tuple[Path, Path]:
    suffix = wage_suffix(wage_growth)
    return out_dir() / f"{RUNS}{suffix}.parquet", out_dir() / f"{SAMPLE}{suffix}.parquet"


def main(n_paths: int = N_PATHS, wage_growth: float = WAGE_GROWTH) -> None:
    """Simulate the strategies for the regime model given on the command line and write the results."""
    start = time.perf_counter()
    ctx = setup(n_paths, wage_growth=wage_growth)
    runs = run_grid(ctx)
    samples = sample_paths(ctx, median_paths(runs))
    out_dir().mkdir(parents=True, exist_ok=True)
    runs_path, sample_path = output_paths(wage_growth)
    model_variants.tag(runs).to_parquet(runs_path, index=False)
    model_variants.tag(samples).to_parquet(sample_path, index=False)
    elapsed = time.perf_counter() - start
    print(f"{n_paths} paths, {len(runs):,} runs: {elapsed:.1f} s")
    for path in (runs_path, sample_path):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-paths", type=int, default=N_PATHS)
    parser.add_argument("--wage-growth", type=float, default=WAGE_GROWTH)
    args = parser.parse_args(model_variants.parse_cli())
    main(args.n_paths, args.wage_growth)
