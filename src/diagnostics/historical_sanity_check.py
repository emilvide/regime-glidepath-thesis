"""Check of the benchmark, momentum and Consensus on the historical window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import bootstrap, data, placebo_reorderings, portfolio, simulate_strategies, model_variants
from src.validation_benchmark import hedge_ratio_returns

START_AGE = 50
DELTA_MAX = 0.05
CALENDAR_YEARS = (2008, 2022)


def out_path():
    return model_variants.subdir("diagnostics") / "strategy_sanity.csv"


def metrics(monthly_returns: pd.Series, turnover: np.ndarray) -> dict:
    index = (1 + monthly_returns).cumprod()
    drawdown = index / np.maximum.accumulate(np.concatenate([[1.0], index.to_numpy()]))[1:] - 1
    years = len(monthly_returns) / 12
    row = {
        "ann_return": index.iloc[-1] ** (1 / years) - 1,
        "ann_vol": monthly_returns.std(ddof=1) * np.sqrt(12),
        "max_drawdown": drawdown.min(),
        "avg_annual_turnover": turnover.sum() / years,
    }
    for year in CALENDAR_YEARS:
        row[f"return_{year}"] = (1 + monthly_returns[monthly_returns.index.year == year]).prod() - 1
    return row


def destination_path(returns: pd.DataFrame, cibor: np.ndarray, ages, labels: pd.Series,
                     glidepath: pd.DataFrame, signal_returns: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    signal_returns = returns if signal_returns is None else signal_returns
    series = bootstrap.calendar_month_series(signal_returns, data.load_rates(), labels, **portfolio.rule_inputs())
    states = portfolio.c_states(series["signal_c"], series)
    table = portfolio.tilt_state_weights(glidepath, ages, DELTA_MAX)
    hist = returns.assign(**{portfolio.LOAN_TICKER: cibor})[list(glidepath.columns)].to_numpy(dtype=float)
    sim = portfolio.simulate_paths(hist, np.arange(len(returns))[None, :], table["weights"], states[None, :],
                                   np.zeros(len(returns)), initial_value=placebo_reorderings.HIST_INITIAL_VALUE,
                                   tax_year_end=portfolio.calendar_year_ends(returns.index))
    return sim["monthly_returns"][0], sim["turnover"][0]


def base_returns() -> pd.DataFrame:
    rates = data.load_rates()
    return hedge_ratio_returns(data.load_returns_hedged(), data.load_returns_unhedged(), rates["usd_dkk"],
                               simulate_strategies.BASE["hedge"])


def no_contributions(glidepath: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"pension_pr_maaned": 0.0}, index=glidepath.index)


def run() -> pd.DataFrame:
    hedged = data.load_returns_hedged()
    returns = base_returns()
    cibor = data.load_rates().loc[returns.index, "cibor_md"].to_numpy()
    glidepath = data.load_model_glidepath()
    ages = np.minimum(START_AGE + np.arange(len(returns)) // 12, glidepath.index.max())
    labels = portfolio.load_labels()

    deltas = {
        "A": np.zeros(len(returns)),
        "B": portfolio.strategy_b_deltas(portfolio.momentum_signals(hedged[portfolio.EQUITY_MOMENTUM_TICKER]), DELTA_MAX),
        "C": portfolio.strategy_c_deltas(portfolio.signal_labels(labels, returns.index), DELTA_MAX),
    }
    rows = {}
    for strategy, d in deltas.items():
        if strategy == "C" and not model_variants.original_rule():
            monthly, turnover = destination_path(returns, cibor, ages, labels, glidepath, hedged)
        else:
            result = portfolio.simulate_path(returns, cibor, ages, d, glidepath, no_contributions(glidepath),
                                             initial_value=placebo_reorderings.HIST_INITIAL_VALUE)
            monthly, turnover = result["monthly_returns"], result["turnover"]
        rows[strategy] = metrics(pd.Series(monthly, index=returns.index), turnover)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "strategy"
    return table


if __name__ == "__main__":
    model_variants.parse_cli()
    table = run()
    out = out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    model_variants.tag(table).to_csv(out, float_format="%.6f")
    shown = table.copy()
    for col in shown.columns:
        shown[col] = shown[col].map(lambda v: f"{v:.2%}" if col != "avg_annual_turnover" else f"{v:.3f}")
    print(shown.to_string())
