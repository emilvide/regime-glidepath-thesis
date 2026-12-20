"""The validation with the listed alternatives smoothed by their trailing 12-month average.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, portfolio
from src.validation_benchmark import PERIOD_MONTHS, ROOT, reported_cases

OUTPUT = ROOT / "results" / "validation" / "sampension" / "phase2_multiyear_smoothed.csv"

SMOOTHING_MONTHS = 12
ALT_TICKERS = portfolio.ALT_TICKERS
ALT_YEARS = range(2021, 2026)


def smoothed_returns(returns: pd.DataFrame, window: int = SMOOTHING_MONTHS,
                     min_periods: int | None = None) -> pd.DataFrame:
    out = returns.copy()
    out[list(ALT_TICKERS)] = returns[list(ALT_TICKERS)].rolling(window, min_periods=min_periods).mean()
    return out


def run_variant(returns: pd.DataFrame, rates: pd.DataFrame, glidepath: pd.DataFrame,
                cases: pd.DataFrame) -> pd.Series:
    model = []
    for case in cases.itertuples(index=False):
        result = portfolio.simulate_strategy_a(case.age, case.year, returns=returns, rates=rates,
                                               glidepath=glidepath, months=PERIOD_MONTHS[case.period])
        model.append(result["annual_return"] * 100)
    out = pd.Series(model, index=cases.index)
    if out.isna().any():
        raise ValueError("validation: NaN model return")
    return out


def alternatives_annual(returns: pd.DataFrame, years=ALT_YEARS) -> pd.Series:
    ew = returns[list(ALT_TICKERS)].mean(axis=1)
    annual = (1 + ew).groupby(ew.index.year).prod() - 1
    return annual.loc[list(years)] * 100


def run() -> pd.DataFrame:
    cases = reported_cases()
    hedged, rates = data.load_returns_hedged(), data.load_rates()
    glidepath = data.load_model_glidepath()
    smoothed = smoothed_returns(hedged)

    out = cases.rename(columns={"return_pct": "reported_return_pct"})
    out["hedge_ratio"] = 1.0
    out["model_unsmoothed_pct"] = run_variant(hedged, rates, glidepath, cases)
    out["model_smoothed_pct"] = run_variant(smoothed, rates, glidepath, cases)
    out["diff_unsmoothed_pp"] = out["model_unsmoothed_pct"] - out["reported_return_pct"]
    out["diff_smoothed_pp"] = out["model_smoothed_pct"] - out["reported_return_pct"]

    alt = pd.DataFrame({"alt_ew_unsmoothed_pct": alternatives_annual(hedged),
                        "alt_ew_smoothed_pct": alternatives_annual(smoothed)})
    calendar = out["period"] == "calendar"
    for col in alt.columns:
        out[col] = np.where(calendar, out["year"].map(alt[col]), np.nan)
    return out


def comparison_table(results: pd.DataFrame) -> pd.DataFrame:
    table = results.set_index(["year", "age"])[
        ["reported_return_pct", "diff_unsmoothed_pp", "diff_smoothed_pp"]]
    table.columns = ["reported", "diff unsmoothed", "diff smoothed"]
    mad = table.drop(columns="reported").abs().mean()
    table.loc[("Mean |diff|", ""), :] = [np.nan, *mad]
    return table


def main() -> pd.DataFrame:
    results = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False, float_format="%.6f", lineterminator="\n")
    return results


if __name__ == "__main__":
    print(comparison_table(main()).to_string(float_format=lambda v: f"{v:+.2f}", na_rep=""))
