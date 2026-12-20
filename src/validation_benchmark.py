"""The benchmark against Sampension's reported returns, 2021-2026, by age (tab:validation, tab:validation_ages).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import data, portfolio

ROOT = Path(__file__).resolve().parent.parent
REPORTED = ROOT / "data" / "raw" / "sampension" / "sampension_reported_returns.csv"
OUTPUT = ROOT / "results" / "validation" / "sampension" / "phase2_multiyear.csv"

HEDGE_RATIOS = (1.0, 0.75, 0.5, 0.0)
HEDGED_EQUITY = ("GDDUWI", "GDUEEGF")
HIGH_YIELD = "LG30TRUU"


PARTLY_HEDGED = (*HEDGED_EQUITY, HIGH_YIELD)


HEDGED_ALTERNATIVES = ("NMX30UT", "RUGL")
VALIDATION_AGES_RECENT = (25, 51, 55, 60, 65, 66)
RECENT_YEARS = (2025, 2026)
PERIOD_MONTHS = {"calendar": 12, "ytd_jan_aug": 8}


def reported_cases(path: Path = REPORTED) -> pd.DataFrame:
    df = pd.read_csv(path)
    unknown = set(df["period"]) - set(PERIOD_MONTHS)
    if unknown:
        raise ValueError(f"{path.name}: unknown period(s) {sorted(unknown)}")
    recent = df["year"].isin(RECENT_YEARS)
    df = df[~recent | df["age"].isin(VALIDATION_AGES_RECENT)]
    return df[["year", "period", "age", "return_pct"]].reset_index(drop=True)


def hedge_ratio_returns(hedged: pd.DataFrame, unhedged: pd.DataFrame, usd_dkk: pd.Series,
                        ratio: float, tickers=PARTLY_HEDGED) -> pd.DataFrame:
    out = hedged.copy()
    if ratio == 1.0:
        return out
    fx = usd_dkk.pct_change().reindex(hedged.index)
    if fx.isna().any():
        raise ValueError("hedge_ratio_returns: no previous month-end USD/DKK for every month")
    for t in tickers:
        dkk = (1 + unhedged[t]) * (1 + fx) - 1
        out[t] = ratio * hedged[t] + (1 - ratio) * dkk
    return out


def run(cases: pd.DataFrame | None = None, ratios=HEDGE_RATIOS, tickers=PARTLY_HEDGED) -> pd.DataFrame:
    cases = reported_cases() if cases is None else cases
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    glidepath = data.load_model_glidepath()
    rows = []
    for ratio in ratios:
        returns = hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], ratio, tickers)
        for case in cases.itertuples(index=False):
            months = PERIOD_MONTHS[case.period]
            result = portfolio.simulate_strategy_a(case.age, case.year, returns=returns, rates=rates,
                                                   glidepath=glidepath, months=months)
            model = result["annual_return"] * 100
            rows.append({
                "year": case.year, "period": case.period,
                "months": f"{case.year}-01 to {case.year}-{months:02d}", "age": case.age,
                "hedge_ratio": ratio, "model_return_pct": model, "reported_return_pct": case.return_pct,
                "difference_pp": model - case.return_pct,
            })
    out = pd.DataFrame(rows)
    if out["model_return_pct"].isna().any():
        raise ValueError("validation: NaN model return (missing USD/DKK for a month?)")
    return out


def compact_table(results: pd.DataFrame) -> pd.DataFrame:
    diff = results.pivot_table(index=["year", "age"], columns="hedge_ratio", values="difference_pp")
    diff = diff[sorted(diff.columns, reverse=True)]
    diff.columns = [f"diff {h:.0%}" for h in diff.columns]
    reported = results.groupby(["year", "age"])["reported_return_pct"].first().rename("reported")
    table = pd.concat([reported, diff], axis=1)
    mad = table.drop(columns="reported").abs().mean()
    table.loc[("Mean |diff|", ""), :] = [np.nan, *mad]
    return table


def main() -> pd.DataFrame:
    results = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False, float_format="%.6f", lineterminator="\n")
    return results


if __name__ == "__main__":
    table = compact_table(main())
    print(table.to_string(float_format=lambda v: f"{v:+.2f}", na_rep=""))
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}")
