"""The validation with Sampension's own returns on its alternatives in place of the listed indices (last column of
tab:validation, tab:validation_ages, tab:alternatives_returns).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, portfolio
from src.validation_benchmark import OUTPUT as MULTIYEAR, ROOT, hedge_ratio_returns, reported_cases
from src.validation_smoothed_alternatives import run_variant

ALTERNATIVES = ROOT / "data" / "raw" / "sampension" / "sampension_alternatives_annual.csv"
OUTPUT = ROOT / "results" / "validation" / "sampension" / "actual_alternatives.csv"
OUTPUT_PROXIES = ROOT / "results" / "validation" / "sampension" / "actual_alternatives_vs_proxies.csv"

HEDGE_RATIO = 0.75
PROXY = {"private_equity": "LPX50TR", "infrastructure": "NMX30UT", "real_estate": "RUGL"}
if set(PROXY.values()) != set(portfolio.ALT_TICKERS):
    raise ValueError("PROXY must map onto portfolio.ALT_TICKERS")


def sampension_alternatives(path=ALTERNATIVES) -> pd.DataFrame:
    df = pd.read_csv(path)
    table = df.pivot(index="year", columns="asset", values="return_pct").rename(columns=PROXY)
    if table.isna().any().any():
        raise ValueError(f"{path.name}: a year without all three alternatives")
    return table[list(PROXY.values())]


def replace_alternatives(returns: pd.DataFrame, annual_pct: pd.DataFrame) -> pd.DataFrame:
    out = returns.copy()
    for year, row in annual_pct.iterrows():
        months = out.index.year == year
        if months.sum() != 12:
            raise ValueError(f"replace_alternatives: {year} is not a full year in the returns")
        for ticker, pct in row.items():
            out.loc[months, ticker] = (1 + pct / 100) ** (1 / 12) - 1
    return out


def proxies_annual(returns: pd.DataFrame, years) -> pd.DataFrame:
    alt = returns[list(PROXY.values())]
    annual = (1 + alt).groupby(alt.index.year).prod() - 1
    return annual.loc[list(years)] * 100


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = reported_cases()
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    glidepath = data.load_model_glidepath()
    base = hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], HEDGE_RATIO)
    actual = sampension_alternatives()
    replaced = replace_alternatives(base, actual)

    out = cases.rename(columns={"return_pct": "reported_return_pct"})
    out["hedge_ratio"] = HEDGE_RATIO
    out["alternatives_replaced"] = out["year"].isin(actual.index) & (out["period"] == "calendar")
    out["model_listed_pct"] = run_variant(base, rates, glidepath, cases)
    out["model_actual_pct"] = run_variant(replaced, rates, glidepath, cases)
    out["diff_listed_pp"] = out["model_listed_pct"] - out["reported_return_pct"]
    out["diff_actual_pp"] = out["model_actual_pct"] - out["reported_return_pct"]
    multi = pd.read_csv(MULTIYEAR)
    multi = multi[np.isclose(multi["hedge_ratio"], HEDGE_RATIO)].set_index(["year", "period", "age"])
    listed = out.set_index(["year", "period", "age"])["model_listed_pct"]
    if not np.allclose(listed, multi.loc[listed.index, "model_return_pct"], rtol=0, atol=1e-5):
        raise AssertionError("gate: the listed-proxy returns differ from phase2_multiyear.csv at 75%")

    proxies = proxies_annual(hedged, actual.index)
    comparison = pd.concat({"sampension": actual, "listed": proxies}, axis=1)
    rows = []
    for asset, ticker in PROXY.items():
        for year in actual.index:
            s, p = comparison.loc[year, ("sampension", ticker)], comparison.loc[year, ("listed", ticker)]
            rows.append({"year": year, "asset": asset, "proxy": ticker, "sampension_pct": s, "listed_pct": p,
                         "listed_minus_sampension_pp": p - s})
    return out, pd.DataFrame(rows)


def by_year(results: pd.DataFrame) -> pd.DataFrame:
    g = results.assign(abs_listed=results["diff_listed_pp"].abs(), abs_actual=results["diff_actual_pp"].abs())
    cols = ["diff_listed_pp", "diff_actual_pp", "abs_listed", "abs_actual"]
    table = g.groupby("year")[cols].mean()
    table["cases"] = g.groupby("year").size()
    table.loc["All"] = [*g[cols].mean(), len(g)]
    return table


def main() -> tuple[pd.DataFrame, pd.DataFrame]:
    results, comparison = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False, float_format="%.6f", lineterminator="\n")
    comparison.to_csv(OUTPUT_PROXIES, index=False, float_format="%.6f", lineterminator="\n")
    return results, comparison


if __name__ == "__main__":
    results, comparison = main()
    fmt = lambda v: f"{v:+.2f}"
    print(comparison.pivot(index="year", columns="asset",
                           values=["sampension_pct", "listed_pct"]).to_string(float_format=fmt))
    print()
    print(results.set_index(["year", "age"])[["reported_return_pct", "diff_listed_pp", "diff_actual_pp"]]
          .to_string(float_format=fmt))
    print()
    print(by_year(results).to_string(float_format=fmt))
    print(f"\nWrote {OUTPUT.relative_to(ROOT)} and {OUTPUT_PROXIES.relative_to(ROOT)}")
