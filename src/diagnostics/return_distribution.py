"""Distribution of monthly returns and of wealth at retirement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import data, model_variants
from src.diagnostics import significance_historical_path as sig

ROOT = model_variants.ROOT
OUT = ROOT / "results" / "diagnostics" / "return_distribution" / "tables"
TRIAL = ROOT / "thesis" / "figures_test"
HEAD = "% (src/diagnostics/return_distribution.py): not referenced by the LaTeX files."
SIG = ROOT / "results" / "diagnostics" / "significance" / "tables"
WEALTH_SOURCE = ROOT / "results" / "diagnostics" / "path_summary" / "tables" / "band_5pp.csv"
NORMAL_3SD = float(stats.norm.cdf(-3))


def write(table: pd.DataFrame, path, notes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=False, float_format="%.6f")
    print(path.relative_to(ROOT).as_posix(), len(table), "rows")


def spx_excess_monthly() -> pd.Series:
    tr = data.load_training_spx_total_return()
    daily = pd.DataFrame({"r": tr["spx_tr_ret"], "rf": tr["spx_tr_ret"] - tr["spx_tr_excess_ret"]}).dropna()
    m = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    return (m["r"] - m["rf"]).rename("spx_excess")


def moments(x: pd.Series, series: str, period: str) -> dict:
    x = x.dropna()
    mu, sd = x.mean(), x.std(ddof=1)
    return {"series": series, "period": period, "months": len(x),
            "mean_pct_annual": 100 * 12 * mu, "volatility_pct_annual": 100 * np.sqrt(12) * sd,
            "skewness": stats.skew(x, bias=False), "excess_kurtosis": stats.kurtosis(x, fisher=True, bias=False),
            "worst_month_pct": 100 * x.min(), "worst_month": str(x.idxmin()),
            "share_below_minus10_pct": 100 * float((x < -0.10).mean()),
            "share_below_mean_minus_3sd_pct": 100 * float((x < mu - 3 * sd).mean()),
            "normal_share_below_mean_minus_3sd_pct": 100 * NORMAL_3SD,
            "months_below_mean_minus_3sd": int((x < mu - 3 * sd).sum())}


def return_moments() -> pd.DataFrame:
    spx = spx_excess_monthly()
    hist = pd.read_csv(SIG / "returns.csv", comment="#")
    hist.index = pd.PeriodIndex(hist["month"], freq="M")
    rows = [moments(spx.loc["1970-01":"2026-08"], "S&P 500 excess return", "1970-01 to 2026-08"),
            moments(spx.loc["2000-10":"2026-08"], "S&P 500 excess return", "2000-10 to 2026-08"),
            moments(hist["A"], "Benchmark (A), historical path", "2000-10 to 2026-08"),
            moments(hist["C"], "Consensus (C), historical path", "2000-10 to 2026-08")]
    out = pd.DataFrame(rows)
    for col in ("share_below_mean_minus_3sd_pct", "normal_share_below_mean_minus_3sd_pct", "months_below_mean_minus_3sd"):
        out.loc[~out["series"].str.startswith("S&P"), col] = np.nan
    return out


def return_table(t: pd.DataFrame) -> None:
    labels = ["S\\&P 500 excess return, 1970--2026", "S\\&P 500 excess return, 2000--2026",
              "Benchmark, historical path, 2000--2026", "Consensus, historical path, 2000--2026"]
    cols = [("mean_pct_annual", 1), ("volatility_pct_annual", 1), ("skewness", 2), ("excess_kurtosis", 2),
            ("worst_month_pct", 1), ("share_below_minus10_pct", 1)]
    body = []
    for label, (_, r) in zip(labels, t.iterrows()):
        body.append(f"    {label} & " + " & ".join(rf"\num{{{r[c]:.{d}f}}}" for c, d in cols) + r" \\")
    two = lambda a, b: rf"\sphead{{\begin{{tabular}}[b]{{@{{}}r@{{}}}}{a}\\{b}\end{{tabular}}}}"
    heads = [two("Mean,", r"\% a year"), two("Volatility,", r"\% a year"), r"\sphead{Skewness}",
             two("Excess", "kurtosis"), two("Worst", r"month, \%"), two(r"Months", r"below $-10\%$, \%")]
    tex = [HEAD, r"\begin{table}[htbp]", r"  \centering",
           r"  \caption{Distribution of monthly returns: the S\&P 500, the benchmark and Consensus, "
           r"1970--2026 and 2000--2026}",
           r"  \label{tab:return_distribution}", r"  \small", r"  \sptablestyle", r"  \setlength{\tabcolsep}{3pt}",
           r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}Xrrrrrr@{}}", r"    \sptoprule",
           "    & " + " & ".join(heads) + r" \\", r"    \spmidrule", *body, r"    \bottomrule", r"  \end{tabularx}",
           r"  \exhibitnote{Note: S\&P 500: total return in excess of the three-month T-bill, from January 1970 "
           r"and from October 2000, both to August 2026. Benchmark and Consensus: monthly returns on the historical "
           r"path of a saver aged 41 in October 2000, $\pm5$pp band, after PAL tax and net of 10 basis points of "
           r"trading costs. Mean and volatility annualised; skewness and kurtosis of monthly returns, a normal "
           r"distribution has 0 for both. Source: Bloomberg; FRED; our calculations.}",
           r"\end{table}"]
    (TRIAL / "tab_4_return_distribution_trial.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    shown = pd.DataFrame({"row": [l.replace("\\&", "&").replace("--", "-") for l in labels],
                          **{c: t[c].round(d).to_numpy() for c, d in cols}})
    shown.to_csv(TRIAL / "tab_4_return_distribution_trial.csv", index=False)
    sig.preview(shown, TRIAL / "tab_4_return_distribution_trial.png", "tab_4_return_distribution_trial (preview)")
    print("thesis/figures_test/tab_4_return_distribution_trial.tex")


def wealth_check() -> pd.DataFrame:
    stored = pd.read_csv(SIG / "wealth_distribution.csv", comment="#").set_index("strategy")
    paths = pd.read_csv(WEALTH_SOURCE)
    rows = []
    for s in "ABCD":
        w = paths[f"{s}_wealth_m"]
        mine = {"mean": w.mean(), "p5": np.percentile(w, 5), "median": w.median(), "p95": np.percentile(w, 95),
                "skewness": stats.skew(w, bias=False)}
        for k, v in mine.items():
            rows.append({"strategy": s, "measure": k, "stored": stored.loc[s, k], "from_band_5pp": v,
                         "abs_difference": abs(stored.loc[s, k] - v)})
    out = pd.DataFrame(rows)
    if out["abs_difference"].max() > 1e-6:
        raise AssertionError("wealth_distribution.csv does not match band_5pp.csv")
    return out


def wealth_rows_table() -> pd.DataFrame:
    stored = pd.read_csv(SIG / "wealth_distribution.csv", comment="#").set_index("strategy")
    a, c = stored.loc["A"], stored.loc["C"]
    rows = [("Median", "median"), ("5th percentile", "p5"), ("95th percentile", "p95"), ("Skewness", "skewness")]
    body, shown = [], []
    for label, k in rows:
        diff = c[k] - a[k]
        sign = lambda x, d: rf"\num{{{x:+.{d}f}}}" if round(x, d) != 0 else rf"\num{{{0:.{d}f}}}"
        pct = "" if k == "skewness" else sign(100 * diff / a[k], 1)
        body.append(rf"    {label} & \num{{{a[k]:.2f}}} & \num{{{c[k]:.2f}}} & {sign(diff, 2)} & {pct} \\")
        shown.append({"row": label, "Benchmark": round(a[k], 2), "Consensus": round(c[k], 2),
                      "Difference DKKm": round(diff, 2),
                      "Difference %": "" if k == "skewness" else round(100 * diff / a[k], 1)})
    tex = [HEAD, "% Extra rows for tab:wealth (Benchmark, Consensus, difference in DKKm and %), shown here as a table.",
           r"\begin{table}[htbp]", r"  \centering",
           r"  \caption{Wealth at 67 in DKKm, further rows: median, percentiles and skewness, "
           r"5,000 simulated paths from 2000--2026 returns}",
           r"  \label{tab:wealth_distribution_rows}", r"  \small", r"  \sptablestyle",
           r"  \begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X*{4}{R{20mm}}@{}}", r"    \sptoprule",
           r"    & & & \multicolumn{2}{c}{\sphead{Difference}} \\", r"    \cmidrule(l){4-5}",
           r"    & \sphead{Benchmark} & \sphead{Consensus} & \sphead{DKKm} & \sphead{\%} \\", r"    \spmidrule",
           *body, r"    \bottomrule", r"  \end{tabularx}",
           r"  \exhibitnote{Note: $\pm5$pp band, after PAL tax and net of 10 basis points of trading costs; real "
           r"2024 DKK; skewness has no unit and its difference is in units. Source: our calculations.}",
           r"\end{table}"]
    (TRIAL / "tab_6_wealth_distribution_rows_trial.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    df = pd.DataFrame(shown)
    df.to_csv(TRIAL / "tab_6_wealth_distribution_rows_trial.csv", index=False)
    sig.preview(df, TRIAL / "tab_6_wealth_distribution_rows_trial.png", "tab_6_wealth_distribution_rows_trial (preview)")
    print("thesis/figures_test/tab_6_wealth_distribution_rows_trial.tex")
    return df


def main() -> None:
    t = return_moments()
    write(t, OUT / "return_moments.csv",
          ["(src/diagnostics/return_distribution.py): moments of monthly returns.",
           "S&P 500: total return in excess of the 3-month T-bill (training_daily_spx_total_return.csv, spx_tr_ret and "
           "spx_tr_ret - spx_tr_excess_ret compounded monthly, R - Rf). A and C: the historical path of "
           "src/diagnostics/significance_historical_path.py (saver aged 41 in 2000-10, 5pp band, after PAL tax, net of 10bp), read from "
           "results/diagnostics/significance/tables/returns.csv; total returns.",
           "Mean and volatility annualised (12 x mean, sqrt(12) x sd), %; skewness adjusted Fisher-Pearson; excess "
           "kurtosis bias-corrected; shares in % of months; normal_share_below_mean_minus_3sd_pct = Phi(-3)."])
    return_table(t)
    w = wealth_check()
    write(w, OUT / "wealth_check.csv",
          ["(src/diagnostics/return_distribution.py): the stored wealth at 67, "
           "results/diagnostics/significance/tables/wealth_distribution.csv, checked against its source "
           "results/diagnostics/path_summary/tables/band_5pp.csv (5,000 paths, m 2024 DKK, after PAL tax, net of "
           "10bp, 5pp band). Every difference is below 1e-6."])
    wealth_rows_table()
    print(t.drop(columns=["worst_month"]).round(3).to_string())


if __name__ == "__main__":
    main()
