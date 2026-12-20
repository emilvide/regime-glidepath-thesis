"""Appendix table of skewness and excess kurtosis of returns (tab:return_moments).

Daily S&P 500 excess return 1970-2026, and monthly returns of the benchmark portfolio and its indices 2000-2026.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data
from src import thesis_exhibits as te

ROOT = Path(__file__).resolve().parents[1]
MOMENTS = ROOT / "results/diagnostics/return_distribution/tables/return_moments.csv"
OUT = ROOT / "thesis/figures_test"
SHORT = {"GDDUWI": "MSCI World", "GDUEEGF": "MSCI EM", "LEATTREU": "Euro Agg.\\ Treasury", "NYKRINDX": "Nykredit",
         "LGCPTRUU": "Global Agg.\\ Corporate", "LG30TRUU": "Global High Yield", "JPEIGLBL": "EMBI Global",
         "LPX50TR": "LPX50", "NMX30UT": "NMX30", "RUGL": "FTSE EPRA Nareit"}


def main() -> None:
    stored = pd.read_csv(MOMENTS, comment="#").set_index(["series", "period"])
    rows = []

    raw = data.load_training_spx_total_return()
    raw = raw[(raw.index >= "1970-01-01") & (raw.index <= "2026-08-31")]
    spx = raw["spx_tr_excess_ret"].dropna()

    total = (1 + raw["spx_tr_ret"]).resample("ME").prod() - 1
    bill = (1 + (raw["spx_tr_ret"] - raw["spx_tr_excess_ret"])).resample("ME").prod() - 1
    monthly = total - bill
    ref = stored.loc[("S&P 500 excess return", "1970-01 to 2026-08")]
    if len(monthly) != ref["months"] or not np.isclose(monthly.skew(), ref["skewness"], atol=1e-6) \
            or not np.isclose(monthly.kurt(), ref["excess_kurtosis"], atol=1e-6):
        raise AssertionError("monthly S&P 500 moments do not reproduce return_moments.csv")
    rows += [("Regime data", "S\\&P 500, daily", "1970--2026", len(spx), spx.skew(), spx.kurt()),
             ("Regime data", "S\\&P 500, monthly", "1970--2026", len(monthly), monthly.skew(), monthly.kurt())]

    bench = stored.loc[("Benchmark (A), historical path", "2000-10 to 2026-08")]
    rows.append(("Portfolio", "Benchmark", "2000--2026", int(bench["months"]), bench["skewness"],
                 bench["excess_kurtosis"]))

    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    inst = te.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], te.run_experiment.BASE["hedge"])
    if len(inst) != 311:
        raise AssertionError("expected 311 months")
    tab44 = pd.read_csv(te.DATA_DIR / "tab_4_4_indices.csv")
    tab44 = tab44.dropna(subset=["column"]).set_index("column")
    for column, name in SHORT.items():
        r = inst[column]
        if not np.isclose(100 * r.min(), tab44.loc[column, "worst_month_pct"], atol=1e-4):
            raise AssertionError(f"worst month of {column} does not reproduce tab_4_4_indices.csv")
        rows.append(("Portfolio", name, "2000--2026", len(r), r.skew(), r.kurt()))

    out = pd.DataFrame(rows, columns=["panel", "series", "period", "observations", "skewness", "excess_kurtosis"])
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "tab_A_return_moments_trial.csv", index=False, float_format="%.6f")

    def k(x: float) -> str:
        return f"\\num{{{x:.1f}}}" if abs(x) >= 10 else f"\\num{{{x:.2f}}}"

    lines = []
    for panel, label in (("Regime data", "Regime data, S\\&P 500 excess return, 1970--2026"),
                         ("Portfolio", "Portfolio, monthly, 2000--2026")):
        lines.append(f"    \\multicolumn{{3}}{{@{{}}l}}{{\\sphead{{{label}}}}} \\\\")
        for r in out[out.panel == panel].itertuples():
            name = r.series.replace("S\\&P 500, ", "").capitalize() if panel == "Regime data" else r.series
            lines.append(f"    {name} & {k(r.skewness)} & {k(r.excess_kurtosis)} \\\\")
        if panel == "Regime data":
            lines.append("    \\spmidrule")
    (OUT / "tab_A_return_moments_trial.tex").write_text("\n".join(lines) + "\n")
    print(out.to_string())


if __name__ == "__main__":
    main()
