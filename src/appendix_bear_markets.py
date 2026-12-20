"""Appendix table of bear markets and volatility by training period (tab:bear_markets).

Counts the bear markets dated by the Pagan-Sossounov rules and computes the volatility of the daily S&P 500 excess
return in each training period (from 1937, 1963 and 1970 to September 2000) and in the analysis period.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data

WINDOWS = (("Training from 1937", "1937-01", "2000-09"), ("Training from 1963", "1963-01", "2000-09"),
           ("Training from 1970", "1970-01", "2000-09"), ("Analysis period", "2000-10", "2026-08"))


def main() -> None:
    chron = pd.read_csv(ROOT / "results/diagnostics/regime_quality/chronology.csv")
    chron = chron[chron["phase"] == "bear"]
    months = pd.Series(0, index=pd.period_range("1928-01", "2026-08", freq="M"))
    spans = []
    for r in chron.itertuples():
        span = pd.period_range(r.first_month, r.trough_month, freq="M")
        if len(span) != r.months:
            raise AssertionError(f"chronology length mismatch at {r.first_month}")
        spans.append(span)
    excess = data.load_training_spx_excess_return_spliced()["spx_tr_excess_ret"].dropna()
    rows = []
    for name, start, end in WINDOWS:
        window = pd.period_range(start, end, freq="M")
        inside = [s for s in spans if len(s.intersection(window))]
        bear_months = sum(len(s.intersection(window)) for s in inside)
        r = excess[pd.Period(start).start_time: pd.Period(end).end_time]
        rows.append({"window": name, "start": start, "end": end, "months": len(window), "bear_markets": len(inside),
                     "bear_months_pct": 100 * bear_months / len(window),
                     "median_length_months": float(np.median([len(s) for s in inside])),
                     "volatility_pct": 100 * r.std() * np.sqrt(252),
                     "downside_deviation_pct": 100 * np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(252),
                     "first_day": r.index[0].date(), "last_day": r.index[-1].date()})
    out = pd.DataFrame(rows)
    path = ROOT / "thesis/figures_test/tab_A_bear_overview_trial.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    print(out.to_string())


if __name__ == "__main__":
    main()
