"""Choice of regime model by its portfolio result in a validation period. Not reported in the thesis.
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src import results_tables, build_data, data, portfolio, regime, model_variants

SPECS = ("hmm_returns_only_d", "jump_returns_only_d", "hmm_long_macro_d", "jump_long_macro_d")
GRID = regime.ORIGINAL_LAMBDA_GRID
TRAINING_END = "1989-09"


TRAINING_START = "1970-01"
DATA_END = "2000-09"
SCORE_START = "1990-01"
SWITCH_COST = 0.001
OUT = model_variants.VALIDATION_ROOT / "selection" / "validation_selection.csv"
LABELS_OUT = model_variants.VALIDATION_ROOT / "selection" / "validation_selection_labels.csv"


def candidates() -> list[tuple[str, float | None]]:
    out = []
    for name in SPECS:
        model = regime.load_spec(regime.SPECS_DIR / f"{name}.yaml").model
        out += [(name, lam) for lam in GRID] if model == "jump" else [(name, None)]
    return out


def validation_spec(name: str) -> regime.Spec:
    return replace(regime.load_spec(regime.SPECS_DIR / f"{name}.yaml", TRAINING_START), training_end=TRAINING_END)


def candidate_labels(name: str, lam: float | None) -> tuple[pd.Series, int]:
    spec = validation_spec(name)
    features, equity = regime.load_inputs(spec)
    end = pd.Period(DATA_END, "M").end_time
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        result = regime.run_spec(spec, features.loc[:end], equity.loc[:end], jump_penalty=lam)
    monthly = result.labels_monthly["label"].astype(int)
    empty = sum(bool(np.isnan(r["state_mean_return"]).any()) for r in result.summary["refits"])
    return monthly[monthly.index > pd.Period(TRAINING_END, "M").start_time], empty


def candidate_name(name: str, lam: float | None) -> str:
    return name if lam is None else f"{name}_lambda{lam:g}"


def compound_by_month(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def monthly_series() -> pd.DataFrame:
    market = data.load_training_daily_market_series()
    ust = build_data.treasury_10y_returns(market["DGS10"]).dropna()
    spx = market["SPX"].dropna()
    rf = (spx.pct_change().iloc[1:] - build_data.spx_excess_returns(spx, market["DTB3"])).dropna()
    out = pd.DataFrame({"ust10": compound_by_month(ust), "rf": compound_by_month(rf)})
    out.index = out.index.to_timestamp()
    out["GDDUWI"] = data.load_training_returns_unhedged()["GDDUWI"]
    return out[["GDDUWI", "ust10", "rf"]]


def switching_returns(labels: pd.Series, series: pd.DataFrame) -> pd.DataFrame:
    months = pd.date_range(SCORE_START, pd.Period(DATA_END, "M").start_time, freq="MS")
    signal = labels.reindex(months - pd.DateOffset(months=1))
    previous = labels.reindex(months - pd.DateOffset(months=2))
    if signal.isna().any() or previous.isna().any():
        raise ValueError("switching_returns: a label before the score window is missing")
    stressed = signal.to_numpy() == portfolio.STRESSED
    s = series.loc[months]
    if s.isna().any().any():
        raise ValueError("switching_returns: missing GDDUWI, Treasury or T-bill return")
    switch = signal.to_numpy() != previous.to_numpy()
    gross = np.where(stressed, s["ust10"], s["GDDUWI"])
    return pd.DataFrame({"r": gross - SWITCH_COST * switch, "rf": s["rf"].to_numpy(), "stressed": stressed,
                         "switch": switch}, index=months)


def score(returns: pd.DataFrame) -> dict[str, float]:
    r, rf = returns["r"].to_numpy(), returns["rf"].to_numpy()
    ann_vol = r.std(ddof=1) * np.sqrt(12)
    return {"sharpe": 12 * (r - rf).mean() / ((r - rf).std(ddof=1) * np.sqrt(12)),
            "ann_return": np.prod(1 + r) ** (12 / len(r)) - 1, "ann_vol": ann_vol,
            "n_switches": int(returns["switch"].sum()), "share_stressed": float(returns["stressed"].mean())}


def ranking(labels: dict[tuple[str, float | None], pd.Series], series: pd.DataFrame,
            empty_fits: dict[tuple[str, float | None], int]) -> pd.DataFrame:
    rows = []
    for (name, lam), lab in labels.items():
        spec = validation_spec(name)
        rows.append({"candidate": candidate_name(name, lam), "spec": name, "model": spec.model,
                     "lambda": np.nan if lam is None else lam, **score(switching_returns(lab, series)),
                     "fits_with_empty_state": empty_fits[(name, lam)]})
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["variant"] = [variant_of(s, lam) for s, lam in zip(table["spec"], table["lambda"])]
    return table


def variant_of(name: str, lam: float) -> str:
    for v in model_variants.REGIME_VARIANTS:
        fixed = model_variants.jump_penalty(v)
        if model_variants.spec(v) == name and (np.isnan(lam) if fixed is None else fixed == lam):
            return v
    return ""


def reference_sharpes(series: pd.DataFrame) -> dict[str, float]:
    months = pd.date_range(SCORE_START, pd.Period(DATA_END, "M").start_time, freq="MS")
    s = series.loc[months]
    return {col: 12 * (s[col] - s["rf"]).mean() / (s[col].std(ddof=1) * np.sqrt(12)) for col in ("GDDUWI", "ust10")}


def _run(candidate: tuple[str, float | None]) -> tuple[pd.Series, int]:
    return candidate_labels(*candidate)


def main() -> None:
    start = time.perf_counter()
    cands = candidates()
    workers = max(1, min(len(cands), (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        runs = dict(zip(cands, pool.map(_run, cands)))
    labels = {c: lab for c, (lab, _) in runs.items()}
    series = monthly_series()
    table = ranking(labels, series, {c: empty for c, (_, empty) in runs.items()})
    refs = reference_sharpes(series)
    notes = [
        "Validation selection (src/selection_by_validation_period.py), in the style of Gu, Kelly and "
        "Xiu (2020). Not used to change the preferred specification.",
        f"Candidates: the four daily specifications, each jump model at every lambda in {GRID} "
        "(fixed, not selected). Trained on 1970-01 to 1989-09, refitted each September 1990 to 1999, classified "
        "online 1989-10 to 2000-09 with data to 2000-09 only.",
        "Score: Sharpe ratio over 1990-01 to 2000-09 (129 months) of 100% GDDUWI (USD) when calm and 100% "
        "synthetic 10-year Treasury when stressed, the label for month t setting month t+1, 10bp per switch; "
        "Sharpe = 12 * mean(r - rf) / (sqrt(12) * std(r - rf)), rf the 3-month T-bill (DTB3).",
        f"Reference Sharpe ratios over the same window: 100% GDDUWI {refs['GDDUWI']:.3f}, 100% Treasury "
        f"{refs['ust10']:.3f}.",
        "variant: the variant with that specification and lambda (src.model_variants), empty if none. n_switches: months whose "
        "allocation changed; share_stressed: share of the 129 months in the Treasury; fits_with_empty_state: "
        "fits (training model and 10 refits) in which one state has no observations, a degenerate fit.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, OUT, notes)
    pd.DataFrame({candidate_name(*c): lab for c, lab in labels.items()}).rename_axis("Date").to_csv(LABELS_OUT)
    print(f"validation_selection.csv in {time.perf_counter() - start:.1f} s ({workers} workers)")
    shown = table.copy()
    shown["lambda"] = shown["lambda"].map(lambda v: "-" if np.isnan(v) else f"{v:g}")
    print(shown[["rank", "spec", "lambda", "sharpe", "ann_return", "n_switches", "share_stressed",
                 "fits_with_empty_state"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"References: GDDUWI {refs['GDDUWI']:.3f}, Treasury {refs['ust10']:.3f}")


if __name__ == "__main__":
    main()
