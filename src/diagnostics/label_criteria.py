"""Shared measures of a set of monthly regime labels: share stressed, spell lengths and switches a year.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import regime, model_variants

MACRO_FEATURES = ["bond_dd_10", "yield_trend_21", "term_spread_21", "credit_spread_21"]
FALSE_ALARM_MARGIN = 3
TRAINING = ("1970-01", "2000-09")
ANALYSIS = ("2000-10", "2026-08")


def monthly_spx(source: str | None = None) -> tuple[pd.Series, pd.Series]:
    daily, close = regime.equity_series(source)
    excess = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    close = close.groupby(close.index.to_period("M")).last()
    excess.index, close.index = excess.index.to_timestamp(), close.index.to_timestamp()
    return excess, close


def read_monthly(name: str) -> pd.Series:
    df = pd.read_csv(model_variants.labels_path(name), parse_dates=["Date"], index_col="Date")
    return df["label"].astype(int)


def _months(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="MS")


def state_moments(labels: pd.Series, ret: pd.Series) -> dict:
    r = ret.reindex(labels.index)
    out = {}
    for state, name in ((0, "calm"), (1, "stressed")):
        x = r[labels == state].dropna()
        out[f"eq_mean_{name}"] = 100 * 12 * x.mean() if len(x) else np.nan
        out[f"eq_vol_{name}"] = 100 * np.sqrt(12) * x.std() if len(x) > 1 else np.nan
    out["separation_t"] = regime.separation_t(labels.to_numpy(), r.to_numpy(dtype=float))
    return out


def exit_lags(labels: pd.Series, close: pd.Series, episodes, flagged: dict[str, bool]) -> dict[str, float]:
    out = {}
    for name, start, end in episodes:
        if not flagged[name]:
            continue
        trough = close.loc[start:end].idxmin()
        calm = labels.loc[trough:][labels.loc[trough:] == 0]
        out[name] = float((calm.index[0].to_period("M") - trough.to_period("M")).n) if len(calm) else np.nan
    return out


def hit_rate_pct(labels: pd.Series, episodes) -> float:
    inside = pd.Series(False, index=labels.index)
    for _, start, end in episodes:
        inside |= (labels.index >= pd.Timestamp(start)) & (labels.index <= pd.Timestamp(end))
    return 100 * float((labels[inside] == 1).mean())


def false_alarm_pct(labels: pd.Series) -> float:
    covered = pd.Series(False, index=labels.index)
    for _, start, end in regime.TRAINING_EPISODES + regime.ANALYSIS_EPISODES:
        lo = pd.Period(start, "M") - FALSE_ALARM_MARGIN
        hi = pd.Period(end, "M") + FALSE_ALARM_MARGIN
        covered |= (labels.index >= lo.start_time) & (labels.index <= hi.start_time)
    stressed = labels == 1
    return 100 * float((stressed & ~covered).sum() / stressed.sum()) if stressed.any() else np.nan


def months_2022(labels: pd.Series) -> str:
    months = [d.month for d, s in labels.loc["2022-01":"2022-12"].items() if s == 1]
    runs, i = [], 0
    while i < len(months):
        j = i
        while j + 1 < len(months) and months[j + 1] == months[j] + 1:
            j += 1
        runs.append(f"{months[i]}" if i == j else f"{months[i]}-{months[j]}")
        i = j + 1
    return ",".join(runs) or "none"


def macro_zscores(name: str) -> dict[str, float]:
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml")
    summary = json.loads((model_variants.subdir("model", name) / "fit_summary.json").read_text(encoding="utf-8"))
    training_model = summary["refits"][0]
    order = summary["feature_order"]
    features, _ = regime.load_inputs(spec)
    scaler = regime.Scaler(np.array(training_model["scaler_mean"]), np.array(training_model["scaler_std"]))
    z = pd.DataFrame(scaler.transform(features[order].to_numpy(dtype=float)), index=features.index, columns=order)
    out = {}
    for tag, (start, end) in (("1970_2000", TRAINING), ("2000_2026", ANALYSIS)):
        window = z.loc[pd.Period(start, "M").start_time:pd.Period(end, "M").end_time]
        out.update({f"z_{f}_{tag}": float(window[f].mean()) for f in MACRO_FEATURES})
    return out


def criteria_row(spec: regime.Spec, summary: dict, labels: pd.Series, excess: pd.Series, close: pd.Series,
                 reference_labels: pd.Series, reference: str = "daily") -> dict:
    row = {"spec": spec.name, "model": spec.model, "feature_set": spec.name.rsplit("_", 1)[0],
           "frequency": spec.frequency,
           "lambda": np.nan if summary.get("lambda") is None else summary["lambda"],
           "stability_pct": summary["stability_pct"]}
    lags_all = {}
    for period, (start, end), episodes in (("training", TRAINING, regime.TRAINING_EPISODES),
                                           ("analysis", ANALYSIS, regime.ANALYSIS_EPISODES)):
        months = _months(start, end)
        lab = labels.reindex(months)
        if lab.isna().any():
            raise ValueError(f"{spec.name}: missing monthly labels in the {period} period")
        switches, duration = regime.switches_and_duration(lab)
        flagged = regime.episodes_flagged(lab, episodes)
        lags = exit_lags(lab, close, episodes, flagged)
        lags_all.update(lags)
        row.update({
            f"agree_{reference}_{period}": float((lab == reference_labels.reindex(months)).mean()),
            f"n_switches_{period}": switches,
            f"avg_duration_{period}": duration,
            **{f"{k}_{period}": v for k, v in state_moments(lab, excess).items()},
            f"crises_flagged_{period}": sum(flagged.values()),
            f"crises_missed_{period}": ", ".join(n for n, f in flagged.items() if not f) or "none",
            f"exit_lag_mean_{period}": float(np.nanmean(list(lags.values()))) if lags else np.nan,
            f"stressed_share_{period}": 100 * float((lab == 1).mean()),
        })
        row[f"hit_rate_{period}"] = hit_rate_pct(lab, episodes)
        row[f"false_alarm_{period}"] = false_alarm_pct(lab)
    row["exit_lag_by_episode"] = "; ".join(f"{n} {v:.0f}" for n, v in lags_all.items())
    row["stressed_2022"] = months_2022(labels)
    row["n_stressed_2022"] = int((labels.loc["2022-01":"2022-12"] == 1).sum())
    return row
