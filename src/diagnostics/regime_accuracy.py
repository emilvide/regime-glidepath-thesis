"""Accuracy of the regime labels against bear-market datings (chapter 5).

Dates bear markets with the Pagan-Sossounov and Lunde-Timmermann rules and scores each model's monthly labels by
balanced accuracy, hit rates and switches a year, also against NBER recessions (tab:regime_oos, tab:robust_models,
tab:robust_labels, tab:datings).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import data, regime, shu_monthly_lambda, model_variants, volatility_control
from src.diagnostics import label_criteria

OUT_DIR = model_variants.DIAGNOSTICS_ROOT / "regime_quality"
OUT = OUT_DIR / "scores.csv"
CHRONOLOGY = OUT_DIR / "chronology.csv"


WINDOW, CENSOR, MIN_CYCLE, MIN_PHASE, BIG_MOVE = 8, 6, 16, 4, 0.20


LT_UP, LT_DOWN = 0.20, 0.15


KVD_DIR = model_variants.ROOT / "data" / "raw" / "kole_vandijk"
KVD_PS = {"window": 32, "censor": 13, "min_cycle": 70, "min_phase": 16, "big_move": 0.20}
KVD_REPORTED_IAD = 0.068
KVD_CHECK = OUT_DIR / "kole_vandijk_check.csv"
KVD_PERIOD = ("1970-01", "2013-12")
LT_FILTERS = ((0.20, 0.15), (0.20, 0.10), (0.15, 0.15), (0.15, 0.10))
LT_CHRONOLOGY = OUT_DIR / "chronology_lunde_timmermann.csv"
CHRONOLOGY_COMPARISON = OUT_DIR / "chronology_comparison.csv"

REFERENCES = {"bear": "pagan_sossounov", "lt_bear": "lunde_timmermann"}
TRAINING, ANALYSIS = label_criteria.TRAINING, label_criteria.ANALYSIS
SHU_TRAINING_START = "1990-01"
SHU_VARIANTS = ("shu", *model_variants.SHU_VALIDATION_VARIANTS)
VOL_LABELS = (shu_monthly_lambda.MONTHLY_START, shu_monthly_lambda.MONTHLY_END)
THRESHOLDS = (1, 2, 3)


def members_count(name: str) -> int:
    return len(model_variants.members(name))


def thresholds_of(name: str) -> tuple[int, ...]:
    return tuple(range(1, members_count(name) + 1))
EARLY = {"1966": 1966, "1969_70": 1970}
STARTS = (model_variants.DEFAULT_TRAINING_START, model_variants.SENSITIVITY_TRAINING_START)


def _alternate(points: list[tuple[int, str]], v: np.ndarray) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for t, kind in points:
        if out and out[-1][1] == kind:
            keep_new = v[t] > v[out[-1][0]] if kind == "P" else v[t] < v[out[-1][0]]
            if keep_new:
                out[-1] = (t, kind)
            continue
        out.append((t, kind))
    return out


def _censor(points: list[tuple[int, str]], v: np.ndarray, censor: int = CENSOR) -> list[tuple[int, str]]:
    n = len(v)
    points = [(t, k) for t, k in points if censor <= t < n - censor]
    changed = True
    while changed and points:
        changed = False
        t, k = points[0]
        if t > 0 and ((k == "P" and v[:t].max() > v[t]) or (k == "T" and v[:t].min() < v[t])):
            points, changed = points[1:], True
            continue
        t, k = points[-1]
        if t < n - 1 and ((k == "P" and v[t + 1:].max() > v[t]) or (k == "T" and v[t + 1:].min() < v[t])):
            points, changed = points[:-1], True
    return points


def turning_points(level: pd.Series, window: int = WINDOW, censor: int = CENSOR, min_cycle: int = MIN_CYCLE,
                   min_phase: int = MIN_PHASE, big_move: float = BIG_MOVE) -> pd.DataFrame:
    v = np.log(level.to_numpy(dtype=float))
    n = len(v)
    points = []
    for t in range(n):
        lo, hi = max(0, t - window), min(n, t + window + 1)
        if v[t] == v[lo:hi].max():
            points.append((t, "P"))
        elif v[t] == v[lo:hi].min():
            points.append((t, "T"))
    points = _censor(_alternate(points, v), v, censor)
    while True:
        before = list(points)
        cycles = [(points[i + 2][0] - points[i][0], i) for i in range(len(points) - 2)
                  if points[i + 2][0] - points[i][0] < min_cycle]
        if cycles:
            _, i = min(cycles)
            (a, kind), (b, _) = points[i], points[i + 2]
            weaker = (a if v[a] < v[b] else b) if kind == "P" else (a if v[a] > v[b] else b)
            points = _alternate([p for p in points if p[0] != weaker], v)
        else:
            phases = [(points[i + 1][0] - points[i][0], i) for i in range(len(points) - 1)
                      if points[i + 1][0] - points[i][0] < min_phase
                      and abs(np.exp(v[points[i + 1][0]] - v[points[i][0]]) - 1) <= big_move]
            if phases:
                _, i = min(phases)
                points = _alternate(points[:i] + points[i + 2:], v)
        points = _censor(points, v, censor)
        if points == before:
            break
    return pd.DataFrame({"date": level.index[[t for t, _ in points]], "kind": [k for _, k in points]})


def month_end_level() -> pd.Series:
    level = data.load_training_spx_total_return()["SPX_TR"].dropna()
    out = level.groupby(level.index.to_period("M")).last()
    out.index = out.index.to_timestamp()
    return out


def bear_phases(points: pd.DataFrame) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    out = []
    rows = list(points.itertuples(index=False))
    for peak, trough in zip(rows[:-1], rows[1:]):
        if peak.kind == "P" and trough.kind == "T":
            first = (pd.Period(peak.date, "M") + 1).start_time
            out.append((f"{first:%Y-%m} to {trough.date:%Y-%m}", first, trough.date))
    return out


def chronology() -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp]], pd.Series]:
    level = month_end_level()
    phases = bear_phases(turning_points(level))
    return phases, level


def lt_turning_points(level: pd.Series, up: float = LT_UP, down: float = LT_DOWN) -> pd.DataFrame:
    p = level.to_numpy(dtype=float)
    state, hi, lo, ihi, ilo = 0, p[0], p[0], 0, 0
    points = []
    for t in range(1, len(p)):
        x = p[t]
        if state >= 0 and x >= hi:
            hi, ihi = x, t
        if state <= 0 and x <= lo:
            lo, ilo = x, t
        if state != -1 and x < (1 - down) * hi:
            points.append((ihi, "P"))
            state, lo, ilo = -1, x, t
        elif state != 1 and x > (1 + up) * lo:
            points.append((ilo, "T"))
            state, hi, ihi = 1, x, t
    return pd.DataFrame({"date": level.index[[t for t, _ in points]], "kind": [k for _, k in points]})


def monthly_points(points: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    months = [(pd.Period(d, "M").start_time, k) for d, k in zip(points["date"], points["kind"])]
    removed = 0
    i = 0
    while i < len(months) - 1:
        if months[i][0] == months[i + 1][0]:
            months = months[:i] + months[i + 2:]
            removed += 1
            i = max(i - 1, 0)
            continue
        i += 1
    return pd.DataFrame({"date": [m for m, _ in months], "kind": [k for _, k in months]}), removed


def daily_level() -> pd.Series:
    return data.load_training_spx_total_return()["SPX_TR"].dropna()


def lt_chronology(up: float = LT_UP, down: float = LT_DOWN) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    daily = lt_turning_points(daily_level(), up, down)
    monthly, removed = monthly_points(daily)
    return daily, monthly, removed


def month_states(points: pd.DataFrame, months: pd.DatetimeIndex) -> pd.Series:
    out = pd.Series(np.nan, index=months)
    rows = list(points.itertuples(index=False))
    if not rows:
        return out
    out.loc[:rows[0].date] = 0.0 if rows[0].kind == "P" else 1.0
    for a, b in zip(rows[:-1], rows[1:]):
        out.loc[(pd.Period(a.date, "M") + 1).start_time:b.date] = 1.0 if a.kind == "P" else 0.0
    out.loc[(pd.Period(rows[-1].date, "M") + 1).start_time:] = 1.0 if rows[-1].kind == "P" else 0.0
    return out


def phase_list(points: pd.DataFrame) -> list[dict]:
    rows = list(points.itertuples(index=False))
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        first = (pd.Period(a.date, "M") + 1).start_time
        out.append({"kind": "bear" if a.kind == "P" else "bull", "first_month": first, "last_month": b.date,
                    "months": (pd.Period(b.date, "M") - pd.Period(first, "M")).n + 1})
    return out


COMPARISON_PERIODS = {"1970-2000": ("1970-01", "2000-09"), "2000-2026": ANALYSIS}


def comparison_table(ps_points: pd.DataFrame, lt_monthly: dict[str, tuple[pd.DataFrame, int]]) -> pd.DataFrame:
    rows = []
    chronologies = {"pagan_sossounov": (ps_points, 0), **lt_monthly}
    for period, (first, last) in COMPARISON_PERIODS.items():
        months = _months(first, last)
        ps_states = month_states(ps_points, months)
        for name, (points, removed) in chronologies.items():
            states = month_states(points, months)
            phases = [p for p in phase_list(points) if months[0] <= p["first_month"] <= months[-1]]
            row = {"chronology": name, "period": period, "months": len(months)}
            for kind in ("bull", "bear"):
                these = [p["months"] for p in phases if p["kind"] == kind]
                row[f"n_{kind}"] = len(these)
                row[f"mean_{kind}_months"] = float(np.mean(these)) if these else np.nan
            row["bear_share"] = float(states.mean())
            row["agree_with_pagan_sossounov"] = float((states == ps_states).mean())
            row["zero_month_phases_removed"] = removed
            rows.append(row)
    return pd.DataFrame(rows)


def kvd_excess_index() -> pd.Series:
    raw = pd.read_csv(KVD_DIR / "data_raw_week.txt", sep="\t", header=None, parse_dates=[0], index_col=0)
    joined = pd.read_csv(KVD_DIR / "data_joined_week.txt", sep="\t", header=None, parse_dates=[0], index_col=0)
    start = raw.index[raw.index.get_loc(joined.index[0]) - 1]
    growth = (1 + joined[1]) / (1 + joined[2])
    out = pd.concat([pd.Series([raw.loc[start, 1]], index=[start]), raw.loc[start, 1] * growth.cumprod()])
    out.index.name = "Date"
    return out


def positional_states(points: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    out = pd.Series(np.nan, index=index)
    pos = list(index.get_indexer(points["date"]))
    kinds = list(points["kind"])
    if not pos:
        return out
    out.iloc[:pos[0] + 1] = 0.0 if kinds[0] == "P" else 1.0
    for a, b, k in zip(pos[:-1], pos[1:], kinds[:-1]):
        out.iloc[a + 1:b + 1] = 1.0 if k == "P" else 0.0
    out.iloc[pos[-1] + 1:] = 1.0 if kinds[-1] == "P" else 0.0
    return out


def kvd_check(ps_points: pd.DataFrame, lt_monthly: pd.DataFrame) -> pd.DataFrame:
    weekly = kvd_excess_index()
    theirs_weekly = {"lunde_timmermann": lt_turning_points(weekly, LT_UP, LT_DOWN),
                     "pagan_sossounov": turning_points(weekly, **KVD_PS)}
    months = _months(*KVD_PERIOD)
    ours = {"pagan_sossounov": month_states(ps_points, months), "lunde_timmermann": month_states(lt_monthly, months)}
    theirs = {k: month_states(monthly_points(v)[0], months) for k, v in theirs_weekly.items()}
    rows = []
    for mine, a in ours.items():
        for other, b in theirs.items():
            rows.append({"comparison": f"ours {mine} vs Kole-van Dijk {other}", "frequency": "monthly",
                         "period": f"{KVD_PERIOD[0]} to {KVD_PERIOD[1]}", "share_same_state": float((a == b).mean()),
                         "bear_share_first": float(a.mean()), "bear_share_second": float(b.mean()), "reported": np.nan})
    a, b = (positional_states(v, weekly.index) for v in theirs_weekly.values())
    rows.append({"comparison": "Kole-van Dijk lunde_timmermann vs pagan_sossounov (rebuilt)", "frequency": "weekly",
                 "period": f"{weekly.index[0]:%Y-%m-%d} to {weekly.index[-1]:%Y-%m-%d}",
                 "share_same_state": float((a == b).mean()), "bear_share_first": float(a.mean()),
                 "bear_share_second": float(b.mean()), "reported": 1 - KVD_REPORTED_IAD})
    a, b = theirs.values()
    rows.append({"comparison": "Kole-van Dijk lunde_timmermann vs pagan_sossounov (rebuilt)", "frequency": "monthly",
                 "period": f"{KVD_PERIOD[0]} to {KVD_PERIOD[1]}", "share_same_state": float((a == b).mean()),
                 "bear_share_first": float(a.mean()), "bear_share_second": float(b.mean()), "reported": np.nan})
    return pd.DataFrame(rows)


def _months(first: str, last: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.Period(first, "M").start_time, pd.Period(last, "M").start_time, freq="MS")


def _as_months(phases) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    return [(n, pd.Period(a, "M").start_time, pd.Period(b, "M").start_time) for n, a, b in phases]


def phase_scores(stressed: pd.Series, phases, period: pd.DatetimeIndex) -> dict[str, float]:
    positive = pd.Series(False, index=stressed.index)
    for _, first, last in phases:
        positive |= (stressed.index >= first) & (stressed.index <= last)
    s, p = stressed.reindex(period).astype(bool), positive.reindex(period).fillna(False).astype(bool)
    recall = float((s & p).sum() / p.sum()) if p.any() else np.nan
    precision = float((s & p).sum() / s.sum()) if s.any() else np.nan
    f1 = 0.0 if recall == 0 else 2 * precision * recall / (precision + recall)
    starts, ends = [], []
    for _, first, last in phases:
        inside = stressed.loc[first:last]
        if not inside.any():
            continue
        if first in period:
            starts.append((pd.Period(inside.idxmax(), "M") - pd.Period(first, "M")).n)
        after = (pd.Period(last, "M") + 1).start_time
        if after in period:
            calm = stressed.loc[after:][stressed.loc[after:] == 0]
            ends.append((pd.Period(calm.index[0], "M") - pd.Period(after, "M")).n if len(calm) else np.nan)
    return {"recall": recall, "precision": precision, "f1": f1,
            "lag_start": float(np.mean(starts)) if starts else np.nan,
            "lag_end": float(np.nanmean(ends)) if ends and not np.all(np.isnan(ends)) else np.nan}


def realised_vol() -> pd.Series:
    return volatility_control.realised_vol()


def vol_scores(signal: pd.Series, rv: pd.Series, first: str) -> dict[str, float]:
    x = signal.loc[pd.Period(first, "M").start_time:].astype(float)
    target = rv.shift(-1).reindex(x.index)
    forecasts, means, bench, actual = [], [], [], []
    for m in _months(*VOL_LABELS):
        known = x.index[x.index < m]
        X, y = x.loc[known], target.loc[known]
        slope, intercept = np.polyfit(X.to_numpy(), y.to_numpy(), 1)
        f = intercept + slope * x.loc[m]
        if not f > 0:
            raise ValueError(f"non-positive volatility forecast for {m:%Y-%m}")
        forecasts.append(f)
        means.append(y.mean())
        bench.append(rv.loc[m])
        actual.append(target.loc[m])
    f, mu, b, a = (np.array(z, dtype=float) for z in (forecasts, means, bench, actual))
    qlike = lambda h: float(np.mean(a ** 2 / h ** 2 - np.log(a ** 2 / h ** 2) - 1))
    sse = np.sum((a - f) ** 2)
    return {"vol_r2_oos": 1 - sse / np.sum((a - mu) ** 2), "vol_r2_vs_benchmark": 1 - sse / np.sum((a - b) ** 2),
            "vol_qlike": qlike(f), "vol_qlike_benchmark": qlike(b)}


def load_signal(name: str, start: str | None) -> tuple[pd.Series, str]:
    if name == volatility_control.NAME:
        labels = pd.read_csv(volatility_control.labels_path(), parse_dates=["Date"], index_col="Date")["label"]
        return labels.astype(int), TRAINING[0]
    if name in SHU_VARIANTS:
        daily = pd.read_csv(model_variants.subdir("labels", name) / "labels_daily.csv", parse_dates=["Date"], index_col="Date")
        first = max(pd.Period(SHU_TRAINING_START, "M"), pd.Period(daily.index[0], "M") + 1)
        monthly = shu_monthly_lambda.monthly(daily, str(first), ANALYSIS[1])["label"].astype(int)
        stored = pd.read_csv(model_variants.labels_path(name), parse_dates=["Date"], index_col="Date")["label"]
        if not monthly.loc[stored.index].equals(stored.astype(int)):
            raise AssertionError(f"{name}: monthly labels from labels_daily.csv differ from labels_monthly.csv")
        return monthly, str(first)
    path = model_variants.subdir("labels", name, start) / "labels_monthly.csv"
    table = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    labels = ((members_count(name) * table["stressed_share"]).round().astype(int) if model_variants.scaled(name)
              else table["label"].astype(int))
    return labels, TRAINING[0]


def score(name: str, start: str | None, references: dict, rv: pd.Series) -> list[dict]:
    labels, first = load_signal(name, start)
    periods = {"training": _months(first, TRAINING[1]), "analysis": _months(*ANALYSIS)}
    if labels.reindex(periods["training"].union(periods["analysis"])).isna().any():
        raise ValueError(f"{name} ({start}): labels missing in the scored periods")
    episodes = {"training": _as_months(regime.TRAINING_EPISODES), "analysis": _as_months(regime.ANALYSIS_EPISODES)}
    control = name == volatility_control.NAME
    scaled = not control and model_variants.scaled(name)
    vol = vol_scores(labels / members_count(name) if scaled else labels, rv, first)
    phases = references["bear"]
    rows = []
    for threshold in (thresholds_of(name) if scaled else (None,)):
        stressed = (labels >= threshold).astype(int) if scaled else labels
        row = {"variant": name, "training_start": "none (expanding)" if control else start or "none (rolling)",
               "threshold": "" if threshold is None else f"{threshold} of {members_count(name)}",
               "training_period": f"{periods['training'][0]:%Y-%m} to {periods['training'][-1]:%Y-%m}"}
        for period, months in periods.items():
            for reference, positive in (("bear", phases), ("episodes", episodes[period])):
                row.update({f"{reference}_{k}_{period}": v for k, v in phase_scores(stressed, positive, months).items()})
        row.update(vol)
        for tag, year in EARLY.items():
            early = [p for p in phases if p[2].year == year]
            if start != model_variants.SENSITIVITY_TRAINING_START or len(early) != 1:
                row[f"flags_{tag}"], row[f"recall_{tag}"] = "", np.nan
                continue
            _, a, b = early[0]
            row[f"flags_{tag}"] = "yes" if regime.episodes_flagged(stressed, [(tag, a, b)])[tag] else "no"
            row[f"recall_{tag}"] = float(stressed.loc[a:b].mean())

        for prefix, positive in references.items():
            if prefix == "bear":
                continue
            for period, months in periods.items():
                row.update({f"{prefix}_{k}_{period}": v for k, v in phase_scores(stressed, positive, months).items()})
        rows.append(row)
    return rows


def lt_phases(monthly: pd.DataFrame) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    out = bear_phases(monthly)
    if len(monthly) and monthly["kind"].iloc[-1] == "P":
        first = (pd.Period(monthly["date"].iloc[-1], "M") + 1).start_time
        out.append((f"{first:%Y-%m} to open", first, pd.Period(ANALYSIS[1], "M").start_time))
    return out


def build() -> tuple[pd.DataFrame, ...]:
    phases, _ = chronology()
    for tag, year in EARLY.items():
        if len([p for p in phases if p[2].year == year]) != 1:
            raise ValueError(f"expected one bear phase with its trough in {year} ({tag})")
    lt = {(up, down): lt_chronology(up, down) for up, down in LT_FILTERS}
    references = {"bear": phases, "lt_bear": lt_phases(lt[(LT_UP, LT_DOWN)][1])}
    rv = realised_vol()
    rows = [r for name in model_variants.TRAINING_START_VARIANTS for start in STARTS for r in score(name, start, references, rv)]
    rows += [r for name in SHU_VARIANTS for r in score(name, None, references, rv)]
    rows += score(volatility_control.NAME, None, references, rv)
    table = pd.DataFrame(rows)
    phase_table = pd.DataFrame([{"phase": "bear", "first_month": f"{a:%Y-%m}", "trough_month": f"{b:%Y-%m}",
                                 "months": (pd.Period(b, "M") - pd.Period(a, "M")).n + 1} for _, a, b in phases])
    lt_rows = []
    for (up, down), (daily, monthly, _) in lt.items():
        days = dict(zip(daily["date"].map(lambda d: pd.Period(d, "M").start_time), daily["date"]))
        for p in phase_list(monthly):
            lt_rows.append({"filter": f"{up * 100:g}/{down * 100:g}", "phase": p["kind"],
                            "first_month": f"{p['first_month']:%Y-%m}", "last_month": f"{p['last_month']:%Y-%m}",
                            "months": p["months"], "turning_point_day": f"{days[p['last_month']]:%Y-%m-%d}"})
    ps_points = turning_points(month_end_level())
    comparison = comparison_table(ps_points, {f"lunde_timmermann_{up * 100:g}_{down * 100:g}": lt[(up, down)][1:]
                                              for up, down in LT_FILTERS})
    return table, phase_table, pd.DataFrame(lt_rows), comparison, kvd_check(ps_points, lt[(LT_UP, LT_DOWN)][1])


COMPACT = {"bear_f1_training": "F1 bear trn", "bear_f1_analysis": "F1 bear 00-26",
           "bear_recall_analysis": "rec 00-26", "bear_precision_analysis": "prec 00-26",
           "bear_lag_start_analysis": "lag in", "bear_lag_end_analysis": "lag out",
           "lt_bear_f1_training": "F1 LT trn", "lt_bear_f1_analysis": "F1 LT 00-26",
           "episodes_f1_training": "F1 ep trn", "episodes_f1_analysis": "F1 ep 00-26",
           "vol_r2_oos": "vol R2", "vol_qlike": "QLIKE", "vol_qlike_benchmark": "QLIKE RV_m",
           "flags_1966": "1966", "flags_1969_70": "1969-70"}


def compact(table: pd.DataFrame) -> pd.DataFrame:
    out = table[["variant", "training_start", "threshold", "training_period", *COMPACT]].rename(columns=COMPACT)
    out["training_start"] = out["training_start"].str.replace("none (rolling)", "rolling", regex=False).str.replace(
        "none (expanding)", "expanding", regex=False)
    out["training_period"] = out["training_period"].str.replace(" to ", "..", regex=False)
    return out


NEIGHBOURS = tuple(n for n in ("jump_lambda10", "jump_lambda35") if n not in model_variants.TRAINING_START_VARIANTS)
NEIGHBOUR_CHECK = ("jump_lambda5", "jump_lambda20", "jump_lambda50", model_variants.ENSEMBLE)
NEIGHBOURS_OUT = OUT_DIR / "lambda_neighbours_scores.csv"


def neighbours() -> pd.DataFrame:
    phases, _ = chronology()
    references = {"bear": phases, "lt_bear": lt_phases(lt_chronology(LT_UP, LT_DOWN)[1])}
    rv = realised_vol()
    start = model_variants.DEFAULT_TRAINING_START
    stored = pd.read_csv(OUT)
    stored = stored[stored["training_start"] == start].assign(threshold=lambda t: t["threshold"].fillna(""))
    checked = 0
    for name in NEIGHBOUR_CHECK:
        for row in score(name, start, references, rv):
            mine = pd.Series(row)
            theirs = stored[(stored["variant"] == name) & (stored["threshold"] == row["threshold"])].iloc[0]
            for col, value in mine.items():
                if isinstance(value, float) and not (np.isnan(value) and pd.isna(theirs[col])):
                    if not np.isclose(value, theirs[col], rtol=0, atol=1e-6):
                        raise AssertionError(f"gate: {name} {row['threshold']} {col} differs from scores.csv")
                    checked += 1
    table = pd.DataFrame([r for name in NEIGHBOURS for r in score(name, start, references, rv)])
    table.to_csv(NEIGHBOURS_OUT, index=False, float_format="%.6f")
    print(f"{NEIGHBOURS_OUT.relative_to(model_variants.ROOT)}; gate: {checked} values of scores.csv reproduced")
    print(compact(table).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return table


CONCORDANCE_OUT = OUT_DIR / "concordance.csv"
AGREEMENT_REFERENCES = ("bear", "lt_bear", "episodes")


def newey_west_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def newey_west_t(y: np.ndarray, x: np.ndarray) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    g = X * (y - X @ beta)[:, None]
    S = g.T @ g
    for lag in range(1, newey_west_lags(len(y)) + 1):
        gamma = g[lag:].T @ g[:-lag]
        S += (1 - lag / (newey_west_lags(len(y)) + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt((bread @ S @ bread)[1, 1]))


def agreement_scores(stressed: pd.Series, phases, period: pd.DatetimeIndex) -> dict[str, float]:
    positive = pd.Series(False, index=stressed.index)
    for _, first, last in phases:
        positive |= (stressed.index >= first) & (stressed.index <= last)
    s, p = stressed.reindex(period).astype(bool), positive.reindex(period).fillna(False).astype(bool)
    recall = float((s & p).sum() / p.sum()) if p.any() else np.nan
    recall_calm = float((~s & ~p).sum() / (~p).sum()) if (~p).any() else np.nan
    ps, pp_ = s.mean(), p.mean()
    return {"recall": recall, "recall_calm": recall_calm, "balanced_accuracy": (recall + recall_calm) / 2,
            "concordance": float((s == p).mean()), "concordance_independent": ps * pp_ + (1 - ps) * (1 - pp_),
            "concordance_t": newey_west_t(p.to_numpy(), s.to_numpy())}


def agreement_rows(name: str, start: str | None, references: dict) -> list[dict]:
    labels, first = load_signal(name, start)
    periods = {"training": _months(first, TRAINING[1]), "analysis": _months(*ANALYSIS)}
    episodes = {"training": _as_months(regime.TRAINING_EPISODES), "analysis": _as_months(regime.ANALYSIS_EPISODES)}
    control = name == volatility_control.NAME
    scaled = not control and model_variants.scaled(name)
    rows = []
    for threshold in (thresholds_of(name) if scaled else (None,)):
        stressed = (labels >= threshold).astype(int) if scaled else labels
        row = {"variant": name, "training_start": "none (expanding)" if control else start or "none (rolling)",
               "threshold": "" if threshold is None else f"{threshold} of {members_count(name)}",
               "training_period": f"{periods['training'][0]:%Y-%m} to {periods['training'][-1]:%Y-%m}"}
        for reference in AGREEMENT_REFERENCES:
            for period, months in periods.items():
                positive = episodes[period] if reference == "episodes" else references[reference]
                row.update({f"{reference}_{k}_{period}": v for k, v in agreement_scores(stressed, positive, months).items()})
        rows.append(row)
    return rows


CANDIDATE_ROWS = {"Consensus": (model_variants.ALL_FIVE, ""), "Consensus (5, 20, 50)": (model_variants.ALL_THREE, ""),
                  "Consensus (5, 50)": (model_variants.BOTH_5_50, ""), "lambda 20": ("jump_lambda20", ""),
                  "scaled ensemble (3 of 5)": (model_variants.ENSEMBLE, "3 of 5")}


def concordance() -> pd.DataFrame:
    phases, _ = chronology()
    references = {"bear": phases, "lt_bear": lt_phases(lt_chronology(LT_UP, LT_DOWN)[1])}
    rows = [r for name in model_variants.TRAINING_START_VARIANTS for start in STARTS for r in agreement_rows(name, start, references)]
    rows += [r for name in SHU_VARIANTS for r in agreement_rows(name, None, references)]
    rows += agreement_rows(volatility_control.NAME, None, references)
    rows += [r for name in NEIGHBOURS for r in agreement_rows(name, model_variants.DEFAULT_TRAINING_START, references)]
    table = pd.DataFrame(rows)

    key = ["variant", "training_start", "threshold"]
    stored = pd.concat([pd.read_csv(OUT), *([pd.read_csv(NEIGHBOURS_OUT)] if NEIGHBOURS else [])], ignore_index=True)
    stored["threshold"] = stored["threshold"].fillna("")
    merged = table.merge(stored, on=key, how="left", suffixes=("", "_stored"), validate="one_to_one")
    if len(merged) != len(table) or len(table) != len(stored):
        raise AssertionError(f"gate: {len(table)} rows against {len(stored)} stored")
    checked = 0
    for reference in AGREEMENT_REFERENCES:
        for period in ("training", "analysis"):
            mine, theirs = merged[f"{reference}_recall_{period}"], merged[f"{reference}_recall_{period}_stored"]
            if not np.allclose(mine, theirs, rtol=0, atol=1e-6, equal_nan=True):
                raise AssertionError(f"gate: {reference} recall ({period}) differs from the stored scores")
            checked += int(mine.notna().sum())
    table.to_csv(CONCORDANCE_OUT, index=False, float_format="%.6f")
    print(f"{CONCORDANCE_OUT.relative_to(model_variants.ROOT)}: {len(table)} rows; gate: {checked} recalls reproduced")
    print_agreement(table, stored)
    return table


def print_agreement(table: pd.DataFrame, stored: pd.DataFrame) -> None:
    start = model_variants.DEFAULT_TRAINING_START
    shown = {**CANDIDATE_ROWS, **{f"lambda {lam}": (f"jump_lambda{lam}", "") for lam in (5, 10, 35, 50)},
             "HMM (returns)": ("hmm_returns", "")}
    rows = []
    for label, (name, threshold) in shown.items():
        mine = table[(table["variant"] == name) & (table["training_start"] == start) & (table["threshold"] == threshold)].iloc[0]
        theirs = stored[(stored["variant"] == name) & (stored["training_start"] == start)
                        & (stored["threshold"] == threshold)].iloc[0]
        row = {"model": label}
        for reference, tag in (("bear", "PS"), ("lt_bear", "LT"), ("episodes", "ep")):
            row[f"F1 {tag}"] = f"{theirs[f'{reference}_f1_analysis']:.2f}"
            row[f"BA {tag}"] = f"{mine[f'{reference}_balanced_accuracy_analysis']:.2f}"
            row[f"C {tag} (indep.; t)"] = (f"{mine[f'{reference}_concordance_analysis']:.2f} "
                                           f"({mine[f'{reference}_concordance_independent_analysis']:.2f}; "
                                           f"{mine[f'{reference}_concordance_t_analysis']:.1f})")
        rows.append(row)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n2000-10 to 2026-08, 1970 start: F1, balanced accuracy (BA), concordance C (value under independence; "
              "Newey-West t)")
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nRanking of the candidates (best first):")
    for period in ("training", "analysis"):
        for reference, tag in (("bear", "bear phases, Pagan-Sossounov rules"), ("lt_bear", "bear phases, Lunde-Timmermann rules (20/15)"),
                               ("episodes", "episodes")):
            ranks = {}
            for measure, frame, col in (("F1", stored, f"{reference}_f1_{period}"),
                                        ("BA", table, f"{reference}_balanced_accuracy_{period}"),
                                        ("C", table, f"{reference}_concordance_{period}"),
                                        ("C - indep.", table, None)):
                values = {}
                for label, (name, threshold) in CANDIDATE_ROWS.items():
                    r = frame[(frame["variant"] == name) & (frame["training_start"] == start)
                              & (frame["threshold"] == threshold)].iloc[0]
                    values[label] = (r[f"{reference}_concordance_{period}"] - r[f"{reference}_concordance_independent_{period}"]
                                     if col is None else r[col])
                ranks[measure] = " > ".join(f"{k} {v:.3f}" for k, v in sorted(values.items(), key=lambda kv: -kv[1]))
            order = {m: tuple(part.rsplit(" ", 1)[0] for part in r.split(" > ")) for m, r in ranks.items()}
            same = len(set(order.values())) == 1
            print(f"  {period}, {tag}: {'same order' if same else 'ORDER DIFFERS'}")
            for m, r in ranks.items():
                print(f"    {m:>10}: {r}")


NBER_OUT = OUT_DIR / "nber_scores.csv"
NBER_PHASES = OUT_DIR / "nber_phases.csv"


def nber_phases() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    rec = data.load_nber_recessions()
    starts = rec.index[(rec == 1) & (rec.shift(fill_value=0) == 0)]
    ends = rec.index[(rec == 1) & (rec.shift(-1, fill_value=0) == 0)]
    return [(f"{a:%Y-%m} to {b:%Y-%m}", a, b) for a, b in zip(starts, ends)]


def nber_rows(name: str, start: str | None, phases: dict) -> list[dict]:
    labels, first = load_signal(name, start)
    periods = {"training": _months(first, TRAINING[1]), "analysis": _months(*ANALYSIS)}
    control = name == volatility_control.NAME
    scaled = not control and model_variants.scaled(name)
    rows = []
    for threshold in (thresholds_of(name) if scaled else (None,)):
        stressed = (labels >= threshold).astype(int) if scaled else labels
        row = {"variant": name, "training_start": "none (expanding)" if control else start or "none (rolling)",
               "threshold": "" if threshold is None else f"{threshold} of {members_count(name)}",
               "training_period": f"{periods['training'][0]:%Y-%m} to {periods['training'][-1]:%Y-%m}"}
        for period, months in periods.items():
            row.update({f"nber_{k}_{period}": v for k, v in phase_scores(stressed, phases["nber"], months).items()})
            row.update({f"nber_{k}_{period}": v for k, v in agreement_scores(stressed, phases["nber"], months).items()
                        if k != "recall"})
            row.update({f"gate_bear_{k}_{period}": v for k, v in phase_scores(stressed, phases["bear"], months).items()
                        if k in ("recall", "precision", "f1")})
        rows.append(row)
    return rows


def nber_phase_table(phases) -> pd.DataFrame:
    rec = data.load_nber_recessions()
    rows = []
    for period, (first, last) in {"training": TRAINING, "analysis": ANALYSIS}.items():
        a = rec.reindex(_months(first, last)).to_numpy(dtype=int)
        spells = regime.spell_durations(a)
        state = np.concatenate(([a[0]], a[np.flatnonzero(np.diff(a)) + 1]))
        rows.append({"period": period, "first": first, "last": last, "recessions": int((state == 1).sum()),
                     "mean_recession_months": float(spells[state == 1].mean()) if (state == 1).any() else np.nan,
                     "expansions": int((state == 0).sum()), "mean_expansion_months": float(spells[state == 0].mean()),
                     "recession_share": float(a.mean()),
                     "recessions_dated": "; ".join(n for n, x, y in phases if x <= pd.Period(last, "M").start_time
                                                   and y >= pd.Period(first, "M").start_time)})
    return pd.DataFrame(rows)


def nber() -> pd.DataFrame:
    ps, _ = chronology()
    phases = {"nber": nber_phases(), "bear": ps}
    rows = [r for name in model_variants.TRAINING_START_VARIANTS for start in STARTS for r in nber_rows(name, start, phases)]
    rows += [r for name in SHU_VARIANTS for r in nber_rows(name, None, phases)]
    rows += nber_rows(volatility_control.NAME, None, phases)
    rows += [r for name in NEIGHBOURS for r in nber_rows(name, model_variants.DEFAULT_TRAINING_START, phases)]
    table = pd.DataFrame(rows)
    key = ["variant", "training_start", "threshold"]
    stored = pd.concat([pd.read_csv(OUT), *([pd.read_csv(NEIGHBOURS_OUT)] if NEIGHBOURS else [])], ignore_index=True)
    stored["threshold"] = stored["threshold"].fillna("")
    merged = table.merge(stored, on=key, how="left", validate="one_to_one")
    if len(table) != len(stored) or merged["bear_f1_analysis"].isna().any():
        raise AssertionError(f"gate: {len(table)} rows against {len(stored)} stored")
    checked = 0
    for k in ("recall", "precision", "f1"):
        for period in ("training", "analysis"):
            mine, theirs = merged[f"gate_bear_{k}_{period}"], merged[f"bear_{k}_{period}"]
            if not np.allclose(mine, theirs, rtol=0, atol=1e-6, equal_nan=True):
                raise AssertionError(f"gate: bear {k} ({period}) differs from the stored scores")
            checked += int(mine.notna().sum())
    table = table.drop(columns=[c for c in table.columns if c.startswith("gate_")])
    table.to_csv(NBER_OUT, index=False, float_format="%.6f")
    phase_table = nber_phase_table(phases["nber"])
    phase_table.to_csv(NBER_PHASES, index=False, float_format="%.4f")
    print(f"{NBER_OUT.relative_to(model_variants.ROOT)}: {len(table)} rows; {NBER_PHASES.name}; gate: {checked} values of "
          "the stored Pagan and Sossounov scores reproduced")
    print("NBER recessions:", ", ".join(n for n, _, _ in phases["nber"]))
    print(phase_table.drop(columns="recessions_dated").to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print_four(stored, table)
    return table


def print_four(stored: pd.DataFrame, nber_table: pd.DataFrame) -> None:
    agree = pd.read_csv(CONCORDANCE_OUT).assign(threshold=lambda t: t["threshold"].fillna(""))
    shown = {**CANDIDATE_ROWS, "lambda 5": ("jump_lambda5", ""),
             "lambda 50": ("jump_lambda50", ""), "HMM (returns)": ("hmm_returns", "")}
    pick = lambda t, n, th: t[(t["variant"] == n) & (t["training_start"] == model_variants.DEFAULT_TRAINING_START)
                              & (t["threshold"] == th)].iloc[0]
    rows = []
    for label, (name, threshold) in shown.items():
        s, a, n = pick(stored, name, threshold), pick(agree, name, threshold), pick(nber_table, name, threshold)
        row = {"model": label}
        for ref, tag in (("bear", "PS"), ("lt_bear", "LT"), ("episodes", "episodes")):
            row[f"F1 / BA {tag}"] = f"{s[f'{ref}_f1_analysis']:.2f} / {a[f'{ref}_balanced_accuracy_analysis']:.2f}"
        row["F1 / BA NBER"] = f"{n['nber_f1_analysis']:.2f} / {n['nber_balanced_accuracy_analysis']:.2f}"
        rows.append(row)
    print("\n2000-10 to 2026-08, 1970 start: F1 / balanced accuracy")
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(rows).to_string(index=False))


EPISODES_OUT = OUT_DIR / "stress_episodes.csv"
EPISODE_LOOKBACK, EPISODE_LOOKAHEAD, EPISODE_FLAG = 12, 6, 2


def episodes() -> pd.DataFrame:
    level = daily_level()
    rows = []
    for period, listed in (("training", regime.TRAINING_EPISODES), ("analysis", regime.ANALYSIS_EPISODES)):
        for name, first, last in listed:
            a, b = pd.Period(first, "M"), pd.Period(last, "M")
            window = level.loc[(a - EPISODE_LOOKBACK).start_time:b.end_time]
            peak = window.idxmax()
            after = level.loc[peak:(b + EPISODE_LOOKAHEAD).end_time]
            trough = after.idxmin()
            start_gap = (a - pd.Period(peak, "M")).n
            end_gap = (b - pd.Period(trough, "M")).n
            inside = level.loc[a.start_time:b.end_time]
            drawdown = inside / inside.cummax() - 1
            low = drawdown.idxmin()
            high = inside.loc[:low].idxmax()
            rows.append({"period": period, "episode": name, "first_month": first, "last_month": last,
                         "peak": f"{peak:%Y-%m-%d}", "trough": f"{trough:%Y-%m-%d}",
                         "fall": float(level[trough] / level[peak] - 1),
                         "start_minus_peak_months": start_gap, "end_minus_trough_months": end_gap,
                         "flag": abs(start_gap) > EPISODE_FLAG or abs(end_gap) > EPISODE_FLAG,
                         "within_peak": f"{high:%Y-%m-%d}", "within_trough": f"{low:%Y-%m-%d}",
                         "within_fall": float(drawdown[low])})
    table = pd.DataFrame(rows)
    table.to_csv(EPISODES_OUT, index=False, float_format="%.4f")
    print(f"{EPISODES_OUT.relative_to(model_variants.ROOT)}")
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.1%}"))
    return table


def main() -> None:
    begin = time.perf_counter()
    table, phases, lt_table, comparison, kvd = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.6f")
    phases.to_csv(CHRONOLOGY, index=False)
    lt_table.to_csv(LT_CHRONOLOGY, index=False)
    comparison.to_csv(CHRONOLOGY_COMPARISON, index=False, float_format="%.6f")
    kvd.to_csv(KVD_CHECK, index=False, float_format="%.6f")
    print(f"{OUT.relative_to(model_variants.ROOT)}, {CHRONOLOGY.name}, {LT_CHRONOLOGY.name} and {CHRONOLOGY_COMPARISON.name} "
          f"in {time.perf_counter() - begin:.0f} s")
    print("Bear phases, Pagan–Sossounov rules:", ", ".join(f"{a}..{b}" for a, b in
                                                         zip(phases["first_month"], phases["trough_month"])
                                                         if a >= "1960"))
    main_filter = lt_table[(lt_table["filter"] == f"{LT_UP * 100:g}/{LT_DOWN * 100:g}") & (lt_table["phase"] == "bear")]
    print("Bear phases, Lunde–Timmermann rules (20/15):", ", ".join(
        f"{a}..{b}" for a, b in zip(main_filter["first_month"], main_filter["last_month"]) if a >= "1960"))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(comparison.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(kvd.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(compact(table).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    import sys

    commands = {"neighbours": neighbours, "concordance": concordance, "nber": nber, "episodes": episodes}
    commands[sys.argv[1]]() if sys.argv[1:2] and sys.argv[1] in commands else main()
