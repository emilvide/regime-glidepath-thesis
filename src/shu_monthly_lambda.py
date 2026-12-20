"""The monthly choice of the jump penalty of Shu, Yu and Mulvey (2024), applied to our data (app:shu, tab:shu).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

from src import data, regime, model_variants

FEATURES = ("eq_dd_10_tr", "eq_sortino_20_tr", "eq_sortino_60_tr")

GRID = (0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 35.0, 50.0, 70.0, 100.0, 150.0)
WINDOW = 3000
REFIT_MONTHS = (6, 12)
VALIDATION_YEARS = 8
DELAY = 2
COST = 0.001
K = 2
N_INIT = regime.N_INIT
SEED = regime.SEED
CLIP_MUL = 3.0
TRADING_DAYS = 252
BULL, BEAR = 0, 1

IMPLEMENTATIONS = ("jumpmodels", "repo")
REPLICATION = ("1990-01-01", "2023-12-31")
PUBLISHED = {"regime_shifts": 30, "bear_share": 0.197, "ann_return": 0.112, "ann_vol": 0.131, "sharpe": 0.68,
             "max_drawdown": -0.266}

PUBLISHED_BUY_AND_HOLD = {"ann_return": 0.102, "ann_vol": 0.182, "sharpe": 0.48, "max_drawdown": -0.552}
TABLE3_PERIOD = ("1982-01-01", "2023-12-31")
TABLE3 = {0.0: 9.7, 5.0: 2.7, 15.0: 1.7, 35.0: 0.8, 70.0: 0.5, 150.0: 0.4}
MONTHLY_START, MONTHLY_END = "2000-09", "2026-07"


CALENDAR_START = "1970-01-02"
EXCESS_START = "1969-01-03"


SELECTION_RULES = ("best", "one_se")
VALIDATION_VERSIONS = {"shu_val3": (3, "best"), "shu_val5": (5, "best"), "shu": (VALIDATION_YEARS, "best"),
                       "shu_val12": (12, "best"), "shu_1se": (VALIDATION_YEARS, "one_se")}
COUNT_YEARS = ("2000-01", "2026-12")
SENSITIVITY_DIR = model_variants.ROBUSTNESS_ROOT / "shu_validation_window"

OUT_DIR = model_variants.results_dir("shu")


def out_dir(implementation: str = "jumpmodels"):
    return OUT_DIR if implementation == "jumpmodels" else OUT_DIR / "own_implementation"


def compute_ewm_DD(ret_ser: pd.Series, hl: float) -> pd.Series:
    ret_ser_neg = np.minimum(ret_ser, 0.)
    sq_mean = ret_ser_neg.pow(2).ewm(halflife=hl).mean()
    return np.sqrt(sq_mean)


def jumpmodels_features(ret_ser: pd.Series) -> pd.DataFrame:
    out = {"eq_dd_10_tr": np.log(compute_ewm_DD(ret_ser, 10))}
    for hl in (20, 60):
        out[f"eq_sortino_{hl}_tr"] = ret_ser.ewm(halflife=hl).mean().div(compute_ewm_DD(ret_ser, hl))
    return pd.DataFrame(out)


def load_inputs(implementation: str = "jumpmodels") -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    features = data.load_training_daily_regime_features().loc[CALENDAR_START:, list(FEATURES)]
    tr_all = data.load_training_spx_total_return()
    if implementation == "jumpmodels":
        excess = tr_all.loc[EXCESS_START:, "spx_tr_excess_ret"].dropna()
        features = jumpmodels_features(excess).reindex(features.index)
    if features.isna().any().any():
        raise ValueError("NaN in the total return features")
    tr = tr_all.reindex(features.index)
    if tr[["spx_tr_ret", "spx_tr_excess_ret"]].isna().any().any():
        raise ValueError("the total return series does not cover every feature date")
    excess = tr["spx_tr_excess_ret"].rename("excess")
    rf = (tr["spx_tr_ret"] - tr["spx_tr_excess_ret"]).rename("rf")
    return features, excess, rf


def refit_positions(index: pd.DatetimeIndex) -> list[int]:
    dates = index.to_series()
    last = dates.groupby(index.to_period("M")).max()
    last = last[last.index.month.isin(REFIT_MONTHS)]
    positions = [index.get_loc(d) for d in last]
    return [p for p in positions if p >= WINDOW - 1]


def order_by_cumret(states: np.ndarray, excess: np.ndarray) -> np.ndarray:
    return np.argsort(-np.array([excess[states == s].sum() for s in range(K)]), kind="stable")


def online_windowed(loss: np.ndarray, first_target: int, jump_penalty: float, window: int = WINDOW) -> np.ndarray:
    n_targets = len(loss) - first_target
    if first_target - window + 1 < 0:
        raise ValueError("a target has fewer than window rows up to it")
    v = np.empty((n_targets, loss.shape[1]))
    out = np.empty(n_targets, dtype=int)
    first_start = first_target - window + 1
    for s in range(first_start, len(loss)):

        lo, hi = max(0, s - first_target), min(n_targets - 1, s - first_start - 1)
        if lo <= hi:
            vo = v[lo:hi + 1]
            v[lo:hi + 1] = loss[s] + np.minimum(vo, vo.min(axis=1, keepdims=True) + jump_penalty)
        if s - first_start < n_targets:
            v[s - first_start] = loss[s]
        if s >= first_target:
            out[s - first_target] = int(np.argmin(v[s - first_target]))
    return out


def fit_block(X: np.ndarray, excess: np.ndarray, grid=GRID, n_init: int = N_INIT, seed: int = SEED) -> list[dict]:
    train = slice(0, WINDOW)
    scaler = regime.Scaler.fit(X[train])
    Z = scaler.transform(X)
    out = []
    for lam in grid:
        fit = regime.fit_jump(Z[train], lam, K, None, n_init, seed)
        order = order_by_cumret(fit.states, excess[train])
        centroids = fit.centroids[order]
        states = np.argsort(order)[fit.states]
        labels = online_windowed(regime._loss_matrix(Z, centroids), WINDOW, lam)
        out.append({"lambda": lam, "centroids": centroids, "objective": fit.objective,
                    "fit_switches": int(np.sum(np.diff(states) != 0)), "fit_bear_share": float(states.mean()),
                    "cumret": [float(excess[train][states == s].sum()) for s in range(K)],
                    "scaler_mean": scaler.mean, "scaler_std": scaler.std, "labels": labels})
    return out


def fit_block_jumpmodels(X: np.ndarray, excess: np.ndarray, grid=GRID, n_init: int = N_INIT,
                         seed: int = SEED) -> list[dict]:
    train = slice(0, WINDOW)
    clipper = DataClipperStd(mul=CLIP_MUL).fit(X[train])
    scaler = StandardScalerPD().fit(clipper.transform(X[train]))
    Z = scaler.transform(clipper.transform(X))
    out = []
    for lam in grid:
        jm = JumpModel(n_components=K, jump_penalty=lam, n_init=n_init, random_state=seed)
        jm.fit(Z[train], excess[train], sort_by="cumret")
        states = np.asarray(jm.labels_, dtype=int)
        labels = np.array([int(jm.predict_online(Z[t - WINDOW + 1:t + 1])[-1]) for t in range(WINDOW, len(Z))])
        out.append({"lambda": lam, "centroids": np.asarray(jm.centers_), "objective": float(jm.val_),
                    "fit_switches": int(np.sum(np.diff(states) != 0)), "fit_bear_share": float(states.mean()),
                    "cumret": [float(excess[train][states == s].sum()) for s in range(K)],
                    "scaler_mean": scaler.scaler.mean_, "scaler_std": scaler.scaler.scale_, "labels": labels})
    return out


def _fit_block_job(args):
    implementation, *rest = args
    return (fit_block_jumpmodels if implementation == "jumpmodels" else fit_block)(*rest)


def online_labels(features: pd.DataFrame, excess: pd.Series, workers: int | None = None, grid=GRID,
                  implementation: str = "jumpmodels") -> tuple[pd.DataFrame, pd.DataFrame]:
    index = features.index
    X, eq = features.to_numpy(dtype=float), excess.to_numpy(dtype=float)
    refits = refit_positions(index)
    jobs = []
    for i, p in enumerate(refits):
        end = refits[i + 1] if i + 1 < len(refits) else len(index) - 1
        if end <= p:
            continue
        rows = slice(p - WINDOW + 1, end + 1)
        jobs.append((p, end, (implementation, X[rows], eq[rows], grid)))
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        results = list(pool.map(_fit_block_job, [j[2] for j in jobs]))
    labels = pd.DataFrame(np.nan, index=index[refits[0] + 1:], columns=[f"{g:g}" for g in grid])
    records = []
    for (p, end, _), result in zip(jobs, results):
        dates = index[p + 1:end + 1]
        for r in result:
            labels.loc[dates, f"{r['lambda']:g}"] = r["labels"]
            records.append({"refit": index[p].date().isoformat(), "window_start": index[p - WINDOW + 1].date().isoformat(),
                            "classifies_to": index[end].date().isoformat(), "lambda": r["lambda"],
                            "objective": r["objective"], "fit_switches": r["fit_switches"],
                            "fit_bear_share": r["fit_bear_share"], "cumret_bull": r["cumret"][BULL],
                            "cumret_bear": r["cumret"][BEAR],
                            "centroids": json.dumps(r["centroids"].tolist()),
                            "scaler_mean": json.dumps(np.asarray(r["scaler_mean"]).tolist()),
                            "scaler_std": json.dumps(np.asarray(r["scaler_std"]).tolist())})
    if labels.isna().any().any():
        raise ValueError("unlabelled days after the first refit")
    labels.index.name = "Date"
    return labels.astype(int), pd.DataFrame(records)


def strategy_excess(labels: pd.Series, excess: pd.Series) -> pd.Series:
    labels = labels.reindex(excess.index)
    weight = (labels == BULL).astype(float).where(labels.notna()).shift(DELAY)
    cost = COST * weight.diff().abs().fillna(0.0)
    return (weight * excess - cost).where(weight.notna())


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if len(r) > 1 and sd > 0 else float("nan")


def sharpe_se(s: float, n: int) -> float:
    return float(np.sqrt((TRADING_DAYS + s ** 2 / 2) / n)) if n > 1 and np.isfinite(s) else float("nan")


def select_lambdas(labels: pd.DataFrame, excess: pd.Series, validation_years: int = VALIDATION_YEARS,
                   rule: str = "best") -> pd.DataFrame:
    if rule not in SELECTION_RULES:
        raise ValueError(f"rule must be one of {SELECTION_RULES}")
    returns = pd.DataFrame({c: strategy_excess(labels[c], excess) for c in labels.columns})
    index = excess.index
    first_label = labels.index[0]
    rows = []
    for month in pd.period_range(labels.index[0].to_period("M") + 1, index[-1].to_period("M") + 1, freq="M"):
        start = month.start_time
        window_start = start - pd.DateOffset(years=validation_years)
        days = index[(index >= window_start) & (index < start)]
        if days[0] < first_label:
            continue
        window = returns.loc[days]
        s = {c: sharpe(window[c]) for c in labels.columns}
        values = np.array([s[c] if np.isfinite(s[c]) else -np.inf for c in labels.columns])
        best = int(np.argmax(values))
        row = {"month": str(month), "window_start": days[0].date().isoformat(),
               "window_end": days[-1].date().isoformat(), "n_days": len(days)}
        if rule == "one_se":
            se = {c: sharpe_se(s[c], int(window[c].notna().sum())) for c in labels.columns}
            within = np.flatnonzero(values >= values[best] - se[labels.columns[best]])
            row.update({"lambda": max(float(labels.columns[i]) for i in within),
                        "best_lambda": float(labels.columns[best]), **s, **{f"se_{c}": v for c, v in se.items()}})
        else:
            row.update({"lambda": float(labels.columns[best]), **s})
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


def final_labels(labels: pd.DataFrame, selection: pd.DataFrame, refits: pd.DataFrame,
                 lambda_timing: str = "paper") -> pd.DataFrame:
    period = labels.index.to_period("M")
    month = pd.Index(period.astype(str))
    if lambda_timing == "paper":
        last = labels.index.to_series().groupby(period).transform("max").to_numpy() == labels.index.to_numpy()
        month = pd.Index(np.where(last, (period + 1).astype(str), month))
    keep = month.isin(selection.index)
    days = labels.index[keep]
    lam = selection["lambda"].reindex(month[keep]).to_numpy()
    columns = [f"{x:g}" for x in lam]
    label = labels.loc[days].to_numpy()[np.arange(len(days)), [labels.columns.get_loc(c) for c in columns]]
    refit_dates = pd.DatetimeIndex(sorted(set(pd.to_datetime(refits["refit"]))))
    version = refit_dates[np.searchsorted(refit_dates, days, side="left") - 1]
    out = pd.DataFrame({"label": label, "lambda": lam, "model_version": version.strftime("%Y-%m-%d")}, index=days)
    out.index.name = "Date"
    return out


def monthly(daily: pd.DataFrame, start: str = MONTHLY_START, end: str = MONTHLY_END) -> pd.DataFrame:
    out = regime.monthly_labels(daily)
    return out.loc[pd.Period(start, "M").start_time:pd.Period(end, "M").start_time]


def distance_scores(daily: pd.DataFrame, refits: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    features, _, _ = load_inputs("jumpmodels")
    X = features.to_numpy(dtype=float)
    index = features.index
    online = labels.copy()
    online.columns = [f"{float(c):g}" for c in online.columns]
    fits = refits.assign(key=refits["lambda"].map(lambda v: f"{float(v):g}")).set_index(["refit", "key"])
    out = pd.Series(np.nan, index=daily.index, name="distance_score")
    for version, rows in daily.groupby("model_version"):
        p = index.get_loc(pd.Timestamp(version))
        train = slice(p - WINDOW + 1, p + 1)
        clipper = DataClipperStd(mul=CLIP_MUL).fit(X[train])
        scaler = StandardScalerPD().fit(clipper.transform(X[train]))
        np.testing.assert_allclose(scaler.scaler.mean_, json.loads(fits.loc[(version, "0"), "scaler_mean"]),
                                   rtol=1e-10, err_msg=f"gate: preprocessing of the {version} refit")
        Z = scaler.transform(clipper.transform(X[[index.get_loc(d) for d in rows.index]]))
        loss0 = regime._loss_matrix(Z, np.array(json.loads(fits.loc[(version, "0"), "centroids"])))
        if not np.array_equal(loss0.argmin(axis=1), online.loc[rows.index, "0"].to_numpy()):
            raise ValueError(f"gate: the lambda 0 centroids of the {version} refit do not give its online labels")
        for lam, part in rows.groupby("lambda"):
            centroids = np.array(json.loads(fits.loc[(version, f"{float(lam):g}"), "centroids"]))
            at = rows.index.get_indexer(part.index)
            out.loc[part.index] = regime.distance_score(Z[at], centroids)
    if out.isna().any():
        raise ValueError("days without a distance score")
    return out


def strategy_metrics(total: pd.Series, excess: pd.Series) -> dict:
    wealth = (1 + total).cumprod()
    years = len(total) / TRADING_DAYS
    return {"ann_return": float(wealth.iloc[-1] ** (1 / years) - 1),
            "ann_return_arithmetic": float(total.mean() * TRADING_DAYS),
            "ann_vol": float(total.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "sharpe": sharpe(excess),
            "max_drawdown": float((wealth / np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:] - 1).min())}


def replication(daily: pd.DataFrame, excess: pd.Series, rf: pd.Series) -> pd.DataFrame:
    lo, hi = REPLICATION
    labels = daily["label"]
    strat = strategy_excess(labels, excess).loc[lo:hi].dropna()
    total = strat + rf.loc[strat.index]
    in_window = labels.loc[lo:hi]
    ours = {"regime_shifts": int((in_window.diff().abs() > 0).sum()), "bear_share": float(in_window.mean()),
            **strategy_metrics(total, strat)}
    days = strat.index
    bh = {"regime_shifts": np.nan, "bear_share": np.nan,
          **strategy_metrics(excess.loc[days] + rf.loc[days], excess.loc[days])}
    rows = [{"metric": m, "ours": ours[m], "published": PUBLISHED.get(m, np.nan), "buy_and_hold": bh[m]}
            for m in ours]
    table = pd.DataFrame(rows)
    table.attrs["first_day"], table.attrs["last_day"] = days[0].date().isoformat(), days[-1].date().isoformat()
    return table


def fixed_lambda_table(labels: pd.DataFrame, excess: pd.Series, rf: pd.Series) -> pd.DataFrame:
    rows = []
    for c in labels.columns:
        t3 = labels[c].loc[TABLE3_PERIOD[0]:TABLE3_PERIOD[1]]
        rep = labels[c].loc[REPLICATION[0]:REPLICATION[1]]
        strat = strategy_excess(labels[c], excess).loc[REPLICATION[0]:REPLICATION[1]].dropna()
        rows.append({"lambda": float(c),
                     "shifts_per_year_1982_2023": (t3.diff().abs() > 0).sum() / (len(t3) / TRADING_DAYS),
                     "table3_shifts_per_year": TABLE3.get(float(c), np.nan),
                     "shifts_1990_2023": int((rep.diff().abs() > 0).sum()), "bear_share_1990_2023": float(rep.mean()),
                     **strategy_metrics(strat + rf.loc[strat.index], strat)})
    return pd.DataFrame(rows)


def lambda_path_summary(selection: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    lo, hi = (pd.Period(d, "M") for d in REPLICATION)
    months = pd.PeriodIndex(selection.index, freq="M")
    windows = {"1990-2023": selection[(months >= lo) & (months <= hi)], "full": selection}
    out = pd.DataFrame({name: w["lambda"].value_counts().reindex(GRID, fill_value=0) for name, w in windows.items()})
    out.index.name = "lambda"
    changes = {name: int((w["lambda"].diff().fillna(0) != 0).sum()) for name, w in windows.items()}
    return out, changes


def spell_stats(labels: pd.Series) -> dict:
    states = labels.to_numpy(dtype=int)
    switches = int(np.sum(np.diff(states) != 0))
    return {"n_months": len(states), "mean_spell_months": float(regime.spell_durations(states).mean()),
            "switches": switches, "switches_per_year": switches / (len(states) / 12),
            "bear_share": float(states.mean())}


def stored_online() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(OUT_DIR / "labels" / "online_labels.csv", index_col="Date", parse_dates=True)
    return labels, pd.read_csv(OUT_DIR / "model" / "refits.csv")


def validation_variant(name: str, labels: pd.DataFrame, refits: pd.DataFrame, excess: pd.Series) -> dict:
    years, rule = VALIDATION_VERSIONS[name]
    selection = select_lambdas(labels, excess, years, rule)
    daily = final_labels(labels, selection, refits, "paper")
    return {"selection": selection, "daily": daily, "monthly": monthly(daily)}


def _csv(table: pd.DataFrame, **kwargs) -> str:
    return table.to_csv(lineterminator="\n", **kwargs)


def _files(result: dict) -> dict[str, str]:
    return {"labels/labels_daily.csv": _csv(result["daily"]), "labels/labels_monthly.csv": _csv(result["monthly"]),
            "model/validation_sharpe.csv": _csv(result["selection"], float_format="%.6f"),
            "model/lambda_path.csv": _csv(result["selection"][["lambda"]])}


SHARPE_TOL = 1e-5


def gate_main_version(result: dict) -> None:
    for path, text in _files(result).items():
        if path == "model/validation_sharpe.csv":
            mine, theirs = result["selection"], pd.read_csv(OUT_DIR / path, index_col=0)
            numbers = [t.drop(columns="lambda").apply(pd.to_numeric, errors="coerce").to_numpy(float)
                       for t in (mine, theirs)]
            same = (list(theirs.columns) == [str(c) for c in mine.columns]
                    and theirs["lambda"].tolist() == mine["lambda"].tolist()
                    and np.allclose(*numbers, rtol=0, atol=SHARPE_TOL, equal_nan=True))
        else:
            same = (OUT_DIR / path).read_text(encoding="utf-8").replace("\r\n", "\n") == text
        if not same:
            raise AssertionError(f"gate: the 8-year version does not reproduce results/variants/shu/{path}")


def count_window(selection: pd.DataFrame) -> pd.DataFrame:
    months = pd.PeriodIndex(selection.index, freq="M")
    return selection[(months >= pd.Period(COUNT_YEARS[0], "M")) & (months <= pd.Period(COUNT_YEARS[1], "M"))]


def sensitivity_row(name: str, result: dict, main: pd.Series) -> dict:
    years, rule = VALIDATION_VERSIONS[name]
    window = count_window(result["selection"])
    counts = window["lambda"].value_counts().reindex(GRID, fill_value=0)
    labels = result["monthly"]["label"]
    if not labels.index.equals(main.index):
        raise ValueError(f"{name}: monthly labels on other months than shu's")
    return {"variant": name, "validation_years": years, "rule": rule,
            "first_selection": result["selection"].index[0], "n_selections": len(window),
            **{f"n_lambda_{lam:g}": int(n) for lam, n in counts.items()},
            "lambda_changes": int((window["lambda"].diff().fillna(0) != 0).sum()),
            **{k: v for k, v in spell_stats(labels).items() if k != "n_months"},
            "agree_with_shu": float((labels == main).mean())}


def write_version(name: str, result: dict, row: dict) -> None:
    root = model_variants.results_dir(name)
    for path, text in _files(result).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8", newline="")
    years, rule = VALIDATION_VERSIONS[name]
    window = count_window(result["selection"])
    summary = {
        "method": "Shu, Yu and Mulvey (2024) rolling lambda selection, validation window sensitivity (src/shu_monthly_lambda.py)",
        "variant": name, "base": "shu",
        "online_labels": "results/variants/shu/labels/online_labels.csv (shu's fits and online labels, not refitted)",
        "validation_years": years, "selection_rule": rule,
        "selection_rule_note": ("best: the highest validation Sharpe ratio, ties to the smaller lambda"
                                if rule == "best" else
                                "one_se: the largest lambda whose validation Sharpe ratio is at least the best's less "
                                "the best's standard error"),
        "sharpe_se": "Lo (2002), iid: sqrt((252 + SR^2 / 2) / n), SR annualised, n daily returns in the window",
        "lambda_grid": list(GRID), "window": WINDOW, "delay_days": DELAY, "cost_one_way": COST,
        "first_selection": result["selection"].index[0], "last_selection": result["selection"].index[-1],
        "lambda_counts": {f"{COUNT_YEARS[0]}..{COUNT_YEARS[1]}": {f"{lam:g}": int(n) for lam, n in
                          window["lambda"].value_counts().reindex(GRID, fill_value=0).items()}},
        "lambda_changes": row["lambda_changes"],
        "monthly_labels": [MONTHLY_START, MONTHLY_END], "monthly_spells": spell_stats(result["monthly"]["label"]),
        "agree_with_shu": row["agree_with_shu"],
    }
    (root / "model" / "fit_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


SENSITIVITY_NOTES = [
    "Shu, Yu and Mulvey (2024) lambda selection, validation window sensitivity (src/shu_monthly_lambda.py, VALIDATION_VERSIONS; "
    "Alternative selection: Shu, Yu and Mulvey (2024), Validation window). A grid fixed in advance: "
    "validation windows of 3, 5, 8 and 12 years with the highest Sharpe ratio (rule best), and 8 years with the "
    "one-standard-error rule (one_se: the largest lambda whose validation Sharpe ratio is at least the best's less "
    "the best's standard error, Lo (2002) iid, sqrt((252 + SR^2 / 2) / n)). All on shu's online labels per lambda "
    "(same 3,000-day window and refits); shu is the 8-year version.",
    f"n_lambda_<l>, n_selections and lambda_changes: the selections for the months {COUNT_YEARS[0]} to the last "
    "selection (2026), each month's lambda chosen at the end of the month before. mean_spell_months, switches, "
    f"switches_per_year and bear_share: the monthly labels {MONTHLY_START} to {MONTHLY_END} (the analysis period's "
    "signal months; shu.spell_stats). agree_with_shu: the share of those monthly labels equal to shu's.",
]


def sensitivity() -> pd.DataFrame:
    from src import results_tables

    labels, refits = stored_online()
    _, excess, _ = load_inputs("jumpmodels")
    results = {name: validation_variant(name, labels, refits, excess) for name in VALIDATION_VERSIONS}
    gate_main_version(results["shu"])
    main = results["shu"]["monthly"]["label"]
    rows = {name: sensitivity_row(name, r, main) for name, r in results.items()}
    for name in model_variants.SHU_VALIDATION_VARIANTS:
        write_version(name, results[name], rows[name])
    table = pd.DataFrame(list(rows.values()))
    out = SENSITIVITY_DIR / "tables" / "validation_window.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, out, SENSITIVITY_NOTES)
    return table


PHASE_FILES = {"simulation": ("runs.parquet", "runs_private.parquet", "sample_paths.parquet"),
               "tables": ("headline.csv", "paired.csv", "retirement_timing.csv", "costs.csv", "band_sensitivity.csv",
                          "private_investor.csv", "timing_decomposition.csv"),
               "diagnostics": ("strategy_sanity.csv", "phase7_first_look.csv")}
PLACEBO_KEYS = ["version", "strategy", "reference", "metric", "statistic"]


def gate_unchanged() -> None:
    from src.diagnostics import crash_reentry_rules, bond_signal_2022 as lim

    def same(name: str, kind: str, file: str) -> int:
        if file != "sample_paths.parquet":
            return lim._same(name, "shu", kind, file)
        mine, theirs = (pd.read_parquet(model_variants.subdir(kind, v, design=model_variants.design(name)) / file).drop(
                        columns=list(crash_reentry_rules.LABEL_COLUMNS)) for v in (name, "shu"))
        mine, theirs = (lim._unchanged_rows(t.assign(**{c: t[c].astype(str) for c in t.select_dtypes("category")}))
                        for t in (mine, theirs))
        if len(mine) == 0 or not mine.equals(theirs):
            raise AssertionError(f"gate: A, B, A2 or B2 in {name}/{kind}/{file} differ from shu")
        return len(mine)

    for name in model_variants.SHU_VALIDATION_VARIANTS:
        n = sum(same(name, kind, f) for kind, files in PHASE_FILES.items() for f in files)
        mine, theirs = (pd.read_csv(model_variants.subdir("placebo", v, design=model_variants.design(name)) / "placebo.csv",
                                    comment="#").query(
            "version == 'historical'").reset_index(drop=True) for v in (name, "shu"))
        refs = [t[PLACEBO_KEYS + ["reference_value"]] for t in (mine, theirs)]
        real = [t.loc[t["strategy"].isin(["B", "B2"]), PLACEBO_KEYS + ["real"]] for t in (mine, theirs)]
        if not (refs[0].equals(refs[1]) and real[0].equals(real[1])):
            raise AssertionError(f"gate: A, B, A2 or B2 in {name}'s placebo test differ from shu's")
        print(f"{name}: A, B, A2 and B2 identical to shu in {sum(map(len, PHASE_FILES.values()))} files ({n:,} rows) "
              "and in the placebo test's real and reference values")


def run(workers: int | None = None, implementation: str = "jumpmodels") -> dict:
    if implementation not in IMPLEMENTATIONS:
        raise ValueError(f"implementation must be one of {IMPLEMENTATIONS}")
    features, excess, rf = load_inputs(implementation)
    labels, refits = online_labels(features, excess, workers, implementation=implementation)
    selection = select_lambdas(labels, excess)
    daily = final_labels(labels, selection, refits, "paper" if implementation == "jumpmodels" else "month")
    month_labels = monthly(daily)
    return {"labels": labels, "refits": refits, "selection": selection, "daily": daily,
            "monthly": month_labels, "replication": replication(daily, excess, rf),
            "fixed_lambda": fixed_lambda_table(labels, excess, rf),
            "lambda_summary": lambda_path_summary(selection), "spells": spell_stats(month_labels["label"])}


def write(result: dict, implementation: str = "jumpmodels") -> None:
    labels, model, diagnostics = (out_dir(implementation) / kind for kind in ("labels", "model", "diagnostics"))
    for folder in (labels, model, diagnostics):
        folder.mkdir(parents=True, exist_ok=True)
    result["labels"].to_csv(labels / "online_labels.csv")
    result["refits"].to_csv(model / "refits.csv", index=False)
    result["selection"].to_csv(model / "validation_sharpe.csv", float_format="%.6f")
    result["selection"][["lambda"]].to_csv(model / "lambda_path.csv")
    result["daily"].to_csv(labels / "labels_daily.csv")
    result["monthly"].to_csv(labels / "labels_monthly.csv")
    result["fixed_lambda"].to_csv(diagnostics / "fixed_lambda.csv", index=False, float_format="%.6f")
    rep = result["replication"]
    rep.to_csv(diagnostics / "replication.csv", index=False, float_format="%.6f")
    counts, changes = result["lambda_summary"]
    summary = {
        "method": "Shu, Yu and Mulvey (2024) rolling lambda selection (src/shu_monthly_lambda.py)",
        "implementation": implementation,
        "features": list(FEATURES), "lambda_grid": list(GRID), "lambda_grid_note": "assumed; not stated in the paper",
        "window": WINDOW, "refit_months": list(REFIT_MONTHS), "validation_years": VALIDATION_YEARS,
        "delay_days": DELAY, "cost_one_way": COST, "n_init": N_INIT, "seed": SEED,
        "first_refit": result["refits"]["refit"].iloc[0], "last_refit": result["refits"]["refit"].iloc[-1],
        "first_selection": result["selection"].index[0], "last_selection": result["selection"].index[-1],
        "replication_days": [rep.attrs["first_day"], rep.attrs["last_day"]],
        "replication": rep.set_index("metric")[["ours", "published"]].to_dict(orient="index"),
        "lambda_counts": {k: {f"{lam:g}": int(n) for lam, n in v.items()} for k, v in counts.to_dict().items()},
        "lambda_changes": changes,
        "monthly_labels": [MONTHLY_START, MONTHLY_END], "monthly_spells": result["spells"],
    }
    (model / "fit_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


def main(implementation: str = "jumpmodels") -> None:
    t0 = time.perf_counter()
    result = run(implementation=implementation)
    write(result, implementation)
    if implementation == "jumpmodels":
        from src import regime_figure

        regime_figure.plot_variant("shu")
    print(f"{out_dir(implementation).relative_to(model_variants.ROOT)} in {(time.perf_counter() - t0) / 60:.1f} min")
    rep = result["replication"]
    print(f"Replication, {rep.attrs['first_day']} to {rep.attrs['last_day']}:")
    print(rep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(result["fixed_lambda"].round(3).to_string(index=False))
    counts, changes = result["lambda_summary"]
    print("Selected lambda, months chosen:")
    print(counts.to_string())
    print(f"lambda changes: {changes}")
    print(f"Monthly labels {MONTHLY_START} to {MONTHLY_END}: {result['spells']}")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["validation"]:
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print(sensitivity().to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    elif sys.argv[1:] == ["gate"]:
        gate_unchanged()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "jumpmodels")
