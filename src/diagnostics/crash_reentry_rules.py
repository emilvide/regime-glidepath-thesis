"""Alternative rules for fast crashes and for re-entering equities after a stressed spell. Not reported in the thesis.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from src import bootstrap, data, placebo_reorderings, portfolio, regime, model_variants
from src.diagnostics import bond_signal_2022 as lim

START = model_variants.DESIGN_TEST_TRAINING_START
TABLES = model_variants.FAST_CRASHES_ROOT / "tables"
BASE = model_variants.PART3_BASE


PART3_MEMBERS = model_variants.THREE_MEMBERS
TRAINING_END = DATA_END = "2000-09"
WF_TRAINING_END = "1980-09"
WF_START = "1980-11"
SWITCH_COST = lim.SWITCH_COST
CRASHES = (("1987", "1987-10", "1987-12"), ("1998", "1998-08", "1998-10"))
CRASH_SEARCH_MONTHS = 6
CRASH_STRIPS = {"1987": ("1987-07", "1988-06"), "1998": ("1998-05", "1999-04")}
YEARS = (1987, 1994, 1998)
INFLATION_WINDOWS = (("1973-74", "1973-01", "1974-12"), ("1979-81", "1979-01", "1981-12"),
                     ("1982", "1982-01", "1982-12"), ("1987", "1987-01", "1987-12"), ("1990", "1990-01", "1990-12"),
                     ("1994", "1994-01", "1994-12"), ("1998", "1998-01", "1998-12"))
RULE_WINDOWS = (("Volcker, rising yields", "1979-10", "1981-09"), ("Volcker, falling yields", "1981-10", "1982-08"),
                ("1994", "1994-02", "1994-11"))
MIN_SHARE = 0.5
PROXY_SAVER_AGE = 50
FREQUENCIES = ("monthly", "weekly", "daily")
DAILY_DELAY = 2
ACTUAL_START = "2001-01"
CRISIS_YEARS = (2008, 2020, 2022)

VERSIONS = {
    "current": BASE,
    "reentry1m": f"{BASE}_reentry1m",
    "reentry3m": f"{BASE}_reentry3m",
    "ensemble": model_variants.ENSEMBLE,
    "inflation3pct": f"{BASE}_inflation3pct",
    "inflationrising": f"{BASE}_inflationrising",
}

FOLLOWUP_VERSIONS = {f"trendstress{k}m": f"{BASE}_trendstress{k}m" for k in model_variants.TREND_STRESS_MONTHS}
ALL_VERSIONS = {**VERSIONS, **FOLLOWUP_VERSIONS}
FOLLOWUP_COMPARED = ("current", "reentry1m", "reentry3m", *FOLLOWUP_VERSIONS)
LONG_BEAR = ("1973-74", "1973-01", "1974-12")
FOLLOWUP_EPISODES = (LONG_BEAR, *CRASHES)
FOLLOWUP_STRIPS = {"1973-74": ("1972-10", "1975-06"), **CRASH_STRIPS}
FOLLOWUP_CRISIS_YEARS = (2001, 2002, 2008, 2020, 2022)
FOLLOWUP_CRISIS_VARIANTS = (BASE, model_variants.ENSEMBLE, f"{BASE}_reentry1m", f"{BASE}_reentry3m",
                            *FOLLOWUP_VERSIONS.values())


def month_index(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.Period(start, "M").start_time, pd.Period(end, "M").start_time, freq="MS")


def previous_month(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index) - pd.DateOffset(months=1)


def set_training_start(start: str) -> None:
    global START, TABLES
    lim.set_training_start(start)
    START = lim.START
    root = model_variants.FAST_CRASHES_ROOT
    TABLES = (root if START == model_variants.DESIGN_TEST_TRAINING_START else root / model_variants.sensitivity_dir(START).name) / "tables"


def spec(name: str, training_end: str) -> regime.Spec:
    return lim.load_spec(model_variants.spec(name), training_end)


def monthly_returns() -> pd.DataFrame:
    return lim.compounded(lim.daily_returns(), "M")


def daily_proxy_returns() -> pd.DataFrame:
    daily = lim.daily_returns()
    wealth = {c: (1 + daily[c].dropna()).cumprod() for c in daily}
    dates = daily.index
    out = pd.DataFrame({c: w.reindex(dates).ffill().pct_change() for c, w in wealth.items()}, index=dates)
    return out.iloc[1:].fillna(0.0)


def proxy_weights(states: np.ndarray, e2: np.ndarray) -> np.ndarray:
    states = np.asarray(states)
    equity = np.clip(np.asarray(e2, dtype=float) + portfolio.STATE_SIGN[states], 0.0, 1.0)
    cash = np.isin(states, portfolio.CASH_STATES)
    return np.stack([equity, np.where(cash, 0.0, 1 - equity), np.where(cash, 1 - equity, 0.0)], axis=1)


def run_weights(weights: np.ndarray, returns: pd.DataFrame, previous: np.ndarray) -> pd.DataFrame:
    r = returns[["spx", "ust10", "tbill"]].to_numpy(dtype=float)
    before = np.vstack([previous[None, :], weights[:-1]])
    turnover = 0.5 * np.abs(weights - before).sum(axis=1)
    gross = (weights * r).sum(axis=1)
    return pd.DataFrame({"r": gross - SWITCH_COST * turnover, "gross": gross, "tbill": returns["tbill"].to_numpy(),
                         "equity": weights[:, 0], "ust10_weight": weights[:, 1], "tbill_weight": weights[:, 2],
                         "turnover": turnover}, index=returns.index)


def version_states(version: str, labels: dict[str, pd.Series], months: pd.DatetimeIndex, spx: pd.Series,
                   inflation: pd.DataFrame) -> np.ndarray:
    name = ALL_VERSIONS[version]
    if model_variants.scaled(name):
        members = PART3_MEMBERS if name == model_variants.ENSEMBLE else model_variants.members(name)
        share = pd.concat([labels[m] for m in members], axis=1).mean(axis=1)
        return portfolio.strategy_c_states(portfolio.signal_labels(share, months), scaled=True)
    signals = portfolio.signal_labels(labels[BASE], months)
    k = model_variants.trailing_months(name)
    if k is not None:
        full = month_index(labels[BASE].index[1].strftime("%Y-%m"), months[-1].strftime("%Y-%m"))
        positive = pd.Series(portfolio.trailing_positive(spx.reindex(full).to_numpy(), k), index=full)
        if positive.reindex(full[k:]).isna().any():
            raise ValueError("version_states: S&P 500 returns missing for the re-entry rule")
        apply = portfolio.reentry_signals if model_variants.reentry(name) is not None else portfolio.trend_stress_signals
        rule = apply(portfolio.signal_labels(labels[BASE], full), positive.to_numpy())
        signals = pd.Series(rule, index=full).reindex(months).to_numpy()
    flag = model_variants.inflation_flag(name)
    infl = None if flag is None else portfolio.signal_labels(inflation[flag].astype(float), months)
    return portfolio.strategy_c_states(signals, model_variants.destination(name), inflation_signals=infl)


def saver_e2(months: pd.DatetimeIndex, start: str) -> np.ndarray:
    e2 = portfolio.private_equity_weight()
    offset = np.array([(pd.Period(m, "M") - pd.Period(start, "M")).n for m in months])
    ages = np.minimum(PROXY_SAVER_AGE + np.floor_divide(offset, 12), e2.index.max())
    return e2.loc[ages].to_numpy(dtype=float)


def monthly_proxy(version: str, labels: dict[str, pd.Series], window: pd.DatetimeIndex,
                  returns: pd.DataFrame, inflation: pd.DataFrame, start: str = WF_START) -> pd.DataFrame:
    months = window.insert(0, window[0] - pd.DateOffset(months=1))
    weights = proxy_weights(version_states(version, labels, months, returns["spx"], inflation),
                            saver_e2(months, start))
    return run_weights(weights[1:], returns.loc[window], weights[0])


def label_as_of(labels: pd.Series, cutoffs) -> np.ndarray:
    labels = labels.dropna()
    pos = np.searchsorted(labels.index.to_numpy(dtype="datetime64[ns]"),
                          pd.DatetimeIndex(cutoffs).to_numpy(dtype="datetime64[ns]"), side="right") - 1
    out = np.where(pos >= 0, labels.to_numpy(dtype=float)[np.maximum(pos, 0)], np.nan)
    return out


def frequency_signals(daily_labels: pd.Series, dates: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    if frequency == "monthly":
        cutoffs = (dates.to_period("M") - 1).end_time
    elif frequency == "weekly":
        cutoffs = (dates.to_period("W-FRI") - 1).end_time
    elif frequency == "daily":
        cutoffs = pd.DatetimeIndex([pd.Timestamp("1900-01-01")] * DAILY_DELAY).append(dates[:-DAILY_DELAY])
    else:
        raise ValueError(f"unknown frequency {frequency!r}")
    out = label_as_of(daily_labels, cutoffs)
    if frequency == "daily":
        out[:DAILY_DELAY] = np.nan
    return out


def daily_positions(daily_labels: pd.Series, dates: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    signal = frequency_signals(daily_labels, dates, frequency)
    return np.where(np.isnan(signal), np.nan, (signal == portfolio.CALM).astype(float))


def run_daily(equity: np.ndarray, r_equity: np.ndarray, r_bond: np.ndarray, previous: float) -> pd.DataFrame:
    before = np.concatenate([[previous], equity[:-1]])
    change = np.abs(equity - before)
    gross = equity * r_equity + (1 - equity) * r_bond
    return pd.DataFrame({"r": gross - SWITCH_COST * change, "gross": gross, "equity": equity, "turnover": change})


def to_monthly(daily: pd.Series) -> pd.Series:
    out = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    out.index = out.index.to_timestamp()
    return out


def max_drawdown(r) -> float:
    index = np.cumprod(1 + np.asarray(r, dtype=float))
    return float((index / np.maximum.accumulate(np.concatenate([[1.0], index]))[1:] - 1).min())


def metrics(monthly: pd.Series, rf: pd.Series, daily: pd.Series | None = None, equity=None, turnover=None) -> dict:
    r, f = monthly.to_numpy(dtype=float), rf.reindex(monthly.index).to_numpy(dtype=float)
    vol = r.std(ddof=1) * np.sqrt(12)
    years = len(r) / 12
    row = {"ann_return": float(np.prod(1 + r) ** (1 / years) - 1), "ann_vol": float(vol),
           "sharpe": float(12 * (r - f).mean() / ((r - f).std(ddof=1) * np.sqrt(12))), "max_drawdown": max_drawdown(r)}
    if daily is not None:
        row["max_drawdown_daily"] = max_drawdown(daily)
    for year in sorted(set(monthly.index.year) & set(YEARS + CRISIS_YEARS)):
        row[f"return_{year}"] = float((1 + monthly[monthly.index.year == year]).prod() - 1)
    if equity is not None:
        row["mean_equity_weight"] = float(np.mean(equity))
    if turnover is not None:
        row["switches_per_year"] = float((np.asarray(turnover) > 0).sum() / years)
        row["turnover_per_year"] = float(np.sum(turnover) / years)
    return row


def episode_periods(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return np.flatnonzero((index >= pd.Period(start, "M").start_time) & (index <= pd.Period(end, "M").end_time))


def exit_reentry(equity: pd.Series, level: pd.Series, start: str, end: str) -> dict:
    index = equity.index
    w = equity.to_numpy(dtype=float)
    stop = (pd.Period(end, "M") + CRASH_SEARCH_MONTHS).end_time
    first = int(index.searchsorted(pd.Period(start, "M").start_time))
    out = np.flatnonzero((w[first:] < 1) & (index[first:] <= stop))
    row = {"exit": "", "reentry": "", "periods_out": np.nan}
    if len(out):
        e = first + out[0]
        while e > 0 and w[e - 1] < 1:
            e -= 1
        back = np.flatnonzero(w[e:] == 1)
        row["exit"] = index[e].strftime("%Y-%m-%d")
        if len(back):
            row["reentry"] = index[e + back[0]].strftime("%Y-%m-%d")
            row["periods_out"] = int(back[0])
    inside = episode_periods(index, start, end)
    trough = inside[np.argmin(level.reindex(index[inside]).to_numpy(dtype=float))]
    row["trough"] = index[trough].strftime("%Y-%m-%d")
    out_after = np.flatnonzero((w[trough:] < 1) & (index[trough:] <= stop))
    if not len(out_after):
        row["reentry_lag"] = 0
    else:
        o = trough + out_after[0]
        back = np.flatnonzero(w[o:] == 1)
        row["reentry_lag"] = int(o + back[0] - trough) if len(back) else np.nan
    return row


def spx_levels(freq: str, dates: pd.DatetimeIndex) -> pd.Series:
    tr = data.load_training_spx_total_return()["SPX_TR"]
    if freq == "M":
        monthly = tr.groupby(tr.index.to_period("M")).last()
        monthly.index = monthly.index.to_timestamp()
        return monthly.reindex(dates)
    return pd.Series(label_as_of(tr, dates), index=dates)


def crash_rows(period: str, positions: dict[str, pd.Series], levels: pd.Series) -> list[dict]:
    rows = []
    for version, equity in positions.items():
        for name, start, end in CRASHES:
            rows.append({"period": period, "version": version, "episode": name,
                         **exit_reentry(equity, levels, start, end)})
    return rows


def in_sample() -> regime.RunResult:
    result = lim.fit(spec(BASE, TRAINING_END), model_variants.jump_penalty(BASE), DATA_END)
    stored = pd.read_csv(model_variants.subdir("labels", BASE) / "labels_daily.csv", parse_dates=["Date"],
                         index_col="Date")["label"]
    mine = result.labels_daily["label"].astype(int)
    if not mine.equals(stored.loc[mine.index].astype(int)):
        raise AssertionError(f"gate: the in-sample labels differ from the stored labels of {BASE}")
    return result


def inflation_table(inflation: pd.DataFrame, labels: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, start, end in INFLATION_WINDOWS:
        months = month_index(start, end)
        w = inflation.loc[months]
        signals = portfolio.signal_labels(labels, months)
        stressed = signals == portfolio.STRESSED
        row = {"window": name, "start": start, "end": end, "n_months": len(months),
               "mean_inflation_yoy": float(w["inflation_yoy"].mean()),
               "min_inflation_yoy": float(w["inflation_yoy"].min()),
               "max_inflation_yoy": float(w["inflation_yoy"].max()), "stressed_months": int(stressed.sum())}
        for destination, flag in model_variants.INFLATION_FLAGS.items():
            high = portfolio.signal_labels(inflation[flag].astype(float), months) == 1
            row[f"share_high_{flag}"] = float(w[flag].mean())
            row[f"cash_months_{flag}"] = int((stressed & high).sum())
            row[f"bond_months_{flag}"] = int((stressed & ~high).sum())
        r = (1 + returns.loc[months]).prod() - 1
        row.update(spx_return=r["spx"], ust10_return=r["ust10"], tbill_return=r["tbill"])
        rows.append(row)
    return pd.DataFrame(rows)


def rule_window_table(inflation: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, start, end in RULE_WINDOWS:
        months = month_index(start, end)
        r = (1 + returns.loc[months]).prod() - 1
        right = "cash" if r["tbill"] > r["ust10"] else "bonds"
        row = {"window": name, "start": start, "end": end, "tbill_return": r["tbill"], "ust10_return": r["ust10"],
               "right_destination": right}
        for flag in model_variants.INFLATION_FLAGS.values():
            high = inflation.loc[months, flag].to_numpy(dtype=bool)
            share = float(high.mean() if right == "cash" else (~high).mean())
            row[f"share_right_{flag}"] = share
            row[f"passes_{flag}"] = bool(share >= MIN_SHARE)
        rows.append(row)
    return pd.DataFrame(rows)


def crash_strip(labels: pd.Series, returns: pd.DataFrame, inflation: pd.DataFrame, strips: dict = CRASH_STRIPS,
                versions: tuple = ("current", "reentry1m", "reentry3m")) -> pd.DataFrame:
    out = []
    labels_all = {BASE: labels}
    for name, (start, end) in strips.items():
        months = month_index(start, end)
        row = pd.DataFrame({"episode": name, "spx_return": returns.loc[months, "spx"].to_numpy(),
                            "label": labels.reindex(months).to_numpy(),
                            "signal_label": portfolio.signal_labels(labels, months)}, index=months)
        for k in model_variants.REENTRY_MONTHS:
            row[f"trailing_{k}m_positive"] = portfolio.trailing_positive(
                returns["spx"].reindex(month_index("1969-02", end)).to_numpy(), k)[-len(months):]
        for version in versions:
            states = version_states(version, labels_all, months, returns["spx"], inflation)
            row[f"equity_{version}"] = proxy_weights(states, np.zeros(len(months)))[:, 0]
        out.append(row)
    return pd.concat(out).rename_axis("Date")


def training() -> None:
    start = time.perf_counter()
    result = in_sample()
    labels = result.labels_monthly["label"].astype(int).astype(float)
    daily_labels = result.labels_daily["label"].astype(float)
    returns = monthly_returns()
    inflation = data.load_inflation()
    TABLES.mkdir(parents=True, exist_ok=True)
    labels.rename("label").to_frame().to_csv(TABLES / "training_labels.csv")


    months = month_index("1970-02", TRAINING_END)
    monthly_positions = {v: pd.Series(proxy_weights(version_states(v, {BASE: labels}, months, returns["spx"],
                                                                   inflation), np.zeros(len(months)))[:, 0],
                                      index=months) for v in ("current", "reentry1m", "reentry3m")}
    rows = crash_rows("monthly", monthly_positions, spx_levels("M", months))
    dates = daily_proxy_returns().loc[:pd.Period(TRAINING_END, "M").end_time].index
    dates = dates[dates >= pd.Timestamp("1970-01-01")]
    daily_pos = {f: pd.Series(daily_positions(daily_labels, dates, f), index=dates) for f in FREQUENCIES}
    rows += crash_rows("daily", daily_pos, spx_levels("D", dates))
    crashes = pd.DataFrame(rows)
    crashes.to_csv(TABLES / "training_crashes.csv", index=False)
    strip = crash_strip(labels, returns, inflation)
    strip.to_csv(TABLES / "training_crash_months.csv", float_format="%.6f")


    windows = inflation_table(inflation, labels, returns)
    windows.to_csv(TABLES / "training_inflation.csv", index=False, float_format="%.6f")
    rule = rule_window_table(inflation, returns)
    rule.to_csv(TABLES / "training_inflation_rule.csv", index=False, float_format="%.6f")
    print(f"training checks in {time.perf_counter() - start:.0f} s")
    print_training(crashes, strip, windows, rule)


def print_training(crashes, strip, windows, rule) -> None:
    pct = lambda v: "" if pd.isna(v) else f"{v:+.1%}"
    print("Ideas 1 and 3: exit and re-entry around the fast crashes, in-sample labels (jump_lambda20, "
          "training model). Monthly versions in months, daily-engine frequencies in trading days;")
    print("reentry_lag = periods from the S&P 500 TR trough to the re-entry ending the first spell out of equities "
          "at or after it (0 if none).")
    print(crashes.to_string(index=False))
    shown = strip.copy()
    shown["spx_return"] = shown["spx_return"].map(pct)
    shown.index = shown.index.strftime("%Y-%m")
    print(shown.to_string(float_format=lambda v: f"{v:.0f}"))
    print("Idea 4: the inflation indicator (CPIAUCSL year on year, lagged one month) and the destination in the "
          "stressed months of the in-sample labels:")
    w = windows.copy()
    for c in ("mean_inflation_yoy", "min_inflation_yoy", "max_inflation_yoy", "spx_return", "ust10_return",
              "tbill_return"):
        w[c] = w[c].map(pct)
    for c in [c for c in w if c.startswith("share_high")]:
        w[c] = w[c].map(lambda v: f"{v:.0%}")
    print(w.drop(columns=["start", "end"]).to_string(index=False))
    r = rule.copy()
    for c in ("tbill_return", "ust10_return"):
        r[c] = r[c].map(pct)
    for c in [c for c in r if c.startswith("share_right")]:
        r[c] = r[c].map(lambda v: f"{v:.0%}")
    print(r.to_string(index=False))


def walk_forward_fits() -> dict[str, regime.RunResult]:
    names = list(PART3_MEMBERS)
    results = lim.parallel([(spec(n, WF_TRAINING_END), model_variants.jump_penalty(n), DATA_END) for n in names])
    out = dict(zip(names, results))
    stored = pd.read_csv(lim.TABLES / "walk_forward_labels.csv", parse_dates=["Date"], index_col="Date")[BASE]
    mine = lim.monthly(out[BASE])
    if not mine.equals(stored.loc[mine.index].astype(int)):
        raise AssertionError("gate: the walk-forward labels of the base differ from those of the 2022 limitation")
    return out


def walk_forward_table(labels: dict[str, pd.Series], daily_labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = monthly_returns()
    inflation = data.load_inflation()
    window = month_index(WF_START, DATA_END)
    rows, crash = [], []
    positions = {}
    for version in VERSIONS:
        p = monthly_proxy(version, labels, window, returns, inflation)
        rows.append({"version": version, "variant": VERSIONS[version], "engine": "monthly", "frequency": "monthly",
                     **metrics(p["r"], p["tbill"], equity=p["equity"], turnover=p["turnover"])})
        positions[version] = p["equity"]

    part2 = lim.proxy_returns(labels[BASE], pd.Series(dtype=float), "bonds", window, returns)
    if not np.allclose(part2["r"].to_numpy(), monthly_proxy("current", labels, window, returns, inflation)["r"],
                       rtol=0, atol=1e-15):
        raise AssertionError("gate: the current proxy differs from limitation_2022.proxy_returns")
    full = month_index("1980-01", DATA_END)
    full_pos = {}
    for version in ("current", "reentry1m", "reentry3m"):
        months = full.insert(0, full[0] - pd.DateOffset(months=1))
        states = version_states(version, labels, months, returns["spx"], inflation)
        full_pos[version] = pd.Series(proxy_weights(states, np.zeros(len(months)))[1:, 0], index=full)
    crash += crash_rows("monthly", full_pos, spx_levels("M", full))


    daily = daily_proxy_returns()
    days = daily.loc[pd.Period(WF_START, "M").start_time:pd.Period(DATA_END, "M").end_time]
    before = daily.index[daily.index < days.index[0]]
    calendar = before[-DAILY_DELAY - 1:].append(days.index)
    daily_pos = {}
    for frequency in FREQUENCIES:
        equity = daily_positions(daily_labels, calendar, frequency)
        if np.isnan(equity[DAILY_DELAY:]).any():
            raise ValueError("walk-forward: a daily label is missing")
        held = equity[-len(days):]
        run = run_daily(held, days["spx"].to_numpy(), days["ust10"].to_numpy(), equity[-len(days) - 1])
        run.index = days.index
        m = to_monthly(run["r"])
        if frequency == "monthly":
            gross = to_monthly(run["gross"])
            p = monthly_proxy("current", labels, window, returns, inflation)
            if not np.allclose(gross.to_numpy(), p["gross"].to_numpy(), rtol=0, atol=1e-12):
                raise AssertionError("gate: the daily proxy at monthly frequency differs from the monthly proxy")
        rows.append({"version": f"{frequency}" if frequency != "monthly" else "monthly_daily_engine",
                     "variant": BASE, "engine": "daily", "frequency": frequency,
                     **metrics(m, to_monthly(days["tbill"]), daily=run["r"], equity=held, turnover=run["turnover"])})
        daily_pos[frequency] = pd.Series(held, index=days.index)
    crash += crash_rows("daily", daily_pos, spx_levels("D", days.index))
    for asset in ("spx", "ust10", "tbill"):
        r = returns.loc[window, asset]
        rows.append({"version": f"100% {asset}", "variant": "", "engine": "monthly", "frequency": "",
                     **metrics(r, returns.loc[window, "tbill"])})
    return pd.DataFrame(rows), pd.DataFrame(crash)


def walkforward() -> None:
    start = time.perf_counter()
    fits = walk_forward_fits()
    labels = {n: lim.monthly(r).astype(float) for n, r in fits.items()}
    daily_labels = fits[BASE].labels_daily["label"].astype(float)
    table, crashes = walk_forward_table(labels, daily_labels)
    TABLES.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(labels)
    out["stressed_share"] = out[list(PART3_MEMBERS)].mean(axis=1)
    out.rename_axis("Date").to_csv(TABLES / "walk_forward_labels.csv", float_format="%.6f")
    daily_labels.rename("label").rename_axis("Date").to_frame().to_csv(TABLES / "walk_forward_daily_labels.csv")
    table.to_csv(TABLES / "walk_forward.csv", index=False, float_format="%.6f")
    crashes.to_csv(TABLES / "walk_forward_crashes.csv", index=False)
    print(f"walk-forward in {time.perf_counter() - start:.0f} s")
    print_walk_forward(table, crashes)
    decide()


def print_walk_forward(table: pd.DataFrame, crashes: pd.DataFrame) -> None:
    pct = lambda v: "" if pd.isna(v) else f"{v:+.1%}"
    cols = ["version", "frequency", "ann_return", "ann_vol", "sharpe", "max_drawdown", "max_drawdown_daily",
            "return_1987", "return_1994", "return_1998"]
    shown = table[cols].copy()
    for c in cols[2:]:
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}") if c == "sharpe" else shown[c].map(pct)
    print(shown.to_string(index=False))
    print(crashes.to_string(index=False))


def common_condition(v: pd.Series, current: pd.Series, drawdown: str = "max_drawdown") -> dict[str, bool]:
    return {"sharpe_at_least_current": bool(v["sharpe"] >= current["sharpe"]),
            "drawdown_no_larger": bool(v[drawdown] >= current[drawdown])}


def faster_reentry(crashes: pd.DataFrame, period: str, version: str, reference: str) -> dict[str, bool]:
    lag = crashes[crashes["period"] == period].set_index(["version", "episode"])["reentry_lag"]
    mine = [lag[(version, e)] for e, _, _ in CRASHES]
    ref = [lag[(reference, e)] for e, _, _ in CRASHES]
    no_later = all(m <= r for m, r in zip(mine, ref))
    return {"reentry_no_later_both": bool(no_later), "reentry_earlier_one": bool(any(m < r for m, r in zip(mine, ref)))}


def decide() -> pd.DataFrame:
    table = pd.read_csv(TABLES / "walk_forward.csv").set_index("version")
    crashes = pd.read_csv(TABLES / "walk_forward_crashes.csv", dtype={"episode": str})
    rule = pd.read_csv(TABLES / "training_inflation_rule.csv")
    current = table.loc["current"]
    rows = []
    for version in ("reentry1m", "reentry3m"):
        checks = {**common_condition(table.loc[version], current), **faster_reentry(crashes, "monthly", version,
                                                                                     "current")}
        rows.append({"idea": "1 re-entry", "version": version, **checks})
    rows.append({"idea": "2 ensemble", "version": "ensemble", **common_condition(table.loc["ensemble"], current)})
    monthly_daily = table.loc["monthly_daily_engine"]
    for version in ("weekly", "daily"):
        checks = {**common_condition(table.loc[version], monthly_daily, "max_drawdown_daily"),
                  **faster_reentry(crashes, "daily", version, "monthly")}
        rows.append({"idea": "3 frequency", "version": version, **checks})
    for version, flag in (("inflation3pct", "high_3pct"), ("inflationrising", "high_rising")):
        right = {f"right_destination_{w.split(',')[0].lower().replace(' ', '_')}"
                 f"{'_' + w.split(', ')[1].split()[0] if ',' in w else ''}": bool(p)
                 for w, p in zip(rule["window"], rule[f"passes_{flag}"])}
        rows.append({"idea": "4 inflation", "version": version, **common_condition(table.loc[version], current),
                     **right})
    out = pd.DataFrame(rows)
    checks = [c for c in out.columns if c not in ("idea", "version")]
    out["passes"] = out[checks].apply(lambda r: bool(r.dropna().astype(bool).all()), axis=1)
    out["walk_forward_sharpe"] = [table.loc[v, "sharpe"] for v in out["version"]]
    proposed = []
    for idea, group in out.groupby("idea", sort=False):
        passing = group[group["passes"]]
        proposed.append(passing.sort_values("walk_forward_sharpe", ascending=False)["version"].iloc[0]
                        if len(passing) else "")
    out["proposed"] = out["version"].isin([p for p in proposed if p])
    out.to_csv(TABLES / "decision.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.T.to_string(header=False))
    print("Proposed design changes: " + (", ".join(p for p in proposed if p) or "none"))
    return out


def ensemble_labels(name: str = model_variants.ENSEMBLE) -> pd.DataFrame:
    members = model_variants.members(name)
    frames = {m: pd.read_csv(model_variants.labels_path(m), parse_dates=["Date"], index_col="Date")["label"] for m in members}
    index = frames[members[0]].index
    if any(not f.index.equals(index) for f in frames.values()):
        raise ValueError("ensemble: the members' labels have different months")
    out = pd.DataFrame({f"label_{m}": f.astype(int) for m, f in frames.items()}, index=index)
    out.insert(0, "stressed_share", out.mean(axis=1))
    out.insert(1, "label", (out["stressed_share"] > 0.5).astype(int))
    return out.rename_axis("Date")


def ensemble(name: str = model_variants.ENSEMBLE) -> None:
    out = ensemble_labels(name)
    path = model_variants.labels_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, float_format="%.10f")
    analysis = out.loc[pd.Period("2000-09", "M").start_time:pd.Period("2026-07", "M").start_time, "stressed_share"]
    print(f"{path.relative_to(model_variants.ROOT)}: {len(out)} months; 2000-09 to 2026-07, share of months at s = 0, 1/3, "
          f"2/3, 1: " + ", ".join(f"{(np.isclose(analysis, s)).mean():.0%}" for s in portfolio.STRESSED_SHARES))


def actual_inputs() -> dict:
    daily = data.load_private_daily().iloc[1:]
    daily = daily.loc[pd.Period(ACTUAL_START, "M").start_time:]
    labels = pd.read_csv(model_variants.subdir("labels", BASE) / "labels_daily.csv", parse_dates=["Date"],
                         index_col="Date")["label"].astype(float)
    months = month_index(ACTUAL_START, "2026-08")
    e2 = portfolio.private_equity_weight()
    offset = np.array([(pd.Period(m, "M") - pd.Period("2000-10", "M")).n for m in months])
    ages = np.minimum(placebo_reorderings.HIST_START_AGE + offset // 12, e2.index.max())
    return {"daily": daily, "labels": labels, "months": months, "e2": pd.Series(e2.loc[ages].to_numpy(), index=months),
            "cibor": data.load_rates()["cibor_md"]}


def actual_a2(ctx: dict) -> pd.DataFrame:
    daily = ctx["daily"]
    rows = []
    previous = ctx["e2"].iloc[0]
    for month, group in daily.groupby(daily.index.to_period("M")):
        target = ctx["e2"].loc[month.start_time]
        we, wb = np.cumprod(1 + group["GDDUWI_DKK_ret"].to_numpy()), np.cumprod(1 + group["LEATTREU_ret"].to_numpy())
        value = target * we + (1 - target) * wb
        gross = value / np.concatenate([[1.0], value[:-1]]) - 1
        equity_start = target * np.concatenate([[1.0], we[:-1]]) / np.concatenate([[1.0], value[:-1]])
        cost = np.zeros(len(group))
        cost[0] = SWITCH_COST * abs(target - previous)
        previous = target
        rows.append(pd.DataFrame({"r": gross - cost, "gross": gross, "equity": equity_start,
                                  "turnover": cost / SWITCH_COST}, index=group.index))
    return pd.concat(rows)


def actual_c2(ctx: dict, frequency: str) -> pd.DataFrame:
    daily = ctx["daily"]

    calendar = data.load_private_daily().index
    full = pd.bdate_range(end=calendar[0] - pd.Timedelta(days=1), periods=DAILY_DELAY + 1).append(calendar)
    equity = pd.Series(daily_positions(ctx["labels"], full, frequency), index=full)
    held = equity.loc[daily.index].to_numpy()
    if np.isnan(held).any():
        raise ValueError("actual: a label is missing")
    previous = equity.iloc[full.get_loc(daily.index[0]) - 1]
    run = run_daily(held, daily["GDDUWI_DKK_ret"].to_numpy(), daily["LEATTREU_ret"].to_numpy(), previous)
    run.index = daily.index
    return run


def actual() -> pd.DataFrame:
    start = time.perf_counter()
    ctx = actual_inputs()
    runs = {"A2": actual_a2(ctx), **{f"C2 {f}": actual_c2(ctx, f) for f in FREQUENCIES}}

    hist = lim.historical_returns(BASE)
    for name, key in (("A2", "A2"), ("C2 monthly", "C2")):
        mine = to_monthly(runs[name]["gross"])
        theirs = hist[key].loc[mine.index]

        if not np.allclose(mine.to_numpy(), theirs.to_numpy(), rtol=0, atol=1e-8):
            raise AssertionError(f"gate: the daily {name} differs from the historical path by "
                                 f"{np.abs(mine.to_numpy() - theirs.to_numpy()).max():.2g}")
    rows = []
    for name, run in runs.items():
        for cost in ("net", "gross"):
            r = run["r"] if cost == "net" else run["gross"]
            rows.append({"strategy": name, "costs": cost,
                         **metrics(to_monthly(r), ctx["cibor"], daily=r, equity=run["equity"],
                                   turnover=run["turnover"])})
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "actual_frequency.csv", index=False, float_format="%.6f")
    pd.DataFrame({n: run["r"] for n, run in runs.items()}).rename_axis("Date").to_csv(
        TABLES / "actual_frequency_daily.csv", float_format="%.10g")
    print(f"actual portfolio in {time.perf_counter() - start:.0f} s")
    pct = lambda v: f"{v:+.1%}"
    shown = table[table["costs"] == "net"].drop(columns="costs").set_index("strategy").T
    print(shown.to_string(float_format=lambda v: f"{v:.3f}"))
    return table


def crisis() -> pd.DataFrame:
    active = model_variants.current()
    rows = []
    try:
        for name in (BASE, *model_variants.PART3_VARIANTS):
            returns = lim.historical_returns(name)
            sanity = pd.read_csv(model_variants.subdir("diagnostics", name) / "strategy_sanity.csv", index_col="strategy")
            for strategy, r in returns.items():
                for year in CRISIS_YEARS:
                    value = float((1 + r[r.index.year == year]).prod() - 1)
                    if strategy in ("A", "C") and year in (2008, 2022):
                        if abs(value - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                            raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity")
                    rows.append({"variant": name, "strategy": strategy, "costs": "gross", "year": year,
                                 "return": value})
    finally:
        model_variants.use(active)
    actual_table = pd.read_csv(TABLES / "actual_frequency.csv")
    for _, row in actual_table[actual_table["costs"] == "net"].iterrows():
        for year in CRISIS_YEARS:
            rows.append({"variant": f"{BASE} (actual daily, idea 3)", "strategy": row["strategy"], "costs": "net 10bp",
                         "year": year, "return": row[f"return_{year}"]})
    table = pd.DataFrame(rows)
    for strategy in ("A", "A2"):
        gross = table[(table["strategy"] == strategy) & (table["costs"] == "gross")]
        if gross.groupby("year")["return"].nunique().max() != 1:
            raise AssertionError(f"gate: {strategy} differs between variants")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "crisis_returns.csv", index=False, float_format="%.6f")
    wide = table.pivot_table(index=["variant", "costs"], columns=["strategy", "year"], values="return", sort=False)
    with pd.option_context("display.width", 250):
        print(wide.map(lambda v: "" if pd.isna(v) else f"{v:+.1%}").to_string())
    return table


def out_spells(equity: pd.Series, start: str, stop: str) -> str:
    out = equity.to_numpy(dtype=float) < 1
    index = equity.index
    lo, hi = pd.Period(start, "M").start_time, pd.Period(stop, "M").end_time
    spells, i = [], 0
    while i < len(out):
        if not out[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(out) and out[j + 1]:
            j += 1
        if index[j] >= lo and index[i] <= hi:
            spells.append(f"{index[i]:%Y-%m} to {index[j]:%Y-%m}")
        i = j + 1
    return "; ".join(spells)


def followup_episode_rows(period: str, positions: dict[str, pd.Series], proxies: dict[str, pd.DataFrame],
                          levels: pd.Series, returns: pd.DataFrame, episodes=FOLLOWUP_EPISODES) -> list[dict]:
    rows = []
    for version, equity in positions.items():
        for name, start, end in episodes:
            months = month_index(start, end)
            r = (1 + returns.loc[months]).prod() - 1
            stop = (pd.Period(end, "M") + CRASH_SEARCH_MONTHS).strftime("%Y-%m")
            rows.append({"period": period, "version": version, "episode": name,
                         **exit_reentry(equity, levels, start, end),
                         "months": len(months), "months_in_equities": int((equity.reindex(months) == 1).sum()),
                         "out_spells": out_spells(equity, start, stop),
                         "c2_return": float((1 + proxies[version]["r"].reindex(months)).prod() - 1),
                         "spx_return": r["spx"], "ust10_return": r["ust10"]})
    return rows


def followup_positions(labels: pd.Series, full: pd.DatetimeIndex, returns: pd.DataFrame,
                       inflation: pd.DataFrame) -> tuple[dict, dict]:
    positions, proxies = {}, {}
    months = full.insert(0, full[0] - pd.DateOffset(months=1))
    for version in FOLLOWUP_COMPARED:
        states = version_states(version, {BASE: labels}, months, returns["spx"], inflation)
        positions[version] = pd.Series(proxy_weights(states, np.zeros(len(months)))[1:, 0], index=full)
        proxies[version] = monthly_proxy(version, {BASE: labels}, full, returns, inflation,
                                         start=full[0].strftime("%Y-%m"))
    return positions, proxies


def followup_training() -> None:
    labels = pd.read_csv(TABLES / "training_labels.csv", parse_dates=["Date"], index_col="Date")["label"]
    stored = portfolio.load_labels(model_variants.labels_path(BASE)).loc[labels.index]
    if not labels.equals(stored):
        raise AssertionError("gate: training_labels.csv differs from the stored labels of the base")
    returns = monthly_returns()
    inflation = data.load_inflation()
    full = month_index("1970-02", TRAINING_END)
    positions, proxies = followup_positions(labels, full, returns, inflation)
    episodes = pd.DataFrame(followup_episode_rows("in-sample", positions, proxies, spx_levels("M", full), returns))
    part3 = pd.read_csv(TABLES / "training_crashes.csv", dtype={"episode": str})
    part3 = part3[part3["period"] == "monthly"].set_index(["version", "episode"])
    for _, row in episodes[episodes["version"].isin(VERSIONS) & episodes["episode"].isin(part3.index.levels[1])].iterrows():
        for c in ("exit", "reentry", "trough", "reentry_lag"):
            if str(row[c]) != str(part3.loc[(row["version"], row["episode"]), c]):
                raise AssertionError(f"gate: {row['version']} {row['episode']} {c} differs from training_crashes.csv")
    strip =crash_strip(labels, returns, inflation, FOLLOWUP_STRIPS, FOLLOWUP_COMPARED)
    TABLES.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(TABLES / "followup_training.csv", index=False, float_format="%.6f")
    strip.to_csv(TABLES / "followup_training_months.csv", float_format="%.6f")
    print_followup_episodes("Training-period checks, in-sample labels (jump_lambda20, training model 1970-01 to "
                            "2000-09); months; C2 proxy net of 10bp, full switching:", episodes)


def print_followup_episodes(title: str, episodes: pd.DataFrame) -> None:
    pct = lambda v: f"{v:+.1%}"
    shown = episodes.copy()
    for c in ("exit", "reentry", "trough"):
        shown[c] = shown[c].str[:7]
    for c in ("c2_return", "spx_return", "ust10_return"):
        shown[c] = shown[c].map(pct)
    print(title)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(shown.drop(columns=["period", "months"]).to_string(index=False))


def followup_walkforward() -> None:
    stored = pd.read_csv(TABLES / "walk_forward_labels.csv", parse_dates=["Date"], index_col="Date")[BASE]
    part2 = pd.read_csv(lim.TABLES / "walk_forward_labels.csv", parse_dates=["Date"], index_col="Date")[BASE]
    if not stored.astype(int).equals(part2.loc[stored.index].astype(int)):
        raise AssertionError("gate: the walk-forward labels of the base differ from those of the 2022 limitation")
    labels = stored.astype(float)
    returns = monthly_returns()
    inflation = data.load_inflation()
    window = month_index(WF_START, DATA_END)
    part3 = pd.read_csv(TABLES / "walk_forward.csv").set_index("version")
    rows = []
    for version in FOLLOWUP_COMPARED:
        p = monthly_proxy(version, {BASE: labels}, window, returns, inflation)
        row = {"version": version, "variant": ALL_VERSIONS[version],
               **metrics(p["r"], p["tbill"], equity=p["equity"], turnover=p["turnover"])}
        if version in part3.index:
            for metric in ("ann_return", "max_drawdown"):
                if abs(row[metric] - part3.loc[version, metric]) > 1e-6:
                    raise AssertionError(f"gate: walk-forward {version} {metric} differs from walk_forward.csv")
        rows.append(row)
    for asset in ("spx", "ust10"):
        r = returns.loc[window, asset]
        rows.append({"version": f"100% {asset}", "variant": "", **metrics(r, returns.loc[window, "tbill"])})
    table = pd.DataFrame(rows)
    full = month_index("1980-01", DATA_END)
    positions, proxies = followup_positions(labels, full, returns, inflation)
    crashes = pd.DataFrame(followup_episode_rows("walk-forward", positions, proxies, spx_levels("M", full), returns,
                                                 CRASHES))
    part3_crashes = pd.read_csv(TABLES / "walk_forward_crashes.csv", dtype={"episode": str})
    part3_crashes = part3_crashes[part3_crashes["period"] == "monthly"].set_index(["version", "episode"])
    for _, row in crashes[crashes["version"].isin(VERSIONS)].iterrows():
        if row["reentry_lag"] != part3_crashes.loc[(row["version"], row["episode"]), "reentry_lag"]:
            raise AssertionError(f"gate: the re-entry lag of {row['version']} differs from walk_forward_crashes.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "followup_walk_forward.csv", index=False, float_format="%.6f")
    crashes.to_csv(TABLES / "followup_walk_forward_crashes.csv", index=False, float_format="%.6f")
    pct = lambda v: "" if pd.isna(v) else f"{v:+.1%}"
    cols = ["version", "ann_return", "ann_vol", "sharpe", "max_drawdown", "return_1987", "return_1994", "return_1998",
            "mean_equity_weight", "switches_per_year"]
    shown = table[cols].copy()
    for c in cols[1:]:
        shown[c] = shown[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}") if c in (
            "sharpe", "switches_per_year") else shown[c].map(pct)
    print("Walk-forward, C2 proxy, 1980-11 to 2000-09, net of 10bp per one-way trade:")
    print(shown.to_string(index=False))
    print_followup_episodes("Walk-forward, exit and re-entry around the fast crashes (months):", crashes)
    followup_decide()


def followup_decide() -> pd.DataFrame:
    table = pd.read_csv(TABLES / "followup_walk_forward.csv").set_index("version")
    crashes = pd.read_csv(TABLES / "followup_walk_forward_crashes.csv", dtype={"episode": str})
    lag = crashes.set_index(["version", "episode"])["reentry_lag"]
    training = pd.read_csv(TABLES / "followup_training.csv", dtype={"episode": str})
    bear = training[training["episode"] == LONG_BEAR[0]].set_index("version")["months_in_equities"]
    current = table.loc["current"]
    rows = []
    for version in FOLLOWUP_VERSIONS:
        row = {"version": version, "variant": ALL_VERSIONS[version], **common_condition(table.loc[version], current)}
        for episode, _, _ in CRASHES:
            row[f"lag_{episode}"] = lag[(version, episode)]
            row[f"lag_{episode}_current"] = lag[("current", episode)]
        row["reentry_shorter_both"] = bool(all(lag[(version, e)] < lag[("current", e)] for e, _, _ in CRASHES))
        row["months_in_equities_1973_74"] = int(bear[version])
        row["months_in_equities_1973_74_current"] = int(bear["current"])
        row["no_longer_in_equities_1973_74"] = bool(bear[version] <= bear["current"])
        row["walk_forward_sharpe"] = table.loc[version, "sharpe"]
        row["current_sharpe"] = current["sharpe"]
        row["walk_forward_max_drawdown"] = table.loc[version, "max_drawdown"]
        row["current_max_drawdown"] = current["max_drawdown"]
        rows.append(row)
    out = pd.DataFrame(rows)
    checks = ["sharpe_at_least_current", "drawdown_no_larger", "reentry_shorter_both", "no_longer_in_equities_1973_74"]
    out["passes"] = out[checks].all(axis=1)
    passing = out[out["passes"]].sort_values("walk_forward_sharpe", ascending=False)
    out["proposed"] = out["version"].isin(passing["version"].iloc[:1])
    out.to_csv(TABLES / "followup_decision.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.set_index("version").T.to_string())
    print("Proposed: " + (", ".join(out.loc[out["proposed"], "version"]) or "none") + " (2000-2026 cannot validate the "
          "corrected rule; both versions are disclosed sensitivities there)")
    return out


def followup_crisis() -> pd.DataFrame:
    active = model_variants.current()
    rows = []
    try:
        for name in FOLLOWUP_CRISIS_VARIANTS:
            returns = lim.historical_returns(name)
            sanity = pd.read_csv(model_variants.subdir("diagnostics", name) / "strategy_sanity.csv", index_col="strategy")
            for strategy, r in returns.items():
                for year in FOLLOWUP_CRISIS_YEARS:
                    value = float((1 + r[r.index.year == year]).prod() - 1)
                    if strategy in ("A", "C") and f"return_{year}" in sanity:
                        if abs(value - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                            raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity")
                    rows.append({"variant": name, "strategy": strategy, "costs": "gross", "year": year,
                                 "return": value})
    finally:
        model_variants.use(active)
    table = pd.DataFrame(rows)
    for strategy in ("A", "A2"):
        if table[table["strategy"] == strategy].groupby("year")["return"].nunique().max() != 1:
            raise AssertionError(f"gate: {strategy} differs between variants")
    part3 = pd.read_csv(TABLES / "crisis_returns.csv")
    part3 = part3[part3["costs"] == "gross"].set_index(["variant", "strategy", "year"])["return"]
    for _, row in table.iterrows():
        key = (row["variant"], row["strategy"], row["year"])
        if key in part3.index and abs(part3[key] - row["return"]) > 1e-6:
            raise AssertionError(f"gate: {key} differs from crisis_returns.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "followup_crisis_returns.csv", index=False, float_format="%.6f")
    wide = table.pivot_table(index="variant", columns=["strategy", "year"], values="return", sort=False)
    with pd.option_context("display.width", 250):
        print("Crisis test, saver aged 50 in 2000-10, historical path, gross, calendar-year returns:")
        print(wide.map(lambda v: f"{v:+.1%}").to_string())
    return table


LABEL_COLUMNS = ("regime", "signal_label")


def _same_outcomes(name: str, kind: str, file: str) -> int:
    if not (model_variants.scaled(name) and file == "sample_paths.parquet"):
        return lim._same(name, model_variants.base(name), kind, file)
    mine, theirs = (pd.read_parquet(d / file) for d in (model_variants.subdir(kind, name), model_variants.base_dir(kind, name)))
    mine, theirs = (t.drop(columns=list(LABEL_COLUMNS)).assign(
        **{c: t[c].astype(str) for c in t.select_dtypes("category")}) for t in (mine, theirs))
    mine, theirs = lim._unchanged_rows(mine), lim._unchanged_rows(theirs)
    if len(mine) == 0 or not mine.equals(theirs):
        raise AssertionError(f"gate: A or B in {name}/{kind}/{file} differ from {model_variants.base(name)}")
    print(f"  {name}/{kind}/{file}: compared without the label columns {', '.join(LABEL_COLUMNS)}")
    return len(mine)


def _placebo_versions(name: str, base: bool = False) -> set[str]:
    folder = model_variants.base_dir("placebo", name) if base else model_variants.subdir("placebo", name)
    return set(pd.read_csv(folder / "placebo.csv", comment="#")["version"])


def _b_placebos(name: str) -> np.ndarray:
    active = model_variants.current()
    try:
        model_variants.use(name)
        ctx = placebo_reorderings.historical_context()
        series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], portfolio.load_labels(),
                                                 **portfolio.rule_inputs())
        return placebo_reorderings.draw_placebos(ctx, series)["B"]
    finally:
        model_variants.use(active)


def _same_b_placebos(name: str) -> None:
    if not np.array_equal(_b_placebos(name), _b_placebos(BASE), equal_nan=True):
        raise AssertionError(f"gate: the B placebos of {name} differ from {BASE}'s")


def gate() -> None:
    files = {"simulation": ("runs.parquet", "runs_private.parquet", "sample_paths.parquet"),
             "tables": ("headline.csv", "paired.csv", "retirement_timing.csv", "costs.csv", "band_sensitivity.csv",
                        "private_investor.csv", "timing_decomposition.csv"),
             "diagnostics": ("strategy_sanity.csv",), "placebo": ("placebo.csv", "placebo_draws.csv")}
    for name in model_variants.PART3_VARIANTS + model_variants.PART3_FOLLOWUP_VARIANTS:
        counts = {f"{kind}/{f}": _same_outcomes(name, kind, f) for kind, fs in files.items() for f in fs}
        extra = _placebo_versions(name) - _placebo_versions(name, base=True)
        if extra:
            _same_b_placebos(name)
            print(f"  {name}/placebo: {', '.join(sorted(extra))} not run for {BASE}; its B placebos are identical "
                  f"to {BASE}'s, and its real B, B2, A and A2 equal the simulation runs (placebo.check_bootstrap)")
        placebo_c = {n: pd.read_csv(d / "placebo.csv", comment="#")
                     for n, d in ((name, model_variants.subdir("placebo", name)), (BASE, model_variants.base_dir("placebo", name)))}
        refs = [t[t["strategy"].isin(["C", "C2"]) & (t["version"] == "historical")][
                    ["strategy", "metric", "reference_value"]].reset_index(drop=True) for t in placebo_c.values()]
        if not refs[0].equals(refs[1]):
            raise AssertionError(f"gate: the A and A2 references of {name}'s placebo differ from {BASE}")
        print(f"{name}: A, B, A2 and B2 identical to {BASE} in {len(counts)} files ({sum(counts.values()):,} rows)")


if __name__ == "__main__":
    commands = {"training": training, "walkforward": walkforward, "decide": decide, "ensemble": ensemble,
                "macro_scaled_ensemble_3": lambda: ensemble(model_variants.MACRO_ENSEMBLE),
                "actual": actual, "crisis": crisis, "gate": gate, "followup_training": followup_training,
                "followup_walkforward": followup_walkforward, "followup_decide": followup_decide,
                "followup_crisis": followup_crisis}
    explicit = "--training-start" in sys.argv
    command = lim.parse_cli("python -m src.diagnostics.crash_reentry_rules", commands)
    if command in ("ensemble", "macro_scaled_ensemble_3"):
        if not explicit:
            model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
    else:
        set_training_start(lim.START)
        if command not in ("training", "walkforward", "decide") and START != model_variants.DESIGN_TEST_TRAINING_START:
            raise SystemExit(f"{command}: the Part 3 variants are on {model_variants.DESIGN_TEST_TRAINING_START}")
    commands[command]()
