"""A bond-market regime signal tested on 2022, when equities and bonds fell together. Not reported in the thesis.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src import bootstrap, build_data, data, placebo_reorderings, portfolio, regime, model_variants

START = model_variants.DESIGN_TEST_TRAINING_START
TABLES = model_variants.LIMITATION_2022_ROOT / "tables"
TRAINING_END = "2000-09"
DATA_END = "2000-09"
WF_TRAINING_END = "1980-09"
WF_START = {"jump_lambda20": "1980-11", "hmm_returns": "1980-11", "shu": "1990-01"}
SWITCH_COST = 0.001
YEARS = (2008, 2020, 2022)

WINDOWS = (
    ("1973-74", "1973-01", "1974-12"),
    ("Volcker, rising yields", "1979-10", "1981-09"),
    ("Volcker, falling yields", "1981-10", "1982-08"),
    ("1982 rally", "1982-07", "1982-12"),
    ("1994", "1994-02", "1994-11"),
)


EARLY_WINDOWS = (("1966-70", "1966-01", "1970-12"),)

EPISODES = (
    ("volcker", "1980-11", "1981-09"),
    ("crash_1987", "1987-10", "1987-12"),
    ("gulf_1990", "1990-07", "1990-10"),
    ("bonds_1994", "1994-02", "1994-11"),
    ("year_1994", "1994-01", "1994-12"),
    ("ltcm_1998", "1998-08", "1998-10"),
)
MARGIN = 0.01
MIN_SHARE = 0.5


def root(start: str | None = None):
    start = START if start is None else str(pd.Period(start, "M"))
    if start == model_variants.DESIGN_TEST_TRAINING_START:
        return model_variants.LIMITATION_2022_ROOT
    return model_variants.LIMITATION_2022_ROOT / model_variants.sensitivity_dir(start).name


def set_training_start(start: str) -> None:
    global START, TABLES
    START = str(pd.Period(start, "M"))
    TABLES = root() / "tables"
    model_variants.use_training_start(START)


def windows() -> tuple:
    early = tuple(w for w in EARLY_WINDOWS if pd.Period(w[1], "M") >= pd.Period(START, "M"))
    return early + WINDOWS


def load_spec(name: str, training_end: str) -> regime.Spec:
    return replace(regime.load_spec(regime.SPECS_DIR / f"{name}.yaml", START), training_end=training_end)


def bond_spec(training_end: str = TRAINING_END) -> regime.Spec:
    return load_spec(model_variants.BOND_SPEC, training_end)


def fit(spec: regime.Spec, lam: float | None, data_end: str | None) -> regime.RunResult:
    features, ret = regime.load_inputs(spec)
    if data_end is not None:
        end = pd.Period(data_end, "M").end_time
        features, ret = features.loc[:end], ret.loc[:end]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return regime.run_spec(spec, features, ret, jump_penalty=lam)


def _fit(job: tuple) -> regime.RunResult:
    return fit(*job)


def parallel(jobs: list[tuple]) -> list[regime.RunResult]:
    with ProcessPoolExecutor(model_variants.workers(max(1, min(len(jobs), (os.cpu_count() or 2) - 1)))) as pool:
        return list(pool.map(_fit, jobs))


def monthly(result: regime.RunResult) -> pd.Series:
    return result.labels_monthly["label"].astype(int)


def daily_returns() -> pd.DataFrame:
    tr = data.load_training_spx_total_return()
    ust = build_data.treasury_10y_returns(data.load_training_daily_market_series()["DGS10"]).dropna()
    return pd.concat({"spx": tr["spx_tr_ret"], "ust10": ust, "tbill": tr["spx_tr_ret"] - tr["spx_tr_excess_ret"]},
                     axis=1)


def compounded(daily: pd.DataFrame, freq: str) -> pd.DataFrame:
    out = daily.apply(lambda s: (1 + s.dropna()).groupby(s.dropna().index.to_period(freq)).prod() - 1)
    if freq == "M":
        out.index = out.index.to_timestamp()
    else:
        out.index = out.index.year
    return out


def window_months(labels: pd.Series, start: str, end: str) -> pd.Series:
    return labels.loc[pd.Period(start, "M").start_time:pd.Period(end, "M").start_time]


def episode_rows(labels: pd.Series, lam: float, monthly_returns: pd.DataFrame) -> list[dict]:
    flagged = regime.episodes_flagged(labels, windows())
    rows = []
    for name, start, end in windows():
        w = window_months(labels, start, end)
        stressed = w.index[w == portfolio.STRESSED]
        r = (1 + monthly_returns.loc[w.index]).prod() - 1
        rows.append({"lambda": lam, "window": name, "start": start, "end": end, "n_months": len(w),
                     "stressed_share": float(w.mean()), "flagged": flagged[name],
                     "first_stressed": stressed[0].strftime("%Y-%m") if len(stressed) else "",
                     "last_stressed": stressed[-1].strftime("%Y-%m") if len(stressed) else "",
                     "spx_return": r["spx"], "ust10_return": r["ust10"], "tbill_return": r["tbill"],
                     "ust10_minus_tbill": r["ust10"] - r["tbill"]})
    return rows


def zscores() -> pd.DataFrame:
    features = data.load_training_daily_regime_features()[["bond_dd_10", "yield_trend_21"]]
    train = features.loc[pd.Period(START, "M").start_time:pd.Period(TRAINING_END, "M").end_time]
    z = (features - train.mean()) / train.std(ddof=0)
    rows = []
    for name, start, end in windows():
        w = z.loc[pd.Period(start, "M").start_time:pd.Period(end, "M").end_time]
        rows.append({"window": name, "start": start, "end": end, **{f"z_{c}": float(w[c].mean()) for c in w}})
    return pd.DataFrame(rows)


def label_strip(labels: pd.Series) -> list[str]:
    lines = []
    for year in sorted(set(labels.index.year)):
        months = labels[labels.index.year == year]
        cells = ["S" if months.get(pd.Timestamp(year, m, 1)) == 1 else
                 "." if pd.Timestamp(year, m, 1) in months.index else " " for m in range(1, 13)]
        lines.append(f"{year} {''.join(cells)}")
    return lines


def training() -> None:
    start = time.perf_counter()
    lams = model_variants.BOND_LAMBDAS
    results = parallel([(bond_spec(), lam, DATA_END) for lam in lams])
    excess = regime.bond_series()
    labels, episodes, persistence = {}, [], []
    monthly_returns = compounded(daily_returns(), "M")
    for lam, result in zip(lams, results):
        m = monthly(result)
        labels[f"lambda{lam:g}"] = m
        episodes += episode_rows(m, lam, monthly_returns)
        daily = result.labels_daily["label"].astype(int)
        props = result.summary["properties"]["training"]
        persistence.append({"lambda": lam, "separation_t_calm_minus_stressed": regime.separation_t(
            daily.to_numpy(), excess.reindex(daily.index).to_numpy()), **{k: props[k] for k in (
                "mean_spell_months", "switches_per_year", "stressed_share")},
            "state_mean_excess_return_calm_stressed": result.summary["refits"][0]["state_mean_return"]})
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).rename_axis("Date").to_csv(TABLES / "training_labels.csv")
    episodes = pd.DataFrame(episodes)
    persistence = pd.DataFrame(persistence)
    episodes.to_csv(TABLES / "training_episodes.csv", index=False, float_format="%.6f")
    persistence.to_csv(TABLES / "training_persistence.csv", index=False, float_format="%.6f")
    z = zscores()
    z.to_csv(TABLES / "training_zscores.csv", index=False, float_format="%.4f")
    annual = compounded(daily_returns(), "Y").loc[pd.Period(START, "M").year:2000].rename_axis("year")
    annual.to_csv(TABLES / "annual_returns.csv", float_format="%.6f")
    print(f"training check in {time.perf_counter() - start:.0f} s")
    print_training(labels["lambda20"], episodes, persistence, z, annual)


def print_training(labels, episodes, persistence, z, annual) -> None:
    print(f"Bond signal (jump_bond_d, lambda 20), in-sample monthly labels {START} to {TRAINING_END} (S stressed):")
    print("\n".join(label_strip(labels)))
    pct = lambda v: f"{v:+.1%}"
    shown = episodes.assign(stressed_share=episodes["stressed_share"].map(lambda v: f"{v:.0%}"),
                            **{c: episodes[c].map(pct) for c in ("spx_return", "ust10_return", "tbill_return",
                                                                 "ust10_minus_tbill")})
    print(shown.drop(columns=["start", "end"]).to_string(index=False))
    print(persistence.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(z.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    print(annual.map(pct).to_string())


def shu_monthly() -> pd.Series:
    daily = pd.read_csv(model_variants.subdir("labels", "shu") / "labels_daily.csv", parse_dates=["Date"], index_col="Date")
    return regime.monthly_labels(daily)["label"].astype(int)


def walk_forward_labels() -> pd.DataFrame:
    jobs = [(load_spec(model_variants.spec(b), WF_TRAINING_END), model_variants.jump_penalty(b), DATA_END)
            for b in model_variants.DERIVED_BASES if not model_variants.standalone(b)]
    jobs += [(bond_spec(WF_TRAINING_END), lam, DATA_END) for lam in model_variants.BOND_LAMBDAS]
    results = parallel(jobs)
    names = [b for b in model_variants.DERIVED_BASES if not model_variants.standalone(b)] + [f"bond_lambda{lam:g}" for lam in
                                                                              model_variants.BOND_LAMBDAS]
    out = pd.DataFrame({n: monthly(r) for n, r in zip(names, results)})
    out["shu"] = shu_monthly().reindex(out.index)
    return out.rename_axis("Date")


def proxy_returns(eq: pd.Series, bond: pd.Series, destination: str, months: pd.DatetimeIndex,
                  monthly_returns: pd.DataFrame) -> pd.DataFrame:
    def allocation(m: pd.Timestamp) -> str | None:
        e = eq.get(m - pd.DateOffset(months=1))
        if e is None or np.isnan(e):
            return None
        if e == portfolio.CALM:
            return "spx"
        if destination == "bonds":
            return "ust10"
        if destination == "cash":
            return "tbill"
        return "tbill" if bond.get(m - pd.DateOffset(months=1)) == portfolio.STRESSED else "ust10"

    held = [allocation(m) for m in months]
    if None in held:
        raise ValueError("proxy_returns: an equity label is missing in the window")
    previous = [allocation(months[0] - pd.DateOffset(months=1))] + held[:-1]
    switch = np.array([p is not None and p != h for p, h in zip(previous, held)])
    s = monthly_returns.loc[months]
    gross = np.array([s.at[m, h] for m, h in zip(months, held)])
    return pd.DataFrame({"r": gross - SWITCH_COST * switch, "tbill": s["tbill"].to_numpy(), "held": held,
                         "switch": switch}, index=months)


def proxy_metrics(p: pd.DataFrame) -> dict:
    r, rf = p["r"].to_numpy(), p["tbill"].to_numpy()
    vol = r.std(ddof=1) * np.sqrt(12)
    index = np.cumprod(1 + r)
    row = {"ann_return": index[-1] ** (12 / len(r)) - 1, "ann_vol": vol,
           "sharpe": 12 * (r - rf).mean() / ((r - rf).std(ddof=1) * np.sqrt(12)),
           "max_drawdown": float((index / np.maximum.accumulate(np.concatenate([[1.0], index]))[1:] - 1).min()),
           "share_spx": float((p["held"] == "spx").mean()), "share_ust10": float((p["held"] == "ust10").mean()),
           "share_tbill": float((p["held"] == "tbill").mean()), "n_switches": int(p["switch"].sum())}
    for name, start, end in EPISODES:
        w = p.loc[pd.Period(start, "M").start_time:pd.Period(end, "M").start_time, "r"]
        covered = len(w) == (pd.Period(end, "M") - pd.Period(start, "M")).n + 1
        row[f"return_{name}"] = float((1 + w).prod() - 1) if covered else np.nan
    return row


def walk_forward_table(labels: pd.DataFrame, monthly_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    end = pd.Period(DATA_END, "M").start_time
    for b in model_variants.DERIVED_BASES:
        months = pd.date_range(pd.Period(WF_START[b], "M").start_time, end, freq="MS")
        window = f"{WF_START[b]} to {DATA_END}"
        versions = [("bonds", "bonds", None), ("cash", "cash", None)]
        versions += [("bond_signal" if lam == model_variants.BOND_LAMBDA else f"bond_signal_lambda{lam:g}", "bond_signal",
                      labels[f"bond_lambda{lam:g}"]) for lam in model_variants.BOND_LAMBDAS]
        for version, destination, bond in versions:
            p = proxy_returns(labels[b], bond if bond is not None else pd.Series(dtype=float), destination, months,
                              monthly_returns)
            rows.append({"base": b, "version": version, "window": window, **proxy_metrics(p)})
        for asset in ("spx", "ust10", "tbill"):
            s = monthly_returns.loc[months]
            p = pd.DataFrame({"r": s[asset], "tbill": s["tbill"], "held": asset, "switch": False}, index=months)
            rows.append({"base": b, "version": f"100% {asset}", "window": window, **proxy_metrics(p)})
    return pd.DataFrame(rows)


def walkforward() -> None:
    start = time.perf_counter()
    labels = walk_forward_labels()
    monthly_returns = compounded(daily_returns(), "M")
    table = walk_forward_table(labels, monthly_returns)
    TABLES.mkdir(parents=True, exist_ok=True)
    labels.to_csv(TABLES / "walk_forward_labels.csv")
    table.to_csv(TABLES / "walk_forward.csv", index=False, float_format="%.6f")
    print(f"walk-forward in {time.perf_counter() - start:.0f} s")
    print_walk_forward(table)
    decide()


def print_walk_forward(table: pd.DataFrame) -> None:
    shown = table[~table["version"].str.startswith("100%") | (table["version"] == "100% spx")].copy()
    pct = lambda v: "" if pd.isna(v) else f"{v:+.1%}"
    for c in ("ann_return", "ann_vol", "max_drawdown", "return_year_1994", "return_bonds_1994", "return_volcker",
              "return_crash_1987", "return_gulf_1990", "return_ltcm_1998"):
        shown[c] = shown[c].map(pct)
    shown["sharpe"] = shown["sharpe"].map(lambda v: f"{v:.2f}")
    cols = ["base", "version", "ann_return", "ann_vol", "sharpe", "max_drawdown", "return_year_1994",
            "return_bonds_1994", "return_volcker", "return_crash_1987", "return_gulf_1990", "return_ltcm_1998"]
    print(shown[cols].to_string(index=False))


def e1_passes(episodes: pd.DataFrame, lam: float = model_variants.BOND_LAMBDA) -> dict[str, bool]:
    e = episodes[episodes["lambda"] == lam].set_index("window")["stressed_share"]
    return {"stressed_1994": bool(e["1994"] >= MIN_SHARE),
            "stressed_volcker_rising": bool(e["Volcker, rising yields"] >= MIN_SHARE),
            "calm_1982_rally": bool(1 - e["1982 rally"] >= MIN_SHARE)}


def at_least_as_good(a: pd.Series, b: pd.Series) -> bool:
    return bool(a["sharpe"] >= b["sharpe"] and a["max_drawdown"] >= b["max_drawdown"])


def beats_bonds(v: pd.Series, bonds: pd.Series) -> dict[str, bool]:
    out = {"at_least_as_good": at_least_as_good(v, bonds),
           "better_1994": bool(v["return_year_1994"] > bonds["return_year_1994"])}
    if not np.isnan(v["return_volcker"]):
        out["better_volcker"] = bool(v["return_volcker"] > bonds["return_volcker"])
    for name in ("crash_1987", "gulf_1990", "ltcm_1998"):
        if not np.isnan(v[f"return_{name}"]):
            out[f"within_margin_{name}"] = bool(v[f"return_{name}"] >= bonds[f"return_{name}"] - MARGIN)
    return out


def decide() -> pd.DataFrame:
    episodes = pd.read_csv(TABLES / "training_episodes.csv")
    table = pd.read_csv(TABLES / "walk_forward.csv").set_index(["base", "version"])
    e1 = e1_passes(episodes)
    rows = []
    for b in model_variants.DERIVED_BASES:
        bonds, cash, signal = (table.loc[(b, v)] for v in ("bonds", "cash", "bond_signal"))
        cash_checks = beats_bonds(cash, bonds)
        signal_checks = beats_bonds(signal, bonds)
        adds = bool(signal["sharpe"] > cash["sharpe"] and signal["max_drawdown"] >= cash["max_drawdown"])
        rows.append({"base": b, "cash_passes": all(cash_checks.values()),
                     "bond_signal_passes": all(e1.values()) and all(signal_checks.values()) and adds,
                     "bond_signal_adds_over_cash": adds,
                     **{f"cash_{k}": v for k, v in cash_checks.items()},
                     **{f"bond_signal_{k}": v for k, v in signal_checks.items()},
                     **{f"e1_{k}": v for k, v in e1.items()}})
    out = pd.DataFrame(rows)
    n_signal, n_cash = int(out["bond_signal_passes"].sum()), int(out["cash_passes"].sum())
    proposed = "bond_signal" if n_signal >= 2 else "cash" if n_cash >= 2 else "none (bonds stay)"
    out["proposed_fix"] = proposed
    out.to_csv(TABLES / "decision.csv", index=False)
    print(f"E1 (bond signal, lambda {model_variants.BOND_LAMBDA:g}): {e1}")
    print(out.T.to_string(header=False))
    print(f"Bond signal passes for {n_signal} of 3 bases, cash for {n_cash} of 3: proposed fix = {proposed}")
    return out


def bond() -> None:
    start = time.perf_counter()
    lams = model_variants.BOND_LAMBDAS
    results = parallel([(bond_spec(), lam, None) for lam in lams])
    checked = pd.read_csv(TABLES / "training_labels.csv", parse_dates=["Date"], index_col="Date")
    for lam, result in zip(lams, results):
        result.summary["variant"] = f"bond_lambda{lam:g}"
        m = monthly(result)
        if not m.loc[checked.index].equals(checked[f"lambda{lam:g}"].astype(int)):
            raise AssertionError(f"gate: training labels at lambda {lam:g} differ from the training check")
        regime.write_outputs(result, model_variants.bond_model_dir(lam))
        props = result.summary["properties"]["analysis"]
        print(f"lambda {lam:g}: analysis mean spell {props['mean_spell_months']:.1f} months, "
              f"{props['switches_per_year']:.2f} switches a year, stressed {props['stressed_share']:.0%}")
    print(f"bond model in {time.perf_counter() - start:.0f} s")


def historical_returns(name: str) -> dict[str, pd.Series]:
    model_variants.use(name)
    ctx = placebo_reorderings.historical_context()
    series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], portfolio.load_labels(),
                                             **portfolio.rule_inputs())
    states = {"A": np.full(len(ctx["hedged"]), portfolio.NO_TILT), "C": portfolio.c_states(series["signal_c"], series)}
    out = {}
    for strategy, source, kind in (("A", "A", "institutional"), ("C", "C", "institutional"),
                                   ("A2", "A", "private"), ("C2", "C", "private")):
        hist, weights = placebo_reorderings.strategy_inputs(ctx, kind, ctx["ages"])
        sim = portfolio.simulate_paths(hist, ctx["indices"], weights, states[source][ctx["indices"]],
                                       ctx["contributions"], **portfolio.tax_inputs(ctx))
        out[strategy] = pd.Series(sim["monthly_returns"][0], index=ctx["hedged"].index)
    return out


def test2022() -> pd.DataFrame:
    active = model_variants.current()
    rows = []
    try:
        for b in model_variants.DERIVED_BASES:
            for name in (b, f"{b}_cash", f"{b}_bondsignal"):
                returns = historical_returns(name)
                sanity = pd.read_csv(model_variants.subdir("diagnostics", name) / "strategy_sanity.csv", index_col="strategy")
                for strategy, r in returns.items():
                    for year in YEARS:
                        value = float((1 + r[r.index.year == year]).prod() - 1)
                        if strategy in ("A", "C") and year in (2008, 2022):
                            if abs(value - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                                raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity")
                        rows.append({"base": b, "variant": name, "destination": model_variants.destination(name),
                                     "strategy": strategy, "year": year, "return": value})
    finally:
        model_variants.use(active)
    table = pd.DataFrame(rows)
    for strategy in ("A", "A2"):
        if table[table["strategy"] == strategy].groupby("year")["return"].nunique().max() != 1:
            raise AssertionError(f"gate: {strategy} differs between variants")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "returns_2008_2020_2022.csv", index=False, float_format="%.6f")
    wide = table.pivot_table(index=["base", "variant"], columns=["strategy", "year"], values="return", sort=False)
    print(wide.map(lambda v: f"{v:+.1%}").to_string())
    return table


TAGS = ["variant", "lambda", "label_spec"]
UNCHANGED = {"A", "B", "A2", "B2", "B - A", "B2 - A2", "B_matched - A", "B - B_matched", "B2_matched - A2",
             "B2 - B2_matched"}


def _unchanged_rows(table: pd.DataFrame) -> pd.DataFrame:
    keep = np.zeros(len(table), dtype=bool)
    for col in ("strategy", "comparison", "item"):
        if col in table:
            keep |= table[col].astype(str).isin(UNCHANGED).to_numpy()
    out = table.loc[keep].drop(columns=[c for c in TAGS if c in table])
    return out.reset_index(drop=True)


def _same(name: str, b: str, kind: str, file: str) -> int:
    base_path = (model_variants.base_dir(kind, name) if b == model_variants.base(name)
                 else model_variants.subdir(kind, b, design=model_variants.design(name))) / file
    path = model_variants.subdir(kind, name) / file
    if file.endswith(".parquet"):
        mine, theirs = (pd.read_parquet(p) for p in (path, base_path))
        mine, theirs = (t.assign(**{c: t[c].astype(str) for c in t.select_dtypes("category")}) for t in (mine, theirs))
    else:
        mine, theirs = (pd.read_csv(p, comment="#", dtype=str) for p in (path, base_path))
    if "version" in mine:
        common = set(mine["version"]) & set(theirs["version"])
        mine, theirs = mine[mine["version"].isin(common)], theirs[theirs["version"].isin(common)]
    mine, theirs = _unchanged_rows(mine), _unchanged_rows(theirs)
    if len(mine) == 0 or not mine.equals(theirs):
        raise AssertionError(f"gate: A, B, A2 or B2 in {name}/{kind}/{file} differ from {b} ({len(mine)} rows)")
    return len(mine)


def gate() -> None:
    files = {"simulation": ("runs.parquet", "runs_private.parquet", "sample_paths.parquet"),
             "tables": ("headline.csv", "paired.csv", "retirement_timing.csv", "costs.csv", "band_sensitivity.csv",
                        "private_investor.csv", "timing_decomposition.csv"),
             "diagnostics": ("strategy_sanity.csv",), "placebo": ("placebo.csv", "placebo_draws.csv")}
    for name in model_variants.DERIVED_VARIANTS:
        b = model_variants.base(name)
        counts = {f"{kind}/{f}": _same(name, b, kind, f) for kind, fs in files.items() for f in fs}
        placebo_c = {n: pd.read_csv(d / "placebo.csv", comment="#")
                     for n, d in ((name, model_variants.subdir("placebo", name)), (b, model_variants.base_dir("placebo", name)))}
        refs = [t[t["strategy"].isin(["C", "C2"]) & (t["version"] == "historical")][
                    ["strategy", "metric", "reference_value"]].reset_index(drop=True) for t in placebo_c.values()]
        if not refs[0].equals(refs[1]):
            raise AssertionError(f"gate: the A and A2 references of {name}'s placebo differ from {b}")
        print(f"{name}: A, B, A2 and B2 identical to {b} in {len(counts)} files ({sum(counts.values()):,} rows)")


def parse_cli(usage: str, commands: dict) -> str:
    args = sys.argv[1:]
    start = model_variants.DESIGN_TEST_TRAINING_START
    if "--training-start" in args:
        i = args.index("--training-start")
        start, args = args[i + 1], args[:i] + args[i + 2:]
    if len(args) != 1 or args[0] not in commands:
        raise SystemExit(f"usage: {usage} {{{','.join(commands)}}} [--training-start YYYY-MM]")
    set_training_start(start)
    return args[0]


if __name__ == "__main__":
    commands = {"training": training, "walkforward": walkforward, "decide": decide, "bond": bond,
                "test2022": test2022, "gate": gate}
    command = parse_cli("python -m src.diagnostics.bond_signal_2022", commands)
    if command in ("bond", "test2022", "gate") and START != model_variants.DESIGN_TEST_TRAINING_START:
        raise SystemExit(f"{command}: the variants of the fix are on {model_variants.DESIGN_TEST_TRAINING_START}")
    commands[command]()
