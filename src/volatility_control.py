"""Strategy D, volatility control: tilts down when the S&P 500's volatility over the past month is above its median
over all months since 1970 up to then, and up when it is below (section 6.1.1).
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import results_tables, bootstrap, data, placebo_reorderings, portfolio, simulate_strategies, simulate_two_asset, model_variants
from src.simulate_strategies import BASE, REBALANCING

NAME = "strategy_d"
LABEL_SPEC = "rv_1m>expanding_median"
ROOT_DIR = model_variants.RESULTS_ROOT / "control" / NAME
PRE_DESIGN_DIR = model_variants.PRE_DESIGN_DIR / NAME
CARRY_DESIGN_DIR = model_variants.CARRY_DESIGN_DIR / NAME
SIGNAL_START = "1970-01"
REFERENCE = model_variants.PART3_BASE
TILTED, PRIVATE_TILTED = ("B", "D"), ("B2", "D2")
PAIRS = (("D", "A"), ("D", "B"), ("D2", "A2"), ("D2", "B2"))
CONTROL_PAIRS = (("C", "D"), ("C2", "D2"))
CONTROL_FILE = "control_d.csv"
DECOMPOSITION = (("D", "A"), ("D2", "A2"))
PLACEBO_SEED = 8020263
PLACEBO_STRATEGIES = {"D": ("D", "A", "institutional"), "D2": ("D", "A2", "private")}
CRISIS_YEARS = (2001, 2002, 2008, 2020, 2022)

CRISIS_VARIANTS = (*model_variants.FINAL_MODELS, "hmm_returns")
UNCHANGED = ("A", "B", "A2", "B2")


STRICT_QUANTILES = {"p67": 0.67, "p80": 0.80}
STRICT_ROOT = model_variants.ROBUSTNESS_ROOT / "strategy_d_thresholds"
QUANTILE = 0.5


def root_dir(design: str | None = None):
    design = model_variants.design_setting() if design is None else design
    case = model_variants.active_case()
    if case is not None and case.control_d and design == model_variants.CURRENT_DESIGN:
        return model_variants.case_dir(NAME)
    return {model_variants.PRE_DESIGN: PRE_DESIGN_DIR, model_variants.CARRY_DESIGN: CARRY_DESIGN_DIR}.get(design, ROOT_DIR)


def subdir(kind: str, design: str | None = None):
    return root_dir(design) / kind


def labels_path():
    if model_variants.active_case() is not None:
        return ROOT_DIR / "labels" / "labels_monthly.csv"
    return subdir("labels") / "labels_monthly.csv"


def tag(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for column, value in (("label_spec", LABEL_SPEC), ("lambda", float("nan")), ("variant", NAME)):
        out.insert(0, column, value)
    return out


def check_tagged(table: pd.DataFrame, what: str) -> None:
    if set(table["variant"].astype(str)) != {NAME} or set(table["label_spec"].astype(str)) != {LABEL_SPEC}:
        raise ValueError(f"{what} was not produced by {NAME}")


def realised_vol() -> pd.Series:
    """The S&P 500's volatility in each month, from its daily returns, in per cent a year."""
    r = data.load_training_spx_total_return()["spx_tr_ret"].dropna()
    rv = 100 * np.sqrt(252 * (r ** 2).groupby(r.index.to_period("M")).mean())
    rv.index = rv.index.to_timestamp()
    return rv


def signal_table(rv: pd.Series | None = None) -> pd.DataFrame:
    """Volatility control's signal: stressed when the month's volatility is above its median over all months since
    1970 up to then."""
    rv = (realised_vol() if rv is None else rv).loc[pd.Period(SIGNAL_START, "M").start_time:]
    if QUANTILE == 0.5:
        median = rv.expanding().median()
        out = pd.DataFrame({"rv": rv, "expanding_median": median, "label": (rv > median).astype(int)})
    else:
        cut = rv.expanding().quantile(QUANTILE)
        out = pd.DataFrame({"rv": rv, "expanding_quantile": cut, "label": (rv > cut).astype(int)})
    out.index.name = "Date"
    return out


class threshold:

    _GLOBALS = ("NAME", "LABEL_SPEC", "ROOT_DIR", "NOTE", "CONTROL_NOTES", "QUANTILE")

    def __init__(self, version: str):
        self.version, self.q = version, STRICT_QUANTILES[version]

    def __enter__(self):
        g = globals()
        self.saved = {k: g[k] for k in self._GLOBALS}
        pct = f"{self.q * 100:g}th percentile"
        g["NAME"] = f"strategy_d_{self.version}"
        g["LABEL_SPEC"] = f"rv_1m>expanding_q{self.q * 100:g}"
        g["ROOT_DIR"] = STRICT_ROOT / g["NAME"]
        g["NOTE"] = self.saved["NOTE"].replace("its expanding median", f"its expanding {pct} (a stricter threshold, "
                                                                        "fixed in advance)")
        g["CONTROL_NOTES"] = [g["NOTE"], *self.saved["CONTROL_NOTES"][1:]]
        g["QUANTILE"] = self.q
        return self

    def __exit__(self, *exc):
        globals().update(self.saved)


def load_signal() -> pd.Series:
    return portfolio.load_labels(labels_path())


def signal() -> pd.DataFrame:
    table = signal_table()
    subdir("labels").mkdir(parents=True, exist_ok=True)
    table.to_csv(labels_path(), float_format="%.10g")
    window = table.loc[pd.Period("2000-09", "M").start_time:pd.Period("2026-07", "M").start_time, "label"]
    print(f"{labels_path().relative_to(model_variants.ROOT)}: {table.index[0]:%Y-%m} to {table.index[-1]:%Y-%m}; "
          f"high in {window.mean():.1%} of 2000-09 to 2026-07, {int((window.diff().abs() == 1).sum())} switches")
    return table


def use_reference() -> None:
    model_variants.use(REFERENCE)
    model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)


def d_states(dates) -> np.ndarray:
    """Volatility control's tilt state per month, from the previous month's signal."""
    return portfolio.tilt_states(portfolio.strategy_c_deltas(portfolio.signal_labels(load_signal(), dates), 1.0))


def context(n_paths: int = simulate_strategies.N_PATHS) -> dict:
    """The simulation inputs with volatility control's states in place of the regime model's."""
    use_reference()
    ctx = simulate_strategies.setup(n_paths)
    ctx["series"]["signal_d"] = portfolio.signal_labels(load_signal(), ctx["hedged"].index)
    ctx["states"] = {"A": ctx["states"]["A"], "B": ctx["states"]["B"],
                     "D": d_states(ctx["hedged"].index)[ctx["indices"]]}
    return ctx


def runs_paths():
    return subdir("simulation") / "runs.parquet", subdir("simulation") / "runs_private.parquet"


def _comparable(table: pd.DataFrame, strategies) -> pd.DataFrame:
    out = table[table["strategy"].astype(str).isin(strategies)]
    out = out.drop(columns=["variant", "lambda", "label_spec"], errors="ignore")
    out = out.assign(**{c: out[c].astype(str) for c in out.select_dtypes("category")})
    return out.sort_values(["strategy", "delta_max", "rebal_freq", "split", "hedge", "alternatives", "path_id"]
                           ).reset_index(drop=True)


def check_unchanged(runs: pd.DataFrame, runs_private: pd.DataFrame) -> int:
    rows = 0
    for mine, stored in ((runs, simulate_strategies.output_paths()[0]), (runs_private, simulate_two_asset.output_path())):
        theirs = pd.read_parquet(stored)
        model_variants.check_tagged(theirs, stored.name)
        a, b = _comparable(mine, UNCHANGED), _comparable(theirs, UNCHANGED)
        if len(a) == 0 or not a.equals(b):
            raise AssertionError(f"gate: A, B, A2 or B2 differ from {REFERENCE}'s {stored.name}")
        rows += len(a)
    return rows


def run(n_paths: int = simulate_strategies.N_PATHS) -> None:
    """Simulate volatility control on the 5,000 paths and write its results."""
    start = time.perf_counter()
    ctx = context(n_paths)
    runs = simulate_strategies.run_grid(ctx, TILTED)
    runs_private = simulate_two_asset.run_private(ctx, tilted=PRIVATE_TILTED)
    rows = check_unchanged(runs, runs_private)
    subdir("simulation").mkdir(parents=True, exist_ok=True)
    for table, path in zip((runs, runs_private), runs_paths()):
        tag(table).to_parquet(path, index=False)
    print(f"{n_paths} paths, {len(runs):,} and {len(runs_private):,} runs in {time.perf_counter() - start:.0f} s; "
          f"A, B, A2 and B2 identical to {REFERENCE} ({rows:,} rows)")


def path_results(ctx: dict) -> dict:
    results = {}
    for sims in (results_tables.institutional_sims(ctx, TILTED), results_tables.private_sims(ctx, PRIVATE_TILTED)):
        for key, sim, achieved, capped in sims:
            for tc_bp in results_tables.COMPUTED_BP:
                results[(*key, tc_bp)] = results_tables.path_table(sim, achieved, capped, ctx, tc_bp)
            results_tables.record_tilt(results, key, achieved, ctx["ages"])
    runs, runs_private = (pd.read_parquet(p) for p in runs_paths())
    check_tagged(runs, "runs.parquet")
    check_tagged(runs_private, "runs_private.parquet")
    results_tables.check_gross(results, runs, {k: BASE[k] for k in ("split", "hedge", "alternatives")})
    results_tables.check_gross(results, runs_private, simulate_two_asset.PRIVATE_GRID)
    return results


NOTE = ("Strategy D, the volatility control (src/volatility_control.py): out of "
        "equities by delta_max after a month whose realised volatility of the daily S&P 500 total return is above "
        "its expanding median from 1970-01, into equities otherwise; D2 switches fully (100pp band). Same paths, "
        "band, tilt mechanics, timing and costs as B and C.")


def tables() -> None:
    start = time.perf_counter()
    ctx = context(pd.read_parquet(runs_paths()[0], columns=["path_id"])["path_id"].nunique())
    results = path_results(ctx)
    strategies = ("A", "B", "D", "A2", "B2", "D2")
    costs = pd.DataFrame([{"strategy": s, "delta_max": results_tables.DELTA_OF[s], "rebal_freq": freq, "tc_bp": tc,
                           **results_tables.levels(results_tables.base(results, s, tc, freq))}
                          for freq in REBALANCING for s in strategies for tc in results_tables.TC_BP])
    headline = costs[(costs["rebal_freq"] == BASE["rebal_freq"]) & costs["tc_bp"].isin(results_tables.REPORT_BP)]
    out = {
        "costs.csv": (costs, [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE]),
        "headline.csv": (headline.drop(columns="rebal_freq").reset_index(drop=True),
                         [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE]),
        "paired.csv": (results_tables.paired_table(results, PAIRS, results_tables.TC_BP),
                       [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]),
        "band_sensitivity.csv": (results_tables.band_sensitivity(results, TILTED),
                                 [NOTE, results_tables.BASE_NOTE.replace("delta_max 5pp (B2 and C2: the 100pp band)",
                                                                   "delta_max 0 to 30pp"), results_tables.COST_NOTE]),
    }
    if model_variants.design_setting() != model_variants.PRE_DESIGN:
        results_tables.add_matched(results, ctx, [s for s, _ in DECOMPOSITION])
        out["timing_decomposition.csv"] = (results_tables.timing_decomposition(results, DECOMPOSITION), [
            NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE,
            results_tables.TIMING_NOTE])
    subdir("tables").mkdir(parents=True, exist_ok=True)
    for name, (table, notes) in out.items():
        results_tables.write_table(tag(table), subdir("tables") / name, notes)
    print(f"{len(out)} tables in {time.perf_counter() - start:.0f} s")
    shown = costs[(costs["tc_bp"] == results_tables.NET_BP) & (costs["rebal_freq"] == BASE["rebal_freq"])]
    print(results_tables.formatted(shown.drop(columns="rebal_freq")).to_string(index=False))


def placebo_test() -> None:
    start = time.perf_counter()
    use_reference()
    hist_ctx = placebo_reorderings.historical_context()
    dates = hist_ctx["hedged"].index
    signal_d = portfolio.signal_labels(load_signal(), dates)
    draws = placebo_reorderings.placebo_signals(signal_d, placebo_reorderings.N_PLACEBO, np.random.default_rng(PLACEBO_SEED))
    to_states = lambda s: portfolio.tilt_states(portfolio.strategy_c_deltas(s, 1.0))
    real = {"A": np.full(len(dates), portfolio.NO_TILT), "D": to_states(signal_d)}
    placebos = {"D": to_states(draws)}
    rows, frames = [], []
    for version, ctx in (("historical", hist_ctx), ("bootstrap", simulate_strategies.setup(placebo_reorderings.N_PATHS))):
        r, d = placebo_reorderings.run_version(ctx, version, real, placebos, tuple(PLACEBO_STRATEGIES), PLACEBO_STRATEGIES)
        rows += r
        frames += d
    table = pd.DataFrame(rows)

    runs, runs_private = (pd.read_parquet(p) for p in runs_paths())
    placebo_reorderings.check_bootstrap(table, runs, runs_private)
    subdir("placebo").mkdir(parents=True, exist_ok=True)
    notes = [NOTE, placebo_reorderings.NOTES[0].split(" C and C2")[0] + " D and D2 use the D placebos (D's monthly labels, "
             f"lagged one month; seed {PLACEBO_SEED}).", placebo_reorderings.NOTES[2].replace("B and C", "D").replace(
             "B2 and C2", "D2"), placebo_reorderings.NOTES[3].split(" bootstrap (only")[0] + " bootstrap: the first 1,000 "
             "simulated paths; metric = mean over paths of terminal wealth or of the worst 12-month drawdown in the "
             "final 20 years.", placebo_reorderings.NOTES[4].replace("A (B, C) or A2 (B2, C2)", "A (D) or A2 (D2)")]
    results_tables.write_table(tag(table), subdir("placebo") / "placebo.csv", notes)
    tag(pd.concat(frames, ignore_index=True)).to_csv(subdir("placebo") / "placebo_draws.csv", index=False,
                                                     float_format="%.10g")
    print(f"placebo.csv in {time.perf_counter() - start:.0f} s")
    print(table.pivot_table(index="strategy", columns=["version", "metric"], values="percentile_rank",
                            sort=False).round(1).to_string())


def _c_tables(ctx: dict) -> dict[str, dict[int, pd.DataFrame]]:
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    private_hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    inputs = {"C": (hist, portfolio.tilt_state_weights(glidepath, ctx["ages"], BASE["delta_max"])),
              "C2": (private_hist, simulate_two_asset.state_weights(e2, ctx["ages"], portfolio.PRIVATE_BAND))}
    stored = {"C": pd.read_parquet(simulate_strategies.output_paths()[0]), "C2": pd.read_parquet(simulate_two_asset.output_path())}
    grids = {"C": {k: BASE[k] for k in ("split", "hedge", "alternatives")}, "C2": simulate_two_asset.PRIVATE_GRID}
    out = {}
    for strategy, (h, table) in inputs.items():
        model_variants.check_tagged(stored[strategy], f"{strategy} runs")
        sim = portfolio.simulate_paths(h, ctx["indices"], table["weights"], ctx["states"]["C"], ctx["contributions"],
                                       rebalance_every=REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        out[strategy] = {tc: results_tables.path_table(sim, achieved, capped, ctx, tc) for tc in results_tables.COMPUTED_BP}
        keep = ((stored[strategy]["strategy"] == strategy) & (stored[strategy]["rebal_freq"] == BASE["rebal_freq"])
                & (stored[strategy]["delta_max"] == results_tables.DELTA_OF[strategy]))
        for col, value in grids[strategy].items():
            keep &= stored[strategy][col] == value
        rows = stored[strategy][keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
        for metric in results_tables.STORED_METRICS:
            np.testing.assert_allclose(out[strategy][0][metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {model_variants.current()} {strategy} {metric} differs from its runs")
    return out


def _d_tables() -> tuple[np.ndarray, dict[str, dict[int, pd.DataFrame]]]:
    n_paths = pd.read_parquet(runs_paths()[0], columns=["path_id"])["path_id"].nunique()
    ctx = context(n_paths)
    results = path_results(ctx)
    return ctx["indices"], {s: {tc: results_tables.base(results, s, tc) for tc in results_tables.TC_BP} for s in ("D", "D2")}


def control_table(c: dict, d: dict) -> pd.DataFrame:
    rows = []
    for (a, b), tc, metric in [(p, t, m) for p in CONTROL_PAIRS for t in results_tables.TC_BP for m in results_tables.PAIRED_METRICS]:
        diff = c[a][tc][metric] - d[b][tc][metric]
        rows.append({"comparison": f"{a} - {b}", "tc_bp": tc, "metric": metric, **results_tables.paired(diff)})
    return pd.DataFrame(rows)


CONTROL_NOTES = [NOTE, "C - D and C2 - D2: the variant's Strategy C (5pp) against D, and C2 against D2 (100pp "
                 "band), on the same simulated paths, per path, then mean, median and share above zero.",
                 results_tables.BASE_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]


def _compare_one(job: tuple) -> tuple[str, str]:
    column, name, start, indices, d = job
    model_variants.use(name)
    model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START if start is None else start)
    ctx = simulate_strategies.setup(len(indices))
    if not np.array_equal(ctx["indices"], indices):
        raise AssertionError(f"gate: the paths of {column} differ from D's")
    table = control_table(_c_tables(ctx), d)
    path = model_variants.subdir("tables") / CONTROL_FILE
    results_tables.write_table(model_variants.tag(table), path, CONTROL_NOTES)
    return column, path.relative_to(model_variants.ROOT).as_posix()


def compare(names: tuple[str, ...] | None = None, workers: int = 6) -> None:
    from src import model_comparison

    start = time.perf_counter()
    indices, d = _d_tables()
    jobs = [(column, name, s, indices, d) for column, name, s in model_comparison.COLUMNS
            if names is None or name in names]

    same = lambda job: model_variants.design(job[1], job[2] or model_variants.DEFAULT_TRAINING_START) == model_variants.design_setting()
    skipped = [job[0] for job in jobs if not same(job)]
    jobs = [job for job in jobs if same(job)]
    if skipped:
        print(f"  not in the {model_variants.design_setting()} design, not compared: {', '.join(skipped)}")
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        for column, path in pool.map(_compare_one, jobs):
            print(f"  {column}: {path}")
    print(f"{CONTROL_FILE} for {len(jobs)} variant columns in {time.perf_counter() - start:.0f} s")


def read_control(name: str | None = None, start: str | None = None) -> pd.DataFrame:
    path = model_variants.subdir("tables", name, start) / CONTROL_FILE
    table = results_tables.read_table(path)
    model_variants.check_tagged(table, path.relative_to(model_variants.ROOT).as_posix(), name)
    return table


def historical_returns() -> dict[str, pd.Series]:
    use_reference()
    ctx = placebo_reorderings.historical_context()
    dates = ctx["hedged"].index
    states = {"A": np.full(len(dates), portfolio.NO_TILT),
              "B": portfolio.tilt_states(portfolio.strategy_b_deltas(portfolio.momentum_signals(
                  ctx["hedged"][portfolio.EQUITY_MOMENTUM_TICKER]), 1.0)),
              "D": d_states(dates)}
    out = {}
    for strategy, source, kind in (("A", "A", "institutional"), ("B", "B", "institutional"), ("D", "D", "institutional"),
                                   ("A2", "A", "private"), ("B2", "B", "private"), ("D2", "D", "private")):
        hist, weights = placebo_reorderings.strategy_inputs(ctx, kind, ctx["ages"])
        sim = portfolio.simulate_paths(hist, ctx["indices"], weights, states[source][ctx["indices"]], ctx["contributions"], **portfolio.tax_inputs(ctx))
        out[strategy] = pd.Series(sim["monthly_returns"][0], index=dates)
    return out


def crisis() -> pd.DataFrame:
    from src.diagnostics import crash_reentry_rules, bond_signal_2022

    def year_return(r: pd.Series, year: int) -> float:
        return float((1 + r[r.index.year == year]).prod() - 1)

    rows = []
    active, active_start = model_variants.current(), model_variants.training_start_setting()
    try:
        controls = historical_returns()
        for strategy, r in controls.items():
            rows += [{"variant": "all", "strategy": strategy, "year": y, "return": year_return(r, y)} for y in CRISIS_YEARS]
        for name in CRISIS_VARIANTS:
            model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
            returns = bond_signal_2022.historical_returns(name)
            sanity = pd.read_csv(model_variants.subdir("diagnostics", name) / "strategy_sanity.csv", index_col="strategy")
            for strategy in ("A", "A2"):
                if not np.allclose(returns[strategy], controls[strategy], rtol=0, atol=1e-15):
                    raise AssertionError(f"gate: {name} {strategy} differs from {strategy} here")
            for strategy in ("A", "B", "C"):
                r = returns[strategy] if strategy == "C" else controls[strategy]
                for year in strategy_sanity_years(sanity):
                    if abs(year_return(r, year) - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                        raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity")
            rows += [{"variant": name, "strategy": s, "year": y, "return": year_return(returns[s], y)}
                     for s in ("C", "C2") for y in CRISIS_YEARS]
    finally:
        model_variants.use(active)
        model_variants.use_training_start(active_start)
    table = pd.DataFrame(rows)
    followup = pd.read_csv(crash_reentry_rules.TABLES / "followup_crisis_returns.csv").set_index(["variant", "strategy", "year"])


    same_design = False
    checked = 0
    for _, row in table.iterrows():
        key = (row["variant"] if row["variant"] != "all" else crash_reentry_rules.BASE, row["strategy"], row["year"])
        if key in followup.index and same_design:
            if abs(followup.loc[key, "return"] - row["return"]) > 1e-6:
                raise AssertionError(f"gate: {key} differs from followup_crisis_returns.csv")
            checked += 1
    subdir("tables").mkdir(parents=True, exist_ok=True)
    out = subdir("tables") / "crisis_returns.csv"
    results_tables.write_table(table, out, [
        "Crisis test (src/volatility_control.py, crisis): calendar-year returns on the historical path, saver aged 50 "
        "in 2000-10 (age-67 allocation from 2017-10), base parameters (B, C and D at 5pp, B2, C2 and D2 at the 100pp "
        "band), monthly rebalancing, gross. variant all: A, A2, B, B2, D and D2, the same for every variant.",
        f"Gates: A, A2 of every variant equal the controls'; A, B and C reproduce strategy_sanity.csv; {checked} "
        "values reproduce results/diagnostics/fast_crashes/tables/followup_crisis_returns.csv"
        + ("." if same_design else " (none: the follow-ups predate the base case of 2026-10-12, "
                                   "the loan base, the 75% hedge of equities and high yield and the PAL tax)."),
        "After the PAL tax (a portfolio of 1 DKK in 2000-10, the tax at each calendar year end); 75% hedge of equities and high yield."])
    print(crisis_wide(table).to_string())
    return table


def strategy_sanity_years(sanity: pd.DataFrame) -> list[int]:
    return [int(c.removeprefix("return_")) for c in sanity.columns if c.startswith("return_")]


def crisis_wide(table: pd.DataFrame) -> pd.DataFrame:
    labels = table.apply(lambda r: r["strategy"] if r["variant"] == "all" else f"{r['strategy']} {r['variant']}", axis=1)
    wide = table.assign(row=labels).pivot_table(index="row", columns="year", values="return", sort=False)
    return wide.map(lambda v: f"{v:+.1%}")


COMMANDS = {"signal": signal, "run": run, "tables": tables, "placebo": placebo_test, "compare": compare,
            "crisis": crisis}


def main(argv: list[str]) -> None:
    """Run the command given on the command line (signal, run, tables)."""
    if argv[:1] == ["compare"] and len(argv) > 1:
        compare(tuple(model_variants.resolve(n) for n in argv[1:]))
        return
    if len(argv) != 1 or argv[0] not in (*COMMANDS, "all"):
        raise SystemExit(f"usage: python -m src.volatility_control {{{','.join(COMMANDS)},all}} (compare [names])")
    for command in (COMMANDS if argv[0] == "all" else (argv[0],)):
        COMMANDS[command]()


if __name__ == "__main__":
    main(sys.argv[1:])
