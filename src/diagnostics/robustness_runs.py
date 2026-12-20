"""Runs the robustness cases of the regime models: other training starts, a rolling 30-year window, a model that
is never re-estimated, other block lengths and seeds, and other portfolio settings (section 6.5).
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import results_tables, bootstrap, data, placebo_reorderings, portfolio, two_asset_band, simulate_strategies, simulate_two_asset
from src import selection_by_validation_period
from src import model_variants
from src import volatility_control
from src.diagnostics import band_by_age, crash_reentry_rules, bond_signal_2022 as lim, candidate_models, first_look
from src.diagnostics import historical_sanity_check
from src.simulate_strategies import BASE

ROOT = model_variants.PHASE_R_ROOT
TABLES = ROOT / "tables"
GATE = ROOT / "gate"
CANDIDATES = model_variants.PHASE_R_CANDIDATES
REFERENCE = model_variants.PART3_BASE
NET_BP = results_tables.NET_BP
REPORT_BP = results_tables.REPORT_BP
ENV = (model_variants.VARIANT_ENV, model_variants.TRAINING_START_ENV, model_variants.DESIGN_ENV, model_variants.SENSITIVITY_DESIGN_ENV,
       model_variants.CASE_ENV)

RUNS = {
    1: [*((n, None) for n in ("jump_lambda20_price", "scaled_ensemble_price", "scaled_ensemble_atleast1",
                              "scaled_ensemble_atleast2", model_variants.ALL_THREE)),
        *((n, "design_tests") for n in model_variants.DESIGN_TEST_CASE_VARIANTS)],
    3: [(n, None) for n in ("jump_lambda10", "jump_lambda35", model_variants.WIDE_ENSEMBLE, "jump_lambda20_rolling30y",
                            "jump_lambda20_frozen", f"{model_variants.ENSEMBLE}_rolling30y", f"{model_variants.ENSEMBLE}_frozen")],
    5: [(n, None) for n in model_variants.ENSEMBLE_DESIGN_TESTS],
    7: [(n, None) for n in model_variants.ALL_THREE_STABILITY],
}

RUNS7_CASES = []
CASE_STEPS = ("phase7", "phase7b", "phase8a", "pairs")
STEPS = ("sanity", "phase7", "phase7b", "phase8a", "placebo", "pairs")
LABEL_COLUMNS = crash_reentry_rules.LABEL_COLUMNS
PAIR_ITEMS = (("C", "A"), ("C", "B"), ("C", "D"), ("B", "A"), ("D", "A"),
              ("C2", "A2"), ("C2", "B2"), ("C2", "D2"), ("B2", "A2"), ("D2", "A2"))
PAIRED_METRICS = results_tables.PAIRED_METRICS


class setting:

    def __init__(self, name: str, case: str | None = None):
        self.name, self.case = name, case

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in ENV}
        model_variants.use(self.name)
        model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
        model_variants.use_design(model_variants.CURRENT_DESIGN)
        model_variants.use_case(self.case)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def write(table: pd.DataFrame, path: Path, notes: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, path, notes)
    print(f"{path.relative_to(model_variants.ROOT).as_posix()}: {len(table)} rows")
    return path


def hashes_path(batch: int) -> Path:
    return GATE / f"hashes_before_batch{batch}.csv"


def hashes(batch: str) -> None:
    found = candidate_models.file_hashes()
    out = hashes_path(int(batch))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(found.items()), columns=["path", "sha256"]).to_csv(out, index=False)
    print(f"{out.relative_to(model_variants.ROOT).as_posix()}: {len(found)} files")


def files_unchanged(batch: int) -> dict:
    before = pd.read_csv(hashes_path(batch)).set_index("path")["sha256"]
    after = candidate_models.file_hashes()
    missing = [p for p in before.index if p not in after]
    changed = [p for p in before.index if p in after and after[p] != before[p] and not p.endswith("README.md")
               and not p.startswith("results/robustness/phase_r/gate/")]
    if missing or changed:
        raise AssertionError(f"gate: files removed {missing[:5]} or changed {changed[:5]} since "
                             f"{hashes_path(batch).name} ({len(missing)} removed, {len(changed)} changed)")
    added = [p for p in after if p not in before.index]
    outside = [p for p in added if not p.startswith("results/robustness/phase_r/")]
    return {"files_before": len(before), "added": len(added), "added_outside_phase_r": outside}


ENSEMBLE_VALIDATION_MEMBERS = {f"{selection_by_validation_period.candidate_name('jump_returns_only_d', lam)}": lam
                               for lam in model_variants.FIXED_LAMBDAS}


def scaled_switching_returns(share: pd.Series, series: pd.DataFrame) -> pd.DataFrame:
    months = pd.date_range(selection_by_validation_period.SCORE_START, pd.Period(selection_by_validation_period.DATA_END, "M").start_time,
                           freq="MS")
    signal = share.reindex(months - pd.DateOffset(months=1)).to_numpy(dtype=float)
    previous = share.reindex(months - pd.DateOffset(months=2)).to_numpy(dtype=float)
    if np.isnan(signal).any() or np.isnan(previous).any():
        raise ValueError("scaled_switching_returns: a share before the score window is missing")
    s = series.loc[months]
    change = np.abs(signal - previous)
    gross = (1 - signal) * s["GDDUWI"].to_numpy() + signal * s["ust10"].to_numpy()
    return pd.DataFrame({"r": gross - selection_by_validation_period.SWITCH_COST * change, "rf": s["rf"].to_numpy(),
                         "stressed": signal, "switch": change > 0}, index=months)


def validation() -> pd.DataFrame:
    stored = results_tables.read_table(selection_by_validation_period.OUT)
    labels = pd.read_csv(selection_by_validation_period.LABELS_OUT, index_col="Date", parse_dates=True)
    series = selection_by_validation_period.monthly_series()
    members = labels[list(ENSEMBLE_VALIDATION_MEMBERS)].astype(int)
    for name in members:
        mine = selection_by_validation_period.score(selection_by_validation_period.switching_returns(members[name], series))
        theirs = stored.set_index("candidate").loc[name]
        for k in ("sharpe", "ann_return", "n_switches", "share_stressed"):
            if not np.isclose(mine[k], theirs[k], rtol=1e-9, atol=1e-12):
                raise AssertionError(f"gate: {name} {k} differs from validation_selection.csv")
    share = members.mean(axis=1)
    majority = (share > 0.5).astype(int)
    rows = []
    for version, returns in (("ensemble, 0/1 (at least 2 of 3 stressed)",
                              selection_by_validation_period.switching_returns(majority, series)),
                             ("ensemble, scaled (GDDUWI 1 - s)", scaled_switching_returns(share, series))):
        sc = selection_by_validation_period.score(returns)
        rank = 1 + int((stored["sharpe"] > sc["sharpe"]).sum())
        rows.append({"candidate": version, "sharpe": sc["sharpe"], "ann_return": sc["ann_return"],
                     "ann_vol": sc["ann_vol"], "n_switches": sc["n_switches"],
                     "share_stressed": sc["share_stressed"], "rank_among_stored": rank,
                     "n_stored": len(stored)})
    for name, lam in ENSEMBLE_VALIDATION_MEMBERS.items():
        row = stored.set_index("candidate").loc[name]
        rows.append({"candidate": f"jump_lambda{lam:g} (stored)", "sharpe": row["sharpe"],
                     "ann_return": row["ann_return"], "ann_vol": row["ann_vol"], "n_switches": row["n_switches"],
                     "share_stressed": row["share_stressed"], "rank_among_stored": int(row["rank"]),
                     "n_stored": len(stored)})
    refs = selection_by_validation_period.reference_sharpes(series)
    for col, label in (("GDDUWI", "100% GDDUWI"), ("ust10", "100% Treasury")):
        rows.append({"candidate": f"{label} (reference)", "sharpe": refs[col],
                     "rank_among_stored": 1 + int((stored["sharpe"] > refs[col]).sum()), "n_stored": len(stored)})
    table = pd.DataFrame(rows)
    table.insert(1, "agree_all_three", np.nan)
    table.loc[0, "agree_all_three"] = float(members.loc[pd.Period(selection_by_validation_period.SCORE_START, "M").start_time
                                                        - pd.DateOffset(months=1):].nunique(axis=1).eq(1).mean())
    write(table, TABLES / "batch1_validation.csv", [
        "Validation selection for the ensemble (src/selection_by_validation_period.py): its members' stored "
        "validation labels (validation_selection_labels.csv; jump_returns_only_d at lambda 5, 20 and 50, trained on "
        "1970-01 to 1989-09, refitted each September, online 1989-10 to 2000-09 with data to 2000-09 only), combined. "
        "0/1: stressed when at least two of the three are (fixed in advance); scaled: GDDUWI 1 - s and the Treasury s, "
        "s the share stressed. Score: Sharpe ratio over 1990-01 to 2000-09 (129 months), the label (share) of month t "
        "setting month t + 1, 10bp per switch (scaled: per unit change of the equity weight).",
        "rank_among_stored: 1 + the number of the 24 stored candidates (validation_selection.csv) with a higher Sharpe "
        "ratio; for a stored candidate its stored rank. agree_all_three: share of the months 1989-12 to 2000-09 (the "
        "labels behind the scored allocations) in which the three members agree. Gate: the members' scores "
        "reproduce validation_selection.csv."])
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


PRICE_LABELS = model_variants.DIAGNOSTICS_ROOT / "total_return" / "price_labels_monthly.csv"


def write_labels(name: str, table: pd.DataFrame) -> Path:
    path = model_variants.subdir("labels", name) / "labels_monthly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.rename_axis("Date").to_csv(path, float_format="%.10f")
    print(f"{path.relative_to(model_variants.ROOT).as_posix()}: {len(table)} months")
    return path


def labels(batch: str = "1") -> None:
    if int(batch) == 3:
        return labels_batch3()
    if int(batch) == 7:
        return labels_batch7()
    price = pd.read_csv(PRICE_LABELS, index_col="Date", parse_dates=True)
    for lam in model_variants.MEMBER_LAMBDAS:
        member = f"jump_lambda{lam:g}"
        write_labels(f"{member}_price", price[[member]].rename(columns={member: "label"}).astype(int))
    with setting("scaled_ensemble_price"):
        write_labels("scaled_ensemble_price", crash_reentry_rules.ensemble_labels("scaled_ensemble_price"))
    ensemble = pd.read_csv(model_variants.labels_path(model_variants.ENSEMBLE), index_col="Date", parse_dates=True)
    stressed = (3 * ensemble["stressed_share"]).round().astype(int)
    for k in (1, 2, 3):
        name = f"{model_variants.ENSEMBLE}_atleast{k}"
        out = pd.DataFrame({"label": (stressed >= k).astype(int), "members_stressed": stressed}, index=ensemble.index)
        write_labels(name, out)

    if not (stressed >= 2).astype(int).equals(ensemble["label"].astype(int)):
        raise AssertionError("gate: the ensemble's majority label differs from at least 2 of 3")


FITS = (*(f"jump_lambda{lam:g}" for lam in model_variants.NEIGHBOUR_LAMBDAS if lam not in model_variants.MEMBER_LAMBDAS),
        *(f"jump_lambda{lam:g}_{suffix}" for suffix in model_variants.WINDOW_SUFFIX.values() for lam in model_variants.MEMBER_LAMBDAS))
FIT_GATE = REFERENCE


def fit_window(name: str) -> str:
    note = model_variants.PHASE_R_VARIANTS[name].labels_note if model_variants.phase_r(name) else None
    return note if note in model_variants.WINDOW_SUFFIX else "expanding"


def _fit_job(name: str) -> tuple[str, float, dict]:
    from dataclasses import replace
    from src import regime
    t0 = time.perf_counter()
    with setting(name):
        spec = replace(regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml", model_variants.PHASE_R_TRAINING_START),
                       window=fit_window(name))
        features, equity = regime.load_inputs(spec)
        result = regime.run_spec(spec, features, equity, jump_penalty=model_variants.jump_penalty(name))
        result.summary["variant"] = name
        if name == FIT_GATE:
            check_refit(name, result)
        else:
            regime.write_outputs(result, model_variants.results_dir(name))
        return name, (time.perf_counter() - t0) / 60, regime.report(result)


REFIT_1970 = model_variants.DIAGNOSTICS_ROOT / "training_start" / "tables" / "refit_1970.csv"


def check_refit(name: str, result) -> None:
    stored = pd.read_csv(model_variants.subdir("labels") / "labels_daily.csv", index_col="Date", parse_dates=True)["label"]
    mine = result.labels_daily["label"].astype(int)
    if not mine.index.equals(stored.index):
        raise AssertionError(f"gate: the refit of {name} has other dates than its stored labels")
    monthly = pd.read_csv(model_variants.subdir("labels") / "labels_monthly.csv", index_col="Date", parse_dates=True)["label"]
    if not result.labels_monthly["label"].astype(int).equals(monthly.astype(int)):
        raise AssertionError(f"gate: the refit of {name} differs from its stored monthly labels")
    documented = int(pd.read_csv(REFIT_1970).set_index("variant").loc[name, "n_changed_days"])
    changed = int((mine != stored.astype(int)).sum())
    if changed != documented:
        raise AssertionError(f"gate: the refit of {name} changes {changed} daily labels, refit_1970.csv {documented}")


def fits(*names: str) -> None:
    start = time.perf_counter()
    jobs = [n for n in (*FITS, FIT_GATE) if not names or n in names]
    with ProcessPoolExecutor(model_variants.workers(min(len(jobs), os.cpu_count() or 1))) as pool:
        for name, minutes, report in pool.map(_fit_job, jobs):
            missed = {p: [n for n, f in report[p]["flagged"].items() if not f] for p in ("training", "analysis")}
            gate_note = " (gate: reproduces the stored labels as in refit_1970.csv)" if name == FIT_GATE else ""
            print(f"  {name}: {minutes:.1f} min; analysis {report['analysis']['switches_monthly']} monthly switches, "
                  f"mean spell {report['analysis']['mean_spell_months']:.1f} months; episodes missed: training "
                  f"{', '.join(missed['training']) or 'none'}, analysis {', '.join(missed['analysis']) or 'none'}"
                  f"{gate_note}")
    print(f"{len(jobs)} fits in {(time.perf_counter() - start) / 60:.1f} min")


def labels_batch3() -> None:
    for name in (model_variants.WIDE_ENSEMBLE, *(f"{model_variants.ENSEMBLE}_{s}" for s in model_variants.WINDOW_SUFFIX.values())):
        with setting(name):
            write_labels(name, crash_reentry_rules.ensemble_labels(name))


LABEL_WINDOW = ("2000-09", "2026-07")


def label_units(name: str) -> pd.Series:
    with setting(name):
        path = model_variants.labels_path()
        if model_variants.scaled():
            n = len(model_variants.members())
            out = (n * pd.read_csv(path, index_col="Date", parse_dates=True)["stressed_share"]).round().astype(int)
        else:
            out = portfolio.load_labels(path).astype(int)
    return out.loc[pd.Period(LABEL_WINDOW[0], "M").start_time:pd.Period(LABEL_WINDOW[1], "M").start_time]


def label_row(name: str, reference: str) -> dict:
    from src import shu_monthly_lambda
    mine, ref = label_units(name), label_units(reference)
    with setting(name):
        n = len(model_variants.members()) if model_variants.scaled() else 1
    with setting(reference):
        n_ref = len(model_variants.members()) if model_variants.scaled() else 1
    stats = shu_monthly_lambda.spell_stats(mine)
    differ = (mine / n - ref / n_ref).abs() > 1e-9
    return {"labels_mean_spell_months": stats["mean_spell_months"], "labels_switches_per_year": stats["switches_per_year"],
            "labels_stressed_share": float(mine.mean() / n), "labels_changed_vs": reference,
            "labels_changed_share": float(differ.mean())}


def run_sanity() -> None:
    table = historical_sanity_check.run()
    out = historical_sanity_check.out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    model_variants.tag(table).to_csv(out, float_format="%.6f")


def run_first_look() -> None:
    table = first_look.run()
    out = first_look.out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    model_variants.tag(table).to_csv(out, index=False, float_format="%.6f")


def base_states(ctx: dict) -> dict[str, np.ndarray]:
    d = volatility_control.d_states(ctx["hedged"].index)[ctx["indices"]]
    return {**ctx["states"], "D": d}


def all_pairs_tables(ctx: dict, check: bool = True) -> dict:
    states = base_states(ctx)
    every = simulate_strategies.REBALANCING[BASE["rebal_freq"]]
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    private_hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    tables = {0.0: portfolio.tilt_state_weights(glidepath, ctx["ages"], 0.0),
              BASE["delta_max"]: portfolio.tilt_state_weights(glidepath, ctx["ages"], BASE["delta_max"])}
    private = {0.0: simulate_two_asset.state_weights(e2, ctx["ages"], 0.0),
               portfolio.PRIVATE_BAND: simulate_two_asset.state_weights(e2, ctx["ages"], portfolio.PRIVATE_BAND)}
    out = {}
    for strategy, source in (("A", "A"), ("B", "B"), ("C", "C"), ("D", "D"),
                             ("A2", "A"), ("B2", "B"), ("C2", "C"), ("D2", "D")):
        delta = results_tables.DELTA_OF[strategy]
        h, table = (private_hist, private[delta]) if strategy.endswith("2") else (hist, tables[delta])
        sim = portfolio.simulate_paths(h, ctx["indices"], table["weights"], states[source], ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        for tc in results_tables.COMPUTED_BP:
            out[(strategy, tc)] = results_tables.path_table(sim, achieved, capped, ctx, tc)
    if check:
        check_against_runs(out)
    return out


def check_against_runs(out: dict) -> None:
    stored = {"variant": (pd.read_parquet(simulate_strategies.output_paths()[0]), pd.read_parquet(simulate_two_asset.output_path())),
              "d": tuple(pd.read_parquet(p) for p in volatility_control.runs_paths())}
    model_variants.check_tagged(stored["variant"][0], "runs.parquet")
    volatility_control.check_tagged(stored["d"][0], "D's runs.parquet")
    for strategy in ("A", "B", "C", "D", "A2", "B2", "C2", "D2"):
        source = "d" if strategy.startswith("D") else "variant"
        private = strategy.endswith("2")
        runs = stored[source][1 if private else 0]
        grid = simulate_two_asset.PRIVATE_GRID if private else {k: BASE[k] for k in ("split", "hedge", "alternatives")}
        keep = ((runs["strategy"] == strategy) & (runs["rebal_freq"] == BASE["rebal_freq"])
                & (runs["delta_max"] == results_tables.DELTA_OF[strategy]))
        for col, value in grid.items():
            keep &= runs[col] == value
        rows = runs[keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
        mine = out[(strategy, 0)]
        if not rows.index.equals(mine.index):
            raise AssertionError(f"gate: path ids of {strategy} differ from the stored runs")
        for metric in results_tables.STORED_METRICS:
            np.testing.assert_allclose(mine[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {model_variants.current()} {strategy} {metric} differs from its runs")


def pairs_table(out: dict) -> pd.DataFrame:
    rows = []
    for (a, b) in PAIR_ITEMS:
        for tc in results_tables.TC_BP:
            for metric in PAIRED_METRICS:
                diff = out[(a, tc)][metric] - out[(b, tc)][metric]
                rows.append({"comparison": f"{a} - {b}", "tc_bp": tc, "metric": metric, **results_tables.paired(diff)})
    return pd.DataFrame(rows)


def levels_table(out: dict) -> pd.DataFrame:
    return pd.DataFrame([{"strategy": s, "tc_bp": tc, **results_tables.levels(out[(s, tc)])}
                         for s in ("A", "B", "C", "D", "A2", "B2", "C2", "D2") for tc in REPORT_BP])


PAIRS_NOTES = [
    "the robustness runs (src/diagnostics/robustness_runs.py, all_pairs): A, B, C, D at 5pp and A2, B2, C2, D2 at the 100pp band (free "
    "switching), base parameters (monthly rebalancing, 50/50 split, 75% hedge of equities and high yield, listed alternatives, PAL tax), on the simulation "
    "paths of this run; D and D2 (Strategy D, src/volatility_control.py) on the same paths. Gate: the gross metrics "
    "reproduce the stored runs (this run's for A, B, C, A2, B2, C2; Strategy D's for D, D2) per path.",
    results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]


def all_pairs() -> None:
    n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
    ctx = simulate_strategies.setup(n)
    out = all_pairs_tables(ctx)
    pairs = pairs_table(out)
    folder = model_variants.subdir("tables")
    check_phase8a(pairs, folder)
    control = volatility_control.control_table({s: {tc: out[(s, tc)] for tc in results_tables.TC_BP} for s in ("C", "C2")},
                                               {s: {tc: out[(s, tc)] for tc in results_tables.TC_BP} for s in ("D", "D2")})
    results_tables.write_table(model_variants.tag(control), folder / volatility_control.CONTROL_FILE, volatility_control.CONTROL_NOTES)
    results_tables.write_table(model_variants.tag(pairs), folder / "paired_all.csv", PAIRS_NOTES)
    results_tables.write_table(model_variants.tag(levels_table(out)), folder / "levels_all.csv", PAIRS_NOTES[:2] + [
        "Levels as headline.csv: median, p5 and p95 of terminal wealth across paths, means over paths otherwise."])


def check_phase8a(pairs: pd.DataFrame, folder: Path) -> None:
    stored = results_tables.read_table(folder / "paired.csv")
    private = results_tables.read_table(folder / "private_investor.csv")
    for _, row in pairs[pairs["tc_bp"].isin(REPORT_BP)].iterrows():
        if row["comparison"] in ("C - A", "B - A", "C - B"):
            found = stored[(stored["comparison"] == row["comparison"]) & (stored["tc_bp"] == row["tc_bp"])
                           & (stored["metric"] == row["metric"])]
            values = {k: float(found[k].iloc[0]) for k in ("mean", "median", "share_above_zero")}
        elif row["comparison"] in ("C2 - A2", "B2 - A2"):
            found = private[(private["section"] == "paired") & (private["item"] == row["comparison"])
                            & (private["tc_bp"] == row["tc_bp"]) & (private["metric"] == row["metric"])]
            values = found.set_index("statistic")["value"].to_dict()
        else:
            continue
        for k in ("mean", "median", "share_above_zero"):
            if not np.isclose(row[k], values[k], rtol=1e-8, atol=1e-10):
                raise AssertionError(f"gate: {row['comparison']} {row['metric']} {k} differs from the summary tables")


def pipeline(job: tuple) -> tuple[str, str | None, float]:
    name, case, steps = job
    t0 = time.perf_counter()
    with setting(name, case):
        for step in steps:
            if step == "sanity":
                run_sanity()
            elif step == "phase7":
                simulate_strategies.main()

                if not model_variants.scaled() and portfolio.risk_tilt() is None:
                    run_first_look()
            elif step == "phase7b":
                simulate_two_asset.main()
            elif step == "phase8a":
                results_tables.main()
            elif step == "placebo":
                placebo_reorderings.main()
            elif step == "pairs":
                all_pairs()
            else:
                raise ValueError(f"unknown step {step!r}")
    return name, case, (time.perf_counter() - t0) / 60


def case_job(job: tuple) -> tuple[str, float]:
    case, steps = job
    t0 = time.perf_counter()
    candidate_steps = tuple(s for s in steps if s != "pairs")
    for name in CANDIDATES if candidate_steps else ():
        pipeline((name, case, candidate_steps))
    with setting(REFERENCE, case):
        volatility_control.run()
        volatility_control.tables()
    for name in CANDIDATES:
        pipeline((name, case, ("pairs",)))
    return case, (time.perf_counter() - t0) / 60


CASE_RUNS = {2: ([f"block{b}" for b in model_variants.BLOCK_LENGTHS] + ["seed2"], ("phase7", "phase7b", "phase8a", "pairs")),
             4: (["risk_a", "risk_b"], STEPS)}


def run_cases(batch: str, *cases: str, steps: tuple | None = None) -> None:
    names, all_steps = CASE_RUNS[int(batch)]
    steps = all_steps if steps is None else steps
    jobs = [(c, steps) for c in names if not cases or c in cases]
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(len(jobs))) as pool:
        for case, minutes in pool.map(case_job, jobs):
            print(f"  {case}: {minutes:.1f} min")
    print(f"{len(jobs)} cases in {(time.perf_counter() - start) / 60:.1f} min")


def run(batch: str, *names: str, workers: int = 6) -> None:
    if int(batch) in CASE_RUNS:
        resume = "--from-d" in names
        return run_cases(batch, *(n for n in names if n != "--from-d"), steps=("pairs",) if resume else None)
    jobs = [(n, c, STEPS) for n, c in RUNS[int(batch)] if not names or n in names]
    if int(batch) == 7:
        jobs += [(n, c, CASE_STEPS) for n, c in RUNS7_CASES if not names or c in names]
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(min(workers, len(jobs)))) as pool:
        for name, case, minutes in pool.map(pipeline, jobs):
            print(f"  {name}{'' if case is None else f' ({case})'}: {minutes:.1f} min")
    print(f"{len(jobs)} runs in {(time.perf_counter() - start) / 60:.1f} min")


SETTING_POINTS = (
    ("base", {}),
    ("split 30/70", {"split": "30/70"}),
    ("split 70/30", {"split": "70/30"}),
    ("hedge 100%", {"hedge": 1.0}),
    ("alternatives smoothed", {"alternatives": "smoothed"}),
)
SETTING_PAIRS = (("C", "A"), ("C", "B"), ("C", "D"))


def setting_tables(ctx: dict, point: dict, runs: pd.DataFrame, d_runs: pd.DataFrame) -> dict:
    grid = {**{k: BASE[k] for k in ("split", "hedge", "alternatives")}, **point}
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[grid["split"]])
    hist = simulate_strategies.asset_returns(grid["hedge"], grid["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    states = base_states(ctx)
    out = {}
    for strategy in ("A", "B", "C", "D"):
        delta = results_tables.DELTA_OF[strategy]
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta)
        sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states[strategy], ctx["contributions"],
                                       rebalance_every=simulate_strategies.REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        for tc in results_tables.COMPUTED_BP:
            out[(strategy, tc)] = results_tables.path_table(sim, achieved, capped, ctx, tc)
        stored = d_runs if strategy == "D" else runs
        keep = ((stored["strategy"] == strategy) & (stored["delta_max"] == delta)
                & (stored["rebal_freq"] == BASE["rebal_freq"]))
        for col, value in grid.items():
            keep &= stored[col] == value
        rows = stored[keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
        for metric in results_tables.STORED_METRICS:
            np.testing.assert_allclose(out[(strategy, 0)][metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {model_variants.current()} {strategy} {metric} at {point}")
    return out


def _settings_job(name: str) -> list[dict]:
    rows = []
    with setting(name):
        runs = pd.read_parquet(simulate_strategies.output_paths()[0])
        model_variants.check_tagged(runs, "runs.parquet")
        d_runs = pd.read_parquet(volatility_control.runs_paths()[0])
        ctx = simulate_strategies.setup(runs["path_id"].nunique())
        stored = results_tables.read_table(model_variants.subdir("tables") / "paired.csv")
        control = results_tables.read_table(model_variants.subdir("tables") / volatility_control.CONTROL_FILE)
        for label, point in SETTING_POINTS:
            out = setting_tables(ctx, point, runs, d_runs)
            for (a, b), tc, metric in [(p, t, m) for p in SETTING_PAIRS for t in REPORT_BP for m in PAIRED_METRICS]:
                stats = results_tables.paired(out[(a, tc)][metric] - out[(b, tc)][metric])
                if label == "base":
                    table = control if b == "D" else stored
                    found = table[(table["comparison"] == f"{a} - {b}") & (table["tc_bp"] == tc)
                                  & (table["metric"] == metric)]
                    for k in ("mean", "median", "share_above_zero"):
                        if not np.isclose(stats[k], float(found[k].iloc[0]), rtol=1e-8, atol=1e-10):
                            raise AssertionError(f"gate: {name} base {a} - {b} {metric} {k} differs")
                rows.append({"variant": name, "setting": label, "comparison": f"{a} - {b}", "tc_bp": tc,
                             "metric": metric, **stats})
    print(f"  {name}: {len(SETTING_POINTS)} settings")
    return rows


def settings() -> pd.DataFrame:
    with ProcessPoolExecutor(model_variants.workers(len(CANDIDATES))) as pool:
        table = pd.DataFrame([r for rows in pool.map(_settings_job, CANDIDATES) for r in rows])
    write(table, TABLES / "batch1_settings.csv", [
        "Paired tables for the settings the simulation ran gross only: the government/mortgage split "
        "(LEATTREU share of G: 30/70, 50/50, 70/30), the hedge ratio of MSCI World, EM and high yield (100%, 75%) and the alternatives (listed, "
        "smoothed: the trailing 12-month average), one at a time from the base (50/50, 75%, listed); C, B and D at "
        "5pp, monthly rebalancing, on the 5,000 simulated paths, net of 10bp (the base) and 20bp (the sensitivity).",
        "The private investor (A2, B2, C2, D2) has none of these settings (MSCI World and SBWGU, both unhedged in DKK, "
        "no alternatives, no government/mortgage split), so it has no rows.",
        "Gates: A, B, C and D at every grid point reproduce their stored gross runs (the variant's runs.parquet; "
        "Strategy D's) per path; the base rows reproduce paired.csv and control_d.csv.",
        results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    return table


CAP_AGES = ((25, 51), (52, 55), (56, 60), (61, 66))


def capping(models: tuple | None = None, out: Path | None = None) -> pd.DataFrame:
    rows = []
    for case in (None, "risk_a", "risk_b"):
        with setting(REFERENCE, case):
            ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
            states = {"B": ctx["states"]["B"], "D": base_states(ctx)["D"]}
            for name in models or CANDIDATES:
                with setting(name, case):
                    states[f"C {name}"] = simulate_strategies.setup(simulate_strategies.N_PATHS)["states"]["C"]
            glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
            ages = np.arange(25, 67)
            for delta in (0.025, 0.05, 0.10):
                table = portfolio.tilt_state_weights(glidepath, ages, delta)
                path_table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta)
                for lo, hi in CAP_AGES:
                    in_group = (ages >= lo) & (ages <= hi)
                    up = [portfolio.tilt_limits(glidepath.loc[a], portfolio.risk_tilt())[0] for a in ages[in_group]]
                    row = {"mechanics": case or "current", "delta_max": delta, "ages": f"{lo}-{hi}",
                           "cap_up_min": min(up), "cap_up_max": max(up),
                           "share_of_ages_full_tilt_up_capped": float(table["capped"][in_group, portfolio.TILT_UP].mean())}
                    months = (ctx["ages"] >= lo) & (ctx["ages"] <= hi)
                    for label, st in states.items():
                        positive = portfolio.STATE_SIGN[st[:, months]] > 0
                        capped = path_table["capped"][np.arange(len(ctx["ages"]))[months][None, :], st[:, months]]
                        row[f"share_positive_capped_{label.replace(' ', '_')}"] = float(capped[positive].mean())
                    rows.append(row)
    table = pd.DataFrame(rows)
    write(table, out or TABLES / "batch4_capping.csv", [
        "how often the safe bucket caps a positive tilt (Tilt mechanics, Risk-bucket "
        "tilt). mechanics: current (government and mortgage first, then credit), risk_a (delta the risk bucket's "
        "change), risk_b (delta the tradable equities' change). cap_up_*: the largest tilt up at the ages of the group "
        "(in the version's units); share_of_ages_full_tilt_up_capped: share of the group's ages at which +delta_max is "
        "capped; share_positive_capped_<strategy>: on the 5,000 simulated paths (base split), the share of path months "
        "with a positive requested tilt whose tilt is capped (the ensemble's +1/3 included)."])
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return table


def same_unaffected(name: str, case: str) -> tuple[int, int]:
    def frames(path_new: Path, path_old: Path, strategies, column: str = "strategy") -> int:
        tables = []
        for path in (path_new, path_old):
            t = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, comment="#", dtype=str)
            t = t.drop(columns=[c for c in (*LABEL_COLUMNS, "variant", "lambda", "label_spec") if c in t])
            t = t.assign(**{c: t[c].astype(str) for c in t.select_dtypes("category")})
            if strategies is not None:
                t = t[t[column].astype(str).isin(strategies)]
            if "version" in t:
                t = t[t["version"] == "historical"]
            tables.append(t.reset_index(drop=True))
        if len(tables[0]) == 0 or not tables[0].equals(tables[1]):
            raise AssertionError(f"gate: {path_new.relative_to(model_variants.ROOT)} differs from the stored run")
        return len(tables[0])

    with setting(name, case):
        new = {k: model_variants.subdir(k) for k in ("simulation", "tables", "placebo")}
        d_new = volatility_control.subdir("simulation")
    with setting(name):
        old = {k: model_variants.subdir(k) for k in new}
        d_old = volatility_control.subdir("simulation")
    checks = [(new["simulation"] / "runs.parquet", old["simulation"] / "runs.parquet", ("A",), "strategy"),
              (new["simulation"] / "sample_paths.parquet", old["simulation"] / "sample_paths.parquet", ("A",), "strategy"),
              (new["simulation"] / "runs_private.parquet", old["simulation"] / "runs_private.parquet", None, "strategy"),
              (new["tables"] / "headline.csv", old["tables"] / "headline.csv", ("A",), "strategy"),
              (new["tables"] / "costs.csv", old["tables"] / "costs.csv", ("A", "A2", "B2", "C2"), "strategy"),
              (new["tables"] / "private_investor.csv", old["tables"] / "private_investor.csv", None, "item"),
              (new["placebo"] / "placebo_draws.csv", old["placebo"] / "placebo_draws.csv", ("C2", "B2"), "strategy"),
              (d_new / "runs_private.parquet", d_old / "runs_private.parquet", None, "strategy"),
              (d_new / "runs.parquet", d_old / "runs.parquet", ("A",), "strategy")]
    rows = sum(frames(*c) for c in checks)
    placebo_rows = [pd.read_csv(d / "placebo.csv", comment="#", dtype=str) for d in (new["placebo"], old["placebo"])]
    placebo_rows = [t[t["version"] == "historical"].drop(columns=["variant", "lambda", "label_spec"])
                    for t in placebo_rows]
    private = [t[t["strategy"].isin(["C2", "B2"])].reset_index(drop=True) for t in placebo_rows]
    refs = [t[["version", "strategy", "metric", "reference_value"]].reset_index(drop=True) for t in placebo_rows]
    if not (private[0].equals(private[1]) and refs[0].equals(refs[1])):
        raise AssertionError(f"gate: {name} ({case}): C2, B2 or the references of the placebo test differ")
    return len(checks) + 1, rows + len(private[0]) + len(refs[0])


def summary_batch4() -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        for case in (None, "risk_a", "risk_b"):
            row = base_row(name) if case is None else run_row(name, case, f"{name} ({case})")
            pairs = _pairs_of(name, case)
            pairs = pairs[pairs["tc_bp"] == NET_BP].set_index(["comparison", "metric"])
            for comparison in ("B - A", "D - A"):
                for metric, key in (("terminal_wealth", "wealth"), ("max_drawdown", "maxdd")):
                    found = pairs.loc[(comparison, metric)]
                    k = f"{comparison.replace(' - ', '-')}_{key}"
                    row[k], row[f"{k}_share"] = float(found["mean"]), float(found["share_above_zero"])
            with setting(name, case):
                timing = results_tables.read_table(model_variants.subdir("tables") / "timing_decomposition.csv")
            found = timing[(timing["strategy"] == "C") & (timing["component"] == "timing") & (timing["tc_bp"] == NET_BP)
                           & (timing["metric"] == "terminal_wealth")]
            row["C_timing_wealth"], row["C_timing_wealth_share"] = float(found["mean"].iloc[0]), float(
                found["share_above_zero"].iloc[0])
            row["C_mean_tilt"] = float(found["mean_tilt"].iloc[0])
            rows.append(row)
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch4_summary.csv", SUMMARY_NOTES + [
        "Batch 4: the risk-bucket tilt, versions risk_a (delta_max "
        "the change of the whole risk bucket) and risk_b (delta_max the change of tradable equities, high yield and EM "
        "debt proportionally on top), against the current mechanics (base). B, C and D change; A and the private "
        "investor do not (a gate), so the C2 columns equal the base's. B-A, D-A: B and D against A; C_timing_wealth: "
        "C - C_matched (timing_decomposition.csv), C_mean_tilt C's mean achieved tilt."])
    print_summary(table.drop(columns=["C_mean_tilt"]))
    return table


B5_VERSIONS = {"current": model_variants.ENSEMBLE, **{n.removeprefix(f"{model_variants.ENSEMBLE}_"): n
                                                 for n in model_variants.ENSEMBLE_DESIGN_TESTS}}
B5_IDEAS = {"cash": "2022 cash", "bondsignal": "2022 bond signal", "inflation3pct": "inflation",
            "inflationrising": "inflation", "reentry1m": "re-entry", "reentry3m": "re-entry",
            "trendstress1m": "trend stress", "trendstress3m": "trend stress"}
WF_EPISODES = (("volcker", "1980-11", "1981-09"), ("crash_1987", "1987-10", "1987-12"),
               ("gulf_1990", "1990-07", "1990-10"), ("ltcm_1998", "1998-08", "1998-10"), ("year_1994", "1994-01", "1994-12"))
LONG_BEAR = crash_reentry_rules.LONG_BEAR


def b5_states(name: str, members: pd.DataFrame, months: pd.DatetimeIndex, spx: pd.Series, inflation: pd.DataFrame,
              bond: pd.Series) -> np.ndarray:
    share = members.mean(axis=1)
    full = crash_reentry_rules.month_index(share.index[1].strftime("%Y-%m"), months[-1].strftime("%Y-%m"))
    with setting(name):
        series = {"signal_bond": portfolio.signal_labels(bond, full)}
        k = model_variants.trailing_months()
        if k is not None:
            series["signal_reentry"] = portfolio.trailing_positive(spx.reindex(full).to_numpy(), k)
        flag = model_variants.inflation_flag()
        if flag is not None:
            series["signal_inflation"] = portfolio.signal_labels(inflation[flag].astype(float), full)
        states = portfolio.c_states(portfolio.signal_labels(share, full), series)
    return pd.Series(states, index=full).reindex(months).to_numpy()


def in_equities(states) -> np.ndarray:
    states = np.asarray(states, dtype=float)
    known = ~np.isnan(states)
    out = np.full(len(states), np.nan)
    out[known] = (portfolio.STATE_SIGN[states[known].astype(int)] >= 0).astype(float)
    return out


def b5_inputs() -> dict:
    wf = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward_labels.csv", index_col="Date", parse_dates=True)
    members = list(model_variants.ENSEMBLE_MEMBERS)
    bond = pd.read_csv(lim.TABLES / "walk_forward_labels.csv", index_col="Date", parse_dates=True)
    stored = {m: portfolio.load_labels(model_variants.labels_path(m)) for m in members}
    training = pd.read_csv(crash_reentry_rules.TABLES / "training_labels.csv", index_col="Date", parse_dates=True)["label"]
    if not stored[REFERENCE].loc[training.index].equals(training.astype(float)):
        raise AssertionError("gate: the stored labels of jump_lambda20 differ from the in-sample training labels")
    in_sample = pd.DataFrame(stored).loc[:pd.Period(crash_reentry_rules.TRAINING_END, "M").start_time]
    return {"wf": wf[members].astype(float), "in_sample": in_sample, "bond_wf": bond["bond_lambda20"].astype(float),
            "bond": portfolio.load_labels(model_variants.bond_model_dir() / "labels" / "labels_monthly.csv"),
            "returns": crash_reentry_rules.monthly_returns(), "inflation": data.load_inflation()}


def b5_training(ctx: dict) -> pd.DataFrame:
    full = crash_reentry_rules.month_index("1970-02", crash_reentry_rules.TRAINING_END)
    months = full.insert(0, full[0] - pd.DateOffset(months=1))
    levels = crash_reentry_rules.spx_levels("M", full)
    rows = []
    for version, name in B5_VERSIONS.items():
        states = b5_states(name, ctx["in_sample"], months, ctx["returns"]["spx"], ctx["inflation"], ctx["bond"])
        equity = pd.Series(in_equities(states)[1:], index=full)
        for episode, start, end in (*crash_reentry_rules.CRASHES, LONG_BEAR):
            window = crash_reentry_rules.month_index(start, end)
            rows.append({"version": version, "variant": name, "episode": episode,
                         **crash_reentry_rules.exit_reentry(equity, levels, start, end),
                         "months": len(window), "months_in_equities": int(equity.reindex(window).sum())})
    return pd.DataFrame(rows)


def b5_walk_forward(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    window = crash_reentry_rules.month_index(crash_reentry_rules.WF_START, crash_reentry_rules.DATA_END)
    months = window.insert(0, window[0] - pd.DateOffset(months=1))
    e2 = crash_reentry_rules.saver_e2(months, crash_reentry_rules.WF_START)
    returns = ctx["returns"]
    rows, crash = [], []
    full = crash_reentry_rules.month_index("1980-01", crash_reentry_rules.DATA_END)
    full_months = full.insert(0, full[0] - pd.DateOffset(months=1))
    levels = crash_reentry_rules.spx_levels("M", full)
    for version, name in B5_VERSIONS.items():
        states = b5_states(name, ctx["wf"], months, returns["spx"], ctx["inflation"], ctx["bond_wf"]).astype(int)
        proxy = crash_reentry_rules.run_weights(crash_reentry_rules.proxy_weights(states, e2)[1:], returns.loc[window],
                                         crash_reentry_rules.proxy_weights(states, e2)[0])
        row = {"version": version, "variant": name, **crash_reentry_rules.metrics(proxy["r"], proxy["tbill"],
                                                                          equity=proxy["equity"], turnover=proxy["turnover"])}
        for episode, start, end in WF_EPISODES:
            r = proxy["r"].loc[pd.Period(start, "M").start_time:pd.Period(end, "M").start_time]
            row[f"return_{episode}"] = float((1 + r).prod() - 1)
        row["share_months_cash"] = float(proxy["tbill_weight"].gt(0).mean())
        rows.append(row)
        positions = pd.Series(in_equities(b5_states(name, ctx["wf"], full_months, returns["spx"], ctx["inflation"],
                                                    ctx["bond_wf"]))[1:], index=full)
        for episode, start, end in crash_reentry_rules.CRASHES:
            crash.append({"version": version, "variant": name, "episode": episode,
                          **crash_reentry_rules.exit_reentry(positions, levels, start, end)})
    table = pd.DataFrame(rows)
    stored = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward.csv").set_index("version").loc["ensemble"]
    for metric in ("ann_return", "ann_vol", "max_drawdown"):
        if abs(table.set_index("version").loc["current", metric] - stored[metric]) > 1e-6:
            raise AssertionError(f"gate: the ensemble's walk-forward {metric} differs from walk_forward.csv")
    return table, pd.DataFrame(crash)


def b5_decide(wf: pd.DataFrame, crashes: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    t = wf.set_index("version")
    cur = t.loc["current"]
    lag = crashes.set_index(["version", "episode"])["reentry_lag"]
    bear = training[training["episode"] == LONG_BEAR[0]].set_index("version")["months_in_equities"]
    e1_bond = pd.read_csv(lim.TABLES / "decision.csv")[[f"e1_{k}" for k in ("stressed_1994", "stressed_volcker_rising",
                                                                              "calm_1982_rally")]].iloc[0].all()
    rule4 = pd.read_csv(crash_reentry_rules.TABLES / "training_inflation_rule.csv")
    common = lambda v: {"sharpe_at_least_current": bool(t.loc[v, "sharpe"] >= cur["sharpe"]),
                        "drawdown_no_larger": bool(t.loc[v, "max_drawdown"] >= cur["max_drawdown"])}
    rows = []
    for version in ("cash", "bondsignal"):
        checks = {**common(version), "better_1994": bool(t.loc[version, "return_year_1994"] > cur["return_year_1994"]),
                  "better_volcker": bool(t.loc[version, "return_volcker"] > cur["return_volcker"]),
                  **{f"within_margin_{e}": bool(t.loc[version, f"return_{e}"] >= cur[f"return_{e}"] - lim.MARGIN)
                     for e in ("crash_1987", "gulf_1990", "ltcm_1998")}}
        if version == "bondsignal":
            checks["e1_bond_signal"] = bool(e1_bond)
            checks["adds_over_cash"] = bool(t.loc["bondsignal", "sharpe"] > t.loc["cash", "sharpe"]
                                            and t.loc["bondsignal", "max_drawdown"] >= t.loc["cash", "max_drawdown"])
        rows.append({"version": version, **checks})
    for version, flag in (("inflation3pct", "high_3pct"), ("inflationrising", "high_rising")):
        rows.append({"version": version, **common(version),
                     **{f"right_destination_{w}": bool(ok) for w, ok in zip(
                         ("volcker_rising", "volcker_falling", "1994"), rule4[f"passes_{flag}"])}})
    for version in ("reentry1m", "reentry3m"):
        mine = [lag[(version, e)] for e, _, _ in crash_reentry_rules.CRASHES]
        ref = [lag[("current", e)] for e, _, _ in crash_reentry_rules.CRASHES]
        rows.append({"version": version, **common(version), "lag_1987": mine[0], "lag_1998": mine[1],
                     "lag_1987_current": ref[0], "lag_1998_current": ref[1],
                     "reentry_no_later_both": bool(all(m <= r for m, r in zip(mine, ref))),
                     "reentry_earlier_one": bool(any(m < r for m, r in zip(mine, ref)))})
    for version in ("trendstress1m", "trendstress3m"):
        mine = [lag[(version, e)] for e, _, _ in crash_reentry_rules.CRASHES]
        ref = [lag[("current", e)] for e, _, _ in crash_reentry_rules.CRASHES]
        rows.append({"version": version, **common(version), "lag_1987": mine[0], "lag_1998": mine[1],
                     "lag_1987_current": ref[0], "lag_1998_current": ref[1],
                     "reentry_shorter_both": bool(all(m < r for m, r in zip(mine, ref))),
                     "months_in_equities_1973_74": int(bear[version]),
                     "months_in_equities_1973_74_current": int(bear["current"]),
                     "no_longer_in_equities_1973_74": bool(bear[version] <= bear["current"])})
    out = pd.DataFrame(rows)
    checks = [c for c in out.columns if c != "version" and out[c].dropna().map(lambda v: isinstance(v, (bool, np.bool_))).all()]
    out["passes"] = out[checks].apply(lambda r: bool(r.dropna().astype(bool).all()), axis=1)
    out["idea"] = out["version"].map(B5_IDEAS)
    out["walk_forward_sharpe"] = [t.loc[v, "sharpe"] for v in out["version"]]
    out["current_sharpe"] = cur["sharpe"]
    proposed = []
    for idea, group in out.groupby("idea", sort=False):
        passing = group[group["passes"]].sort_values("walk_forward_sharpe", ascending=False)
        if len(passing):
            proposed.append(passing["version"].iloc[0])

    if "bondsignal" in proposed and "cash" in proposed:
        proposed.remove("cash")
    out["proposed"] = out["version"].isin(proposed)
    return out


def checks_batch5() -> pd.DataFrame:
    ctx = b5_inputs()
    training = b5_training(ctx)
    wf, crashes = b5_walk_forward(ctx)
    decision = b5_decide(wf, crashes, training)
    note = (""
            "the ensemble (jump_lambda5, jump_lambda20, jump_lambda50) with the 2022 fixes and the Part 3 ideas, "
            "computed before any 2000-2026 result of these versions. 'current' is the ensemble with bonds as the "
            "destination and monthly decisions. In equities: a non-negative net tilt (at most one member stressed).")
    write(training, TABLES / "batch5_training.csv", [note, "In-sample (E1): the members' stored labels to 2000-09 "
          "(each member's training model on 1970-01 to 2000-09); exit and re-entry around 1987 and 1998 (months; "
          "reentry_lag as rule 2 of Part 3, amended) and the allocation months in equities in 1973-01 to 1974-12."])
    write(wf, TABLES / "batch5_walk_forward.csv", [note, "Walk-forward (E1b), the members fitted on 1970-01 to 1980-09, "
          "refitted each September, data to 2000-09 (fast_crashes/tables/walk_forward_labels.csv); bond signal "
          "jump_bond_d at lambda 20 on the same schedule (limitation_2022/tables/walk_forward_labels.csv). C2 proxy over "
          "1980-11 to 2000-09: S&P 500 total return, synthetic 10-year Treasury, T-bills, E2 of a saver aged 50 in "
          "1980-11, 10bp per one-way trade. Gate: 'current' reproduces the stored ensemble row of "
          "fast_crashes/tables/walk_forward.csv."])
    write(crashes, TABLES / "batch5_walk_forward_crashes.csv", [note, "Walk-forward exit and re-entry around the fast "
          "crashes (months), positions from 1980-01."])
    write(decision, TABLES / "batch5_decision.csv", [note, "The decision rules (the same as for "
          "jump_lambda20, the ensemble the only base); passes: every check true; proposed: the passing version with "
          "the higher walk-forward Sharpe ratio within an idea (the bond signal before cash)."])
    pct = lambda v: "" if pd.isna(v) else f"{v:+.1%}"
    shown = wf[["version", "ann_return", "ann_vol", "sharpe", "max_drawdown", "return_year_1994", "return_volcker",
                "return_crash_1987", "return_gulf_1990", "return_ltcm_1998", "mean_equity_weight"]].copy()
    for c in shown.columns[1:]:
        shown[c] = shown[c].map(lambda v: f"{v:.3f}") if c == "sharpe" else shown[c].map(pct)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(training.drop(columns=["variant"]).to_string(index=False))
        print(shown.to_string(index=False))
        print(crashes.drop(columns=["variant"]).to_string(index=False))
        print(decision.set_index("version").T.to_string())
    print("Proposed: " + (", ".join(decision.loc[decision["proposed"], "version"]) or "none"))
    return decision


def summary_batch5() -> pd.DataFrame:
    decision = results_tables.read_table(TABLES / "batch5_decision.csv").set_index("version")
    rows = [base_row(model_variants.ENSEMBLE)]
    for name in model_variants.ENSEMBLE_DESIGN_TESTS:
        version = name.removeprefix(f"{model_variants.ENSEMBLE}_")
        row = run_row(name, None, name)
        row["decision"] = "proposed" if decision.loc[version, "proposed"] else (
            "passes (not proposed)" if decision.loc[version, "passes"] else "sensitivity (fails)")
        rows.append(row)
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch5_summary.csv", SUMMARY_NOTES + [
        "Batch 5: the ensemble's design tests, with the decision of "
        "batch5_decision.csv (taken before these 2000-2026 results), against the ensemble (base)."])
    print_summary(table.drop(columns=["decision"]))
    print(table[["run", "decision"]].to_string(index=False))
    return table


FREQUENCIES = crash_reentry_rules.FREQUENCIES
ACTUAL_START = crash_reentry_rules.ACTUAL_START
B6_CRISIS_YEARS = (2001, 2002, 2008, 2020, 2022)


def b6_daily() -> pd.DataFrame:
    private, sbwgu = data.load_private_daily(), data.load_sbwgu_daily()
    start = pd.Timestamp(private.index[0])
    dates = private.index.union(sbwgu.loc[start:].index)
    levels = pd.DataFrame({"GDDUWI": portfolio_as_of(private["GDDUWI_DKK"], dates),
                           "SBWGU": portfolio_as_of(sbwgu["SBWGU_DKK"], dates)}, index=dates)
    returns = levels.pct_change().iloc[1:]
    monthly = (1 + returns).groupby(returns.index.to_period("M")).prod() - 1
    monthly.index = monthly.index.to_timestamp()
    with setting(REFERENCE):
        expected = portfolio.private_asset_returns().loc[monthly.index]
    gap = np.abs(monthly.to_numpy() - expected.to_numpy()).max()
    if not gap <= 1e-8:
        raise AssertionError(f"gate: the daily private returns differ from the monthly ones by {gap:.2g}")
    return returns.loc[pd.Period(ACTUAL_START, "M").start_time:]


def portfolio_as_of(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    return series.dropna().reindex(series.dropna().index.union(dates)).ffill().reindex(dates)


def b6_daily_labels(name: str) -> pd.Series:
    def daily(member: str) -> pd.Series:
        path = model_variants.subdir("labels", member) / "labels_daily.csv"
        return pd.read_csv(path, index_col="Date", parse_dates=True)["label"].astype(float)
    with setting(name):
        members = model_variants.members() if model_variants.scaled() else (name,)
    frames = pd.concat([daily(m) for m in members], axis=1)
    if frames.isna().any().any():
        raise ValueError(f"{name}: the members' daily labels have different dates")
    return frames.mean(axis=1)


def decision_dates(dates: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    if frequency == "daily":
        return np.ones(len(dates), dtype=bool)
    period = dates.to_period("M" if frequency == "monthly" else "W-FRI")
    return np.concatenate([[True], period[1:] != period[:-1]])


def run_drift(target: np.ndarray, decide: np.ndarray, re: np.ndarray, rb: np.ndarray, previous: float) -> pd.DataFrame:
    n = len(target)
    out = {k: np.empty(n) for k in ("r", "gross", "equity", "turnover")}
    w, last = np.nan, previous
    for i in range(n):
        turnover = 0.0
        if decide[i]:
            turnover, w, last = abs(target[i] - last), target[i], target[i]
        gross = w * re[i] + (1 - w) * rb[i]
        out["gross"][i], out["equity"][i], out["turnover"][i] = gross, w, turnover
        out["r"][i] = gross - crash_reentry_rules.SWITCH_COST * turnover
        w = w * (1 + re[i]) / (1 + gross)
    return pd.DataFrame(out)


def b6_e2(dates: pd.DatetimeIndex) -> np.ndarray:
    e2 = portfolio.private_equity_weight()
    offset = np.array([(p - pd.Period("2000-10", "M")).n for p in dates.to_period("M")])
    return e2.loc[np.minimum(placebo_reorderings.HIST_START_AGE + offset // 12, e2.index.max())].to_numpy(dtype=float)


def b6_runs(name: str, returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dates = returns.index
    e2 = b6_e2(dates)
    re, rb = returns["GDDUWI"].to_numpy(), returns["SBWGU"].to_numpy()
    months = pd.DatetimeIndex(dates.to_period("M").to_timestamp())

    calendar = data.load_private_daily().index.union(data.load_sbwgu_daily().index)
    calendar = calendar[calendar <= dates[-1]]
    labels = b6_daily_labels(name)
    out = {}
    monthly_decide = decision_dates(dates, "monthly")
    with setting(name):
        hedged, rates = data.load_returns_hedged(), data.load_rates()
        b_signal = pd.Series(portfolio.momentum_signals(hedged[portfolio.EQUITY_MOMENTUM_TICKER]), index=hedged.index)
        d_signal = pd.Series(portfolio.signal_labels(volatility_control.load_signal(), hedged.index), index=hedged.index)
    fractions = {"A2": np.zeros(len(dates)), "B2": np.nan_to_num(b_signal.reindex(months).to_numpy()),
                 "D2": 1 - 2 * d_signal.reindex(months).to_numpy()}
    for strategy, f in fractions.items():
        target = np.clip(e2 + f, 0.0, 1.0)
        out[strategy] = run_drift(target, monthly_decide, re, rb, target[0]).set_index(dates)
    for frequency in FREQUENCIES:
        signal = pd.Series(crash_reentry_rules.frequency_signals(labels, calendar, frequency), index=calendar)
        held = signal.reindex(dates).to_numpy()
        if np.isnan(held).any():
            raise ValueError(f"{name} {frequency}: a label is missing")
        before = signal.loc[:dates[0]].iloc[-2]
        target = np.clip(e2 + 1 - 2 * held, 0.0, 1.0)
        previous = float(np.clip(b6_e2(dates[:1] - pd.DateOffset(months=1))[0] + 1 - 2 * before, 0, 1))
        out[f"C2 {frequency}"] = run_drift(target, decision_dates(dates, frequency), re, rb, previous).set_index(dates)
    return out


def b6_gate(name: str, runs: dict[str, pd.DataFrame]) -> int:
    with setting(name):
        ctx = placebo_reorderings.historical_context()
        dates = ctx["hedged"].index
        states = {"A2": np.full(len(dates), portfolio.NO_TILT),
                  "B2": portfolio.tilt_states(portfolio.strategy_b_deltas(portfolio.momentum_signals(
                      ctx["hedged"][portfolio.EQUITY_MOMENTUM_TICKER]), 1.0)),
                  "D2": volatility_control.d_states(dates)}
        series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], portfolio.load_labels(),
                                                              **portfolio.rule_inputs())
        states["C2 monthly"] = portfolio.c_states(series["signal_c"], series)
        hist, weights = placebo_reorderings.strategy_inputs(ctx, "private", ctx["ages"])
        checked = 0
        for strategy, st in states.items():
            sim = portfolio.simulate_paths(hist, ctx["indices"], weights, st[ctx["indices"]], ctx["contributions"],
                                           **portfolio.tax_inputs(ctx))

            expected = pd.Series(sim["pretax_returns"][0], index=dates).loc[pd.Period(ACTUAL_START, "M").start_time:]
            mine = crash_reentry_rules.to_monthly(runs[strategy]["gross"]).loc[expected.index]
            gap = float((mine - expected).abs().max())
            if not gap <= 1e-8:
                raise AssertionError(f"gate: {name} {strategy}: the daily engine differs from the historical path by {gap:.2g}")
            checked += len(expected)
    return checked


def daily_year_ends(dates: pd.DatetimeIndex) -> np.ndarray:
    years = np.asarray(dates.year)
    return np.append(years[1:] != years[:-1], True)


def after_pal(daily: pd.Series) -> pd.Series:
    taxed = portfolio.pal_accumulate(daily.to_numpy(dtype=float), np.zeros(len(daily)), 1.0,
                                     daily_year_ends(pd.DatetimeIndex(daily.index)))
    return pd.Series(taxed["monthly"], index=daily.index)


def frequency(models: tuple | None = None, out: Path | None = None) -> pd.DataFrame:
    models = models or CANDIDATES
    returns = b6_daily()
    cibor = data.load_rates()["cibor_md"]
    rows, daily, checked = [], {}, 0
    for name in models:
        runs = b6_runs(name, returns)
        checked += b6_gate(name, runs)
        for strategy, run in runs.items():
            if strategy in ("A2", "B2", "D2") and name != models[0]:
                continue
            label = strategy if strategy in ("A2", "B2", "D2") else f"{strategy} {name}"
            daily[label] = after_pal(run["r"])
            for costs in ("net", "gross"):
                r = after_pal(run["r"] if costs == "net" else run["gross"])
                monthly = crash_reentry_rules.to_monthly(r)
                row = {"strategy": label, "costs": costs,
                       **crash_reentry_rules.metrics(monthly, cibor, daily=r, equity=run["equity"], turnover=run["turnover"])}
                for year in B6_CRISIS_YEARS:
                    row[f"return_{year}"] = float((1 + monthly[monthly.index.year == year]).prod() - 1)
                rows.append(row)
    table = pd.DataFrame(rows)
    note = ("the private investor in the current design (GDDUWI and SBWGU, both unhedged in DKK; daily "
            "from analysis_daily_returns_private.csv and analysis_daily_returns_sbwgu.csv) on the historical path, saver "
            "aged 50 in 2000-10, 2001-01 to 2026-08. C2 of each candidate at monthly, weekly and daily decisions (weekly: "
            "the label of the last trading day of the previous week; daily: the label at the end of day t sets day t + "
            "2; the ensemble: the mean of its members' daily labels); A2 rebalanced to E2(a) each month, B2 and D2 on "
            "their monthly signals. Weights reset to the target at each decision date and drift in between; 10bp per "
            "one-way trade (per unit change of the target). After the PAL tax: 15.3% of each "
            "calendar year's return of a portfolio of 1 DKK in 2001-01, settled on the year's last date, losses "
            "carried forward. Sharpe on excess return over cibor_md; max drawdown on the "
            "monthly and the daily index.")
    out = out or TABLES / "batch6_frequency.csv"
    write(table, out, [note, f"Gate: gross and before tax, the monthly engine's A2, B2, C2 "
          f"and D2 reproduce the historical path's monthly private returns ({checked} months, within 1e-8); the daily returns "
          "compound to the monthly private returns within 1e-8."])
    pd.DataFrame(daily).rename_axis("Date").to_csv(out.with_name(out.stem + "_daily.csv"), float_format="%.10g")
    shown = table[table["costs"] == "net"].drop(columns="costs").set_index("strategy")
    cols = ["ann_return", "ann_vol", "sharpe", "max_drawdown", "max_drawdown_daily", "switches_per_year",
            *[f"return_{y}" for y in B6_CRISIS_YEARS]]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(shown[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    return table


def summary_batch6() -> pd.DataFrame:
    table = results_tables.read_table(TABLES / "batch6_frequency.csv")
    net = table[table["costs"] == "net"].drop(columns="costs")
    cols = ["strategy", "ann_return", "ann_vol", "sharpe", "max_drawdown", "max_drawdown_daily", "mean_equity_weight",
            "switches_per_year", "turnover_per_year", *[f"return_{y}" for y in B6_CRISIS_YEARS]]
    out = net[cols].reset_index(drop=True)
    write(out, TABLES / "batch6_summary.csv", [
        "the decision frequency (batch6_frequency.csv), net of 10bp per one-way trade: the private "
        "investor in the current design on the historical path, 2001-01 to 2026-08, saver aged 50 in 2000-10. C2 of "
        "each candidate at monthly, weekly and daily decisions; A2, B2 and D2 (monthly) for reference. Returns and "
        "volatility a year; max drawdown on the monthly and the daily index; calendar-year returns."])
    pct = lambda v: f"{v:+.1%}"
    shown = out.copy()
    for c in cols[1:]:
        if c in ("sharpe", "switches_per_year", "turnover_per_year"):
            shown[c] = shown[c].map(lambda v: f"{v:.2f}")
        elif c == "mean_equity_weight":
            shown[c] = shown[c].map(lambda v: f"{v:.0%}")
        else:
            shown[c] = shown[c].map(pct)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(shown.to_string(index=False))
    return out


ALL3 = model_variants.ALL_THREE
ALL3_FORMER = model_variants.ALL_THREE_FORMER
B7_MODELS = (ALL3, model_variants.ENSEMBLE, REFERENCE)
B7_ROOT = ROOT / "ensemble_all3"
CONTEXT_ROOT = B7_ROOT / "context"
EARLY, SENSITIVITY = model_variants.EARLY_TRAINING_START, model_variants.SENSITIVITY_TRAINING_START

ALL3_SOURCES = {f"{ALL3_FORMER}_training1937": (model_variants.ENSEMBLE, EARLY),
                f"{ALL3_FORMER}_training1963": (model_variants.ENSEMBLE, SENSITIVITY),
                f"{ALL3_FORMER}_rolling30y": (f"{model_variants.ENSEMBLE}_rolling30y", None),
                f"{ALL3_FORMER}_frozen": (f"{model_variants.ENSEMBLE}_frozen", None)}
B7_STRATEGIES = ("A", "B", "C", "A2", "B2", "C2")
B7_COMPARISONS = (("C", "A"), ("C", "B"), ("B", "A"), ("C2", "A2"), ("C2", "B2"), ("B2", "A2"))
B7_AGE_BANDS = (*band_by_age.AGE_BANDS, ("62-67", 62, 66))
B7_CRISIS_YEARS = volatility_control.CRISIS_YEARS
B7_ALLOCATION = ("2000-10", "2026-08")


def all_three_labels(name: str, start: str | None) -> pd.DataFrame:
    path = model_variants.subdir("labels", name, start) / "labels_monthly.csv"
    ensemble = pd.read_csv(path, index_col="Date", parse_dates=True)
    stressed = (3 * ensemble["stressed_share"]).round().astype(int)
    total = 0
    for member in model_variants.members(name):
        own = pd.read_csv(model_variants.subdir("labels", member, start) / "labels_monthly.csv", index_col="Date",
                          parse_dates=True)["label"].astype(int)
        column = ensemble[f"label_{member}"].astype(int)
        if not own.reindex(column.index).equals(column):
            raise AssertionError(f"gate: {path.relative_to(model_variants.ROOT)}: {member} differs from its own labels")
        total = total + column
    if not total.equals(stressed):
        raise AssertionError(f"gate: {path.relative_to(model_variants.ROOT)}: the stressed share is not the members' mean")
    return pd.DataFrame({"label": (stressed >= 3).astype(int), "members_stressed": stressed}, index=ensemble.index)


def labels_batch7() -> None:

    stored = pd.read_csv(model_variants.labels_path(ALL3), index_col="Date", parse_dates=True)
    mine = all_three_labels(model_variants.ENSEMBLE, None)
    if not (mine.index.equals(stored.index) and np.array_equal(mine.to_numpy(), stored[mine.columns].to_numpy())):
        raise AssertionError("gate: the 3 of 3 labels at 1970 differ from the stored ones")
    for name, (source, start) in ALL3_SOURCES.items():
        write_labels(name, all_three_labels(source, start))


def context_dir(name: str, start: str) -> Path:
    return CONTEXT_ROOT / f"training_{pd.Period(start, 'M').year}" / name / "tables"


def _context_job(job: tuple) -> str:
    name, start = job
    with candidate_models.setting(name, start):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        out = all_pairs_tables(simulate_strategies.setup(n))
        pairs = pairs_table(out)
        check_phase8a(pairs, model_variants.subdir("tables"))
        folder = context_dir(name, start)
        folder.mkdir(parents=True, exist_ok=True)
        results_tables.write_table(model_variants.tag(pairs), folder / "paired_all.csv", PAIRS_NOTES)
        results_tables.write_table(model_variants.tag(levels_table(out)), folder / "levels_all.csv", PAIRS_NOTES[:2])
    return f"{folder.relative_to(model_variants.ROOT).as_posix()}: paired_all.csv, levels_all.csv"


def context_pairs() -> None:
    jobs = [(n, s) for s in (EARLY, SENSITIVITY) for n in (model_variants.ENSEMBLE, REFERENCE)]
    with ProcessPoolExecutor(model_variants.workers(len(jobs))) as pool:
        for line in pool.map(_context_job, jobs):
            print(line)


def _placebo7_job(strategy: str) -> tuple[list, list]:
    with setting(ALL3):
        hist_ctx = placebo_reorderings.historical_context()
        series = bootstrap.calendar_month_series(hist_ctx["hedged"], hist_ctx["rates"], portfolio.load_labels(),
                                                 **portfolio.rule_inputs())
        draws = placebo_reorderings.draw_placebos(hist_ctx, series)
        rule = {"destination": model_variants.destination(), "bond_signals": series.get("signal_bond"), "series": series}
        placebo_states = {"C": placebo_reorderings.signal_states("C", draws["C"], **rule)}
        real_states = {"A": np.full(len(hist_ctx["hedged"]), portfolio.NO_TILT),
                       "C": placebo_reorderings.signal_states("C", series["signal_c"], **rule)}
        rows, hist_draws = placebo_reorderings.run_version(hist_ctx, "historical", real_states, placebo_states, strategies=(strategy,))
        stored = results_tables.read_table(placebo_reorderings.out_path())
        stored_draws = pd.read_csv(placebo_reorderings.draws_path())
        for row, found_draws in zip(rows, hist_draws):
            found = stored[(stored["version"] == "historical") & (stored["strategy"] == strategy)
                           & (stored["metric"] == row["metric"])]
            for col in ("real", "reference_value", "placebo_mean", "placebo_p5", "placebo_p95", "percentile_rank"):
                if not np.isclose(row[col], float(found[col].iloc[0]), rtol=1e-9, atol=1e-12):
                    raise AssertionError(f"gate: {ALL3} historical {strategy} {row['metric']} {col} differs")
            theirs = stored_draws[(stored_draws["version"] == "historical") & (stored_draws["strategy"] == strategy)
                                  & (stored_draws["metric"] == row["metric"])]["value"].to_numpy()
            if not np.allclose(found_draws["value"].to_numpy(), theirs, rtol=1e-9, atol=0):
                raise AssertionError(f"gate: {ALL3} historical {strategy} placebo draws differ")
        boot_rows, boot_draws = placebo_reorderings.run_version(simulate_strategies.setup(placebo_reorderings.N_PATHS), "bootstrap", real_states,
                                                    placebo_states, strategies=(strategy,))
        placebo_reorderings.check_bootstrap(pd.DataFrame(boot_rows), pd.read_parquet(simulate_strategies.output_paths()[0]),
                                pd.read_parquet(simulate_two_asset.output_path()))
    return boot_rows, boot_draws


def placebo_bootstrap() -> pd.DataFrame:
    with ProcessPoolExecutor(model_variants.workers(2)) as pool:
        out = list(pool.map(_placebo7_job, ("C", "C2")))
    table = model_variants.tag(pd.DataFrame([r for rows, _ in out for r in rows]), ALL3)
    write(table, TABLES / "batch7_placebo_bootstrap.csv", [
        f"the bootstrap placebo test (src/placebo_reorderings.py, its bootstrap version) of {ALL3}, C and C2: the "
        "1,000 C placebos of its stored placebo test (seed 8020261), on the first 1,000 simulated paths; metric: the mean "
        "over paths of terminal wealth and of the worst 12 months of the final 20 years; gross. percentile_rank: "
        "percent of placebos below real, ties counted half.",
        "Gates: the historical version reproduces the stored placebo.csv and placebo_draws.csv of the label set; the "
        "real bootstrap means reproduce runs.parquet and runs_private.parquet on those paths."])
    draws = model_variants.tag(pd.concat([d for _, ds in out for d in ds], ignore_index=True), ALL3)
    draws.to_csv(TABLES / "batch7_placebo_bootstrap_draws.csv", index=False, float_format="%.10g")
    return table


def _age_job(name: str) -> tuple[list, list]:
    with setting(name):
        ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
        sim = band_by_age.Simulator(ctx)
        key = lambda s: (s, results_tables.DELTA_OF[s])
        results = {key(s): band_by_age.summarise(sim.run(s, results_tables.DELTA_OF[s]), ctx) for s in B7_STRATEGIES}
        band_by_age.check_stored(results, band_by_age.stored_runs(name), B7_STRATEGIES)
        ages = np.asarray(ctx["ages"])
        equity = {False: sim.glidepath.loc[ages, list(portfolio.EQUITY_TICKERS)].sum(axis=1).to_numpy(),
                  True: sim.e2.loc[ages].to_numpy()}
    timing, profile = [], []
    for s, r in B7_COMPARISONS:
        by = "A2" if s.endswith("2") else "A"
        bins = band_by_age.timing_bins(results[key(by)]["paths"][0])
        for tc, metric in [(t, m) for t in band_by_age.TCS for m in PAIRED_METRICS]:
            diff = results[key(s)]["paths"][tc][metric] - results[key(r)]["paths"][tc][metric]
            for label in bins.cat.categories:
                timing.append({"variant": name, "comparison": f"{s} - {r}", "binned_by": by, "tc_bp": tc,
                               "years_to_retirement": label, "metric": metric,
                               **band_by_age.paired(diff[bins == label])})
    for s in B7_STRATEGIES:
        achieved, base = results[key(s)]["achieved"], equity[s.endswith("2")]
        for band, lo, hi in B7_AGE_BANDS:
            months = (ages >= lo) & (ages <= hi)
            x = achieved[:, months]
            profile.append({"variant": name, "strategy": s, "age_band": band, "n_months": int(months.sum()),
                            "mean_equity_a": base[months].mean(), "mean_equity_share": (base[None, months] + x).mean(),
                            "mean_tilt": x.mean(), "share_derisked": (x < 0).mean(), "share_raised": (x > 0).mean()})
    return timing, profile


def check_age(timing: pd.DataFrame, profile: pd.DataFrame) -> int:
    checked = 0
    folder = band_by_age.OUT
    stored_t = results_tables.read_table(folder / "retirement_timing.csv")
    stored_a = results_tables.read_table(folder / "tilt_by_age.csv")
    stored_p = results_tables.read_table(two_asset_band.OUT_BANDS / "tables" / "age_profile.csv")
    stored_p = stored_p[stored_p["band"] == "free"]
    for name in (model_variants.ENSEMBLE, REFERENCE):
        mine = timing[timing["variant"] == name].set_index(["comparison", "tc_bp", "years_to_retirement", "metric"])
        for _, row in stored_t[stored_t["variant"].isin([name, "all"]) & stored_t["comparison"].isin(
                ["C - A", "B - A", "C2 - A2", "B2 - A2"])].iterrows():
            got = mine.loc[(row["comparison"], row["tc_bp"], row["years_to_retirement"], row["metric"])]
            if got["n_paths"] != row["n_paths"] or not np.isclose(got["mean"], row["mean"], rtol=1e-9, atol=1e-12):
                raise AssertionError(f"gate: {name} {row['comparison']} {row['years_to_retirement']} differs")
            checked += 1
        mine = profile[profile["variant"] == name].set_index(["strategy", "age_band"])
        for _, row in stored_a[stored_a["variant"].isin([name, "all"]) & stored_a["strategy"].isin(
                ["B", "C", "B2", "C2"])].iterrows():
            got = mine.loc[(row["strategy"], row["age_band"])]
            for col in ("mean_tilt", "share_derisked"):
                if not np.isclose(got[col], row[col], rtol=1e-9, atol=1e-12):
                    raise AssertionError(f"gate: {name} {row['strategy']} {row['age_band']} {col} differs")
            checked += 1
        for _, row in stored_p[stored_p["variant"].isin([name, "all"]) & stored_p["strategy"].isin(
                ["A2", "B2", "C2"])].iterrows():
            got = mine.loc[(row["strategy"], row["age_band"])]
            if not np.isclose(got["mean_equity_share"], row["mean_equity_share"], rtol=1e-9, atol=1e-12):
                raise AssertionError(f"gate: {name} {row['strategy']} {row['age_band']} equity share differs")
            checked += 1

    for frame, keys in ((timing, ["comparison", "tc_bp", "years_to_retirement", "metric"]), (profile, ["strategy", "age_band"])):
        controls = frame[frame["comparison"].isin(["B - A", "B2 - A2"])] if "comparison" in frame else frame[
            frame["strategy"].isin(["A", "B", "A2", "B2"])]
        first = controls[controls["variant"] == B7_MODELS[0]].drop(columns="variant").set_index(keys)
        for name in B7_MODELS[1:]:
            other = controls[controls["variant"] == name].drop(columns="variant").set_index(keys)
            if not first.equals(other):
                raise AssertionError(f"gate: A, B, A2 or B2 by age differ between {B7_MODELS[0]} and {name}")
    return checked


def age() -> tuple[pd.DataFrame, pd.DataFrame]:
    with ProcessPoolExecutor(model_variants.workers(len(B7_MODELS))) as pool:
        out = list(pool.map(_age_job, B7_MODELS))
    timing = pd.DataFrame([r for t, _ in out for r in t])
    profile = pd.DataFrame([r for _, p in out for r in p])
    checked = check_age(timing, profile)
    common = [f"the robustness runs (src/diagnostics/robustness_runs.py, age): {', '.join(B7_MODELS)} on the 5,000 simulated paths, "
              "base parameters (A, B, C at 5pp; A2, B2, C2 at the 100pp band, free switching), monthly rebalancing; "
              "tc_bp 0 gross, 20 net.",
              f"Gates: the gross per-path metrics reproduce each model's stored runs; {checked} rows of "
              "diagnostics/band_and_age/tables/ (retirement_timing.csv, tilt_by_age.csv) and of "
              "sensitivity/private_investor_proportional_band/tables/age_profile.csv (free band) reproduced for the "
              "scaled ensemble and jump_lambda20; A, B, A2, B2 identical across the models."]
    write(timing, TABLES / "batch7_retirement_timing.csv", common + [
        "Paths grouped by the gross months_to_retirement_at_worst of A (institutional) or A2 (private) in five-year "
        "bins over the final 20 years (as band_and_age), for every comparison, C2 - B2 included, so each comparison "
        "uses the same paths in a bin. 0-5: the reference's worst 12 months fall in the final five years before "
        "retirement.", results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    write(profile, TABLES / "batch7_age_profile.csv", common + [
        "Over all paths and months of the age band (55-67 and 62-67: to age 66, the last month): mean_equity_a, A's "
        "tradable equity weight (GDDUWI and GDUEEGF; private: E2(a)); mean_equity_share, that plus the achieved tilt; "
        "share_derisked, months with an achieved tilt below zero."])
    return timing, profile


def derisked_spells(derisked: np.ndarray) -> np.ndarray:
    kinds, lengths = placebo_reorderings.spells(derisked)
    return lengths[kinds == 1]


def behaviour() -> pd.DataFrame:
    rows = []
    months = pd.date_range(pd.Period(B7_ALLOCATION[0], "M").start_time, pd.Period(B7_ALLOCATION[1], "M").start_time,
                           freq="MS")
    for name in B7_MODELS:
        with setting(name):
            ctx = placebo_reorderings.historical_context()
            series = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], portfolio.load_labels(),
                                                     **portfolio.rule_inputs())
            states = {"C": portfolio.c_states(series["signal_c"], series)}
            if name == B7_MODELS[0]:
                states["B"] = portfolio.tilt_states(portfolio.strategy_b_deltas(portfolio.momentum_signals(
                    ctx["hedged"][portfolio.EQUITY_MOMENTUM_TICKER]), 1.0))
        units = label_units(name)
        for strategy, st in states.items():
            sign = pd.Series(portfolio.STATE_SIGN[st], index=ctx["hedged"].index).loc[months]
            derisked = (sign < 0).astype(int).to_numpy()
            if strategy == "C":
                n = len(model_variants.members(name)) if model_variants.scaled(name) else 1
                expected = (units.to_numpy() / n > 0.5).astype(int)
                if not np.array_equal(derisked, expected):
                    raise AssertionError(f"gate: {name}: de-risked months differ from its labels")
            tilt_changes = int((np.diff(sign.to_numpy()) != 0).sum())
            ins_outs = int((np.diff(derisked) != 0).sum())
            spells = derisked_spells(derisked)
            rows.append({"model": name if strategy == "C" else "all", "strategy": strategy, "n_months": len(months),
                         "share_derisked": derisked.mean(), "share_fully_derisked": float((sign <= -1 + 1e-12).mean()),
                         "mean_tilt_fraction": float(sign.mean()),
                         "mean_derisked_spell_months": float(spells.mean()), "n_derisked_spells": len(spells),
                         "mean_tilt_spell_months": float(len(months) / (tilt_changes + 1)),
                         "tilt_changes_per_year": tilt_changes / (len(months) / 12),
                         "derisk_switches_per_year": ins_outs / (len(months) / 12)})
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch7_behaviour.csv", [
        "the robustness runs (src/diagnostics/robustness_runs.py, behaviour): the tilt of C (each model) and B on the historical "
        "allocation months 2000-10 to 2026-08 (the labels of 2000-09 to 2026-07, lagged one month). share_derisked: "
        "months with a net tilt below zero (the scaled ensemble: 2 or 3 of 3 members stressed); share_fully_derisked: "
        "the full tilt down; mean_tilt_fraction: the mean tilt in units of the band; mean_derisked_spell_months: mean "
        "length of the de-risked spells; mean_tilt_spell_months: months per spell of a constant tilt; "
        "tilt_changes_per_year: changes of the tilt (the scaled ensemble: of its share in thirds); "
        "derisk_switches_per_year: moves into or out of de-risking. Gate: C's de-risked months are its stressed label "
        "months (the scaled ensemble: share above 1/2)."])
    crisis_table = crisis_returns()
    return table, crisis_table


def crisis_returns() -> pd.DataFrame:
    def year_return(r: pd.Series, year: int) -> float:
        return float((1 + r[r.index.year == year]).prod() - 1)

    stored = results_tables.read_table(volatility_control.subdir("tables", model_variants.CURRENT_DESIGN) / "crisis_returns.csv")
    stored = stored.set_index(["variant", "strategy", "year"])["return"]
    rows, checked = [], 0
    for name in B7_MODELS:
        with setting(name):
            returns = lim.historical_returns(name)
            sanity = pd.read_csv(model_variants.subdir("diagnostics") / "strategy_sanity.csv", index_col="strategy")
        for strategy in ("A", "C"):
            for year in volatility_control.strategy_sanity_years(sanity):
                if abs(year_return(returns[strategy], year) - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                    raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity.csv")
        for strategy in ("A", "A2", "C", "C2"):
            for year in B7_CRISIS_YEARS:
                value = year_return(returns[strategy], year)
                key = ("all" if strategy in ("A", "A2") else name, strategy, year)
                if key in stored.index:
                    if abs(stored.loc[key] - value) > 1e-9:
                        raise AssertionError(f"gate: {key} differs from the stored crisis test")
                    checked += 1
                if strategy in ("C", "C2") or name == B7_MODELS[0]:
                    rows.append({"variant": key[0], "strategy": strategy, "year": year, "return": value})
    for strategy in ("B", "B2", "D", "D2"):
        for year in B7_CRISIS_YEARS:
            rows.append({"variant": "all", "strategy": strategy, "year": year, "return": float(stored.loc[("all", strategy, year)])})
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch7_crisis.csv", [
        "calendar-year returns on the historical path (saver aged 50 in 2000-10, age-67 allocation from "
        "2017-10), base parameters (5pp; the 100pp band, free switching), monthly rebalancing, gross, current design, "
        "as main_candidates.crisis; B, B2, D, D2 from results/control/strategy_d/tables/crisis_returns.csv.",
        f"Gates: A and C reproduce each model's strategy_sanity.csv; {checked} values reproduce the stored crisis test."])
    return table


def _b7_pairs(name: str, setting_label: str) -> pd.DataFrame:
    if setting_label == "base":
        if name == ALL3:
            with setting(ALL3):
                return results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
        return results_tables.read_table(BASE_PAIRS / name / "tables" / "paired_all.csv")
    if setting_label.startswith("training_"):
        start = EARLY if setting_label.endswith("1937") else SENSITIVITY
        if name == ALL3:
            with setting(f"{ALL3_FORMER}_{setting_label.replace('_', '')}"):
                return results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
        return results_tables.read_table(context_dir(name, start) / "paired_all.csv")
    if setting_label in model_variants.WINDOW_SUFFIX.values():
        with setting(f"{ALL3_FORMER if name == ALL3 else name}_{setting_label}"):
            return results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
    return _pairs_of(name, setting_label)


B7_SETTINGS = ("base", "training_1937", "training_1963", "rolling30y", "frozen", "block12", "block24", "block60", "seed2")
B7_STABILITY_PAIRS = ("C - A", "C - B", "C2 - A2", "C2 - B2")


def summary_batch7() -> dict[str, pd.DataFrame]:
    pct = lambda v: f"{v:.0%}"
    money = lambda m, s: f"{m / 1e6:+.2f}m ({s:.0%})"
    points = lambda m, s: f"{m * 100:+.1f} ({s:.0%})"
    fmt = {"terminal_wealth": money, "max_drawdown": points, "worst_12m_drawdown_final20y": points}
    out = {}


    rows = []
    for name in B7_MODELS:
        with setting(name):
            t = results_tables.read_table(model_variants.subdir("tables") / "timing_decomposition.csv")
        t = t[t["tc_bp"] == NET_BP]
        for strategy in ("C", "C2", "B", "B2"):
            for _, r in t[t["strategy"] == strategy].iterrows():
                rows.append({"model": name if strategy.startswith("C") else "all", "source": name,
                             "strategy": strategy, "component": r["component"], "comparison": r["comparison"],
                             "metric": r["metric"], "mean": r["mean"], "share_above_zero": r["share_above_zero"],
                             "mean_tilt": r["mean_tilt"], "share_negative_tilt": r["share_negative_tilt"]})
    timing = pd.DataFrame(rows)
    b = timing[timing["model"] == "all"]
    first = b[b["source"] == B7_MODELS[0]].drop(columns="source").reset_index(drop=True)
    for name in B7_MODELS[1:]:
        if not first.equals(b[b["source"] == name].drop(columns="source").reset_index(drop=True)):
            raise AssertionError(f"gate: B or B2's timing decomposition differs in {name}")
    timing = pd.concat([timing[timing["model"] != "all"], first.assign(source=B7_MODELS[0])]).drop(columns="source")
    out["timing"] = write(timing.reset_index(drop=True), TABLES / "batch7_timing.csv", [
        "the timing decomposition (the summary tables, timing_decomposition.csv) of C and C2 of each "
        "model, and of B and B2 (the same in every model; a gate), net of 10bp. total = S - reference = exposure "
        "(S_matched - reference) + timing (S - S_matched); S_matched holds S's mean achieved tilt at each age.",
        results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    shown = timing.assign(value=[fmt[m](v, s) for m, v, s in zip(timing["metric"], timing["mean"], timing["share_above_zero"])])
    shown["row"] = shown["strategy"] + " " + shown["model"].map(lambda m: model_variants.former(m).replace("returns_", "")) + ", " + shown["component"]
    print("\nStep 1: timing decomposition, net of 10bp (mean, share of paths above zero)")
    print(shown.pivot_table(index="row", columns="metric", values="value", aggfunc="first", sort=False).to_string())


    boot = results_tables.read_table(TABLES / "batch7_placebo_bootstrap.csv")
    rows = []
    for name in B7_MODELS:
        for strategy in ("C", "C2"):
            row = {"model": name, "strategy": strategy}
            for metric in ("ann_return", "max_drawdown"):
                row[f"historical_{metric}"] = _placebo_rank(name, None, strategy, metric)
            for metric in ("terminal_wealth", "worst_12m_drawdown_final20y"):
                if name == ALL3:
                    found = boot[(boot["strategy"] == strategy) & (boot["metric"] == metric)]
                    row[f"bootstrap_{metric}"] = float(found["percentile_rank"].iloc[0])
                    row[f"bootstrap_{metric}_real_minus_placebo_mean"] = float(found["real"].iloc[0] - found["placebo_mean"].iloc[0])
                else:
                    with setting(name):
                        t = results_tables.read_table(model_variants.subdir("placebo") / "placebo.csv")
                    found = t[(t["version"] == "bootstrap") & (t["strategy"] == strategy) & (t["metric"] == metric)]
                    row[f"bootstrap_{metric}"] = float(found["percentile_rank"].iloc[0])
                    row[f"bootstrap_{metric}_real_minus_placebo_mean"] = float(found["real"].iloc[0] - found["placebo_mean"].iloc[0])
            rows.append(row)
    for strategy in ("B", "B2"):
        row = {"model": "all (jump_lambda20's B placebos)", "strategy": strategy}
        for metric in ("ann_return", "max_drawdown"):
            row[f"historical_{metric}"] = _placebo_rank(REFERENCE, None, strategy, metric)
        for metric in ("terminal_wealth", "worst_12m_drawdown_final20y"):
            row[f"bootstrap_{metric}"] = _placebo_rank(REFERENCE, None, strategy, metric, "bootstrap")
        rows.append(row)
    placebo_table = pd.DataFrame(rows)
    out["placebo"] = write(placebo_table, TABLES / "batch7_placebo.csv", [
        "placebo percentile ranks of C and C2 (percent of the 1,000 placebos below the real "
        "value): historical (annualised return, max drawdown, 2000-10 to 2026-08) from each model's placebo.csv; "
        "bootstrap (mean terminal wealth, mean worst 12 months of the final 20 years, first 1,000 simulated paths) from "
        f"batch7_placebo_bootstrap.csv for {ALL3} and from placebo.csv for the others; _real_minus_placebo_mean in DKK "
        "or return. B and B2: jump_lambda20's placebo test."])
    print("\nStep 2: placebo ranks (historical: return, max drawdown; bootstrap: wealth, worst 12 months)")
    cols = ["model", "strategy", "historical_ann_return", "historical_max_drawdown", "bootstrap_terminal_wealth",
            "bootstrap_worst_12m_drawdown_final20y"]
    print(placebo_table[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}"))


    rows = []
    for setting_label in B7_SETTINGS:
        for name in B7_MODELS:
            t = _b7_pairs(name, setting_label)
            t = t[t["tc_bp"] == NET_BP].set_index(["comparison", "metric"])
            for comparison in B7_STABILITY_PAIRS:
                for metric in ("terminal_wealth", "max_drawdown"):
                    r = t.loc[(comparison, metric)]
                    rows.append({"setting": setting_label, "model": name, "comparison": comparison, "metric": metric,
                                 "mean": float(r["mean"]), "share_above_zero": float(r["share_above_zero"])})
    stability = pd.DataFrame(rows)
    out["stability"] = write(stability, TABLES / "batch7_stability.csv", [
        "C - A, C - B, C2 - A2, C2 - B2 (terminal wealth, max drawdown), net of 10bp, of the "
        f"three models in each setting: base (1970 start, expanding window, 36-month blocks, seed 20261001); training "
        f"from 1937 and 1963 ({ALL3}: from the stored member fits, the ensemble's labels files there; the others: their "
        "stored current-design runs, paired_all.csv in ensemble_all3/context/); the rolling 30-year and frozen windows "
        "(batch 3's member fits); blocks of 12, 24, 60 months and the second seed (batch 2's paths; the others: batch "
        "2's runs).", results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    shown = stability.assign(value=[fmt[m](v, s) for m, v, s in zip(stability["metric"], stability["mean"],
                                                                     stability["share_above_zero"])])
    shown["column"] = shown["comparison"] + shown["metric"].map(
        {"terminal_wealth": " wealth", "max_drawdown": " maxdd"})
    print("\nStep 3: stability, net of 10bp (mean, share of paths above zero)")
    with pd.option_context("display.width", 300, "display.max_columns", 20):
        print(shown.pivot_table(index=["setting", "model"], columns="column", values="value", aggfunc="first",
                                sort=False).to_string())


    timing_age = results_tables.read_table(TABLES / "batch7_retirement_timing.csv")
    profile = results_tables.read_table(TABLES / "batch7_age_profile.csv")
    rows = []
    for name in B7_MODELS:
        t = timing_age[(timing_age["variant"] == name) & (timing_age["tc_bp"] == NET_BP)
                       & (timing_age["years_to_retirement"] == "0-5") & (timing_age["metric"] == "worst_12m_drawdown_final20y")]
        row = {"model": name}
        for comparison in ("C2 - A2", "C2 - B2", "B2 - A2", "C - A", "C - B"):
            r = t[t["comparison"] == comparison].iloc[0]
            key = comparison.replace(" - ", "-")
            row[f"worst12_0_5y_{key}"], row[f"worst12_0_5y_{key}_share"] = r["mean"], r["share_above_zero"]
            row[f"worst12_0_5y_{key}_n_paths"] = int(r["n_paths"])
        p = profile[profile["variant"] == name].set_index(["strategy", "age_band"])
        for strategy in ("C2", "C"):
            for band, _, _ in B7_AGE_BANDS:
                row[f"equity_{strategy}_{band}"] = float(p.loc[(strategy, band), "mean_equity_share"])
        rows.append(row)
    p = profile[profile["variant"] == ALL3].set_index(["strategy", "age_band"])
    for strategy in ("A2", "B2", "A", "B"):
        rows.append({"model": f"all ({strategy})", **{f"equity_{strategy}_{band}": float(
            p.loc[(strategy, band), "mean_equity_share"]) for band, _, _ in B7_AGE_BANDS}})
    age_table = pd.DataFrame(rows)
    out["age"] = write(age_table, TABLES / "batch7_age.csv", [
        "the robustness runs, step 4 (from batch7_retirement_timing.csv and batch7_age_profile.csv): the worst 12 months of "
        "the final 20 years on the paths where the reference's (A2; A) worst 12 months fall 0-5 years before "
        "retirement, net of 10bp (mean paired difference, share above zero, number of paths); the mean equity share "
        "by age band (tradable equities of the institutional portfolio; the private investor's MSCI World weight). "
        "Rows 'all (S)': A, B, A2, B2, the same for every model; their equity columns are named after S."])
    print("\nStep 4: worst 12 months, paths with the reference's worst 12 months 0-5 years before retirement, net of 10bp")
    shown = pd.DataFrame({"model": age_table["model"][:len(B7_MODELS)]})
    for comparison in ("C2-A2", "C2-B2", "B2-A2", "C-A", "C-B"):
        shown[comparison] = [points(m, s) for m, s in zip(age_table[f"worst12_0_5y_{comparison}"][:len(B7_MODELS)],
                                                          age_table[f"worst12_0_5y_{comparison}_share"][:len(B7_MODELS)])]
    print(shown.to_string(index=False))
    print("Mean equity share by age band")
    eq = profile[profile["strategy"].isin(["A", "B", "C", "A2", "B2", "C2"])].copy()
    eq["row"] = [s if s in ("A", "B", "A2", "B2") else f"{s} {model_variants.former(v).replace('returns_', '')}" for s, v in
                 zip(eq["strategy"], eq["variant"])]
    eq = eq.drop_duplicates(["row", "age_band"])
    print(eq.pivot_table(index="row", columns="age_band", values="mean_equity_share", aggfunc="first",
                         sort=False).to_string(float_format=lambda v: f"{v:.1%}"))


    behaviour_table = results_tables.read_table(TABLES / "batch7_behaviour.csv")
    crisis = results_tables.read_table(TABLES / "batch7_crisis.csv")
    print("\nStep 5: behaviour on the historical allocation months 2000-10 to 2026-08")
    cols = ["model", "strategy", "share_derisked", "share_fully_derisked", "mean_derisked_spell_months",
            "n_derisked_spells", "mean_tilt_spell_months", "tilt_changes_per_year", "derisk_switches_per_year"]
    print(behaviour_table[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    crisis["row"] = [s if v == "all" else f"{s} {model_variants.former(v).replace('returns_', '')}" for s, v in zip(crisis["strategy"], crisis["variant"])]
    print("Crisis-year returns (gross)")
    print(crisis.pivot_table(index="row", columns="year", values="return", aggfunc="first",
                             sort=False).to_string(float_format=lambda v: f"{v:+.1%}"))
    return out


def gate_batch7() -> list[dict]:
    rows = []
    for case in model_variants.STABILITY_CASES:
        reference_case = case
        files, n = same_as_reference(ALL3, case, reference_case)
        rows.append({"gate": "A_B_A2_B2_identical_to_returns_lambda20_in_the_case", "subject": f"{ALL3} ({case})",
                     "files": files, "rows": n})
        print(f"{rows[-1]['subject']}: A, B, A2 and B2 identical to {REFERENCE} ({reference_case}) in {files} files "
              f"({n:,} rows)")
    return rows


PHASE_FILES ={"simulation": ("runs.parquet", "runs_private.parquet", "sample_paths.parquet"),
               "tables": ("headline.csv", "paired.csv", "retirement_timing.csv", "costs.csv", "band_sensitivity.csv",
                          "private_investor.csv", "timing_decomposition.csv"),
               "diagnostics": ("strategy_sanity.csv", "phase7_first_look.csv")}
PLACEBO_KEYS = ["version", "strategy", "reference", "metric", "statistic"]


def _rows(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        table = pd.read_parquet(path)
        if path.name == "sample_paths.parquet":
            table = table.drop(columns=list(LABEL_COLUMNS))
        table = table.assign(**{c: table[c].astype(str) for c in table.select_dtypes("category")})
    else:
        table = pd.read_csv(path, comment="#", dtype=str)
    return lim._unchanged_rows(table)


def same_as_reference(name: str, case: str | None, reference_case: str | None = None) -> tuple[int, int]:
    with setting(name, case):
        mine = {k: model_variants.subdir(k) for k in (*PHASE_FILES, "placebo")}
        b_as_reference = model_variants.scaled() or model_variants.base() == REFERENCE
    with setting(REFERENCE, reference_case):
        reference_dirs = {k: model_variants.subdir(k) for k in mine}
    files = rows = 0
    for kind, names in PHASE_FILES.items():
        for file in names:
            if kind == "diagnostics" and not (mine[kind] / file).exists():
                continue
            a, b = _rows(mine[kind] / file), _rows(reference_dirs[kind] / file)
            if len(a) == 0 or not a.equals(b):
                raise AssertionError(f"gate: A, B, A2 or B2 in {name}/{kind}/{file} differ from {REFERENCE}")
            files, rows = files + 1, rows + len(a)
    if not (mine["placebo"] / "placebo.csv").exists():
        return files, rows
    tables = [pd.read_csv(d / "placebo.csv", comment="#") for d in (mine["placebo"], reference_dirs["placebo"])]
    tables = [t[t["version"] == "historical"].sort_values(PLACEBO_KEYS).reset_index(drop=True) for t in tables]
    refs = [t[PLACEBO_KEYS + ["reference_value"]] for t in tables]
    real = [t.loc[t["strategy"].isin(["B", "B2"]), PLACEBO_KEYS + ["real"]].reset_index(drop=True) for t in tables]
    if not (refs[0].equals(refs[1]) and real[0].equals(real[1])):
        raise AssertionError(f"gate: A, B, A2 or B2 in {name}'s placebo test differ from {REFERENCE}")
    files, rows = files + 1, rows + len(refs[0])
    if b_as_reference:
        for file in ("placebo.csv", "placebo_draws.csv"):
            t = [pd.read_csv(d / file, comment="#", dtype=str) for d in (mine["placebo"], reference_dirs["placebo"])]
            t = [x[(x["version"] == "historical") & x["strategy"].isin(["B", "B2"])].drop(
                columns=["variant", "lambda", "label_spec"]).reset_index(drop=True) for x in t]
            if not t[0].equals(t[1]):
                raise AssertionError(f"gate: B or B2 placebos in {name}/{file} differ from {REFERENCE}")
            files, rows = files + 1, rows + len(t[0])
    return files, rows


def gate(batch: str) -> pd.DataFrame:
    batch = int(batch)
    rows = []
    if batch == 4:
        for case in CASE_RUNS[4][0]:
            for name in CANDIDATES:
                files, n = same_unaffected(name, case)
                rows.append({"gate": "A_and_private_identical_to_stored", "subject": f"{name} ({case})", "files": files,
                             "rows": n})
                print(f"{rows[-1]['subject']}: A, A2, B2, C2, D2 identical to the stored runs in {files} files ({n:,} rows)")
    if batch == 6:
        returns = b6_daily()
        rows.append({"gate": "daily_private_returns_compound_to_monthly", "subject": "GDDUWI, SBWGU in DKK",
                     "files": 2, "rows": len(returns)})
        for name in CANDIDATES:
            n = b6_gate(name, b6_runs(name, returns))
            rows.append({"gate": "monthly_engine_reproduces_historical_path", "subject": f"A2, B2, C2, D2 ({name})",
                         "files": 0, "rows": n})
            print(f"{name}: the monthly engine reproduces the historical path's A2, B2, C2, D2 ({n} months)")
    for case in (CASE_RUNS.get(batch, ([], ()))[0] if batch != 4 else []):
        files, n = same_as_reference(model_variants.ENSEMBLE, case, case)
        rows.append({"gate": "A_B_A2_B2_identical_to_returns_lambda20_in_the_case", "subject": f"{model_variants.ENSEMBLE} ({case})",
                     "files": files, "rows": n})
        print(f"{rows[-1]['subject']}: A, B, A2 and B2 identical to {REFERENCE} ({case}) in {files} files ({n:,} rows)")
    if batch == 7:
        rows += gate_batch7()
    for name, case in RUNS.get(batch, []):
        files, n = same_as_reference(name, case)
        rows.append({"gate": "A_B_A2_B2_identical_to_returns_lambda20", "subject": name if case is None else f"{name} ({case})",
                     "files": files, "rows": n})
        print(f"{rows[-1]['subject']}: A, B, A2 and B2 identical to {REFERENCE} in {files} files ({n:,} rows)")
    counts = files_unchanged(batch)
    rows.append({"gate": "existing_files_unchanged", "subject": f"results/ and data/ since {hashes_path(batch).name}",
                 "files": counts["files_before"], "rows": counts["added"]})
    if counts["added_outside_phase_r"]:
        print(f"  files added outside results/robustness/phase_r/: {counts['added_outside_phase_r']}")
    print(f"{hashes_path(batch).name}: {counts['files_before']} files, none removed or changed except README files; "
          f"{counts['added']} added")
    table = pd.DataFrame(rows)
    write(table, GATE / f"gate_batch{batch}.csv", [
        f"Gates of the robustness runs, batch {batch} (src/diagnostics/robustness_runs.py, gate): A, B, A2 and B2 of every run identical "
        f"to {REFERENCE}'s (current design) in every result table and in the placebo test's reference and B, B2 "
        "real values (and the whole B, B2 placebo rows where they are drawn as the reference's); D and D2 reproduce "
        "their stored runs per path in every run (all_pairs); every file of results/ and data/ hashed before the "
        "batch unchanged except the README files (rows: files added)."])
    return table


def _pair(name: str, case: str | None, comparison: str, metric: str, tc: int = NET_BP) -> tuple[float, float]:
    with setting(name, case):
        t = results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
    found = t[(t["comparison"] == comparison) & (t["metric"] == metric) & (t["tc_bp"] == tc)]
    return float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])


def _placebo_rank(name: str, case: str | None, strategy: str, metric: str, version: str = "historical") -> float:
    with setting(name, case):
        t = results_tables.read_table(model_variants.subdir("placebo") / "placebo.csv")
    found = t[(t["version"] == version) & (t["strategy"] == strategy) & (t["metric"] == metric)]
    return float(found["percentile_rank"].iloc[0]) if len(found) == 1 else np.nan


def _level(name: str, case: str | None, strategy: str, column: str, tc: int = NET_BP) -> float:
    with setting(name, case):
        t = results_tables.read_table(model_variants.subdir("tables") / "levels_all.csv")
    return float(t[(t["strategy"] == strategy) & (t["tc_bp"] == tc)][column].iloc[0])


SUMMARY_PAIRS = (("C - A", "terminal_wealth"), ("C - A", "max_drawdown"), ("C - B", "terminal_wealth"),
                 ("C - D", "terminal_wealth"), ("C2 - A2", "terminal_wealth"), ("C2 - A2", "max_drawdown"),
                 ("C2 - B2", "terminal_wealth"), ("C2 - D2", "terminal_wealth"))


def run_row(name: str, case: str | None, label: str) -> dict:
    row = {"run": label, "variant": name, "case": case or ""}
    for comparison, metric in SUMMARY_PAIRS:
        mean, share = _pair(name, case, comparison, metric)
        key = f"{comparison.replace(' - ', '-')}_{'wealth' if metric == 'terminal_wealth' else 'maxdd'}"
        row[key], row[f"{key}_share"] = mean, share
    row["C2_mean_max_drawdown"] = _level(name, case, "C2", "mean_max_drawdown")
    row["C2_mean_sharpe"] = _level(name, case, "C2", "mean_sharpe")
    for strategy in ("C", "C2"):
        for metric in ("ann_return", "max_drawdown"):
            row[f"placebo_{strategy}_{metric}"] = _placebo_rank(name, case, strategy, metric)
    return row


def summary(batch: str) -> pd.DataFrame:
    batch = int(batch)
    if batch == 1:
        table = summary_batch1()
    elif batch == 2:
        table = summary_batch2()
    elif batch == 3:
        table = summary_batch3()
    elif batch == 4:
        table = summary_batch4()
    elif batch == 5:
        table = summary_batch5()
    elif batch == 6:
        table = summary_batch6()
    elif batch == 7:
        table = summary_batch7()
    else:
        raise ValueError(f"no summary for batch {batch}")
    return table


BASE_PAIRS = ROOT / "base"


def base_pairs(*names: str) -> None:
    for name in names or CANDIDATES:
        with setting(name):
            n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
            ctx = simulate_strategies.setup(n)
            out = all_pairs_tables(ctx)
            pairs = pairs_table(out)
            control = results_tables.read_table(model_variants.subdir("tables") / volatility_control.CONTROL_FILE)
            for _, row in control.iterrows():
                mine = pairs[(pairs["comparison"] == row["comparison"]) & (pairs["tc_bp"] == row["tc_bp"])
                             & (pairs["metric"] == row["metric"])]
                for k in ("mean", "median", "share_above_zero"):
                    if not np.isclose(float(mine[k].iloc[0]), row[k], rtol=1e-8, atol=1e-10):
                        raise AssertionError(f"gate: {name} {row['comparison']} differs from control_d.csv")
            folder = BASE_PAIRS / name / "tables"
            folder.mkdir(parents=True, exist_ok=True)
            results_tables.write_table(model_variants.tag(pairs), folder / "paired_all.csv", PAIRS_NOTES)
            results_tables.write_table(model_variants.tag(levels_table(out)), folder / "levels_all.csv", PAIRS_NOTES[:2])
            print(f"{folder.relative_to(model_variants.ROOT).as_posix()}: paired_all.csv, levels_all.csv")


def summary_batch1() -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        rows.append(base_row(name))
    for name, case in RUNS[1]:
        rows.append(run_row(name, case, name if case is None else f"{name} (current design)"))
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch1_summary.csv", SUMMARY_NOTES + [
        "Batch 1: the price-based labels of jump_lambda20 and of the ensemble's members; the ensemble at its member "
        "thresholds as a binary label (at least 1, 2, 3 of 3 stressed); jump_lambda20's 2022 fixes and Part 3 ideas "
        "in the current design (their stored results are in the pre_tilt_and_bonds design)."])
    print_summary(table)
    return table


MOVEMENT_PAIRS = ("C - A", "C - B", "C - D", "C2 - A2", "C2 - B2", "C2 - D2")
TRIGGER_PAIRS = (("C - A", "terminal_wealth"), ("C - A", "max_drawdown"), ("C2 - A2", "terminal_wealth"),
                 ("C2 - A2", "max_drawdown"))
PLACEBO_TRIGGER = 0.20


def _pairs_of(name: str, case: str | None) -> pd.DataFrame:
    if case is None:
        return results_tables.read_table(BASE_PAIRS / name / "tables" / "paired_all.csv")
    with setting(name, case):
        return results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")


def movement(cases, tc: int = NET_BP) -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        base = _pairs_of(name, None)
        base = base[base["tc_bp"] == tc].set_index(["comparison", "metric"])
        for case in cases:
            mine = _pairs_of(name, case)
            mine = mine[mine["tc_bp"] == tc].set_index(["comparison", "metric"])
            for comparison in MOVEMENT_PAIRS:
                for metric in PAIRED_METRICS:
                    b, m = base.loc[(comparison, metric)], mine.loc[(comparison, metric)]
                    rows.append({"variant": name, "case": case, "comparison": comparison, "metric": metric,
                                 "base_mean": b["mean"], "case_mean": m["mean"],
                                 "relative_change": (m["mean"] - b["mean"]) / abs(b["mean"]),
                                 "base_share_above_zero": b["share_above_zero"],
                                 "case_share_above_zero": m["share_above_zero"],
                                 "trigger": (comparison, metric) in TRIGGER_PAIRS})
    return pd.DataFrame(rows)


def summary_batch2() -> pd.DataFrame:
    cases = CASE_RUNS[2][0]
    table = movement(cases)
    trigger = table[(table["case"] == "seed2") & table["trigger"]]
    moved = trigger[trigger["relative_change"].abs() > PLACEBO_TRIGGER]
    write(table, TABLES / "batch2_movement.csv", [
        "the robustness runs (src/diagnostics/robustness_runs.py, summary 2): the main paired results of both candidates with "
        "36-month blocks and the simulation seed 20261001 (base) against blocks of 12, 24 and 60 months (seed 20261001) "
        "and a second seed (20261002, 36-month blocks), 5,000 paths each; A, B, C, D at 5pp and A2, B2, C2, D2 at the "
        "100pp band, base parameters, net of 10bp. relative_change = (case - base) / |base| of the mean paired "
        "difference.",
        f"trigger: the results whose move decides the bootstrap placebo at the second seed (fixed before the runs): run "
        f"if any moves by more than {PLACEBO_TRIGGER:.0%} relative.", results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    print(f"Second seed: {len(moved)} of {len(trigger)} trigger results move by more than {PLACEBO_TRIGGER:.0%}"
          + (": " + "; ".join(f"{r.variant} {r.comparison} {r.metric} {r.relative_change:+.0%}"
                              for r in moved.itertuples()) if len(moved) else ""))
    shown = table[table["metric"] != "worst_12m_drawdown_final20y"].copy()
    fmt = lambda v, metric: f"{v / 1e6:+.2f}m" if metric == "terminal_wealth" else f"{v * 100:+.2f}"
    shown["value"] = [f"{fmt(m, metric)} ({s:.0%}; {r:+.0%})" for m, s, r, metric in zip(
        shown["case_mean"], shown["case_share_above_zero"], shown["relative_change"], shown["metric"])]
    base = shown.drop_duplicates(["variant", "comparison", "metric"]).assign(
        case="base (36, seed 1)", value=lambda d: [f"{fmt(m, metric)} ({s:.0%})" for m, s, metric in zip(
            d["base_mean"], d["base_share_above_zero"], d["metric"])])
    wide = pd.concat([base, shown]).pivot_table(index=["variant", "comparison", "metric"], columns="case",
                                                values="value", aggfunc="first", sort=False)
    with pd.option_context("display.width", 300, "display.max_columns", 20):
        print(wide.to_string())
    return table


def summary_batch3() -> pd.DataFrame:
    rows = []
    groups = (("lambda neighbours", [("jump_lambda5", "base"), ("jump_lambda10", "run"), (REFERENCE, "base"),
                                     ("jump_lambda35", "run"), ("jump_lambda50", "base")], REFERENCE),
              ("wider ensemble", [(model_variants.ENSEMBLE, "base"), (model_variants.WIDE_ENSEMBLE, "run")], model_variants.ENSEMBLE),
              ("window, jump_lambda20", [(REFERENCE, "base"), ("jump_lambda20_rolling30y", "run"),
                                            ("jump_lambda20_frozen", "run")], REFERENCE),
              ("window, ensemble", [(model_variants.ENSEMBLE, "base"), (f"{model_variants.ENSEMBLE}_rolling30y", "run"),
                                    (f"{model_variants.ENSEMBLE}_frozen", "run")], model_variants.ENSEMBLE))
    for group, members, reference in groups:
        for name, kind in members:
            row = base_row(name) if kind == "base" else run_row(name, None, name)
            rows.append({"group": group, **row, **label_row(name, reference)})
    table = pd.DataFrame(rows)
    write(table, TABLES / "batch3_summary.csv", SUMMARY_NOTES + [
        "Batch 3: the returns-only jump model at lambda 10 and 35 (new fits, 1970 start, expanding window, annual refits) "
        "next to the stored lambda 5, 20 and 50; the wider ensemble of lambda 5, 10, 20, 50 and 100 (stressed share in "
        "fifths, the scaled tilt) next to the ensemble; jump_lambda20 and the ensemble (its members refitted) with a "
        "rolling 30-year and a frozen window (fitted on 1970-01 to 2000-09 and never refitted).",
        "labels_*: over the label months 2000-09 to 2026-07, the mean spell (an ensemble: spells of its share), "
        "switches per year, mean stressed share, and the share of months whose label (an ensemble: share) differs "
        "from labels_changed_vs."])
    print_summary(table.drop(columns=["group"]))
    shown = table[["run", "labels_mean_spell_months", "labels_switches_per_year", "labels_stressed_share",
                   "labels_changed_vs", "labels_changed_share"]]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


SUMMARY_NOTES = [
    "the robustness runs summary (src/diagnostics/robustness_runs.py, summary): per run, net of 10bp, 5,000 paths unless the batch varies "
    "them, base parameters (C, B, D at 5pp; C2, B2, D2 at the 100pp band, free switching): mean paired difference and "
    "share of paths above zero (_share); max drawdown differences positive when shallower; C2's mean max drawdown and "
    "Sharpe ratio; historical placebo percentile ranks of C and C2 (annualised return, max drawdown).",
]


def base_row(name: str) -> dict:
    row = {"run": f"{name} (base)", "variant": name, "case": ""}
    folder = BASE_PAIRS / name / "tables"
    t = results_tables.read_table(folder / "paired_all.csv")
    lv = results_tables.read_table(folder / "levels_all.csv")
    for comparison, metric in SUMMARY_PAIRS:
        found = t[(t["comparison"] == comparison) & (t["metric"] == metric) & (t["tc_bp"] == NET_BP)]
        key = f"{comparison.replace(' - ', '-')}_{'wealth' if metric == 'terminal_wealth' else 'maxdd'}"
        row[key], row[f"{key}_share"] = float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])
    c2 = lv[(lv["strategy"] == "C2") & (lv["tc_bp"] == NET_BP)]
    row["C2_mean_max_drawdown"], row["C2_mean_sharpe"] = float(c2["mean_max_drawdown"].iloc[0]), float(c2["mean_sharpe"].iloc[0])
    for strategy in ("C", "C2"):
        for metric in ("ann_return", "max_drawdown"):
            row[f"placebo_{strategy}_{metric}"] = _placebo_rank(name, None, strategy, metric)
    return row


def print_summary(table: pd.DataFrame) -> None:
    shown = pd.DataFrame({"run": table["run"]})
    for col in table.columns:
        if col.endswith("_share") or col in ("run", "variant", "case"):
            continue
        if col.endswith("_wealth"):
            shown[col] = [f"{m / 1e6:+.2f}m ({s:.0%})" for m, s in zip(table[col], table[f"{col}_share"])]
        elif col.endswith("_maxdd"):
            shown[col] = [f"{m * 100:+.1f} ({s:.0%})" for m, s in zip(table[col], table[f"{col}_share"])]
        elif col == "C2_mean_max_drawdown":
            shown[col] = table[col].map(lambda v: f"{v:.1%}")
        elif col == "C2_mean_sharpe":
            shown[col] = table[col].map(lambda v: f"{v:.2f}")
        elif col.startswith("placebo"):
            shown[col] = table[col].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 60):
        print(shown.to_string(index=False))


COMMANDS = {"hashes": hashes, "validation": validation, "labels": labels, "fits": fits, "run": run,
            "settings": settings, "capping": capping, "checks": checks_batch5, "frequency": frequency,
            "base_pairs": base_pairs, "gate": gate, "summary": summary, "context": context_pairs,
            "placebo_bootstrap": placebo_bootstrap, "age": age, "behaviour": behaviour}


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: python -m src.diagnostics.robustness_runs {{{','.join(COMMANDS)}}} [args]")
    start = time.perf_counter()
    COMMANDS[argv[0]](*argv[1:])
    print(f"{argv[0]} in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
