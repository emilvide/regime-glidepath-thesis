"""Collects the robustness results of the main models against the benchmark and momentum (tab:robust_estimation,
tab:robust_simulation, tab:robust_benchmark) and the split of the gain into exposure and timing (fig:timing).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import results_tables, data, placebo_reorderings, portfolio, simulate_strategies, simulate_two_asset, model_variants, volatility_control
from src.diagnostics import crash_reentry_rules, robustness_runs, robustness_runs_consensus3
from src.diagnostics import bond_signal_2022 as lim

ROOT = model_variants.ROBUSTNESS_ROOT / "battery"
TABLES = ROOT / "tables"
CHECKS = ROOT / "checks"
MODELS = model_variants.FINAL_MODELS
WF_MEMBERS = CHECKS / "walk_forward_labels_members.csv"
WF_GATE = "jump_lambda20"


def walkforward() -> pd.DataFrame:
    stored = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward_labels.csv", index_col="Date", parse_dates=True)
    missing = [m for m in model_variants.FIVE_MEMBERS if m not in stored.columns]
    names = [*missing, WF_GATE]
    results = lim.parallel([(crash_reentry_rules.spec(n, crash_reentry_rules.WF_TRAINING_END), model_variants.jump_penalty(n),
                             crash_reentry_rules.DATA_END) for n in names])
    fitted = {n: lim.monthly(r) for n, r in zip(names, results)}
    if not fitted[WF_GATE].equals(stored[WF_GATE].loc[fitted[WF_GATE].index].astype(int)):
        raise AssertionError(f"gate: the walk-forward labels of {WF_GATE} differ from the stored ones")
    out = pd.DataFrame({m: (fitted[m] if m in missing else stored[m].astype(int)) for m in model_variants.FIVE_MEMBERS})
    if out.isna().any().any():
        raise ValueError("walk-forward labels missing for a month")
    out = out.astype(int)
    CHECKS.mkdir(parents=True, exist_ok=True)
    out.rename_axis("Date").to_csv(WF_MEMBERS)
    print(f"{WF_MEMBERS.relative_to(model_variants.ROOT)}: {len(out)} months; fitted {', '.join(missing)}; gate: {WF_GATE} "
          "reproduced")
    return out


ENV = robustness_runs.ENV


class setting:

    def __init__(self, name: str, start: str | None = None, case: str | None = None):
        self.name, self.start, self.case = name, start or model_variants.DEFAULT_TRAINING_START, case

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in ENV}
        model_variants.use(self.name)
        model_variants.use_training_start(self.start)
        model_variants.use_design(model_variants.CURRENT_DESIGN)
        model_variants.use_sensitivity_design(model_variants.CURRENT_DESIGN)
        model_variants.use_case(self.case)
        if model_variants.design() != model_variants.CURRENT_DESIGN:
            self.__exit__()
            raise ValueError(f"{self.name} at {self.start}: not in the current design (variant.CURRENT_DESIGN_STARTS)")
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_steps(name: str, start: str | None, case: str | None, steps) -> float:
    t0 = time.perf_counter()
    with setting(name, start, case):
        for step in steps:
            if step == "sanity":
                robustness_runs.run_sanity()
            elif step == "phase7":
                simulate_strategies.main()
                if not model_variants.scaled() and model_variants.tilt_setting() is None:
                    robustness_runs.run_first_look()
            elif step == "phase7b":
                simulate_two_asset.main()
            elif step == "phase8a":
                results_tables.main()
            elif step == "placebo":
                placebo_reorderings.main()
            elif step == "pairs":
                robustness_runs.all_pairs()
            else:
                raise ValueError(f"unknown step {step!r}")
    return (time.perf_counter() - t0) / 60


def _options(args: tuple[str, ...]) -> dict:
    out, rest = {}, list(args)
    while rest:
        key = rest.pop(0)
        if not key.startswith("--") or not rest:
            raise SystemExit(f"bad option {key!r}")
        out[key[2:]] = rest.pop(0)
    return out


def job(name: str, *args: str) -> None:
    opts = _options(args)
    steps = tuple(opts.get("steps", ",".join(robustness_runs.STEPS[:-1])).split(","))
    minutes = run_steps(name, opts.get("start"), opts.get("case"), steps)
    print(f"{name} (start {opts.get('start', model_variants.DEFAULT_TRAINING_START)}, case {opts.get('case')}): "
          f"{', '.join(steps)} in {minutes:.1f} min")


def d(*args: str) -> None:
    case = _options(args).get("case")
    with setting(robustness_runs.REFERENCE, None, case):
        if case is None:
            volatility_control.signal()
        volatility_control.run()
        volatility_control.tables()
        if case is None:
            volatility_control.placebo_test()


DESIGN_SUFFIXES = ("cash", "bondsignal", "inflation3pct", "inflationrising", "reentry1m", "reentry3m", "trendstress1m",
                   "trendstress3m")
NEW_LABEL_MODELS = (model_variants.ALL_FIVE, model_variants.BOTH_5_50, model_variants.ENSEMBLE)


def design_versions(model: str) -> dict[str, str]:
    prefix = model_variants.ALL_THREE_FORMER if model == model_variants.ALL_THREE else model
    return {"current": model, **{v: f"{prefix}_{v}" for v in DESIGN_SUFFIXES}}


def combine_of(model: str):
    if model_variants.scaled(model):
        return lambda m: m[list(model_variants.members(model))]
    counted, k = list(model_variants.counted(model)), model_variants.threshold(model)

    def combine(m: pd.DataFrame) -> pd.DataFrame:
        cols = m[counted]
        label = (cols.sum(axis=1) >= k).astype(float).where(cols.notna().all(axis=1))
        return label.to_frame(model)
    return combine


def check_inputs() -> dict:
    wf = pd.read_csv(WF_MEMBERS, index_col="Date", parse_dates=True)
    bond = pd.read_csv(lim.TABLES / "walk_forward_labels.csv", index_col="Date", parse_dates=True)
    members = list(model_variants.FIVE_MEMBERS)
    stored = {m: portfolio.load_labels(model_variants.labels_path(m)) for m in members}
    training = pd.read_csv(crash_reentry_rules.TABLES / "training_labels.csv", index_col="Date", parse_dates=True)["label"]
    if not stored[robustness_runs.REFERENCE].loc[training.index].equals(training.astype(float)):
        raise AssertionError("gate: the stored labels of jump_lambda20 differ from the in-sample training labels")
    in_sample = pd.DataFrame(stored).loc[:pd.Period(crash_reentry_rules.TRAINING_END, "M").start_time]
    return {"wf": wf[members].astype(float), "in_sample": in_sample, "bond_wf": bond["bond_lambda20"].astype(float),
            "bond": portfolio.load_labels(model_variants.bond_model_dir() / "labels" / "labels_monthly.csv"),
            "returns": crash_reentry_rules.monthly_returns(), "inflation": data.load_inflation()}


def checks() -> pd.DataFrame:
    ctx = check_inputs()


    stored = ARCHIVE / "robustness" / "phase_r" / "tables"

    all3 = design_versions(model_variants.ALL_THREE)
    training = robustness_runs_consensus3.training_checks(ctx, all3, combine_of(model_variants.ALL_THREE))
    wf, crashes = robustness_runs_consensus3.walk_forward_checks(ctx, all3, combine_of(model_variants.ALL_THREE))
    gated = 0
    for t, n in ((training, "training"), (wf, "walk_forward"), (crashes, "walk_forward_crashes"),
                 (robustness_runs.b5_decide(wf, crashes, training), "decision")):

        theirs = results_tables.read_table(stored / f"all3_batch4_{n}.csv").drop(columns="variant", errors="ignore")
        check = CHECKS / f"gate_all3_{n}.csv"
        CHECKS.mkdir(parents=True, exist_ok=True)
        theirs.to_csv(check, index=False)
        gated += robustness_runs_consensus3.same_table(t.drop(columns="variant", errors="ignore"), check,
                                         f"Consensus (lambda 5, 20, 50) {n}")
        check.unlink()
    wf_l, _ = robustness_runs_consensus3.walk_forward_checks(ctx, {"current": robustness_runs.REFERENCE}, lambda m: m[[robustness_runs.REFERENCE]])
    ref = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward.csv").set_index("version").loc["current"]
    for metric in ("ann_return", "ann_vol", "max_drawdown"):
        if abs(wf_l.set_index("version").loc["current", metric] - ref[metric]) > 1e-6:
            raise AssertionError(f"gate: jump_lambda20's walk-forward {metric} differs from walk_forward.csv")
    gated += 1
    out = {k: [] for k in ("training", "walk_forward", "walk_forward_crashes", "decision")}
    for model in NEW_LABEL_MODELS:
        versions = design_versions(model)
        tr = robustness_runs_consensus3.training_checks(ctx, versions, combine_of(model))
        w, c = robustness_runs_consensus3.walk_forward_checks(ctx, versions, combine_of(model))
        dec = robustness_runs.b5_decide(w, c, tr)
        for key, t in (("training", tr), ("walk_forward", w), ("walk_forward_crashes", c), ("decision", dec)):
            out[key].append(t.assign(model=model))
    note = ("The design tests of the final base case ("
            "src/diagnostics/robustness_tests.py, checks): the 2022 fixes and the Part 3 ideas on Consensus "
            "(consensus_5), Consensus (lambda 5, 50) (consensus_2) and the scaled ensemble of five "
            "(scaled_ensemble), computed before any 2000-2026 result of these versions. 'current': the model with bonds "
            "as the destination and monthly decisions. In equities: a non-negative net tilt.")
    gate_note = ("Gates: the same code reproduces Consensus (lambda 5, 20, 50)'s all3_batch4_training.csv, "
                 "all3_batch4_walk_forward.csv, all3_batch4_walk_forward_crashes.csv and all3_batch4_decision.csv and "
                 f"jump_lambda20's walk-forward proxy ({gated} rows); walk-forward labels of lambda 10 and 35: "
                 f"{WF_MEMBERS.relative_to(model_variants.ROOT).as_posix()}.")
    TABLES.mkdir(parents=True, exist_ok=True)
    tables = {}
    for key, frames in out.items():
        t = pd.concat(frames, ignore_index=True)
        t.insert(0, "model", t.pop("model"))
        tables[key] = t
        robustness_runs.write(t, TABLES / f"design_checks_{key}.csv", [note, gate_note])
    dec = tables["decision"]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tables["walk_forward"][["model", "version", "sharpe", "max_drawdown", "return_year_1994",
                                      "return_volcker"]].to_string(index=False))
        print(tables["walk_forward_crashes"].to_string(index=False))
        print(tables["training"][tables["training"]["episode"] == robustness_runs.LONG_BEAR[0]][
            ["model", "version", "months_in_equities"]].to_string(index=False))
        print(dec.drop(columns=["idea"]).to_string(index=False))
    return dec


BASE_1970 = tuple(model_variants.DESIGN_VARIANTS)
EARLY_RUNS = (*MODELS, "jump_lambda50")
SENSITIVITY_RUNS = tuple(model_variants.CURRENT_DESIGN_STARTS[model_variants.SENSITIVITY_TRAINING_START])
VERSION_KINDS = ("price", "rolling30y", "frozen")
CASE_MODEL_STEPS = {"block12": ("phase7", "phase7b", "phase8a"), "block24": ("phase7", "phase7b", "phase8a"),
                    "block60": ("phase7", "phase7b", "phase8a"), "seed2": ("sanity", "phase7", "phase7b", "phase8a", "placebo"),
                    "risk_a": robustness_runs.STEPS[:-1], "risk_b": robustness_runs.STEPS[:-1]}
MACRO_ALL3 = model_variants.MACRO_ALL_THREE
FULL = ",".join(robustness_runs.STEPS[:-1])


def version_name(model: str, kind: str) -> str:
    prefix = model_variants.ALL_THREE_FORMER if model == model_variants.ALL_THREE else model
    return f"{prefix}_{kind}"


def queue_jobs() -> list[dict]:
    py = ["python", "-m", "src.diagnostics.robustness_tests"]
    jobs = []

    def add(name, args, after=(), mem=1.5):
        jobs.append({"name": name, "cmd": [*py, *args], "after": list(after), "mem_gb": mem, "workers": 1})

    add("d", ["d"])
    for v in BASE_1970:
        add(f"b70_{v}", ["job", v, "--steps", FULL])
        add(f"p70_{v}", ["job", v, "--steps", "pairs"], [f"b70_{v}", "d"])
    for v in EARLY_RUNS:
        add(f"b37_{v}", ["job", v, "--start", model_variants.EARLY_TRAINING_START, "--steps", FULL])
        add(f"p37_{v}", ["job", v, "--start", model_variants.EARLY_TRAINING_START, "--steps", "pairs"], [f"b37_{v}", "d"])
    for v in SENSITIVITY_RUNS:
        add(f"b63_{v}", ["job", v, "--start", model_variants.SENSITIVITY_TRAINING_START, "--steps", FULL])
        add(f"p63_{v}", ["job", v, "--start", model_variants.SENSITIVITY_TRAINING_START, "--steps", "pairs"], [f"b63_{v}", "d"])
    for model in MODELS:
        for kind in VERSION_KINDS:
            n = version_name(model, kind)
            add(f"bv_{n}", ["job", n, "--steps", FULL])
            add(f"pv_{n}", ["job", n, "--steps", "pairs"], [f"bv_{n}", "d"])
    for case, steps in CASE_MODEL_STEPS.items():
        for model in MODELS:
            add(f"bc_{case}_{model}", ["job", model, "--case", case, "--steps", ",".join(steps)])
        add(f"dc_{case}", ["d", "--case", case], [f"bc_{case}_{robustness_runs.REFERENCE}"])
        for model in MODELS:
            add(f"pc_{case}_{model}", ["job", model, "--case", case, "--steps", "pairs"],
                [f"bc_{case}_{model}", f"dc_{case}"])
    for model in MODELS:
        for version, n in design_versions(model).items():
            if version == "current":
                continue
            case = ["--case", "design_tests"] if model == robustness_runs.REFERENCE else []
            add(f"bd_{n}", ["job", n, *case, "--steps", FULL])
            add(f"pd_{n}", ["job", n, *case, "--steps", "pairs"], [f"bd_{n}", "d"])
    for n in MACRO_ALL3:
        add(f"bm_{n}", ["job", n, "--steps", FULL])
        add(f"pm_{n}", ["job", n, "--steps", "pairs"], [f"bm_{n}", "d"])
    return jobs


def queue(path: str, *args: str) -> None:
    import json
    skip = set(_options(args).get("skip", "").split(",")) - {""}
    jobs = [j for j in queue_jobs() if j["name"] not in skip]
    names = {j["name"] for j in jobs}
    for j in jobs:
        j["after"] = [a for a in j["after"] if a in names]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    print(f"{path}: {len(jobs)} jobs")


TC = results_tables.NET_BP
SETTINGS = ("base", "training_1937", "training_1963", "price", "rolling30y", "frozen", "block12", "block24", "block60",
            "seed2", "risk_a", "risk_b")
STABILITY_PAIRS = ("C - A", "C - B", "C - D", "C2 - A2", "C2 - B2", "C2 - D2")
HEADLINE_PAIRS = ("C - A", "C - B", "C - D", "C2 - A2", "C2 - B2")
WEALTH_DD = ("terminal_wealth", "max_drawdown")
NOTES = [results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]
ARCHIVE = model_variants.RESULTS_ROOT / "archive" / "pre_2026-10-14"


def setting_args(model: str, name: str) -> tuple[str, str | None, str | None]:
    if name == "base":
        return model, None, None
    if name.startswith("training_"):
        return model, {"training_1937": model_variants.EARLY_TRAINING_START,
                       "training_1963": model_variants.SENSITIVITY_TRAINING_START}[name], None
    if name in VERSION_KINDS:
        return version_name(model, name), None, None
    return model, None, name


def tables_of(model: str, name: str):
    with setting(*setting_args(model, name)):
        return model_variants.subdir("tables")


def pairs_of(model: str, name: str = "base") -> pd.DataFrame:
    return results_tables.read_table(tables_of(model, name) / "paired_all.csv")


def pick(pairs: pd.DataFrame, comparison: str, metric: str, tc: int = TC) -> pd.Series:
    found = pairs[(pairs["comparison"] == comparison) & (pairs["metric"] == metric) & (pairs["tc_bp"] == tc)]
    if len(found) != 1:
        raise ValueError(f"{len(found)} rows for {comparison} {metric} {tc}bp")
    return found.iloc[0]


def write(table: pd.DataFrame, name: str, notes: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    robustness_runs.write(table, TABLES / f"{name}.csv", notes)


def settings() -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        table = pd.DataFrame([r for rows in pool.map(robustness_runs._settings_job, MODELS) for r in rows])
    write(table, "settings", ["The settings run gross only in the simulation, net of 10bp (the base) and 20bp: the government/"
                              "mortgage split (30/70, 70/30 against 50/50), the hedge at 100% (against the 75% base of "
                              "MSCI World, EM and high yield) and the alternatives smoothed, one at a time; C, B and D at 5pp, monthly, the 5,000 "
                              "simulated paths. Gates: A, B, C and D at every grid point reproduce their stored gross runs; "
                              "the base rows reproduce paired.csv and control_d.csv.", *NOTES])
    return table


def _annual_job(model: str) -> list[dict]:
    rows = []
    with setting(model):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        ctx = simulate_strategies.setup(n)
        for rebal in ("monthly", "annual"):
            pairs = robustness_runs.pairs_table(robustness_runs_consensus3.pair_tables(ctx, rebal))
            if rebal == "monthly":
                stored = pairs_of(model).set_index(["comparison", "tc_bp", "metric"])
                for _, row in pairs.iterrows():
                    theirs = stored.loc[(row["comparison"], row["tc_bp"], row["metric"])]
                    if not np.allclose([row[k] for k in ("mean", "median", "share_above_zero")],
                                       [theirs[k] for k in ("mean", "median", "share_above_zero")], rtol=1e-8, atol=1e-10):
                        raise AssertionError(f"gate: {model} {row['comparison']} {row['metric']} differs from paired_all.csv")
            rows += [{"model": model, "rebal_freq": rebal, **r} for r in pairs.to_dict("records")]
    return rows


def annual() -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        table = pd.DataFrame([r for rows in pool.map(_annual_job, MODELS) for r in rows])
    write(table, "annual", ["Every paired comparison of A, B, C, D (5pp) and A2, B2, C2, D2 (the 100pp band) at monthly "
                            "and annual rebalancing (weights reset every 12 path months), base split, hedge and "
                            "alternatives, the 5,000 simulated paths. Gates: the gross metrics reproduce the stored runs at "
                            "each frequency; the monthly rows reproduce each model's paired_all.csv.", *NOTES])
    return table


def bands() -> pd.DataFrame:
    from src.diagnostics import band_by_age
    widths = results_tables.read_table(band_by_age.OUT / "band_widths.csv")
    table = widths[widths["variant"].isin([*MODELS, "all"])]
    write(table, "band_widths", ["From results/diagnostics/band_and_age/tables/band_widths.csv (its gates): B, C and D "
                                 "against A at bands of 2.5, 5, 10, 20 and 30pp; variant all: B and D, the same in every "
                                 "model.", *NOTES])
    return table


def proportional() -> pd.DataFrame:
    from src import two_asset_band
    paired = results_tables.read_table(two_asset_band.OUT_BANDS / "tables" / "paired.csv")
    table = paired[paired["variant"].isin([*MODELS, "all"])]
    write(table, "proportional_band", ["From results/sensitivity/private_investor_proportional_band/tables/paired.csv "
                                       "(src/two_asset_band.py, its gates): the free band (the main case, E2(a) + f x 100pp) "
                                       "and the proportional band (E2(a) + f x E2(a)), both capped to [0, 1].", *NOTES])
    return table


def capping() -> pd.DataFrame:
    return robustness_runs.capping(MODELS, TABLES / "capping.csv")


def frequency() -> pd.DataFrame:
    return robustness_runs.frequency(MODELS, TABLES / "frequency.csv")


def stability() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for name in SETTINGS:
            pairs = pairs_of(model, name)
            for comparison in STABILITY_PAIRS:
                for metric in WEALTH_DD:
                    r = pick(pairs, comparison, metric)
                    rows.append({"model": model, "setting": name, "comparison": comparison, "metric": metric,
                                 "mean": r["mean"], "median": r["median"], "share_above_zero": r["share_above_zero"]})
    table = pd.DataFrame(rows)
    write(table, "stability", ["Each final model in every setting of the battery, net of 10bp: base (1970, expanding, "
                               "total return, 36-month blocks, seed 20261001), training from 1937 and 1963, price-based "
                               "labels, rolling 30-year and frozen windows, blocks of 12, 24 and 60 months, the second "
                               "seed, the risk-bucket tilt (a) and (b); from each run's paired_all.csv.", *NOTES])
    return table


def design() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for version, n in design_versions(model).items():
            case = "design_tests" if model == robustness_runs.REFERENCE and version != "current" else None
            with setting(n, None, case):
                pairs = results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
            for comparison in ("C - A", "C - B", "C2 - A2", "C2 - B2"):
                for metric in WEALTH_DD:
                    r = pick(pairs, comparison, metric)
                    rows.append({"model": model, "version": version, "variant": n, "comparison": comparison,
                                 "metric": metric, "mean": r["mean"], "share_above_zero": r["share_above_zero"]})
    table = pd.DataFrame(rows)
    write(table, "design_tests", ["The design tests on the final base (The design tests of the final base "
                                  "case, and those of jump_lambda20 and the ensemble at 3 of 3): every version of each "
                                  "final model through the result tables, net of 10bp, from its paired_all.csv; 'current' "
                                  "is the model's rule (bonds, monthly). The decisions were taken before these results "
                                  "(design_checks_decision.csv).", *NOTES])
    return table


def timing() -> pd.DataFrame:
    frames, ret = [], []
    for model in MODELS:
        t = results_tables.read_table(tables_of(model, "base") / "timing_decomposition.csv")
        frames.append(t[t["tc_bp"] == TC].drop(columns=["variant", "lambda", "label_spec"]).assign(model=model))
        r = results_tables.read_table(tables_of(model, "base") / "retirement_timing.csv")
        ret.append(r[r["tc_bp"] == TC].drop(columns=["variant", "lambda", "label_spec"]).assign(model=model))
    for name, frame, note in (("timing", pd.concat(frames, ignore_index=True), results_tables.TIMING_NOTE),
                              ("retirement_timing", pd.concat(ret, ignore_index=True),
                               "Paths grouped by the benchmark's months to retirement at its worst 12 months in the "
                               "final 20 years (the summary tables's retirement_timing.csv).")):
        frame.insert(0, "model", frame.pop("model"))
        write(frame, name, [f"From each final model's tables/{name if name == 'retirement_timing' else 'timing_decomposition'}"
                            f".csv, net of {TC}bp.", note, *NOTES])
    return frames[0]


def _current_job(model: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    with setting(model):
        ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
        ctx["inflation"] = None
        out = robustness_runs.all_pairs_tables(ctx, check=False)
    pairs = robustness_runs.pairs_table(out).assign(model=model)
    levels = robustness_runs.levels_table(out).assign(model=model)
    return model, pairs, levels


def current_base() -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        found = list(pool.map(_current_job, MODELS))
    pairs = pd.concat([f[1] for f in found], ignore_index=True)
    levels = pd.concat([f[2] for f in found], ignore_index=True)

    archived = {model_variants.ALL_THREE: ARCHIVE / "variants" / model_variants.former(model_variants.ALL_THREE) / "tables" / "paired_all.csv",
                robustness_runs.REFERENCE: ARCHIVE / "robustness" / "phase_r" / "base" / model_variants.former(robustness_runs.REFERENCE) / "tables" / "paired_all.csv"}
    checked = 0
    for model, path in archived.items():
        stored = results_tables.read_table(path).set_index(["comparison", "tc_bp", "metric"])
        for _, row in pairs[pairs["model"] == model].iterrows():
            theirs = stored.loc[(row["comparison"], row["tc_bp"], row["metric"])]
            for k in ("mean", "median", "share_above_zero"):
                if not np.isclose(row[k], theirs[k], rtol=1e-9, atol=1e-6):
                    raise AssertionError(f"gate: {model} nominal {row['comparison']} {row['metric']} {k} differs from "
                                         f"{path.relative_to(model_variants.ROOT)}")
            checked += 1
    for frame, name in ((pairs, "current_base_pairs"), (levels, "current_base_levels")):
        frame.insert(0, "model", frame.pop("model"))
        write(frame, name, ["The final models on the current base before 2026-10-14: the same code and paths with "
                            "nominal wealth (no price level; contributions in 2024 DKK compounded at nominal returns), "
                            "for the comparison with the final base (headline.csv). Gate: Consensus (lambda 5, 20, 50) "
                            f"and jump_lambda20 reproduce their stored pairs in results/archive/pre_2026-10-14/ "
                            f"({checked} rows).", *NOTES])
    return pairs


def headline() -> pd.DataFrame:
    cur_pairs = results_tables.read_table(TABLES / "current_base_pairs.csv")
    cur_levels = results_tables.read_table(TABLES / "current_base_levels.csv")
    archived = {model_variants.ALL_THREE: ARCHIVE / "variants" / model_variants.former(model_variants.ALL_THREE) / "tables" / "paired_all.csv",
                model_variants.ENSEMBLE: ARCHIVE / "robustness" / "phase_r" / "base" / model_variants.former(model_variants.ENSEMBLE) / "tables" / "paired_all.csv",
                robustness_runs.REFERENCE: ARCHIVE / "robustness" / "phase_r" / "base" / model_variants.former(robustness_runs.REFERENCE) / "tables" / "paired_all.csv"}
    rows = []
    final_levels = results_tables.read_table(tables_of(model_variants.MAIN_MODEL, "base") / "levels_all.csv")
    for s in ("A", "A2"):
        real = float(final_levels[(final_levels["strategy"] == s) & (final_levels["tc_bp"] == TC)]["median_terminal_wealth"].iloc[0])
        nominal = float(cur_levels[(cur_levels["model"] == model_variants.MAIN_MODEL) & (cur_levels["strategy"] == s)
                                   & (cur_levels["tc_bp"] == TC)]["median_terminal_wealth"].iloc[0])
        rows.append({"model": "all", "item": f"{s} median terminal wealth", "metric": "terminal_wealth",
                     "final_base": real, "current_base": nominal, "current_base_source": "nominal (same code, no price level)"})
    for model in MODELS:
        final = pairs_of(model)
        current = results_tables.read_table(archived[model]) if model in archived else cur_pairs[cur_pairs["model"] == model]
        source = ("archived (" + ("three members" if model == model_variants.ENSEMBLE else "stored") + ")" if model in archived
                  else "the same model on the current base")
        for comparison in HEADLINE_PAIRS:
            for metric in WEALTH_DD:
                f, c = pick(final, comparison, metric), pick(current, comparison, metric)
                rows.append({"model": model, "item": comparison, "metric": metric, "final_base": f["mean"],
                             "final_share_above_zero": f["share_above_zero"], "current_base": c["mean"],
                             "current_share_above_zero": c["share_above_zero"], "current_base_source": source})
    table = pd.DataFrame(rows)
    write(table, "headline", ["The final base (2026-10-14: real wealth in 2024 DKK, Consensus of five members, the "
                              "battery rerun) against the current base before it (nominal wealth; results/archive/"
                              "pre_2026-10-14/), net of 10bp, 5,000 simulated paths. Wealth differences in DKK (final: 2024 "
                              "DKK; current: nominal), drawdown differences as returns; mean over paths and share above "
                              "zero.", *NOTES])
    return table


REENTRY_RULES = ("reentry1m", "reentry3m")
REENTRY_STRATEGIES = ("C", "C2")
REENTRY_NOTE = ("The base rule is kept under the protocol: the "
                "1-month re-entry rule passed the checks written before any 2000-2026 result and was proposed (the "
                "3-month rule passed as a sensitivity), but it fails in 2000-2026 against the base rule (less wealth "
                "and deeper drawdowns on most paths and on the historical path, below), so Consensus keeps its rule "
                "(bonds, monthly, no re-entry).")


def _reentry_job(name: str) -> tuple[str, dict, int]:
    with setting(name):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        ctx = simulate_strategies.setup(n)
        out = robustness_runs.all_pairs_tables(ctx)
        states = portfolio.c_states(ctx["series"]["signal_c"], ctx["series"])
    keep = {k: v for k, v in out.items() if k[0] in ("A", *REENTRY_STRATEGIES) and k[1] in results_tables.TC_BP}
    return name, keep, int((states == portfolio.TILT_DOWN).sum())


def reentry() -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    model = model_variants.MAIN_MODEL
    names = {"base": model, **{r: f"{model}_{r}" for r in REENTRY_RULES}}
    with ProcessPoolExecutor(model_variants.workers(len(names))) as pool:
        found = {n: (out, down) for n, out, down in pool.map(_reentry_job, names.values())}
    base_out = found[model][0]
    for rule, n in names.items():
        for tc in results_tables.TC_BP:
            pd.testing.assert_frame_equal(found[n][0][("A", tc)], base_out[("A", tc)], check_exact=True,
                                          obj=f"gate: A of {n} at {tc}bp")
    rows = []
    for rule in REENTRY_RULES:
        n = names[rule]
        stored, stored_base = pairs_of(n), pairs_of(model)
        for s in REENTRY_STRATEGIES:
            ref = "A" if s == "C" else "A2"
            for tc in results_tables.TC_BP:
                for metric in (results_tables.PAIRED_METRICS if tc == TC else ("terminal_wealth",)):
                    diff = found[n][0][(s, tc)][metric] - base_out[(s, tc)][metric]
                    r = results_tables.paired(diff)
                    check = (pick(stored, f"{s} - {ref}", metric, tc)["mean"]
                             - pick(stored_base, f"{s} - {ref}", metric, tc)["mean"])
                    if not np.isclose(r["mean"], check, rtol=1e-8, atol=1e-6):
                        raise AssertionError(f"gate: {n} {s} {metric} {tc}bp: {r['mean']} against paired_all {check}")
                    rows.append({"section": "paired", "rule": rule, "strategy": s, "metric": metric, "tc_bp": tc,
                                 "value": r["mean"], "median": r["median"], "share_above_zero": r["share_above_zero"]})
    for rule, n in names.items():
        for s in REENTRY_STRATEGIES:
            t = found[n][0][(s, TC)]
            rows += [{"section": "levels", "rule": rule, "strategy": s, "metric": "median_terminal_wealth",
                      "tc_bp": TC, "value": float(t["terminal_wealth"].median())},
                     {"section": "levels", "rule": rule, "strategy": s, "metric": "mean_max_drawdown", "tc_bp": TC,
                      "value": float(t["max_drawdown"].mean())}]
        with setting(n):
            sanity = pd.read_csv(model_variants.subdir("diagnostics") / "strategy_sanity.csv", index_col="strategy")
        rows += [{"section": "historical", "rule": rule, "strategy": "C", "metric": m, "value": float(sanity.loc["C", m])}
                 for m in ("ann_return", "max_drawdown", "return_2008")]
        rows.append({"section": "historical", "rule": rule, "strategy": "C", "metric": "months_tilted_down",
                     "value": found[n][1]})
    table = pd.DataFrame(rows)
    write(table, "reentry_against_base", [
        f"The re-entry rules of {model_variants.display_name(model)} ({model}_reentry1m, _reentry3m; results/robustness/phase_r/"
        "consensus_design_tests/) against Consensus' own base rule (results/variants/" + model + "/) on the same 5,000 "
        "simulated paths: the stored runs' paths through phase_r.all_pairs_tables (no new simulation; gates: the gross "
        "metrics reproduce each run's stored runs, A is identical on every path, and each mean difference equals the "
        "difference of the stored C - A or C2 - A2 means of paired_all.csv).",
        "section paired: version - base per path, value the mean, with the median and the share of paths above zero; "
        f"net of {TC}bp, terminal wealth also at {results_tables.SENSITIVITY_BP}bp. section levels: C's and C2's median terminal "
        f"wealth and mean max drawdown under each rule, net of {TC}bp. section historical: the saver aged 50 in 2000-10 "
        "(strategy_sanity.csv: annualised return, max drawdown, 2008 return, after PAL, before costs) and the "
        "number of allocation months 2000-10 to 2026-08 in which C is tilted down.",
        REENTRY_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    return table


DESIGN_PATHS_NOTE = ("The decisions were taken under the protocol before any 2000-2026 result (The design "
                     "tests of the final base case; design_checks_decision.csv): cash, the bond signal, both inflation "
                     "rules and both trend-stress rules fail; the 1-month re-entry rule is proposed and the 3-month rule "
                     "passes as a sensitivity. Consensus keeps its base rule (bonds, monthly), since the proposed rule "
                     "fails in 2000-2026.")


def _design_job(name: str) -> tuple[str, dict, int]:
    name, keep, _ = _reentry_job(name)
    with setting(name):
        ctx = simulate_strategies.setup(1)
        states = portfolio.c_states(ctx["series"]["signal_c"], ctx["series"])
    return name, keep, int((portfolio.STATE_SIGN[states] < 0).sum())


def design_against_base() -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    model = model_variants.MAIN_MODEL
    names = {("base" if v == "current" else v): n for v, n in design_versions(model).items()}
    with ProcessPoolExecutor(model_variants.workers(len(names))) as pool:
        found = {n: (out, down) for n, out, down in pool.map(_design_job, names.values())}
    base_out = found[model][0]
    for n in names.values():
        for tc in results_tables.TC_BP:
            pd.testing.assert_frame_equal(found[n][0][("A", tc)], base_out[("A", tc)], check_exact=True,
                                          obj=f"gate: A of {n} at {tc}bp")
    stored_base = pairs_of(model)
    rows = []
    for version, n in names.items():
        if version == "base":
            continue
        stored = pairs_of(n)
        for s in REENTRY_STRATEGIES:
            ref = "A" if s == "C" else "A2"
            for tc in results_tables.TC_BP:
                for metric in (results_tables.PAIRED_METRICS if tc == TC else ("terminal_wealth",)):
                    r = results_tables.paired(found[n][0][(s, tc)][metric] - base_out[(s, tc)][metric])
                    a, b = (pick(t, f"{s} - {ref}", metric, tc)["mean"] for t in (stored, stored_base))

                    if not np.isclose(r["mean"], a - b, rtol=0, atol=1e-9 * (abs(a) + abs(b)) + 1e-12):
                        raise AssertionError(f"gate: {n} {s} {metric} {tc}bp: {r['mean']} against paired_all {a - b}")
                    rows.append({"version": version, "variant": n, "strategy": s, "metric": metric, "tc_bp": tc,
                                 "mean": r["mean"], "median": r["median"], "share_above_zero": r["share_above_zero"]})
    table = pd.DataFrame(rows)
    downs = {v: found[n][1] for v, n in names.items()}
    table["months_tilted_down"] = table["version"].map(downs)
    table["months_tilted_down_base"] = downs["base"]
    stored_reentry = results_tables.read_table(TABLES / "reentry_against_base.csv")
    stored_reentry = stored_reentry[stored_reentry["section"] == "paired"]
    checked = 0
    for _, r in stored_reentry.iterrows():
        mine = table[(table["version"] == r["rule"]) & (table["strategy"] == r["strategy"])
                     & (table["metric"] == r["metric"]) & (table["tc_bp"] == r["tc_bp"])].iloc[0]
        if not np.allclose([mine["mean"], mine["median"], mine["share_above_zero"]],
                           [r["value"], r["median"], r["share_above_zero"]], rtol=1e-9, atol=1e-9):
            raise AssertionError(f"gate: {r['rule']} {r['strategy']} {r['metric']} differs from reentry_against_base.csv")
        checked += 1
    write(table, "design_against_base", [
        f"Every design test of {model_variants.display_name(model)} ({model}_<version>; results/robustness/phase_r/"
        "consensus_design_tests/) against its own base rule (results/variants/" + model + "/) on the same 5,000 simulated "
        "paths: the stored runs' paths through phase_r.all_pairs_tables (no new simulation). Version - base per path: "
        "mean, median and share of paths above zero; C at 5pp, C2 at the 100pp band (free switching); net of "
        f"{TC}bp, terminal wealth also at {results_tables.SENSITIVITY_BP}bp. months_tilted_down: allocation months 2000-10 to "
        "2026-08 in which C's net tilt is out of equities (into bonds or cash) on the historical path (the base rule's in months_tilted_down_base).",
        "Gates: the gross metrics reproduce each run's stored runs; A is identical on every path in the nine runs; each "
        "mean difference equals the difference of the stored C - A or C2 - A2 means of paired_all.csv; the re-entry rows "
        f"reproduce reentry_against_base.csv ({checked} rows).",
        DESIGN_PATHS_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    with pd.option_context("display.width", 200):
        print(table[table["tc_bp"] == TC].pivot_table(index="version", columns=["strategy", "metric"],
                                                      values=["mean", "share_above_zero"]).round(3).to_string())
    return table


COMMANDS = {"walkforward": walkforward, "job": job, "d": d, "checks": checks, "queue": queue, "settings": settings,
            "annual": annual, "bands": bands, "proportional": proportional, "capping": capping, "frequency": frequency,
            "stability": stability, "design": design, "timing": timing, "current_base": current_base,
            "headline": headline, "reentry": reentry, "design_against_base": design_against_base}


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: python -m src.diagnostics.robustness_tests {{{','.join(COMMANDS)}}} [args]")
    start = time.perf_counter()
    COMMANDS[argv[0]](*argv[1:])
    print(f"{argv[0]} in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
