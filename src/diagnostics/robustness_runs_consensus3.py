"""The robustness cases of robustness_runs for Consensus with lambda 5, 20 and 50.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import results_tables, data, portfolio, two_asset_band, simulate_strategies, simulate_two_asset, style, selection_by_validation_period, model_variants
from src import volatility_control
from src.diagnostics import band_by_age, crash_reentry_rules, candidate_models, robustness_runs
from src.simulate_strategies import BASE

ALL3 = model_variants.ALL_THREE
MODELS = (ALL3, model_variants.ENSEMBLE, robustness_runs.REFERENCE)
TABLES = robustness_runs.TABLES
GATE = robustness_runs.GATE
NET_BP = results_tables.NET_BP
REPORT_BP = results_tables.REPORT_BP
PAIRED_METRICS = results_tables.PAIRED_METRICS
setting = robustness_runs.setting
write = robustness_runs.write
RUNS = {1: [(model_variants.ALL_THREE_PRICE, None)], 2: [(n, None) for n in model_variants.ALL_THREE_COMPOSITIONS],
        3: [(ALL3, case) for case in model_variants.RISK_CASES], 4: [(n, None) for n in model_variants.ALL_THREE_DESIGN_TESTS],
        6: [(n, None) for n in model_variants.MACRO_ALL_THREE]}


DESIGN_VERSIONS = {"current": ALL3,
                   **{n.removeprefix(f"{model_variants.ALL_THREE_FORMER}_"): n for n in model_variants.ALL_THREE_DESIGN_TESTS}}
SHORT = {ALL3: "Consensus", model_variants.ENSEMBLE: "scaled ensemble", robustness_runs.REFERENCE: "lambda 20"}


def table_path(batch: int, name: str) -> Path:
    return TABLES / f"all3_batch{batch}_{name}.csv"


def hashes_path(batch: int) -> Path:
    return GATE / f"hashes_before_all3_batch{batch}.csv"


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


def validation() -> pd.DataFrame:
    stored = results_tables.read_table(selection_by_validation_period.OUT)
    labels = pd.read_csv(selection_by_validation_period.LABELS_OUT, index_col="Date", parse_dates=True)
    series = selection_by_validation_period.monthly_series()
    members = labels[list(robustness_runs.ENSEMBLE_VALIDATION_MEMBERS)].astype(int)
    by_name = stored.set_index("candidate")
    for name in members:
        mine = selection_by_validation_period.score(selection_by_validation_period.switching_returns(members[name], series))
        for k in ("sharpe", "ann_return", "n_switches", "share_stressed"):
            if not np.isclose(mine[k], by_name.loc[name, k], rtol=1e-9, atol=1e-12):
                raise AssertionError(f"gate: {name} {k} differs from validation_selection.csv")
    count = members.sum(axis=1)
    batch1 = results_tables.read_table(TABLES / "batch1_validation.csv").set_index("candidate")
    rows = []
    for k, label in ((3, "ensemble, 3 of 3 (all three stressed)"), (2, "ensemble, 2 of 3 (at least two stressed)"),
                     (1, "ensemble, 1 of 3 (at least one stressed)")):
        sc = selection_by_validation_period.score(selection_by_validation_period.switching_returns((count >= k).astype(int), series))
        rows.append({"candidate": label, "sharpe": sc["sharpe"], "ann_return": sc["ann_return"], "ann_vol": sc["ann_vol"],
                     "n_switches": sc["n_switches"], "share_stressed": sc["share_stressed"],
                     "rank_among_stored": 1 + int((stored["sharpe"] > sc["sharpe"]).sum()), "n_stored": len(stored)})
        if k == 2:
            theirs = batch1.loc["ensemble, 0/1 (at least 2 of 3 stressed)"]
            for col in ("sharpe", "ann_return", "ann_vol", "n_switches", "share_stressed", "rank_among_stored"):
                if not np.isclose(rows[-1][col], float(theirs[col]), rtol=1e-9, atol=1e-12):
                    raise AssertionError(f"gate: the 2 of 3 rule's {col} differs from batch1_validation.csv")
    scaled = batch1.loc["ensemble, scaled (GDDUWI 1 - s)"]
    rows.append({"candidate": "ensemble, scaled (GDDUWI 1 - s; batch1_validation.csv)",
                 **{c: float(scaled[c]) for c in ("sharpe", "ann_return", "ann_vol", "n_switches", "share_stressed",
                                                  "rank_among_stored", "n_stored")}})
    for name, lam in robustness_runs.ENSEMBLE_VALIDATION_MEMBERS.items():
        row = by_name.loc[name]
        rows.append({"candidate": f"jump_lambda{lam:g} (stored)", "sharpe": row["sharpe"],
                     "ann_return": row["ann_return"], "ann_vol": row["ann_vol"], "n_switches": row["n_switches"],
                     "share_stressed": row["share_stressed"], "rank_among_stored": int(row["rank"]),
                     "n_stored": len(stored)})
    refs = selection_by_validation_period.reference_sharpes(series)
    for col, label in (("GDDUWI", "100% GDDUWI"), ("ust10", "100% Treasury")):
        rows.append({"candidate": f"{label} (reference)", "sharpe": refs[col],
                     "rank_among_stored": 1 + int((stored["sharpe"] > refs[col]).sum()), "n_stored": len(stored)})
    table = pd.DataFrame(rows)
    write(table, table_path(1, "validation"), [
        "The 3 of 3 battery, batch 1 (src/diagnostics/robustness_runs_consensus3.py, validation): the validation selection "
        "(src/selection_by_validation_period.py) of the ensemble read at 1, 2 and 3 of its 3 members stressed, from the members' "
        "stored validation labels (validation_selection_labels.csv; jump_returns_only_d at lambda 5, 20 and 50, trained "
        "on 1970-01 to 1989-09, refitted each September, online 1989-10 to 2000-09 with data to 2000-09 only). Score: "
        "Sharpe ratio over 1990-01 to 2000-09 (129 months) of 100% GDDUWI when calm and 100% synthetic 10-year Treasury "
        "when stressed, the label of month t setting month t + 1, 10bp per switch. The 3 of 3 rule was scored as "
        "defined, with nothing chosen on the result.",
        "rank_among_stored: 1 + the number of the 24 stored candidates (validation_selection.csv) with a higher Sharpe "
        "ratio; for a stored candidate its stored rank. Gates: the members' scores reproduce validation_selection.csv; "
        "the 2 of 3 rule reproduces batch1_validation.csv."])
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


def labels(batch: str = "1") -> None:
    batch = int(batch)
    if batch == 1:


        robustness_runs.write_labels(model_variants.ALL_THREE_PRICE, robustness_runs.all_three_labels("scaled_ensemble_price", None))
        return
    if batch == 2:
        stored = pd.read_csv(model_variants.labels_path(ALL3), index_col="Date", parse_dates=True)
        count = sum(member_labels(m) for m in model_variants.ENSEMBLE_MEMBERS)
        if not ((count >= 3).astype(int).equals(stored["label"].astype(int))
                and count.equals(stored["members_stressed"].astype(int))):
            raise AssertionError("gate: counting the members' labels does not reproduce the 3 of 3 labels")
        for name in model_variants.ALL_THREE_COMPOSITIONS:
            robustness_runs.write_labels(name, count_labels(name))
        return
    if batch == 6:
        for name, start in zip(model_variants.MACRO_ALL_THREE, (None, model_variants.SENSITIVITY_TRAINING_START)):
            robustness_runs.write_labels(name, robustness_runs.all_three_labels(model_variants.MACRO_ENSEMBLE, start))
        return
    raise ValueError(f"no labels for batch {batch}")


def member_labels(member: str) -> pd.Series:
    path = model_variants.subdir("labels", member) / "labels_monthly.csv"
    return pd.read_csv(path, index_col="Date", parse_dates=True)["label"].astype(int)


def count_labels(name: str) -> pd.DataFrame:
    members = model_variants.counted(name)
    frames = {m: member_labels(m) for m in members}
    index = frames[members[0]].index
    if any(not f.index.equals(index) for f in frames.values()):
        raise AssertionError(f"gate: the members of {name} have labels for different months")
    count = sum(frames.values())
    if set(members) == set(model_variants.WIDE_ENSEMBLE_MEMBERS):
        wide = pd.read_csv(model_variants.subdir("labels", model_variants.WIDE_ENSEMBLE) / "labels_monthly.csv", index_col="Date",
                           parse_dates=True)
        if not ((len(members) * wide["stressed_share"]).round().astype(int).equals(count)
                and all(wide[f"label_{m}"].astype(int).equals(frames[m]) for m in members)):
            raise AssertionError(f"gate: {name}: the members differ from the stored wider ensemble")
    return pd.DataFrame({"label": (count >= model_variants.threshold(name)).astype(int), "members_stressed": count},
                        index=index)


def run(batch: str, *names: str, workers: int = 6) -> None:
    jobs = [(n, c, robustness_runs.STEPS) for n, c in RUNS[int(batch)] if not names or n in names]
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(min(workers, len(jobs)))) as pool:
        for name, case, minutes in pool.map(robustness_runs.pipeline, jobs):
            print(f"  {name}{'' if case is None else f' ({case})'}: {minutes:.1f} min")
    print(f"{len(jobs)} runs in {(time.perf_counter() - start) / 60:.1f} min")


def settings() -> pd.DataFrame:
    table = pd.DataFrame(robustness_runs._settings_job(ALL3))
    write(table, table_path(1, "settings"), [
        "The 3 of 3 battery, batch 1: paired tables for the settings the simulation ran gross only (as batch1_settings.csv for "
        "the candidates): the government/mortgage split (30/70, 50/50, 70/30), the equity hedge ratio (100%, 75%) and "
        "the alternatives (listed, smoothed), one at a time from the base; C, B and D at 5pp, monthly rebalancing, on "
        "the 5,000 simulated paths, net of 10bp (the base) and 20bp (the sensitivity). The private investor has none of these settings.",
        "Gates: A, B, C and D at every grid point reproduce their stored gross runs per path; the base rows reproduce "
        "paired.csv and control_d.csv.", results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    return table


def pair_tables(ctx: dict, rebal: str) -> dict:
    states = robustness_runs.base_states(ctx)
    every = simulate_strategies.REBALANCING[rebal]
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    private_hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    tables = {0.0: portfolio.tilt_state_weights(glidepath, ctx["ages"], 0.0),
              BASE["delta_max"]: portfolio.tilt_state_weights(glidepath, ctx["ages"], BASE["delta_max"])}
    private = {0.0: simulate_two_asset.state_weights(e2, ctx["ages"], 0.0),
               portfolio.PRIVATE_BAND: simulate_two_asset.state_weights(e2, ctx["ages"], portfolio.PRIVATE_BAND)}
    out = {}
    for strategy in ("A", "B", "C", "D", "A2", "B2", "C2", "D2"):
        delta = results_tables.DELTA_OF[strategy]
        h, table = (private_hist, private[delta]) if strategy.endswith("2") else (hist, tables[delta])
        sim = portfolio.simulate_paths(h, ctx["indices"], table["weights"], states[strategy[0]], ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        for tc in results_tables.COMPUTED_BP:
            out[(strategy, tc)] = results_tables.path_table(sim, achieved, capped, ctx, tc)
    stored = {"variant": (pd.read_parquet(simulate_strategies.output_paths()[0]), pd.read_parquet(simulate_two_asset.output_path())),
              "d": tuple(pd.read_parquet(p) for p in volatility_control.runs_paths())}
    model_variants.check_tagged(stored["variant"][0], "runs.parquet")
    for strategy in ("A", "B", "C", "D", "A2", "B2", "C2", "D2"):
        runs = stored["d" if strategy.startswith("D") else "variant"][1 if strategy.endswith("2") else 0]
        grid = simulate_two_asset.PRIVATE_GRID if strategy.endswith("2") else {k: BASE[k] for k in ("split", "hedge",
                                                                                             "alternatives")}
        keep = (runs["strategy"] == strategy) & (runs["rebal_freq"] == rebal) & (runs["delta_max"] == results_tables.DELTA_OF[strategy])
        for col, value in grid.items():
            keep &= runs[col] == value
        rows = runs[keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
        mine = out[(strategy, 0)]
        if len(rows) == 0 or not rows.index.equals(mine.index):
            raise AssertionError(f"gate: path ids of {strategy} ({rebal}) differ from the stored runs")
        for metric in results_tables.STORED_METRICS:
            np.testing.assert_allclose(mine[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {model_variants.current()} {strategy} {rebal} {metric} differs")
    return out


def _annual_job(name: str) -> list[dict]:
    rows = []
    with setting(name):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        ctx = simulate_strategies.setup(n)
        for rebal in ("monthly", "annual"):
            pairs = robustness_runs.pairs_table(pair_tables(ctx, rebal))
            if rebal == "monthly":
                folder = model_variants.subdir("tables") if name == ALL3 else robustness_runs.BASE_PAIRS / name / "tables"
                stored = results_tables.read_table(folder / "paired_all.csv").set_index(["comparison", "tc_bp", "metric"])
                for _, row in pairs.iterrows():
                    theirs = stored.loc[(row["comparison"], row["tc_bp"], row["metric"])]
                    for k in ("mean", "median", "share_above_zero"):
                        if not np.isclose(row[k], theirs[k], rtol=1e-8, atol=1e-10):
                            raise AssertionError(f"gate: {name} {row['comparison']} {row['metric']} {k} differs "
                                                 "from paired_all.csv")
            rows += [{"variant": name, "rebal_freq": rebal, **r} for r in pairs.to_dict("records")]
    print(f"  {name}: monthly and annual")
    return rows


def annual() -> pd.DataFrame:
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        table = pd.DataFrame([r for rows in pool.map(_annual_job, MODELS) for r in rows])
    write(table, table_path(1, "rebalancing"), [
        "The 3 of 3 battery, batch 1: every paired comparison of A, B, C, D (5pp) and A2, B2, C2, D2 (the 100pp band, "
        "free switching) at monthly and annual rebalancing, base split, hedge and alternatives, on the 5,000 the simulation "
        "paths, for the 3 of 3 label, the scaled ensemble and jump_lambda20 (D and D2 the same in each). Annual: "
        "weights reset to target every 12 path months, at that month's state (the simulation's annual runs).",
        "Gates: the gross metrics of every strategy reproduce the stored runs at each frequency per path (the "
        "variant's runs.parquet and runs_private.parquet; Strategy D's); the monthly rows reproduce paired_all.csv.",
        results_tables.COST_NOTE, results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    return table


def bands() -> pd.DataFrame:
    with setting(ALL3):
        ctx = band_by_age.context(ALL3, simulate_strategies.N_PATHS)
        controls = band_by_age.simulate(ctx, band_by_age.CONTROLS)
        checked = band_by_age.check_stored(controls, band_by_age.stored_runs(None), ("A", "B", "D", "A2", "B2", "D2"))
        mine = band_by_age.simulate(ctx, ("A", "A2", "C", "C2"))
        checked += band_by_age.check_stored(mine, band_by_age.stored_runs(ALL3), ("A", "B", "C", "A2", "B2", "C2"))
        results = {**controls, **{k: v for k, v in mine.items() if k[0] in ("C", "C2")}}
        values = band_by_age.check_tables(ALL3, results)
        table = band_by_age.band_widths(ALL3, results, band_by_age.INSTITUTIONAL)
    stored = results_tables.read_table(band_by_age.OUT / "band_widths.csv")
    keys = ["strategy", "delta_max", "tc_bp", "metric"]
    for strategy in ("B", "D"):
        a = table[table["strategy"] == strategy].drop(columns="variant").set_index(keys).sort_index()
        b = stored[stored["strategy"] == strategy].drop(columns="variant").set_index(keys).sort_index()
        if not (a.index.equals(b.index) and np.allclose(a.to_numpy(float), b[a.columns].to_numpy(float), rtol=1e-9,
                                                         atol=1e-12)):
            raise AssertionError(f"gate: {strategy}'s band widths differ from band_widths.csv")
    write(table, table_path(1, "band_widths"), band_by_age.NOTES["common"] + band_by_age.NOTES["band_widths.csv"] + [
        f"The 3 of 3 battery, batch 1: {ALL3} (band_and_age's tables have the scaled ensemble and jump_lambda20). "
        f"Gates: {checked:,} stored rows reproduced, {values} the summary tables values reproduced; B's and D's rows equal "
        "band_widths.csv."])
    return table


AGE_BANDS = robustness_runs.B7_AGE_BANDS
PRIVATE = ("A2", "B2", "C2", "D2")


def _proportional_job(name: str) -> dict:
    with setting(name):
        ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
        states = robustness_runs.base_states(ctx)
        hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        n_states = portfolio.N_STATES if model_variants.scaled() else 3
        out = {}
        for band, scale in (("proportional", 1.0), ("zero", 0.0)):
            table = two_asset_band.band_weights(e2, ctx["ages"], portfolio.STATE_SIGN[:n_states], "proportional", scale)
            for strategy in PRIVATE if band == "proportional" else ("C2",):
                sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states[strategy[0]],
                                               ctx["contributions"], **portfolio.tax_inputs(ctx))
                achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
                out[(band, strategy)] = {"paths": {tc: results_tables.path_table(sim, achieved, capped, ctx, tc)
                                                   for tc in results_tables.COMPUTED_BP},
                                         "achieved": achieved, "capped": capped, "returns": sim["monthly_returns"]}
        if not np.array_equal(out[("zero", "C2")]["returns"], out[("proportional", "A2")]["returns"]):
            raise AssertionError(f"gate: {name}: C2 at a zero proportional band differs from A2")
        return {"name": name, "results": out, "ages": np.asarray(ctx["ages"]), "e2": e2,
                "hash": two_asset_band.paths_hash(ctx)}


def proportional() -> dict[str, pd.DataFrame]:
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        outs = list(pool.map(_proportional_job, MODELS))
    if len({o["hash"] for o in outs}) != 1:
        raise AssertionError("gate: the paths differ between the models")
    paired, timing, profile = [], [], []
    for o in outs:
        name, res, ages = o["name"], o["results"], o["ages"]
        scope = lambda s: name if s == "C2" else "all"
        for s, ref, tc, metric in [(s, r, t, m) for s in PRIVATE for r in PRIVATE for t in REPORT_BP
                                   for m in PAIRED_METRICS]:
            if s == ref or s == "A2" or (s != "C2" and ref == "C2"):
                continue
            diff = res[("proportional", s)]["paths"][tc][metric] - res[("proportional", ref)]["paths"][tc][metric]
            paired.append({"band": "proportional", "variant": scope(s), "comparison": f"{s} - {ref}", "tc_bp": tc,
                           "metric": metric, **results_tables.paired(diff)})
        bins = band_by_age.timing_bins(res[("proportional", "A2")]["paths"][0])
        for s, ref in (("C2", "A2"), ("C2", "B2"), ("B2", "A2"), ("D2", "A2")):
            for tc, metric in [(t, m) for t in REPORT_BP for m in PAIRED_METRICS]:
                diff = res[("proportional", s)]["paths"][tc][metric] - res[("proportional", ref)]["paths"][tc][metric]
                for label in bins.cat.categories:
                    timing.append({"band": "proportional", "variant": scope(s) if ref != "C2" else name,
                                   "comparison": f"{s} - {ref}", "binned_by": "A2", "tc_bp": tc,
                                   "years_to_retirement": label, "metric": metric,
                                   **band_by_age.paired(diff[bins == label])})
        base = o["e2"].loc[ages].to_numpy()
        for s in PRIVATE:
            achieved, capped = res[("proportional", s)]["achieved"], res[("proportional", s)]["capped"]
            for age_band, lo, hi in AGE_BANDS:
                months = (ages >= lo) & (ages <= hi)
                x = achieved[:, months]
                profile.append({"band": "proportional", "variant": scope(s), "strategy": s, "age_band": age_band,
                                "n_months": int(months.sum()), "mean_e2": base[months].mean(),
                                "mean_equity_share": (base[None, months] + x).mean(), "mean_tilt": x.mean(),
                                "share_derisked": (x < 0).mean(), "share_raised": (x > 0).mean(),
                                "share_capped": capped[:, months].mean()})
    tables = {"paired": two_asset_band.merge_common([pd.DataFrame(paired)], ["band", "comparison", "tc_bp", "metric"],
                                                  "paired"),
              "timing": two_asset_band.merge_common([pd.DataFrame(timing)],
                                                  ["band", "comparison", "tc_bp", "years_to_retirement", "metric"],
                                                  "timing"),
              "profile": two_asset_band.merge_common([pd.DataFrame(profile)], ["band", "strategy", "age_band"], "profile")}
    checked = check_proportional(tables, {o["name"]: o for o in outs})
    notes = [
        "The 3 of 3 battery, batch 1 (src/diagnostics/robustness_runs_consensus3.py, proportional): the private investor under the "
        "proportional band: equity E2(a) "
        "+ f x E2(a), capped to [0, 1], the rest in SBWGU, both unhedged in DKK; f the tilt fraction of A, B, C, D (the "
        "scaled ensemble's C in thirds). 3 of 3, the scaled ensemble and jump_lambda20 on the 5,000 simulated paths, "
        "monthly rebalancing; tc_bp 0 gross, 20 net. variant all: A2, B2, D2, the same for every model (a gate).",
        f"Gates ({checked} values): the scaled ensemble's and jump_lambda20's rows that private_band has "
        "(paired.csv, retirement_timing.csv, age_profile.csv of results/sensitivity/private_investor_proportional_band/"
        "tables/, proportional band) reproduced, with the variant-independent rows; the 3 of 3 label's mean net terminal "
        "wealth of A2, B2, C2, D2 equal results/diagnostics/utility/tables/utility.csv; C2 at a zero band equals A2.",
        results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]
    write(tables["paired"], table_path(1, "proportional_paired"), notes)
    write(tables["timing"], table_path(1, "proportional_retirement_timing"), notes + [
        "Paths grouped by A2's gross months_to_retirement_at_worst in five-year bins over the final 20 years (A2 is "
        "the same under both bands); 0-5: A2's worst 12 months fall in the final five years before retirement. "
        "ci95_low, ci95_high describe the spread across paths, not a significance test."])
    write(tables["profile"], table_path(1, "proportional_age_profile"), notes + [
        "Over all paths and months of the age band (55-67 and 62-67: to age 66, the last month): mean_e2, E2(a); "
        "mean_equity_share, E2(a) + the achieved tilt; share_capped: months where the cap at 0 or 1 binds."])
    return tables


def check_proportional(tables: dict, outs: dict) -> int:
    folder = two_asset_band.OUT_BANDS / "tables"
    checked = 0
    for file, mine, keys, values in (
            ("paired.csv", tables["paired"], ["variant", "comparison", "tc_bp", "metric"],
             ["n_paths", "mean", "median", "share_above_zero"]),
            ("retirement_timing.csv", tables["timing"], ["variant", "comparison", "tc_bp", "years_to_retirement", "metric"],
             ["n_paths", "mean", "median", "share_above_zero", "std"]),
            ("age_profile.csv", tables["profile"], ["variant", "strategy", "age_band"],
             ["mean_e2", "mean_equity_share", "mean_tilt", "share_derisked", "share_raised", "share_capped"])):
        theirs = results_tables.read_table(folder / file)
        theirs = theirs[(theirs["band"] == "proportional") & theirs["variant"].isin(["all", *MODELS])]
        if "strategy" in theirs:
            theirs = theirs[theirs["strategy"].isin(PRIVATE)]
        if "comparison" in theirs:
            theirs = theirs[theirs["comparison"].isin(mine["comparison"].unique()) & theirs["tc_bp"].isin(REPORT_BP)]
        joined = mine.merge(theirs, on=keys, how="inner", suffixes=("", "_stored"))
        if len(joined) != len(theirs) or len(joined) == 0:
            raise AssertionError(f"gate: {file}: {len(joined)} of {len(theirs)} stored rows matched")
        for v in values:
            if not np.allclose(joined[v].to_numpy(float), joined[f"{v}_stored"].to_numpy(float), equal_nan=True,
                               **two_asset_band.TOLERANCE):
                raise AssertionError(f"gate: {file}: {v} differs from private_band's table")
        checked += len(joined) * len(values)
    utility = results_tables.read_table(model_variants.DIAGNOSTICS_ROOT / "utility" / "tables" / "utility.csv")
    utility = utility[utility["portfolio"] == "proportional"]
    for s in PRIVATE:
        found = utility[(utility["strategy"] == s) & utility["variant"].isin([ALL3 if s == "C2" else "all"])]
        mine = outs[ALL3]["results"][("proportional", s)]["paths"][NET_BP]["terminal_wealth"].mean()
        if len(found) != 1 or not np.isclose(mine, float(found["mean_wealth"].iloc[0]), rtol=1e-9):
            raise AssertionError(f"gate: {ALL3} proportional {s} mean wealth differs from utility.csv")
        checked += 1
    return checked


def all_three(members: pd.DataFrame) -> pd.DataFrame:
    return members.min(axis=1, skipna=False).to_frame("all3")


def training_checks(ctx: dict, versions: dict, combine) -> pd.DataFrame:
    full = crash_reentry_rules.month_index("1970-02", crash_reentry_rules.TRAINING_END)
    months = full.insert(0, full[0] - pd.DateOffset(months=1))
    levels = crash_reentry_rules.spx_levels("M", full)
    labels = combine(ctx["in_sample"])
    rows = []
    for version, name in versions.items():
        states = robustness_runs.b5_states(name, labels, months, ctx["returns"]["spx"], ctx["inflation"], ctx["bond"])
        equity = pd.Series(robustness_runs.in_equities(states)[1:], index=full)
        for episode, start, end in (*crash_reentry_rules.CRASHES, robustness_runs.LONG_BEAR):
            window = crash_reentry_rules.month_index(start, end)
            rows.append({"version": version, "variant": name, "episode": episode,
                         **crash_reentry_rules.exit_reentry(equity, levels, start, end),
                         "months": len(window), "months_in_equities": int(equity.reindex(window).sum())})
    return pd.DataFrame(rows)


def walk_forward_checks(ctx: dict, versions: dict, combine) -> tuple[pd.DataFrame, pd.DataFrame]:
    window = crash_reentry_rules.month_index(crash_reentry_rules.WF_START, crash_reentry_rules.DATA_END)
    months = window.insert(0, window[0] - pd.DateOffset(months=1))
    e2 = crash_reentry_rules.saver_e2(months, crash_reentry_rules.WF_START)
    returns = ctx["returns"]
    labels = combine(ctx["wf"])
    rows, crash = [], []
    full = crash_reentry_rules.month_index("1980-01", crash_reentry_rules.DATA_END)
    full_months = full.insert(0, full[0] - pd.DateOffset(months=1))
    levels = crash_reentry_rules.spx_levels("M", full)
    for version, name in versions.items():
        states = robustness_runs.b5_states(name, labels, months, returns["spx"], ctx["inflation"], ctx["bond_wf"]).astype(int)
        weights = crash_reentry_rules.proxy_weights(states, e2)
        proxy = crash_reentry_rules.run_weights(weights[1:], returns.loc[window], weights[0])
        row = {"version": version, "variant": name, **crash_reentry_rules.metrics(proxy["r"], proxy["tbill"],
                                                                          equity=proxy["equity"], turnover=proxy["turnover"])}
        for episode, start, end in robustness_runs.WF_EPISODES:
            r = proxy["r"].loc[pd.Period(start, "M").start_time:pd.Period(end, "M").start_time]
            row[f"return_{episode}"] = float((1 + r).prod() - 1)
        row["share_months_cash"] = float(proxy["tbill_weight"].gt(0).mean())
        rows.append(row)
        positions = pd.Series(robustness_runs.in_equities(robustness_runs.b5_states(name, labels, full_months, returns["spx"],
                                                                    ctx["inflation"], ctx["bond_wf"]))[1:], index=full)
        for episode, start, end in crash_reentry_rules.CRASHES:
            crash.append({"version": version, "variant": name, "episode": episode,
                          **crash_reentry_rules.exit_reentry(positions, levels, start, end)})
    return pd.DataFrame(rows), pd.DataFrame(crash)


SHARPE_COLUMNS = ("sharpe", "walk_forward_sharpe", "current_sharpe")


def same_table(mine: pd.DataFrame, path: Path, what: str) -> int:
    theirs = results_tables.read_table(path)
    if list(mine.columns) != list(theirs.columns) or len(mine) != len(theirs):
        raise AssertionError(f"gate: {what}: other columns or rows than {path.name}")
    for col in (c for c in mine.columns if c not in SHARPE_COLUMNS):
        a, b = mine[col].reset_index(drop=True), theirs[col].reset_index(drop=True)
        numeric = pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b)
        if numeric and pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            if not np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                raise AssertionError(f"gate: {what}: {col} differs from {path.name}")
        elif not a.map(text).equals(b.map(text)):
            raise AssertionError(f"gate: {what}: {col} differs from {path.name}")
    return len(mine)


def text(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def checks() -> pd.DataFrame:
    ctx = robustness_runs.b5_inputs()
    gated = 0


    training_e = training_checks(ctx, robustness_runs.B5_VERSIONS, lambda m: m)
    wf_e, crashes_e = walk_forward_checks(ctx, robustness_runs.B5_VERSIONS, lambda m: m)
    gated += same_table(training_e, TABLES / "batch5_training.csv", "the ensemble's in-sample checks")
    gated += same_table(wf_e, TABLES / "batch5_walk_forward.csv", "the ensemble's walk-forward")
    gated += same_table(crashes_e, TABLES / "batch5_walk_forward_crashes.csv", "the ensemble's walk-forward crashes")
    gated += same_table(robustness_runs.b5_decide(wf_e, crashes_e, training_e), TABLES / "batch5_decision.csv",
                        "the ensemble's decision")
    wf_l, crashes_l = walk_forward_checks(ctx, {"current": robustness_runs.REFERENCE}, lambda m: m[[robustness_runs.REFERENCE]])
    stored = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward.csv").set_index("version").loc["current"]
    for metric in ("ann_return", "ann_vol", "max_drawdown"):
        if abs(wf_l.set_index("version").loc["current", metric] - stored[metric]) > 1e-6:
            raise AssertionError(f"gate: jump_lambda20's walk-forward {metric} differs from walk_forward.csv")
    stored = pd.read_csv(crash_reentry_rules.TABLES / "walk_forward_crashes.csv", comment="#", dtype={"episode": str})
    stored = stored[(stored["version"] == "current") & (stored["period"] == "monthly")].set_index("episode")["reentry_lag"]
    if not all(int(stored.loc[e]) == int(lag) for e, lag in zip(crashes_l["episode"], crashes_l["reentry_lag"])):
        raise AssertionError("gate: jump_lambda20's walk-forward re-entry lags differ from walk_forward_crashes.csv")
    gated += 1
    training = training_checks(ctx, DESIGN_VERSIONS, all_three)
    wf, crashes = walk_forward_checks(ctx, DESIGN_VERSIONS, all_three)
    decision = robustness_runs.b5_decide(wf, crashes, training)
    note = ("The 3 of 3 battery, batch 4: the 3 of 3 label "
            "(all of jump_lambda5, jump_lambda20, jump_lambda50 stressed) with the 2022 fixes and the Part 3 "
            "ideas, computed before any 2000-2026 result of these versions. 'current' is the 3 of 3 label with bonds as "
            "the destination and monthly decisions. In equities: a non-negative tilt (a calm label).")
    gate_note = (f"Gate: the same code reproduces the scaled ensemble's batch5_training.csv, batch5_walk_forward.csv, "
                 f"batch5_walk_forward_crashes.csv and batch5_decision.csv and jump_lambda20's walk-forward proxy "
                 f"and re-entry lags (fast_crashes/tables/walk_forward*.csv); {gated} rows.")
    write(training, table_path(4, "training"), [note, gate_note, "In-sample (E1): the members' stored labels to "
          "2000-09 (each member's training model on 1970-01 to 2000-09), combined; exit and re-entry around 1987 and "
          "1998 (months; reentry_lag as rule 2 of Part 3, amended) and the allocation months in equities in 1973-01 to "
          "1974-12."])
    write(wf, table_path(4, "walk_forward"), [note, gate_note, "Walk-forward (E1b), the members fitted on 1970-01 to "
          "1980-09, refitted each September, data to 2000-09 (fast_crashes/tables/walk_forward_labels.csv), combined; "
          "bond signal jump_bond_d at lambda 20 on the same schedule. C2 proxy over 1980-11 to 2000-09: S&P 500 total "
          "return, synthetic 10-year Treasury, T-bills, E2 of a saver aged 50 in 1980-11, 10bp per one-way trade."])
    write(crashes, table_path(4, "walk_forward_crashes"), [note, "Walk-forward exit and re-entry around the fast "
          "crashes (months), positions from 1980-01."])
    write(decision, table_path(4, "decision"), [note, gate_note, "The decision rules (the same as for "
          "jump_lambda20 and the ensemble, the 3 of 3 label the only base); passes: every check true; proposed: the "
          "passing version with the higher walk-forward Sharpe ratio within an idea (the bond signal before cash)."])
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


def daily_count(members=model_variants.ENSEMBLE_MEMBERS) -> pd.Series:
    frames = [pd.read_csv(model_variants.subdir("labels", m) / "labels_daily.csv", index_col="Date", parse_dates=True)["label"]
              .astype(int) for m in members]
    if any(not f.index.equals(frames[0].index) for f in frames):
        raise AssertionError("gate: the members' daily labels have different days")
    return sum(frames)


def frequency_runs(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dates = returns.index
    e2 = robustness_runs.b6_e2(dates)
    re, rb = returns["GDDUWI"].to_numpy(), returns["SBWGU"].to_numpy()
    months = pd.DatetimeIndex(dates.to_period("M").to_timestamp())
    calendar = data.load_private_daily().index.union(data.load_sbwgu_daily().index)
    calendar = calendar[calendar <= dates[-1]]
    labels = (daily_count() >= 3).astype(float)
    out = {}
    with setting(ALL3):
        hedged = data.load_returns_hedged()
        b_signal = pd.Series(portfolio.momentum_signals(hedged[portfolio.EQUITY_MOMENTUM_TICKER]), index=hedged.index)
        d_signal = pd.Series(portfolio.signal_labels(volatility_control.load_signal(), hedged.index), index=hedged.index)
    fractions = {"A2": np.zeros(len(dates)), "B2": np.nan_to_num(b_signal.reindex(months).to_numpy()),
                 "D2": 1 - 2 * d_signal.reindex(months).to_numpy()}
    monthly_decide = robustness_runs.decision_dates(dates, "monthly")
    for strategy, f in fractions.items():
        target = np.clip(e2 + f, 0.0, 1.0)
        out[strategy] = robustness_runs.run_drift(target, monthly_decide, re, rb, target[0]).set_index(dates)
    for frequency in robustness_runs.FREQUENCIES:
        signal = pd.Series(crash_reentry_rules.frequency_signals(labels, calendar, frequency), index=calendar)
        held = signal.reindex(dates).to_numpy()
        if np.isnan(held).any():
            raise ValueError(f"{ALL3} {frequency}: a label is missing")
        before = signal.loc[:dates[0]].iloc[-2]
        target = np.clip(e2 + 1 - 2 * held, 0.0, 1.0)
        previous = float(np.clip(robustness_runs.b6_e2(dates[:1] - pd.DateOffset(months=1))[0] + 1 - 2 * before, 0, 1))
        out[f"C2 {frequency}"] = robustness_runs.run_drift(target, robustness_runs.decision_dates(dates, frequency), re, rb,
                                                   previous).set_index(dates)
    return out


def frequency() -> pd.DataFrame:
    returns = robustness_runs.b6_daily()
    cibor = data.load_rates()["cibor_md"]
    runs = frequency_runs(returns)
    checked = robustness_runs.b6_gate(ALL3, runs)
    rows = []
    for strategy, run_ in runs.items():
        label = strategy if strategy in ("A2", "B2", "D2") else f"{strategy} {ALL3}"
        for costs in ("net", "gross"):
            r = robustness_runs.after_pal(run_["r"] if costs == "net" else run_["gross"])
            monthly = crash_reentry_rules.to_monthly(r)
            row = {"strategy": label, "costs": costs,
                   **crash_reentry_rules.metrics(monthly, cibor, daily=r, equity=run_["equity"], turnover=run_["turnover"])}
            for year in robustness_runs.B6_CRISIS_YEARS:
                row[f"return_{year}"] = float((1 + monthly[monthly.index.year == year]).prod() - 1)
            rows.append(row)
    table = pd.DataFrame(rows)
    stored = results_tables.read_table(TABLES / "batch6_frequency.csv")
    for strategy in ("A2", "B2", "D2"):
        a = table[table["strategy"] == strategy].reset_index(drop=True)
        b = stored[stored["strategy"] == strategy].reset_index(drop=True)[a.columns]
        num = [c for c in a.columns if c not in ("strategy", "costs")]
        if not (a[["strategy", "costs"]].equals(b[["strategy", "costs"]])
                and np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), rtol=1e-9, atol=1e-12)):
            raise AssertionError(f"gate: {strategy} differs from batch6_frequency.csv")
    write(table, table_path(4, "frequency"), [
        "The 3 of 3 battery, batch 4: the decision frequency (the robustness runs' rules; The design tests on "
        "the ensemble at 3 of 3): the private investor in the current design on the historical path, saver aged 50 in "
        "2000-10, 2001-01 to 2026-08, daily (GDDUWI and SBWGU, both unhedged in DKK). C2 of the 3 of 3 label at monthly, "
        "weekly and daily decisions, its daily label stressed when all three members' daily labels are; A2, B2, D2 at "
        "their monthly signals; 10bp per one-way trade; weights reset at each decision date, drifting in between.",
        f"Gates: gross, the monthly engine's A2, B2, C2 and D2 reproduce the historical path's monthly private returns "
        f"({checked} months, within 1e-8); the daily returns compound to the monthly private returns within 1e-8; A2, B2 "
        "and D2 equal batch6_frequency.csv."])
    shown = table[table["costs"] == "net"].drop(columns="costs").set_index("strategy")
    cols = ["ann_return", "ann_vol", "sharpe", "max_drawdown", "max_drawdown_daily", "switches_per_year",
            *[f"return_{y}" for y in robustness_runs.B6_CRISIS_YEARS]]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(shown[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    return table


FIGURE_CAPTION = ("Shading: the months whose 3 of 3 label is stressed, all three members (lambda 5, 20 and 50) stressed on "
                  "the month's last trading day; the label of month t sets the allocation of month t + 1 (C's tilt "
                  "-delta_max, C2's equity E2(a) - 100pp). Panel 2: the number of members stressed on each day (their "
                  "daily labels); a month is shaded when the count is 3 on its last trading day. Training period: the "
                  "members' training models (1970-01 to 2000-09); analysis period: online, refitted each September.")


def figure() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import regime, regime_figure as rf

    count = daily_count()
    stored = pd.read_csv(model_variants.labels_path(ALL3), index_col="Date", parse_dates=True)
    month_end = count.groupby(count.index.to_period("M")).last()
    month_end.index = month_end.index.to_timestamp()
    if not (month_end.reindex(stored.index).astype(int).equals(stored["members_stressed"].astype(int))
            and (month_end.reindex(stored.index) >= 3).astype(int).equals(stored["label"].astype(int))):
        raise AssertionError("gate: the members' daily labels at month end differ from the stored 3 of 3 labels")
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(ALL3)}.yaml")
    title = f"{ALL3} ({spec.name}, lambda 5, 20 and 50 all stressed)"
    training_start = pd.Period(spec.training_start, "M").start_time
    split = pd.Period(spec.training_end, "M").end_time
    spx = rf.spx_index()
    paths = []
    for period, index, episodes in (("training", spx.loc[training_start:split], regime.TRAINING_EPISODES),
                                    ("analysis", spx.loc[split:], regime.ANALYSIS_EPISODES)):
        window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        n = count.loc[window]
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
        rf._index_panel(axes[0], index, stored["label"].loc[window], "monthly",
                        f"{title}: {index.name} (daily, log scale), stressed months shaded", pad=24)
        rf._mark_episodes(axes[0], episodes, index.index[0])
        axes[1].fill_between(n.index, 0, n.to_numpy(), step="post", color=rf.STRESS_COLOUR, alpha=rf.STRESS_ALPHA, lw=0)
        axes[1].step(n.index, n.to_numpy(), where="post", color=rf.STRESS_LINE, lw=0.5)
        for level in (1, 2):
            axes[1].axhline(level, color=style.RULE, lw=0.5, ls=":")
        axes[1].axhline(2.5, color=style.RULE, lw=0.7, ls="--")
        axes[1].set_ylim(0, 3.06)
        axes[1].set_yticks([0, 1, 2, 3])
        axes[1].set_ylabel("members stressed", fontsize=8)
        axes[1].set_title(f"{title}: number of members stressed (daily labels)", fontsize=9, loc="left")
        fig.text(0.01, 0.01, FIGURE_CAPTION, fontsize=7, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        path = model_variants.subdir("figures", ALL3) / f"regime_{period}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
        print(path.relative_to(model_variants.ROOT).as_posix())
    return paths


def figure_table() -> pd.DataFrame:
    count = daily_count()
    stored = pd.read_csv(model_variants.labels_path(ALL3), index_col="Date", parse_dates=True)
    rows = []
    for period, lo, hi in (("training", "1970-01", "2000-09"), ("analysis", "2000-10", "2026-08")):
        months = stored.loc[pd.Period(lo, "M").start_time:pd.Period(hi, "M").start_time]
        days = count.loc[pd.Period(lo, "M").start_time:pd.Period(hi, "M").end_time]
        kinds, lengths = __import__("src.placebo_reorderings", fromlist=["placebo"]).spells(months["label"].to_numpy())
        spans = phase_r_spans(months["label"])
        rows.append({"period": period, "months": len(months), "share_months_stressed": months["label"].mean(),
                     **{f"share_days_{k}_stressed": float((days == k).mean()) for k in range(4)},
                     "n_stressed_spells": int((kinds == 1).sum()),
                     "mean_stressed_spell_months": float(lengths[kinds == 1].mean()), "stressed_spells": spans})
    table = pd.DataFrame(rows)
    write(table, table_path(5, "figure"), [
        "The 3 of 3 battery, batch 5: the regime figure in numbers (figure: results/variants/consensus_3/"
        "figures/regime_{training,analysis}.png): per period, the share "
        "of label months stressed (all three members on the month's last trading day), the share of days with 0 to 3 "
        "members stressed (the daily labels), and the stressed spells of the monthly label (first to last month)."])
    return table


def phase_r_spans(labels: pd.Series) -> str:
    stressed = labels.to_numpy() == 1
    edges = np.flatnonzero(np.diff(np.concatenate(([False], stressed, [False])).astype(int)))
    return "; ".join(f"{labels.index[a]:%Y-%m} to {labels.index[b - 1]:%Y-%m}" for a, b in zip(edges[::2], edges[1::2]))


def gate(batch: str) -> pd.DataFrame:
    batch = int(batch)
    rows = []
    for case, reference_case in ({c: c for c in model_variants.RISK_CASES}.items() if batch == 3 else ()):
        files, n = robustness_runs.same_unaffected(ALL3, case)
        rows.append({"gate": "A_and_private_identical_to_stored", "subject": f"{ALL3} ({case})", "files": files,
                     "rows": n})
        print(f"{rows[-1]['subject']}: A, A2, B2, C2, D2 identical to the stored runs in {files} files ({n:,} rows)")
        files, n = robustness_runs.same_as_reference(ALL3, case, reference_case)
        rows.append({"gate": "A_B_A2_B2_identical_to_returns_lambda20_in_the_case", "subject": f"{ALL3} ({case})",
                     "files": files, "rows": n})
        print(f"{rows[-1]['subject']}: A, B, A2 and B2 identical to {robustness_runs.REFERENCE} ({reference_case}) in {files} "
              f"files ({n:,} rows)")
    for name, case in RUNS.get(batch, []) if batch != 3 else []:
        files, n = robustness_runs.same_as_reference(name, case)
        rows.append({"gate": "A_B_A2_B2_identical_to_returns_lambda20", "subject": name if case is None else
                     f"{name} ({case})", "files": files, "rows": n})
        print(f"{rows[-1]['subject']}: A, B, A2 and B2 identical to {robustness_runs.REFERENCE} in {files} files ({n:,} rows)")
    counts = files_unchanged(batch)
    rows.append({"gate": "existing_files_unchanged", "subject": f"results/ and data/ since {hashes_path(batch).name}",
                 "files": counts["files_before"], "rows": counts["added"]})
    if counts["added_outside_phase_r"]:
        raise AssertionError(f"gate: files added outside results/robustness/phase_r/: {counts['added_outside_phase_r']}")
    print(f"{hashes_path(batch).name}: {counts['files_before']} files, none removed or changed except README files; "
          f"{counts['added']} added, all in results/robustness/phase_r/")
    table = pd.DataFrame(rows)
    write(table, GATE / f"gate_all3_batch{batch}.csv", [
        f"Gates of the 3 of 3 battery, batch {batch} (src/diagnostics/robustness_runs_consensus3.py, gate): A, B, A2 and B2 of every "
        f"run identical to {robustness_runs.REFERENCE}'s (current design) in every result table and in the placebo "
        "test's reference and B, B2 real values; D and D2 reproduce their stored runs per path in every run (the pairs "
        "and every table of the batch); every file of results/ and data/ hashed before the batch unchanged except the "
        "README files (rows: files added, all in results/robustness/phase_r/)."])
    return table


def money(m: float, s: float | None = None) -> str:
    return f"{m / 1e6:+.2f}m" + ("" if s is None or pd.isna(s) else f" ({s:.0%})")


def points(m: float, s: float | None = None) -> str:
    return f"{m * 100:+.1f}" + ("" if s is None or pd.isna(s) else f" ({s:.0%})")


def pairs_of(name: str) -> pd.DataFrame:
    if name in robustness_runs.CANDIDATES:
        return results_tables.read_table(robustness_runs.BASE_PAIRS / name / "tables" / "paired_all.csv")
    with setting(name):
        return results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")


def pair_value(t: pd.DataFrame, comparison: str, metric: str, tc: int = NET_BP) -> tuple[float, float]:
    found = t[(t["comparison"] == comparison) & (t["metric"] == metric) & (t["tc_bp"] == tc)]
    if len(found) != 1:
        raise KeyError(f"{comparison} {metric} {tc}")
    return float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])


def compact(rows: list[dict], title: str) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    shown = table.pivot_table(index=["test", "row"], columns="model", values="value", aggfunc="first", sort=False)
    shown = shown[[SHORT[m] for m in MODELS if SHORT[m] in shown.columns]]
    print(f"\n{title}")
    with pd.option_context("display.width", 250, "display.max_columns", 10, "display.max_colwidth", 40):
        print(shown.to_string())
    return table


def summary(batch: str) -> pd.DataFrame:
    batch = int(batch)
    if batch == 1:
        return summary_batch1()
    if batch == 2:
        return summary_batch2()
    if batch == 3:
        return summary_batch3()
    if batch == 4:
        return summary_batch4()
    if batch == 5:
        return summary_batch5()
    if batch == 6:
        return summary_batch6()
    raise ValueError(f"no summary for batch {batch}")


def summary_batch1() -> pd.DataFrame:
    rows = []

    def add(test: str, row: str, model: str, value: str) -> None:
        rows.append({"test": test, "row": row, "model": SHORT[model], "value": value})


    for m in MODELS:
        t = pairs_of(m)
        for comparison in ("C - A", "C - B", "C2 - A2", "C2 - B2"):
            add("base", f"{comparison} wealth", m, money(*pair_value(t, comparison, "terminal_wealth")))
        for comparison in ("C - A", "C2 - A2"):
            add("base", f"{comparison} max drawdown", m, points(*pair_value(t, comparison, "max_drawdown")))

    widths = pd.concat([results_tables.read_table(band_by_age.OUT / "band_widths.csv"),
                        results_tables.read_table(table_path(1, "band_widths"))])
    for m in MODELS:
        w = widths[(widths["variant"] == m) & (widths["strategy"] == "C") & (widths["tc_bp"] == NET_BP)]
        for delta in simulate_strategies.DELTA_MAX:
            r = w[(w["delta_max"] == delta) & (w["metric"] == "terminal_wealth")].iloc[0]
            d = w[(w["delta_max"] == delta) & (w["metric"] == "max_drawdown")].iloc[0]
            add("band widths", f"C - A at {delta * 100:g}pp: wealth; max DD", m,
                f"{money(r['mean'], r['share_above_zero'])}; {points(d['mean'])}")

    rebal = results_tables.read_table(table_path(1, "rebalancing"))
    for m in MODELS:
        t = rebal[(rebal["variant"] == m) & (rebal["rebal_freq"] == "annual")]
        for comparison in ("C - A", "C - B", "C - D", "C2 - A2", "C2 - B2", "C2 - D2"):
            add("annual rebalancing", f"{comparison} wealth", m, money(*pair_value(t, comparison, "terminal_wealth")))
        add("annual rebalancing", "C2 - A2 max drawdown", m, points(*pair_value(t, "C2 - A2", "max_drawdown")))

    settings_table = pd.concat([results_tables.read_table(TABLES / "batch1_settings.csv"),
                                results_tables.read_table(table_path(1, "settings"))])
    for m in MODELS:
        t = settings_table[(settings_table["variant"] == m) & (settings_table["tc_bp"] == NET_BP)]
        for label, _ in robustness_runs.SETTING_POINTS[1:]:
            s = t[t["setting"] == label]
            add("settings", f"{label}: C - A; C - B; C - D", m, "; ".join(
                money(*pair_value(s, c, "terminal_wealth")) for c in ("C - A", "C - B", "C - D")))

    for m in MODELS:
        t = pairs_of(m)
        for tc in results_tables.TC_BP:
            add("costs", f"{tc}bp: C - A; C2 - A2", m, f"{money(*pair_value(t, 'C - A', 'terminal_wealth', tc))}; "
                f"{money(*pair_value(t, 'C2 - A2', 'terminal_wealth', tc))}")

    for m in MODELS:
        t = pairs_of(m)
        for comparison in ("C - D", "C2 - D2"):
            add("controls", f"{comparison}: wealth; max DD; worst 12m", m, "; ".join(
                [money(*pair_value(t, comparison, "terminal_wealth")),
                 points(*pair_value(t, comparison, "max_drawdown")),
                 points(*pair_value(t, comparison, "worst_12m_drawdown_final20y"))]))

    profile = results_tables.read_table(table_path(1, "proportional_age_profile"))
    timing = results_tables.read_table(table_path(1, "proportional_retirement_timing"))
    paired = results_tables.read_table(table_path(1, "proportional_paired"))
    for m in MODELS:
        t = paired[paired["variant"].isin([m, "all"])]
        for comparison in ("C2 - A2", "C2 - B2", "C2 - D2"):
            add("proportional band", f"{comparison} wealth", m, money(*pair_value(t, comparison, "terminal_wealth")))
        add("proportional band", "C2 - A2 max drawdown", m, points(*pair_value(t, "C2 - A2", "max_drawdown")))
        p = profile[(profile["variant"] == m) & (profile["strategy"] == "C2")].set_index("age_band")
        add("proportional band", "C2 equity 25-44 / 45-54 / 55-67 / 62-67", m,
            " / ".join(f"{p.loc[b, 'mean_equity_share']:.1%}" for b, _, _ in AGE_BANDS))
        for comparison in ("C2 - A2", "C2 - B2"):
            r = timing[(timing["variant"] == m) & (timing["comparison"] == comparison) & (timing["tc_bp"] == NET_BP)
                       & (timing["years_to_retirement"] == "0-5") & (timing["metric"] == "worst_12m_drawdown_final20y")]
            add("proportional band", f"{comparison} worst 12m, A2's worst 0-5y", m,
                points(float(r["mean"].iloc[0]), float(r["share_above_zero"].iloc[0])))
    p = profile[(profile["variant"] == "all")].set_index(["strategy", "age_band"])
    for s in ("A2", "B2"):
        add("proportional band", f"{s} equity 25-44 / 45-54 / 55-67 / 62-67", ALL3,
            " / ".join(f"{p.loc[(s, b), 'mean_equity_share']:.1%}" for b, _, _ in AGE_BANDS))

    price = {ALL3: model_variants.ALL_THREE_PRICE, model_variants.ENSEMBLE: "scaled_ensemble_price",
             robustness_runs.REFERENCE: "jump_lambda20_price"}
    for m in MODELS:
        with setting(price[m]):
            t = results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
        for comparison in ("C - A", "C - B", "C2 - A2", "C2 - B2"):
            add("price-based labels", f"{comparison} wealth", m, money(*pair_value(t, comparison, "terminal_wealth")))
        for comparison in ("C - A", "C2 - A2"):
            add("price-based labels", f"{comparison} max drawdown", m, points(*pair_value(t, comparison, "max_drawdown")))
        units = robustness_runs.label_units(price[m])
        base_units = robustness_runs.label_units(m)
        n = len(model_variants.members(m)) if model_variants.scaled(m) else 1
        add("price-based labels", "label months changed vs total return", m,
            f"{float(((units - base_units).abs() > 0).mean()):.1%} (stressed {units.mean() / n:.0%} vs "
            f"{base_units.mean() / n:.0%})")
        add("price-based labels", "placebo rank C return; C2 return", m,
            f"{robustness_runs._placebo_rank(price[m], None, 'C', 'ann_return'):.1f}; "
            f"{robustness_runs._placebo_rank(price[m], None, 'C2', 'ann_return'):.1f}")

    v = results_tables.read_table(table_path(1, "validation")).set_index("candidate")
    for m, key in ((ALL3, "ensemble, 3 of 3 (all three stressed)"),
                   (model_variants.ENSEMBLE, "ensemble, scaled (GDDUWI 1 - s; batch1_validation.csv)"),
                   (robustness_runs.REFERENCE, "jump_lambda20 (stored)")):
        add("validation selection", "Sharpe 1990-01 to 2000-09 (rank of 24)", m,
            f"{v.loc[key, 'sharpe']:.3f} ({int(v.loc[key, 'rank_among_stored'])})")
        add("validation selection", "share stressed; switches", m,
            f"{v.loc[key, 'share_stressed']:.0%}; {int(v.loc[key, 'n_switches'])}")
    table = compact(rows, "3 of 3, batch 1 (net of 10bp; mean, share of paths above zero)")
    write(table, table_path(1, "summary"), [
        "The 3 of 3 battery, batch 1, compact summary (src/diagnostics/robustness_runs_consensus3.py, summary 1): 3 of 3, the scaled "
        "ensemble and jump_lambda20 side by side, net of 10bp unless stated; wealth in m DKK, drawdowns in points, "
        "the share of paths above zero in brackets. From all3_batch1_*.csv, band_and_age/tables/band_widths.csv, "
        "batch1_settings.csv, batch1_validation.csv and each model's paired_all.csv."])
    return table


B2_GROUPS = (("Consensus", ALL3, "run", ALL3), ("Consensus", f"{model_variants.ENSEMBLE}_narrow_atleast3", "run", ALL3),
             ("Consensus", f"{model_variants.ENSEMBLE}_wide_atleast5", "run", ALL3),
             ("Consensus", "scaled_ensemble_atleast2", "run", ALL3),
             ("Consensus", f"{model_variants.ENSEMBLE}_narrow_atleast2", "run", ALL3),
             ("scaled ensemble", model_variants.ENSEMBLE, "base", model_variants.ENSEMBLE),
             ("scaled ensemble", model_variants.WIDE_ENSEMBLE, "run", model_variants.ENSEMBLE),
             ("lambda 20", robustness_runs.REFERENCE, "base", robustness_runs.REFERENCE),
             ("lambda 20", "jump_lambda10", "run", robustness_runs.REFERENCE),
             ("lambda 20", "jump_lambda35", "run", robustness_runs.REFERENCE))
B2_LABEL = {ALL3: "base: lambda 5, 20, 50, all 3", f"{model_variants.ENSEMBLE}_narrow_atleast3": "lambda 10, 20, 35, all 3",
            f"{model_variants.ENSEMBLE}_wide_atleast5": "lambda 5, 10, 20, 50, 100, all 5",
            "scaled_ensemble_atleast2": "lambda 5, 20, 50, at least 2", f"{model_variants.ENSEMBLE}_narrow_atleast2":
            "lambda 10, 20, 35, at least 2", model_variants.ENSEMBLE: "base: scaled, lambda 5, 20, 50",
            model_variants.WIDE_ENSEMBLE: "scaled, lambda 5, 10, 20, 50, 100", robustness_runs.REFERENCE: "base: lambda 20",
            "jump_lambda10": "lambda 10", "jump_lambda35": "lambda 35"}
MODEL_OF = {"Consensus": ALL3, "scaled ensemble": model_variants.ENSEMBLE, "lambda 20": robustness_runs.REFERENCE}


def run_cells(r: pd.Series) -> dict[str, str]:
    return {"C - A wealth": money(r["C-A_wealth"], r["C-A_wealth_share"]),
            "C - B wealth": money(r["C-B_wealth"], r["C-B_wealth_share"]),
            "C - D wealth": money(r["C-D_wealth"], r["C-D_wealth_share"]),
            "C2 - A2 wealth": money(r["C2-A2_wealth"], r["C2-A2_wealth_share"]),
            "C2 - B2 wealth": money(r["C2-B2_wealth"], r["C2-B2_wealth_share"]),
            "C - A; C2 - A2 max DD": f"{points(r['C-A_maxdd'])}; {points(r['C2-A2_maxdd'])}",
            "C2 mean max DD; Sharpe": f"{r['C2_mean_max_drawdown']:.1%}; {r['C2_mean_sharpe']:.2f}",
            "placebo C; C2 return": f"{r['placebo_C_ann_return']:.1f}; {r['placebo_C2_ann_return']:.1f}"}


def print_runs(table: pd.DataFrame, title: str, test_column: str) -> None:
    rows = []
    for _, r in table.iterrows():
        cells = run_cells(r)
        if "labels_stressed_share" in r and pd.notna(r["labels_stressed_share"]):
            cells["stressed; mean spell; changed"] = (f"{r['labels_stressed_share']:.0%}; "
                                                      f"{r['labels_mean_spell_months']:.1f}m; {r['labels_changed_share']:.1%}")
        for k, v in cells.items():
            rows.append({"test": r[test_column], "row": k, "model": r["model"], "value": v})
    shown = pd.DataFrame(rows).pivot_table(index="row", columns=["model", "test"], values="value", aggfunc="first",
                                           sort=False)
    print(f"\n{title}")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30):
        for model in MODELS:
            if SHORT[model] in shown.columns.get_level_values(0):
                print(shown[SHORT[model]].to_string())


def summary_batch2() -> pd.DataFrame:
    rows = []
    for model, name, kind, reference in B2_GROUPS:
        row = robustness_runs.base_row(name) if kind == "base" else robustness_runs.run_row(name, None, name)
        rows.append({"model": SHORT[MODEL_OF[model]], "composition": B2_LABEL[name], **row,
                     **robustness_runs.label_row(name, reference)})
    table = pd.DataFrame(rows)
    write(table, table_path(2, "summary"), robustness_runs.SUMMARY_NOTES + [
        "The 3 of 3 battery, batch 2: the composition of the ensemble read as a binary label (from the existing fits: "
        "lambda 10 and 35 of the robustness runs, lambda 100 its member fit), against the base 3 of 3 (lambda 5, 20, 50): "
        "all of lambda 10, 20 and 35 stressed, all five of lambda 5, 10, 20, 50 and 100, and at least 2 of 3 of either "
        "triple for comparison (lambda 5, 20, 50: scaled_ensemble_atleast2, the robustness runs). The scaled ensemble and "
        "jump_lambda20 with their analogous tests (the wider scaled ensemble; lambda 10 and 35, batch 3).",
        "labels_*: over the label months 2000-09 to 2026-07, mean spell, switches per year, stressed share, and the "
        "share of months whose label differs from labels_changed_vs (the model's base)."])
    print_runs(table, "3 of 3, batch 2 (net of 10bp): compositions, with the other models' analogous tests", "composition")
    return table


def summary_batch3() -> pd.DataFrame:
    rows = []
    for name in MODELS:
        for version in ("current", "risk_a", "risk_b"):
            case = None if version == "current" else version
            if case is None and name != ALL3:
                row = robustness_runs.base_row(name)
                pairs = robustness_runs._pairs_of(name, None)
            else:
                row = robustness_runs.run_row(name, case, name)
                with setting(name, case):
                    pairs = results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
            pairs = pairs[pairs["tc_bp"] == NET_BP].set_index(["comparison", "metric"])
            for comparison in ("B - A", "D - A"):
                for metric, key in (("terminal_wealth", "wealth"), ("max_drawdown", "maxdd")):
                    found = pairs.loc[(comparison, metric)]
                    k = f"{comparison.replace(' - ', '-')}_{key}"
                    row[k], row[f"{k}_share"] = float(found["mean"]), float(found["share_above_zero"])
            with setting(name, case):
                timing = results_tables.read_table(model_variants.subdir("tables") / "timing_decomposition.csv")
                runs = pd.read_parquet(simulate_strategies.output_paths()[0], columns=[
                    "strategy", "delta_max", "rebal_freq", "split", "hedge", "alternatives", "share_capped"])
            found = timing[(timing["strategy"] == "C") & (timing["component"] == "timing") & (timing["tc_bp"] == NET_BP)
                           & (timing["metric"] == "terminal_wealth")]
            row["C_timing_wealth"] = float(found["mean"].iloc[0])
            row["C_timing_wealth_share"] = float(found["share_above_zero"].iloc[0])
            keep = (runs["strategy"] == "C") & (runs["delta_max"] == BASE["delta_max"])
            for col in ("rebal_freq", "split", "hedge", "alternatives"):
                keep &= runs[col] == BASE[col]
            row["C_share_capped"] = float(runs.loc[keep, "share_capped"].mean())
            rows.append({"model": SHORT[name], "mechanics": version, **row})
    table = pd.DataFrame(rows)
    write(table, table_path(3, "summary"), robustness_runs.SUMMARY_NOTES + [
        "The 3 of 3 battery, batch 3: the risk-bucket tilt, versions "
        "risk_a (delta_max the change of the whole risk bucket) and risk_b (delta_max the change of tradable equities, "
        "high yield and EM debt proportionally on top), against the current mechanics, for 3 of 3 (cases "
        "risk_{a,b}_atleast3), the scaled ensemble and jump_lambda20. B, C and D change; A and the "
        "private investor do not (a gate), so the C2 columns equal the current mechanics'. B-A, D-A: B and D against A; "
        "C_timing_wealth: C - C_matched (timing_decomposition.csv); C_share_capped: the mean over the 5,000 paths of "
        "C's share of months with a capped tilt (runs.parquet, base grid)."])
    rows = []
    for _, r in table.iterrows():
        cells = {"C - A wealth": money(r["C-A_wealth"], r["C-A_wealth_share"]),
                 "C - B wealth": money(r["C-B_wealth"], r["C-B_wealth_share"]),
                 "C - D wealth": money(r["C-D_wealth"], r["C-D_wealth_share"]),
                 "C - A max DD": points(r["C-A_maxdd"], r["C-A_maxdd_share"]),
                 "B - A; D - A wealth": f"{money(r['B-A_wealth'])}; {money(r['D-A_wealth'])}",
                 "C timing value": money(r["C_timing_wealth"], r["C_timing_wealth_share"]),
                 "C months capped": f"{r['C_share_capped']:.1%}",
                 "placebo C return; max DD": f"{r['placebo_C_ann_return']:.1f}; {r['placebo_C_max_drawdown']:.1f}"}
        for k, v in cells.items():
            rows.append({"test": r["mechanics"], "row": k, "model": r["model"], "value": v})
    shown = pd.DataFrame(rows).pivot_table(index="row", columns=["test", "model"], values="value", aggfunc="first",
                                           sort=False)
    print("\n3 of 3, batch 3 (net of 10bp): the risk-bucket tilt")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30):
        for version in ("current", "risk_a", "risk_b"):
            print(f"[{version}]")
            print(shown[version][[SHORT[m] for m in MODELS]].to_string())
    return table


B4_VERSIONS = ("current", "cash", "bondsignal", "inflation3pct", "inflationrising", "reentry1m", "reentry3m",
               "trendstress1m", "trendstress3m")


def lambda20_decisions() -> dict[str, str]:
    lim = pd.read_csv(model_variants.LIMITATION_2022_ROOT / "tables" / "decision.csv", comment="#").set_index("base").loc[
        robustness_runs.REFERENCE]
    part3 = pd.read_csv(crash_reentry_rules.TABLES / "decision.csv", comment="#").set_index("version")
    follow = pd.read_csv(crash_reentry_rules.TABLES / "followup_decision.csv", comment="#").set_index("version")
    out = {"cash": bool(lim["cash_passes"]), "bondsignal": bool(lim["bond_signal_passes"])}
    word = lambda passes, proposed: "proposed" if proposed else "passes" if passes else "fails"
    result = {v: word(out[v], out[v]) for v in out}
    for v in ("inflation3pct", "inflationrising", "reentry1m", "reentry3m"):
        result[v] = word(bool(part3.loc[v, "passes"]), bool(part3.loc[v, "proposed"]))
    for v in ("trendstress1m", "trendstress3m"):
        result[v] = word(bool(follow.loc[v, "passes"]), bool(follow.loc[v, "proposed"]))
    return result


def summary_batch4() -> pd.DataFrame:
    decisions = {ALL3: results_tables.read_table(table_path(4, "decision")).set_index("version"),
                 model_variants.ENSEMBLE: results_tables.read_table(TABLES / "batch5_decision.csv").set_index("version")}
    word = lambda d, v: "proposed" if d.loc[v, "proposed"] else "passes" if d.loc[v, "passes"] else "fails"
    l20 = lambda20_decisions()
    rows = []
    for name in MODELS:
        for version in B4_VERSIONS:
            if version == "current":
                row = robustness_runs.run_row(ALL3, None, ALL3) if name == ALL3 else robustness_runs.base_row(name)
                decision = "base"
            elif name == robustness_runs.REFERENCE:
                row = robustness_runs.run_row(f"{name}_{version}", "design_tests", f"{name}_{version}")
                decision = l20[version]
            else:
                stem = model_variants.ALL_THREE_FORMER if name == ALL3 else name
                row = robustness_runs.run_row(f"{stem}_{version}", None, f"{stem}_{version}")
                decision = word(decisions[name], version)
            rows.append({"model": SHORT[name], "version": version, "decision": decision, **row})
    table = pd.DataFrame(rows)
    write(table, table_path(4, "summary"), robustness_runs.SUMMARY_NOTES + [
        "The 3 of 3 battery, batch 4: the 2022 fixes and the Part 3 ideas on 3 of 3 (The design tests on "
        "the ensemble at 3 of 3), the scaled ensemble and jump_lambda20 (in the current design, "
        "the robustness runs, case design_tests), with each version's decision, taken on the training-period checks and the "
        "walk-forward before any 2000-2026 result (jump_lambda20: Fast crashes "
        "and inflationary stress, with the follow-ups)."])
    cells = []
    for _, r in table.iterrows():
        values = {"decision": r["decision"], **run_cells(r)}
        for k, v in values.items():
            cells.append({"test": r["version"], "row": k, "model": r["model"], "value": v})
    shown = pd.DataFrame(cells).pivot_table(index="row", columns=["test", "model"], values="value", aggfunc="first",
                                            sort=False)
    print("\n3 of 3, batch 4 (net of 10bp): the design tests, 2000-2026, with the decision taken before")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30):
        for version in B4_VERSIONS:
            print(f"[{version}]")
            print(shown[version][[SHORT[m] for m in MODELS]].to_string())
    freq = pd.concat([results_tables.read_table(table_path(4, "frequency")), results_tables.read_table(TABLES / "batch6_frequency.csv")])
    freq = freq[freq["costs"] == "net"].drop_duplicates("strategy")
    out = []
    for name in MODELS:
        for frequency in robustness_runs.FREQUENCIES:
            r = freq[freq["strategy"] == f"C2 {frequency} {name}"].iloc[0]
            out.append({"test": frequency, "row": "C2: return; Sharpe; max DD (daily)", "model": SHORT[name],
                        "value": f"{r['ann_return']:.1%}; {r['sharpe']:.2f}; {r['max_drawdown_daily']:.1%}"})
            out.append({"test": frequency, "row": "C2: switches a year; 2020; 2022", "model": SHORT[name],
                        "value": f"{r['switches_per_year']:.1f}; {r['return_2020']:+.1%}; {r['return_2022']:+.1%}"})
    shown = pd.DataFrame(out).pivot_table(index=["test", "row"], columns="model", values="value", aggfunc="first",
                                          sort=False)[[SHORT[m] for m in MODELS]]
    print("\nDecision frequency, the private investor on the historical path, 2001-01 to 2026-08, net of 10bp")
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(shown.to_string())
    refs = freq[freq["strategy"].isin(["A2", "B2", "D2"])].set_index("strategy")
    print("References: " + "; ".join(f"{s} {refs.loc[s, 'ann_return']:.1%}, {refs.loc[s, 'sharpe']:.2f}, "
                                      f"{refs.loc[s, 'max_drawdown_daily']:.1%}" for s in ("A2", "B2", "D2")))
    return table


def b4_run(name: str, version: str) -> tuple[str, str | None]:
    if version == "current":
        return name, None
    if name == ALL3:
        return DESIGN_VERSIONS[version], None
    return f"{name}_{version}", "design_tests" if name == robustness_runs.REFERENCE else None


def _c_paths_job(job: tuple[str, str | None]) -> tuple[tuple[str, str | None], dict[str, pd.Series]]:
    name, case = job
    out = {}
    with setting(name, case):
        runs = pd.read_parquet(simulate_strategies.output_paths()[0])
        ctx = simulate_strategies.setup(runs["path_id"].nunique())
        states = robustness_runs.base_states(ctx)
        every = simulate_strategies.REBALANCING[BASE["rebal_freq"]]
        glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
        hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                            ctx["rates"], glidepath.columns)
        private_hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        stored = {"C": runs, "C2": pd.read_parquet(simulate_two_asset.output_path())}
        for strategy in ("C", "C2"):
            delta = results_tables.DELTA_OF[strategy]
            if strategy == "C2":
                h, table, grid = private_hist, simulate_two_asset.state_weights(e2, ctx["ages"], delta), simulate_two_asset.PRIVATE_GRID
            else:
                h, table = hist, portfolio.tilt_state_weights(glidepath, ctx["ages"], delta)
                grid = {k: BASE[k] for k in ("split", "hedge", "alternatives")}
            sim = portfolio.simulate_paths(h, ctx["indices"], table["weights"], states["C"], ctx["contributions"],
                                           rebalance_every=every, **portfolio.tax_inputs(ctx))
            achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
            gross = results_tables.path_table(sim, achieved, capped, ctx, 0)
            s = stored[strategy]
            keep = (s["strategy"] == strategy) & (s["rebal_freq"] == BASE["rebal_freq"]) & (s["delta_max"] == delta)
            for col, value in grid.items():
                keep &= s[col] == value
            rows = s[keep].set_index("path_id").sort_index().rename(columns={"sharpe_gross": "sharpe"})
            if len(rows) == 0 or not rows.index.equals(gross.index):
                raise AssertionError(f"gate: path ids of {name} {strategy} differ from the stored runs")
            for metric in results_tables.STORED_METRICS:
                np.testing.assert_allclose(gross[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                           err_msg=f"gate: {name} {strategy} {metric} differs from its runs")
            out[strategy] = results_tables.path_table(sim, achieved, capped, ctx, NET_BP)["terminal_wealth"]
    print(f"  {name}{'' if case is None else f' ({case})'}: C, C2 replayed")
    return job, out


def against_base() -> pd.DataFrame:
    summary = results_tables.read_table(table_path(4, "summary"))
    jobs = [b4_run(name, version) for name in MODELS for version in B4_VERSIONS]
    with ProcessPoolExecutor(model_variants.workers(6)) as pool:
        paths = dict(pool.map(_c_paths_job, jobs))
    rows = []
    for name in MODELS:
        base = paths[b4_run(name, "current")]
        for version in B4_VERSIONS[1:]:
            mine = paths[b4_run(name, version)]
            r = summary[(summary["model"] == SHORT[name]) & (summary["version"] == version)].iloc[0]
            b = summary[(summary["model"] == SHORT[name]) & (summary["version"] == "current")].iloc[0]
            for strategy, col in (("C", "C-A_wealth"), ("C2", "C2-A2_wealth")):
                stats = results_tables.paired(mine[strategy] - base[strategy])
                if not np.isclose(stats["mean"], r[col] - b[col], rtol=1e-8, atol=1e-2):
                    raise AssertionError(f"gate: {name} {version} {strategy} - base differs from the stored means")
                rows.append({"model": SHORT[name], "version": version, "comparison": f"{strategy} - {strategy} base",
                             "tc_bp": NET_BP, "metric": "terminal_wealth", **stats})
    table = pd.DataFrame(rows)
    write(table, table_path(4, "against_base"), [
        "The 3 of 3 battery, batch 4: each design-test version against its model's base rule (bonds, monthly), "
        "version - base per path: C (5pp) and C2 (the 100pp band, free switching) terminal wealth, net of 10bp, "
        "monthly rebalancing, base split, hedge and alternatives, on the 5,000 simulated paths, for 3 of 3, the scaled "
        "ensemble and jump_lambda20 (the runs of all3_batch4_summary.csv).",
        "Replayed from the stored paths, no new simulation. Gates: C and C2 of every run reproduce their stored gross "
        "runs per path; the mean of version - base equals the difference of the stored means against A (A2).",
        results_tables.COST_NOTE, results_tables.PAIRED_NOTE])
    return table


def summary_batch5() -> pd.DataFrame:
    from src import placebo_reorderings
    figure_rows = results_tables.read_table(table_path(5, "figure")).set_index("period")
    rows, cells = [], []
    for name in MODELS:
        with setting(name):
            path = model_variants.labels_path()
            frame = pd.read_csv(path, index_col="Date", parse_dates=True)
            derisked = (frame["stressed_share"] > 0.5) if model_variants.scaled() else frame["label"] == 1
        for period, lo, hi in (("training", "1970-01", "2000-09"), ("analysis", "2000-10", "2026-08")):
            x = derisked.loc[pd.Period(lo, "M").start_time:pd.Period(hi, "M").start_time].astype(int).to_numpy()
            kinds, lengths = placebo_reorderings.spells(x)
            row = {"model": SHORT[name], "period": period, "share_months_derisked": x.mean(),
                   "n_derisked_spells": int((kinds == 1).sum()), "mean_derisked_spell_months": float(lengths[kinds == 1].mean())}
            rows.append(row)
            cells.append({"test": period, "row": "months de-risked; spells; mean spell", "model": SHORT[name],
                          "value": f"{row['share_months_derisked']:.0%}; {row['n_derisked_spells']}; "
                                   f"{row['mean_derisked_spell_months']:.1f}m"})
    for period in ("training", "analysis"):
        f = figure_rows.loc[period]
        cells.append({"test": period, "row": "days with 0 / 1 / 2 / 3 members stressed", "model": SHORT[ALL3],
                      "value": " / ".join(f"{f[f'share_days_{k}_stressed']:.0%}" for k in range(4))})
    table = pd.DataFrame(rows)
    if not np.allclose(table[table["model"] == SHORT[ALL3]]["share_months_derisked"].to_numpy(),
                       figure_rows["share_months_stressed"].to_numpy()):
        raise AssertionError("gate: the 3 of 3 label's stressed months differ from all3_batch5_figure.csv")
    write(table, table_path(5, "summary"), [
        "The 3 of 3 battery, batch 5: the periods of the regime figure (training 1970-01 to 2000-09, analysis 2000-10 to "
        "2026-08) for the three models: the share of label months de-risked (3 of 3, jump_lambda20: stressed; the "
        "scaled ensemble: 2 or 3 of 3 members stressed), the number of de-risked spells and their mean length."])
    compact(cells, "3 of 3, batch 5: the regime figure's periods (label months)")
    return table


B6_PAIRS = (("C - A", "terminal_wealth"), ("C - A", "max_drawdown"), ("C - B", "terminal_wealth"),
            ("C - B", "max_drawdown"), ("C2 - A2", "terminal_wealth"), ("C2 - A2", "max_drawdown"),
            ("C2 - B2", "terminal_wealth"), ("C2 - B2", "max_drawdown"))


def summary_batch6() -> pd.DataFrame:
    models = {"macro 3 of 3": {"1970": model_variants.MACRO_ALL_THREE[0], "1963": model_variants.MACRO_ALL_THREE[1]},
              "returns 3 of 3": {"1970": ALL3, "1963": f"{model_variants.ALL_THREE_FORMER}_training1963"}}
    rows, cells = [], []
    for model, starts in models.items():
        for start, name in starts.items():
            with setting(name):
                t = results_tables.read_table(model_variants.subdir("tables") / "paired_all.csv")
            row = {"model": model, "training_start": start, "variant": name, **robustness_runs.label_row(
                name, starts["1970"] if start == "1963" else name)}
            for comparison, metric in B6_PAIRS:
                mean, share = pair_value(t, comparison, metric)
                key = f"{comparison.replace(' - ', '-')}_{'wealth' if metric == 'terminal_wealth' else 'maxdd'}"
                row[key], row[f"{key}_share"] = mean, share
                cells.append({"test": start, "row": f"{comparison} {'wealth' if metric == 'terminal_wealth' else 'max DD'}",
                              "model": model, "value": (money if metric == "terminal_wealth" else points)(mean, share)})
            for strategy in ("C", "C2"):
                row[f"placebo_{strategy}_ann_return"] = robustness_runs._placebo_rank(name, None, strategy, "ann_return")
            cells.append({"test": start, "row": "stressed share; mean spell", "model": model,
                          "value": f"{row['labels_stressed_share']:.0%}; {row['labels_mean_spell_months']:.1f}m"})
            cells.append({"test": start, "row": "placebo C; C2 return", "model": model,
                          "value": f"{row['placebo_C_ann_return']:.1f}; {row['placebo_C2_ann_return']:.1f}"})
            rows.append(row)
    scaled = results_tables.read_table(model_variants.subdir("tables", model_variants.MACRO_ENSEMBLE) / "paired.csv")
    private = results_tables.read_table(model_variants.subdir("tables", model_variants.MACRO_ENSEMBLE) / "private_investor.csv")
    for comparison, metric in B6_PAIRS:
        if comparison in ("C - A", "C - B"):
            found = scaled[(scaled["comparison"] == comparison) & (scaled["metric"] == metric) & (scaled["tc_bp"] == NET_BP)]
            mean, share = float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])
        elif comparison == "C2 - A2":
            found = private[(private["section"] == "paired") & (private["item"] == comparison)
                            & (private["metric"] == metric) & (private["tc_bp"] == NET_BP)].set_index("statistic")["value"]
            mean, share = float(found["mean"]), float(found["share_above_zero"])
        else:
            continue
        cells.append({"test": "1970", "row": f"{comparison} {'wealth' if metric == 'terminal_wealth' else 'max DD'}",
                      "model": "macro scaled (stored)", "value": (money if metric == "terminal_wealth" else points)(mean, share)})
    table = pd.DataFrame(rows)
    write(table, TABLES / "all3_macro_summary.csv", [
        "The macro ensemble at 3 of 3 (src/diagnostics/robustness_runs_consensus3.py, summary 6): stressed when jump_macro_lambda5, "
        "jump_macro_lambda20 and jump_macro_lambda50 all are, from the stored member fits at the 1970 and 1963 training starts "
        "(the macro ensemble's labels files there), binary tilt, current design, simulated paths (5,000, seed 20261001), "
        "historical placebo; next to the returns-only 3 of 3 at the same starts (1963: the robustness runs). Net of 10bp; "
        "mean paired difference and share of paths above zero; max drawdown differences positive when shallower.",
        "labels_*: over the label months 2000-09 to 2026-07; labels_changed_vs the same model at 1970 (for 1963)."])
    shown = pd.DataFrame(cells).pivot_table(index="row", columns=["test", "model"], values="value", aggfunc="first",
                                            sort=False)
    print("\nThe macro ensemble at 3 of 3 against the returns-only 3 of 3 (net of 10bp)")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30):
        for start in ("1970", "1963"):
            print(f"[training from {start}]")
            print(shown[start].to_string())
    return table


def promote() -> list[Path]:
    import json
    from src import regime

    count = daily_count()
    stored = pd.read_csv(model_variants.labels_path(ALL3), index_col="Date", parse_dates=True)
    daily = pd.DataFrame({"label": (count >= model_variants.threshold(ALL3)).astype(int), "members_stressed": count})
    daily.index.name = "Date"
    month_end = regime.monthly_labels(daily)
    if not (month_end.reindex(stored.index)["members_stressed"].astype(int).equals(stored["members_stressed"].astype(int))
            and month_end.reindex(stored.index)["label"].astype(int).equals(stored["label"].astype(int))):
        raise AssertionError("gate: the members' daily labels at month end differ from the stored 3 of 3 labels")
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(ALL3)}.yaml")
    split = pd.Period(spec.training_end, "M").start_time
    labels = stored["label"].astype(int)
    summary = {"variant": ALL3, "former_name": ", ".join(model_variants.tagged_names(ALL3)[1:]), "label_spec": model_variants.label_spec(ALL3),
               "rule": model_variants.rule(ALL3), "members": list(model_variants.counted(ALL3)),
               "threshold": model_variants.threshold(ALL3), "tilt": "binary", "spec": spec.name,
               "training_start": model_variants.training_start(ALL3), "training_end": spec.training_end,
               "lambda": None, "fitted": "no new fit: the members' stored fits (results/variants/<member>/model/)",
               "properties": {"training": regime.persistence(labels[labels.index <= split]),
                              "analysis": regime.persistence(labels[labels.index > split])}}
    paths = [model_variants.subdir("labels", ALL3) / "labels_daily.csv", model_variants.subdir("model", ALL3) / "fit_summary.json"]
    daily.to_csv(paths[0])
    paths[1].parent.mkdir(parents=True, exist_ok=True)
    paths[1].write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for path in paths:
        print(path.relative_to(model_variants.ROOT).as_posix())
    return paths


COMMANDS = {"hashes": hashes, "validation": validation, "labels": labels, "run": run, "settings": settings,
            "annual": annual, "bands": bands, "proportional": proportional, "checks": checks, "frequency": frequency,
            "figure": lambda: (figure(), figure_table()), "gate": gate, "summary": summary, "promote": promote,
            "against_base": against_base}


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: python -m src.diagnostics.robustness_runs_consensus3 {{{','.join(COMMANDS)}}} [args]")
    start = time.perf_counter()
    COMMANDS[argv[0]](*argv[1:])
    print(f"{argv[0]} in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
