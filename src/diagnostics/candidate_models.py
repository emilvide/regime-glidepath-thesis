"""Side-by-side results of candidate regime models and the 1937 training start.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import results_tables, build_data, data, placebo_reorderings, portfolio, two_asset_band, simulate_strategies, simulate_two_asset, shu_monthly_lambda, model_variants
from src import volatility_control
from src.diagnostics import band_by_age, bond_signal_2022 as lim, training_start

CANDIDATES = model_variants.MAIN_CANDIDATES
CONTEXT = model_variants.CONTEXT_VARIANTS
MODELS = (*CANDIDATES, *CONTEXT)
EARLY, SENSITIVITY, DEFAULT = model_variants.EARLY_TRAINING_START, model_variants.SENSITIVITY_TRAINING_START, model_variants.DEFAULT_TRAINING_START
STARTS = (EARLY, SENSITIVITY, DEFAULT)
NET_BP = results_tables.NET_BP
LABEL_MONTHS = training_start.LABEL_MONTHS
COMMON_TRAINING = training_start.COMMON_TRAINING
SPLICE_WINDOW = ("1954-01-05", "1960-12-31")
TABLES = model_variants.DIAGNOSTICS_ROOT / "main_candidates" / "tables"
HASHES_BEFORE = TABLES / "hashes_before.csv"


HASHES_BEFORE_LAMBDA20 = TABLES / "hashes_before_lambda20.csv"

RERUN = (*CANDIDATES, "jump_lambda20")
OUT = model_variants.COMPARISON_ROOT / "tables" / "main_candidates.csv"

ADDED_ROWS = tuple(f"results/variants/jump_lambda50/placebo/{f}" for f in ("placebo.csv", "placebo_draws.csv"))
HASHED = ("results", "data")

SNAPSHOTS = {HASHES_BEFORE: ADDED_ROWS,
             HASHES_BEFORE_LAMBDA20: tuple(f.relative_to(model_variants.ROOT).as_posix() for f in (OUT, TABLES / "gate.csv"))}
SETTINGS = (model_variants.VARIANT_ENV, model_variants.TRAINING_START_ENV, model_variants.DESIGN_ENV, model_variants.SENSITIVITY_DESIGN_ENV)


class setting:

    def __init__(self, name: str, start: str = DEFAULT):
        self.name, self.start = name, start

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in SETTINGS}
        model_variants.use(self.name)
        model_variants.use_training_start(self.start)
        model_variants.use_design(model_variants.CURRENT_DESIGN)
        model_variants.use_sensitivity_design(model_variants.CURRENT_DESIGN)
        if model_variants.design(self.name) != model_variants.CURRENT_DESIGN:
            self.__exit__()
            raise ValueError(f"{self.name} has no current-design results at {self.start}")
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def has_start(name: str, start: str) -> bool:
    if start == DEFAULT:
        return True
    if name not in model_variants.CURRENT_DESIGN_STARTS.get(start, ()):
        return False
    with setting(name, start):
        return (model_variants.subdir("simulation") / "runs.parquet").exists()


def has_labels(name: str, start: str) -> bool:
    return (model_variants.subdir("labels", name, start) / "labels_monthly.csv").exists()


def write(table: pd.DataFrame, name: str, notes: list[str]) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / name
    results_tables.write_table(table, path, notes)
    print(f"{path.relative_to(model_variants.ROOT).as_posix()}: {len(table)} rows")
    return path


def splice() -> pd.DataFrame:
    spliced = data.load_training_spx_excess_return_spliced()
    both = spliced.loc[SPLICE_WINDOW[0]:SPLICE_WINDOW[1]]
    if both[["rf_dtb3", "rf_french"]].isna().any().any():
        raise ValueError("splice: a rate is missing in the window")
    stored = data.load_training_spx_total_return()["spx_tr_excess_ret"].dropna()
    rows = []
    groups = [(str(y), g) for y, g in both.groupby(both.index.year)] + [("1954-1960", both)]
    for period, g in groups:
        years = len(g) / build_data.TRADING_DAYS
        dtb3, french = g["rf_dtb3"], g["rf_french"]
        monthly = g[["rf_dtb3", "rf_french"]].groupby(g.index.to_period("M")).apply(lambda m: (1 + m).prod() - 1)
        rows.append({"period": period, "n_days": len(g),
                     "dtb3_annualised": float((1 + dtb3).prod() ** (1 / years) - 1),
                     "french_annualised": float((1 + french).prod() ** (1 / years) - 1),
                     "mean_daily_difference_bp": float((french - dtb3).mean() * 1e4),
                     "mean_abs_daily_difference_bp": float((french - dtb3).abs().mean() * 1e4),
                     "max_abs_daily_difference_bp": float((french - dtb3).abs().max() * 1e4),
                     "corr_daily": float(dtb3.corr(french)),
                     "corr_monthly": float(monthly["rf_dtb3"].corr(monthly["rf_french"])) if len(monthly) > 2 else np.nan,
                     "mean_abs_monthly_difference_bp": float((monthly["rf_french"] - monthly["rf_dtb3"]).abs().mean() * 1e4),
                     "share_days_french_zero": float((french == 0).mean())})
    table = pd.DataFrame(rows)

    same = spliced.loc[stored.index, "spx_tr_excess_ret"]
    before = spliced.loc[:data.TOTAL_RETURN_EXCESS_START].iloc[:-1]
    early = data.load_training_daily_regime_features_1937()
    main = data.load_training_daily_regime_features()
    checks = {
        "excess_return_max_abs_difference_from_1954_01_05": float((same - stored).abs().max()),
        "french_rf_zero_share_1936_1953": float((before["rf_french"] == 0).mean()),
        "french_rf_annualised_1936_1953": float((1 + before["rf_french"]).prod() ** (build_data.TRADING_DAYS / len(before)) - 1),
        **{f"{c}_max_abs_difference_from_1963": float((early.loc[main.index, c] - main[c]).abs().max())
           for c in build_data.EARLY_FEATURES},
        **{f"{c}_max_abs_difference_from_1970": float((early.loc["1970":, c] - main.loc["1970":, c]).abs().max())
           for c in build_data.EARLY_FEATURES},
    }
    table = pd.concat([table, pd.DataFrame([{"period": k, "value": v} for k, v in checks.items()])], ignore_index=True)
    write(table, "risk_free_splice.csv", [
        "The risk-free rate of the 1937 training start (build_data.build_spx_excess_return_spliced): rf_french, the "
        "Fama/French daily RF (percent per day, rounded to 0.01) compounded over each interval between S&P 500 trading "
        "days, against rf_dtb3, DTB3 / 100 x days / 365 as of the previous trading day, on the days both exist in "
        "1954-01-05 to 1960-12-31; annualised: compounded over the period, per 252 days. bp: basis points per day "
        "(per month for the monthly difference).",
        "Rows after the years (period, value): the spliced excess return against training_daily_spx_total_return.csv "
        "from 1954-01-05 (the stored file has 8 decimals), RF before DTB3, and the 1937 features against "
        "training_daily_regime_features.csv (both at 8 decimals)."])
    return table


def monthly(name: str, start: str) -> pd.Series:
    return training_start.monthly(name, start)


def persistence(labels: pd.Series, name: str) -> dict:
    window = training_start.window(labels, *LABEL_MONTHS)
    stats = shu_monthly_lambda.spell_stats(window)
    stressed = window.mean() / 3 if model_variants.scaled(name) else stats["bear_share"]
    return {"mean_spell_months": stats["mean_spell_months"], "switches_per_year": stats["switches_per_year"],
            "stressed_share": float(stressed)}


def labels() -> pd.DataFrame:
    rows = []
    for name in ("scaled_ensemble", "jump_lambda5", "jump_lambda20", "jump_lambda50", "hmm_returns"):
        starts = [s for s in STARTS if has_labels(name, s)]
        found = {s: monthly(name, s) for s in starts}
        for s in starts:
            rows.append({"variant": name, "comparison": "persistence", "start": s, **persistence(found[s], name)})
        for i, a in enumerate(starts):
            for b in starts[i + 1:]:
                x, y = (training_start.window(found[s], *LABEL_MONTHS) for s in (a, b))
                tx, ty = (training_start.window(found[s], *COMMON_TRAINING) for s in (a, b))
                rows.append({"variant": name, "comparison": f"{a} vs {b}", "start": "",
                             "changed_2000_2026": float((x != y).mean()), "n_changed_2000_2026": int((x != y).sum()),
                             "changed_training_1970_2000": float((tx != ty).mean())})
    table = pd.DataFrame(rows)

    stored = pd.read_csv(training_start.TABLES / "label_changes.csv").set_index("variant")
    for _, row in table[table["comparison"] == f"{SENSITIVITY} vs {DEFAULT}"].iterrows():
        if not np.isclose(row["changed_2000_2026"], stored.loc[row["variant"], "changed_2000_2026"], atol=1e-6):
            raise AssertionError(f"gate: {row['variant']} labels changed 1963 vs 1970 differ from label_changes.csv")
    write(table, "label_changes.csv", [
        "Monthly labels at the 1937, 1963 and 1970 training starts (the ensemble: its stressed share in thirds). "
        "changed_2000_2026: share of the months 2000-09 to 2026-07 (the labels behind the allocations of 2000-10 to "
        "2026-08) whose label differs; changed_training_1970_2000: the same over 1970-01 to 2000-09 (in-sample "
        "parameters). persistence: mean spell (months), switches per year and stressed share over 2000-09 to 2026-07, "
        "as variant_comparison.csv. The 1963 against 1970 shares reproduce training_start/tables/label_changes.csv."])
    return table


def crisis() -> pd.DataFrame:
    def year_return(r: pd.Series, year: int) -> float:
        return float((1 + r[r.index.year == year]).prod() - 1)

    stored = results_tables.read_table(volatility_control.subdir("tables", model_variants.CURRENT_DESIGN) / "crisis_returns.csv")
    stored = stored.set_index(["variant", "strategy", "year"])["return"]
    rows, checked = [], 0
    for name in MODELS:
        with setting(name):
            returns = lim.historical_returns(name)
            sanity = pd.read_csv(model_variants.subdir("diagnostics") / "strategy_sanity.csv", index_col="strategy")
        for strategy in ("A", "C"):
            for year in volatility_control.strategy_sanity_years(sanity):
                if abs(year_return(returns[strategy], year) - sanity.loc[strategy, f"return_{year}"]) > 1e-6:
                    raise AssertionError(f"gate: {name} {strategy} {year} differs from strategy_sanity.csv")
        for strategy in ("A", "A2", "C", "C2"):
            for year in volatility_control.CRISIS_YEARS:
                value = year_return(returns[strategy], year)
                key = ("all" if strategy in ("A", "A2") else name, strategy, year)
                if key in stored.index:
                    if abs(stored.loc[key] - value) > 1e-9:
                        raise AssertionError(f"gate: {key} differs from the stored crisis test")
                    checked += 1
                rows.append({"variant": name, "strategy": strategy, "year": year, "return": value})
    table = pd.DataFrame(rows)
    write(table, "crisis_returns.csv", [
        "Crisis test (as src/volatility_control.py, crisis): calendar-year returns on the historical path, saver aged "
        "50 in 2000-10 (age-67 allocation from 2017-10), base parameters (C at 5pp, C2 at the 100pp band, free "
        "switching), monthly rebalancing, gross, current design.",
        f"Gates: A and C reproduce strategy_sanity.csv; {checked} values reproduce results/control/strategy_d/tables/"
        "crisis_returns.csv (A, A2 and the C, C2 of the models it has)."])
    return table


def band_weights(e2: pd.Series, ages, band: str) -> np.ndarray:
    n = portfolio.N_STATES if model_variants.scaled() else 3
    fractions = portfolio.STATE_SIGN[:n]
    if band == "free":
        weights = simulate_two_asset.state_weights(e2, ages, portfolio.PRIVATE_BAND)["weights"]
        same = two_asset_band.band_weights(e2, ages, fractions, "free")["weights"]
        if not np.array_equal(weights, same):
            raise AssertionError("gate: the free band weights differ from portfolio.private_state_weights")
        return weights
    return two_asset_band.band_weights(e2, ages, fractions, band)["weights"]


def _placebo_job(name: str) -> list[dict]:
    t0 = time.perf_counter()
    rows = []
    with setting(name):
        hist_ctx = placebo_reorderings.historical_context()
        series = bootstrap_series(hist_ctx)
        draws = placebo_reorderings.draw_placebos(hist_ctx, series)
        rule = {"destination": model_variants.destination(), "bond_signals": series.get("signal_bond"), "series": series}
        placebo_states = placebo_reorderings.signal_states("C", draws["C"], **rule)
        real_states = placebo_reorderings.signal_states("C", series["signal_c"], **rule)
        stored = results_tables.read_table(placebo_reorderings.out_path())
        contexts = {"historical": hist_ctx, "bootstrap": simulate_strategies.setup(placebo_reorderings.N_PATHS)}
        for version, ctx in contexts.items():
            hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
            every = simulate_strategies.REBALANCING[simulate_strategies.BASE["rebal_freq"]]
            indices, metrics = ctx["indices"], placebo_reorderings.METRICS[version]
            a2_weights = simulate_two_asset.state_weights(e2, ctx["ages"], portfolio.PRIVATE_BAND)["weights"]
            a2 = portfolio.simulate_paths(hist, indices, a2_weights, np.full(indices.shape, portfolio.NO_TILT),
                                          ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
            a2 = placebo_reorderings.metrics_of(a2, ctx["cibor_paths"])
            for band in two_asset_band.BANDS:
                weights = band_weights(e2, ctx["ages"], band)
                sim = portfolio.simulate_paths(hist, indices, weights, real_states[indices], ctx["contributions"],
                                               rebalance_every=every, **portfolio.tax_inputs(ctx))
                real = placebo_reorderings.metrics_of(sim, ctx["cibor_paths"])
                values = {k: np.empty(placebo_reorderings.N_PLACEBO) for k in metrics}
                for lo in range(0, placebo_reorderings.N_PLACEBO, placebo_reorderings.CHUNK):
                    chunk = placebo_states[lo:lo + placebo_reorderings.CHUNK]
                    states = chunk[:, indices].reshape(-1, indices.shape[1])
                    sim = portfolio.simulate_paths(hist, np.tile(indices, (len(chunk), 1)), weights, states,
                                                   ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
                    m = placebo_reorderings.metrics_of(sim, np.tile(ctx["cibor_paths"], (len(chunk), 1)))
                    for k in metrics:
                        values[k][lo:lo + len(chunk)] = m[k].reshape(len(chunk), len(indices)).mean(axis=1)
                for k in metrics:
                    v = values[k]
                    row = {"variant": name, "band": band, "version": version, "strategy": "C2", "reference": "A2",
                           "metric": k, "real": real[k].mean(), "reference_value": a2[k].mean(),
                           "placebo_mean": v.mean(), "placebo_p5": np.percentile(v, 5),
                           "placebo_p95": np.percentile(v, 95), "percentile_rank": placebo_reorderings.percentile_rank(real[k].mean(), v),
                           "n_placebo": len(v), "n_paths": len(indices)}
                    if band == "free":
                        found = stored[(stored["version"] == version) & (stored["strategy"] == "C2") & (stored["metric"] == k)]
                        if len(found) != 1:
                            raise AssertionError(f"gate: {name} has no stored {version} C2 placebo for {k}")
                        for col in ("real", "reference_value", "placebo_mean", "placebo_p5", "placebo_p95", "percentile_rank"):
                            if not np.isclose(row[col], found[col].iloc[0], rtol=1e-9, atol=1e-12):
                                raise AssertionError(f"gate: {name} {version} C2 {k} {col} differs from placebo.csv")
                    rows.append(row)
    print(f"  {name}: {(time.perf_counter() - t0) / 60:.1f} min")
    return rows


def bootstrap_series(hist_ctx: dict) -> dict:
    from src import bootstrap
    return bootstrap.calendar_month_series(hist_ctx["hedged"], hist_ctx["rates"], portfolio.load_labels(),
                                           **portfolio.rule_inputs())


def placebo_bands(workers: int = len(MODELS)) -> pd.DataFrame:
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        table = pd.DataFrame([r for rows in pool.map(_placebo_job, MODELS) for r in rows])
    write(table, "placebo_bands.csv", [
        "C2's placebo test under both private bands (src/two_asset_band.py; free switching: E2(a) + f x 100pp, the main "
        "case; proportional: E2(a) + f x E2(a); both capped to [0, 1]): the 1,000 C placebos of placebo.draw_placebos "
        "(the draws of each model's placebo test), base parameters, monthly rebalancing, gross. historical: 2000-10 to "
        "2026-08, saver aged 50 in 2000-10; bootstrap: the first 1,000 simulated paths, means over paths. "
        "percentile_rank: percent of placebos below real, ties counted half.",
        "Gate: under the free band every value reproduces the model's placebo/placebo.csv."])
    return table


ARCHIVE = model_variants.RESULTS_ROOT / "archive"


def file_hashes() -> dict[str, str]:
    out = {}
    for top in HASHED:
        for p in sorted((model_variants.ROOT / top).rglob("*")):
            if p.is_file() and ARCHIVE not in p.parents:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                out[p.relative_to(model_variants.ROOT).as_posix()] = h.hexdigest()
    return out


def _same_as_1970(name: str, start: str) -> tuple[int, int]:
    with setting(name, start):
        new = {k: model_variants.subdir(k) for k in (*shu_monthly_lambda.PHASE_FILES, "placebo")}
    old = {k: model_variants.subdir(k, name, DEFAULT, model_variants.CURRENT_DESIGN) for k in new}
    files = rows = 0
    for kind, names in shu_monthly_lambda.PHASE_FILES.items():
        for file in names:
            paths = [new[kind] / file, old[kind] / file]
            if not paths[1].exists():
                print(f"  {name}: {kind}/{file} not in the 1970 version, not compared")
                continue
            if file.endswith(".parquet"):
                tables = [pd.read_parquet(p) for p in paths]
                if file == "sample_paths.parquet":
                    tables = [t.drop(columns=["regime", "signal_label"]) for t in tables]
                tables = [t.assign(**{c: t[c].astype(str) for c in t.select_dtypes("category")}) for t in tables]
            else:
                tables = [pd.read_csv(p, comment="#", dtype=str) for p in paths]
            mine, theirs = (lim._unchanged_rows(t) for t in tables)
            if len(mine) == 0 or not mine.equals(theirs):
                raise AssertionError(f"gate: A, B, A2 or B2 in {name}/{kind}/{file} differ between {start} and {DEFAULT}")
            files, rows = files + 1, rows + len(mine)
    tables = [pd.read_csv(d / "placebo.csv", comment="#") for d in (new["placebo"], old["placebo"])]
    keys = shu_monthly_lambda.PLACEBO_KEYS
    tables = [t[t["version"] == "historical"].sort_values(keys).reset_index(drop=True) for t in tables]
    refs = [t[keys + ["reference_value"]] for t in tables]
    real = [t.loc[t["strategy"].isin(["B", "B2"]), keys + ["real"]].reset_index(drop=True) for t in tables]
    if not (refs[0].equals(refs[1]) and real[0].equals(real[1])):
        raise AssertionError(f"gate: A, B, A2 or B2 in {name}'s placebo test differ between {start} and {DEFAULT}")
    return files + 1, rows + len(refs[0])


def _added_rows_unchanged(path: str, before: Path) -> int:
    old = pd.read_csv(before, comment="#", dtype=str)
    new = pd.read_csv(model_variants.ROOT / path, comment="#", dtype=str)
    if set(old["version"]) != {"historical"} or "bootstrap" not in set(new["version"]):
        raise AssertionError(f"gate: {path}: expected the historical version before and the bootstrap one added")
    kept = new[new["version"] == "historical"].reset_index(drop=True)
    if not kept.equals(old):
        raise AssertionError(f"gate: {path}: the historical rows changed")
    return len(kept)


def gate(before_dir: str | None = None) -> pd.DataFrame:
    rows = []
    for name in RERUN:
        for start in (EARLY, SENSITIVITY):
            files, n = _same_as_1970(name, start)
            rows.append({"gate": "A_B_A2_B2_identical_to_1970", "subject": f"{name} {start}", "files": files, "rows": n})
            print(f"{name} {start}: A, B, A2 and B2 identical to 1970 in {files} files ({n:,} rows)")
    after = file_hashes()
    for snapshot, allowed in SNAPSHOTS.items():
        before = pd.read_csv(snapshot).set_index("path")["sha256"]
        missing = [p for p in before.index if p not in after]
        changed = [p for p in before.index if p in after and after[p] != before[p] and p not in allowed
                   and not p.endswith("README.md")]
        if missing or changed:
            raise AssertionError(f"gate: files removed {missing[:5]} or changed {changed[:5]} since {snapshot.name} "
                                 f"({len(missing)} removed, {len(changed)} changed)")
        rows.append({"gate": "existing_files_unchanged", "subject": f"results/ and data/ since {snapshot.name}",
                     "files": len(before), "rows": len([p for p in after if p not in before.index])})
        print(f"{snapshot.name}: {len(before)} files, none removed, none changed except {', '.join(allowed)} and README "
              f"files; {rows[-1]['rows']} files added")
    if before_dir is not None:
        for path in ADDED_ROWS:
            n = _added_rows_unchanged(path, Path(before_dir) / Path(path).name)
            rows.append({"gate": "historical_rows_unchanged", "subject": path, "files": 1, "rows": n})
            print(f"{path}: the {n:,} historical rows unchanged, bootstrap rows added")
    table = pd.DataFrame(rows)
    write(table, "gate.csv", [
        "Gates of the main candidates and the 1937 training start: A, B, A2 and B2 of the candidates and of "
        "jump_lambda20 at 1937 and at 1963 (current design) identical to 1970 in every result table and in the "
        "placebo test's reference and B, B2 values; every file of results/ and data/ hashed before the change "
        "(hashes_before.csv) unchanged, except jump_lambda50's placebo files, whose historical rows are unchanged, "
        "and every file hashed before jump_lambda20's runs (hashes_before_lambda20.csv) unchanged except "
        "main_candidates.csv and this file (rows: files added under existing_files_unchanged)."])
    return table


def _paired(path: Path, comparison: str, metric: str, tc: int = NET_BP, **match) -> tuple[float, float]:
    t = results_tables.read_table(path)
    keep = (t["comparison"] == comparison) & (t["metric"] == metric) & (t["tc_bp"] == tc)
    for k, v in match.items():
        keep &= t[k] == v
    found = t[keep]
    if len(found) != 1:
        raise ValueError(f"{path.name}: {len(found)} rows for {comparison} {metric} {match}")
    return float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])


def _private(path: Path, item: str, metric: str, tc: int = NET_BP) -> tuple[float, float]:
    t = results_tables.read_table(path)
    found = t[(t["section"] == "paired") & (t["item"] == item) & (t["metric"] == metric) & (t["tc_bp"] == tc)]
    stat = found.set_index("statistic")["value"]
    return float(stat["mean"]), float(stat["share_above_zero"])


PAIRED_METRICS = {"terminal_wealth": "wealth", "max_drawdown": "max drawdown", "worst_12m_drawdown_final20y": "worst 12 months"}


class Table:
    def __init__(self):
        self.rows = []

    def add(self, section: str, item: str, detail: str, statistic: str, values: dict, unit: str):
        self.rows.append({"section": section, "item": item, "detail": detail, "statistic": statistic, "unit": unit,
                          **{m: values.get(m, np.nan) for m in MODELS}})

    def pair(self, section: str, item: str, detail: str, unit: str, found: dict):
        self.add(section, item, detail, "mean", {m: v[0] for m, v in found.items()}, unit)
        self.add(section, item, detail, "share_above_zero", {m: v[1] for m, v in found.items()}, "share")


def regime_rows(t: Table) -> None:
    section = "1 Regime accuracy"
    scores = results_tables.read_table(model_variants.DIAGNOSTICS_ROOT / "regime_quality" / "scores.csv")
    scores = scores[scores["training_start"] == DEFAULT]
    f1 = {"Bear phases, Pagan–Sossounov rules": "bear_f1", "Bear phases, Lunde–Timmermann rules (20/15)": "lt_bear_f1",
          "stress episodes": "episodes_f1"}
    periods = {"training": "1970-2000", "analysis": "2000-2026"}
    for item, prefix in f1.items():
        for period, label in periods.items():
            col = f"{prefix}_{period}"
            single = {m: float(scores.loc[scores["variant"] == m, col].iloc[0]) for m in MODELS if not model_variants.scaled(m)}
            t.add(section, f"F1, {item}", f"{label}, own label", "value", single, "F1")
            for threshold in ("1 of 3", "2 of 3", "3 of 3"):
                row = scores[(scores["variant"] == model_variants.ENSEMBLE) & (scores["threshold"] == threshold)]
                t.add(section, f"F1, {item}", f"{label}, ensemble {threshold} stressed", "value",
                      {model_variants.ENSEMBLE: float(row[col].iloc[0])}, "F1")
    for col, item, unit in (("vol_r2_oos", "volatility forecast, out-of-sample R2", "R2"),
                            ("vol_qlike", "volatility forecast, QLIKE (lower is better)", "QLIKE")):
        single = {m: float(scores.loc[scores["variant"] == m, col].iloc[0]) for m in MODELS if not model_variants.scaled(m)}
        t.add(section, item, "2000-2026, own label", "value", single, unit)
        for threshold in ("1 of 3", "2 of 3", "3 of 3"):
            row = scores[(scores["variant"] == model_variants.ENSEMBLE) & (scores["threshold"] == threshold)]
            t.add(section, item, f"2000-2026, ensemble {threshold} stressed", "value", {model_variants.ENSEMBLE: float(row[col].iloc[0])}, unit)
    bench = float(scores["vol_qlike_benchmark"].dropna().iloc[0])
    t.add(section, "volatility forecast, QLIKE (lower is better)", "2000-2026, benchmark RV_m (this month's)", "value",
          {m: bench for m in MODELS}, "QLIKE")
    stored = results_tables.read_table(model_variants.COMPARISON_ROOT / "tables" / "variant_comparison.csv")
    stored = stored[stored["section"] == "labels"].set_index("metric")
    for metric, item, unit in (("mean_spell_months", "mean spell", "months"), ("switches_per_year", "switches per year", "per year"),
                               ("stressed_share", "stressed share", "share")):
        values = {}
        for m in MODELS:
            values[m] = persistence(monthly(m, DEFAULT), m)[metric]
            if not np.isclose(values[m], float(stored.loc[metric, m]), rtol=1e-9):
                raise AssertionError(f"gate: {m} {metric} differs from variant_comparison.csv")
        t.add(section, item, "2000-2026 (ensemble: its stressed share in thirds)", "value", values, unit)


def institutional_rows(t: Table) -> None:
    section = "2 Sampension's portfolio (5pp)"
    for comparison in ("C - A", "C - B", "C - D"):
        for metric, label in PAIRED_METRICS.items():
            found = {}
            for m in MODELS:
                file = "control_d.csv" if comparison == "C - D" else "paired.csv"
                found[m] = _paired(model_variants.subdir("tables", m, DEFAULT, model_variants.CURRENT_DESIGN) / file, comparison, metric)
            t.pair(section, f"{comparison}, {label}", "5pp, net of 10bp", "DKK" if metric == "terminal_wealth" else "return", found)
    found = {m: _paired(model_variants.subdir("tables", m, DEFAULT, model_variants.CURRENT_DESIGN) / "timing_decomposition.csv",
                        "C - C_matched", "terminal_wealth", strategy="C") for m in MODELS}
    t.pair(section, "timing value, wealth (C - C_matched)", "5pp, net of 10bp", "DKK", found)
    placebo_rows(t, section, "C", {m: model_variants.subdir("placebo", m, DEFAULT, model_variants.CURRENT_DESIGN) / "placebo.csv" for m in MODELS})
    widths = results_tables.read_table(band_by_age.OUT / "band_widths.csv")
    for delta in (0.10, 0.20):
        for metric, label in PAIRED_METRICS.items():
            found = {}
            for m in MODELS:
                row = widths[(widths["variant"] == m) & (widths["strategy"] == "C") & np.isclose(widths["delta_max"], delta)
                             & (widths["metric"] == metric) & (widths["tc_bp"] == NET_BP)]
                found[m] = (float(row["mean"].iloc[0]), float(row["share_above_zero"].iloc[0]))
            t.pair(section, f"C - A, {label}", f"{delta * 100:g}pp, net of 10bp", "DKK" if metric == "terminal_wealth" else "return", found)


def placebo_rows(t: Table, section: str, strategy: str, paths: dict, band: str | None = None) -> None:
    for version, metrics in placebo_reorderings.METRICS.items():
        values = {}
        for metric in metrics:
            for m, path in paths.items():
                table = results_tables.read_table(path) if band is None else path
                keep = (table["version"] == version) & (table["strategy"] == strategy) & (table["metric"] == metric)
                if band is not None:
                    keep &= (table["band"] == band) & (table["variant"] == m)
                found = table[keep]
                values[m] = float(found["percentile_rank"].iloc[0]) if len(found) == 1 else np.nan
            detail = f"{version}" + ("" if band is None else f", {band} band")
            t.add(section, f"placebo rank, {strategy} {metric}", detail, "percentile", dict(values), "percent")


def private_rows(t: Table) -> None:
    section = "3 Private investor"
    folder = two_asset_band.OUT_BANDS / "tables"
    for band in two_asset_band.BANDS:
        for comparison in ("C2 - A2", "C2 - B2", "C2 - D2"):
            for metric, label in PAIRED_METRICS.items():
                found = {m: _paired(folder / "paired.csv", comparison, metric, band=band, variant=m) for m in MODELS}
                t.pair(section, f"{comparison}, {label}", f"{band} band, net of 10bp",
                       "DKK" if metric == "terminal_wealth" else "return", found)
        found = {m: _paired(folder / "timing.csv", "C2 - C2_matched", "terminal_wealth", band=band, variant=m) for m in MODELS}
        t.pair(section, "timing value, wealth (C2 - C2_matched)", f"{band} band, net of 10bp", "DKK", found)
    bands = results_tables.read_table(TABLES / "placebo_bands.csv")
    for band in two_asset_band.BANDS:
        placebo_rows(t, section, "C2", {m: bands for m in MODELS}, band=band)
    for band in two_asset_band.BANDS:
        found = {m: _paired(folder / "retirement_timing.csv", "C2 - A2", "worst_12m_drawdown_final20y", band=band,
                            variant=m, years_to_retirement="0-5") for m in MODELS}
        t.pair(section, "C2 - A2, worst 12 months, final five years before retirement",
               f"{band} band, A2's worst 12 months 0-5 years before retirement, net of 10bp", "return", found)

    for m in MODELS:
        for metric in PAIRED_METRICS:
            mine = _paired(folder / "paired.csv", "C2 - A2", metric, band="free", variant=m)
            theirs = _private(model_variants.subdir("tables", m, DEFAULT, model_variants.CURRENT_DESIGN) / "private_investor.csv", "C2 - A2", metric)
            if not np.allclose(mine, theirs, rtol=1e-8):
                raise AssertionError(f"gate: {m} C2 - A2 {metric} differs between private_band and private_investor.csv")


def stability_rows(t: Table) -> None:
    section = "4 Stability across training starts"
    for item, file, comparison, metric, unit in (
            ("C - A, wealth", "paired.csv", "C - A", "terminal_wealth", "DKK"),
            ("C - A, max drawdown", "paired.csv", "C - A", "max_drawdown", "return"),
            ("C2 - A2, wealth", "private_investor.csv", "C2 - A2", "terminal_wealth", "DKK")):
        for start in STARTS:
            found = {}
            for m in MODELS:
                if not has_start(m, start):
                    continue
                with setting(m, start):
                    path = model_variants.subdir("tables") / file
                found[m] = _private(path, comparison, metric) if file == "private_investor.csv" else _paired(path, comparison, metric)
            t.pair(section, item, f"training from {start}, net of 10bp", unit, found)
    changes = results_tables.read_table(TABLES / "label_changes.csv")
    for a, b in ((EARLY, DEFAULT), (SENSITIVITY, DEFAULT), (EARLY, SENSITIVITY)):
        found = changes[changes["comparison"] == f"{a} vs {b}"].set_index("variant")["changed_2000_2026"]
        t.add(section, "share of monthly labels changed", f"{a} vs {b}, 2000-09 to 2026-07", "value",
              {m: float(found[m]) for m in MODELS if m in found.index}, "share")


def crisis_rows(t: Table) -> None:
    section = "5 Crises (saver aged 50 in 2000-10, gross)"
    crisis_table = results_tables.read_table(TABLES / "crisis_returns.csv")
    for strategy in ("C", "C2", "A", "A2"):
        for year in volatility_control.CRISIS_YEARS:
            rows = crisis_table[(crisis_table["strategy"] == strategy) & (crisis_table["year"] == year)].set_index("variant")
            detail = "calendar year" + (" (reference, the same for every model)" if strategy in ("A", "A2") else "")
            t.add(section, f"{strategy} return {year}", detail, "value", rows["return"].to_dict(), "return")


NOTES = [
    "The two main candidates, scaled_ensemble and jump_lambda50, with jump_lambda20 and hmm_returns for context "
    "(src/diagnostics/candidate_models.py, table), current design: the tilt's other side in government and mortgage "
    "bonds; the private investor in MSCI World and SBWGU, unhedged in DKK, with free switching (E2(a) + f x 100pp) the "
    "main case and the proportional band (E2(a) + f x E2(a)) a sensitivity. Training from 1970-01 unless the row says "
    "otherwise; 5,000 simulated paths, monthly rebalancing, net of 10bp unless the row says gross.",
    "Paired differences S - R: mean over paths and share of paths above zero; drawdown differences positive when S's "
    "drawdown is shallower; wealth in 2024 DKK. Placebo ranks: percent of the 1,000 placebos below the real value "
    "(historical: annualised return and max drawdown of 2000-10 to 2026-08; bootstrap: mean terminal wealth and worst 12 "
    "months on the first 1,000 paths). Blank: not run (hmm_returns has no current-design results at 1937 and 1963, "
    "and no 1937 fit; jump_lambda20 was run at both starts).",
    "Regime accuracy against the bear phases (Pagan–Sossounov rules; Lunde–Timmermann rules, 20/15), dated with the "
    "Pagan and Sossounov (2003) and Lunde and Timmermann (2004) rules, applied to the S&P 500 total return, "
    "1970–2026, and our stress episodes.",
    "Sources: regime_quality/scores.csv, variant_comparison.csv (persistence, a gate), each model's tables/ and "
    "placebo/, band_and_age/tables/band_widths.csv, sensitivity/private_investor_proportional_band/tables/, and "
    "main_candidates/tables/ (placebo_bands.csv, label_changes.csv, crisis_returns.csv); the 1937 and 1963 runs in "
    "sensitivity/training_1937/ and sensitivity/training_1963_current_design/.",
]


def table() -> pd.DataFrame:
    t = Table()
    for rows in (regime_rows, institutional_rows, private_rows, stability_rows, crisis_rows):
        rows(t)
    out = pd.DataFrame(t.rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(out, OUT, NOTES)
    print(f"{OUT.relative_to(model_variants.ROOT).as_posix()}: {len(out)} rows")
    print_table(out)
    return out


ALL3 = model_variants.ALL_THREE
PHASE_R_TABLES = model_variants.PHASE_R_ROOT / "tables"

ALL_THREE_SOURCES = {"band_widths": PHASE_R_TABLES / "all3_batch1_band_widths.csv",
                     "proportional": PHASE_R_TABLES / "all3_batch1_proportional_paired.csv",
                     "proportional_timing": PHASE_R_TABLES / "all3_batch1_proportional_retirement_timing.csv",
                     "timing": PHASE_R_TABLES / "batch7_timing.csv",
                     "retirement_timing": PHASE_R_TABLES / "batch7_retirement_timing.csv",
                     "placebo_bootstrap": PHASE_R_TABLES / "batch7_placebo_bootstrap.csv",
                     "stability": PHASE_R_TABLES / "batch7_stability.csv",
                     "crisis": PHASE_R_TABLES / "batch7_crisis.csv"}
ALL3_STARTS = {EARLY: "training_1937", SENSITIVITY: "training_1963", DEFAULT: "base"}


def all_three_labels(start: str) -> pd.Series:
    name = ALL3 if start == DEFAULT else f"{model_variants.ALL_THREE_FORMER}_{ALL3_STARTS[start].replace('_', '')}"
    return portfolio.load_labels(model_variants.labels_path(name)).astype(int)


def all_three_value(row: pd.Series) -> float:
    tagged = model_variants.tagged_names(ALL3)
    own = lambda kind: model_variants.subdir(kind, ALL3)
    section, item, detail, statistic = row["section"], row["item"], row["detail"], row["statistic"]
    pick = 0 if statistic == "mean" else 1
    metric = {v: k for k, v in PAIRED_METRICS.items()}.get(item.split(", ", 1)[-1]) if ", " in item else None
    if section.startswith("1 "):
        if any(f"ensemble {k} of 3 stressed" in detail for k in (1, 2, 3)):
            return np.nan
        if detail.startswith("2000-2026, benchmark"):
            return float(row[MODELS[0]])
        if item in ("mean spell", "switches per year", "stressed share"):
            key = {"mean spell": "mean_spell_months", "switches per year": "switches_per_year",
                   "stressed share": "stressed_share"}[item]
            return persistence(all_three_labels(DEFAULT), ALL3)[key]
        scores = results_tables.read_table(model_variants.DIAGNOSTICS_ROOT / "regime_quality" / "scores.csv")
        found = scores[(scores["training_start"] == DEFAULT) & (scores["variant"] == model_variants.ENSEMBLE)
                       & (scores["threshold"] == "3 of 3")]
        prefix = {"F1, Bear phases, Pagan–Sossounov rules": "bear_f1", "F1, Bear phases, Lunde–Timmermann rules (20/15)": "lt_bear_f1",
                  "F1, stress episodes": "episodes_f1"}.get(item)
        col = (f"{prefix}_{'training' if detail.startswith('1970') else 'analysis'}" if prefix else
               {"volatility forecast, out-of-sample R2": "vol_r2_oos",
                "volatility forecast, QLIKE (lower is better)": "vol_qlike"}[item])
        return float(found[col].iloc[0])
    if section.startswith("2 "):
        if item.startswith("placebo rank"):
            strategy, name = item.removeprefix("placebo rank, ").split(" ", 1)
            if detail == "historical":
                t = results_tables.read_table(own("placebo") / "placebo.csv")
                t = t[(t["version"] == "historical") & (t["strategy"] == strategy) & (t["metric"] == name)]
            else:
                t = results_tables.read_table(ALL_THREE_SOURCES["placebo_bootstrap"])
                t = t[t["variant"].isin(tagged) & (t["strategy"] == strategy) & (t["metric"] == name)]
            return float(t["percentile_rank"].iloc[0])
        if item.startswith("timing value"):
            return _paired(own("tables") / "timing_decomposition.csv", "C - C_matched", "terminal_wealth",
                           strategy="C")[pick]
        comparison = item.split(",")[0]
        if detail.startswith("5pp"):
            file = "control_d.csv" if comparison == "C - D" else "paired.csv"
            return _paired(own("tables") / file, comparison, metric)[pick]
        widths = results_tables.read_table(ALL_THREE_SOURCES["band_widths"])
        delta = float(detail.split("pp")[0]) / 100
        found = widths[widths["variant"].isin(tagged) & (widths["strategy"] == "C") & np.isclose(widths["delta_max"], delta)
                       & (widths["metric"] == metric) & (widths["tc_bp"] == NET_BP)]
        return float(found[["mean", "share_above_zero"][pick]].iloc[0])
    if section.startswith("3 "):
        band = "free" if "free band" in detail else "proportional"
        if item.startswith("placebo rank"):
            if band == "proportional":
                return np.nan
            strategy, name = item.removeprefix("placebo rank, ").split(" ", 1)
            if detail.startswith("historical"):
                t = results_tables.read_table(own("placebo") / "placebo.csv")
                t = t[(t["version"] == "historical") & (t["strategy"] == strategy) & (t["metric"] == name)]
            else:
                t = results_tables.read_table(ALL_THREE_SOURCES["placebo_bootstrap"])
                t = t[t["variant"].isin(tagged) & (t["strategy"] == strategy) & (t["metric"] == name)]
            return float(t["percentile_rank"].iloc[0])
        if item.startswith("timing value"):
            if band == "proportional":
                return np.nan
            t = results_tables.read_table(ALL_THREE_SOURCES["timing"])
            t = t[t["model"].isin(tagged) & (t["comparison"] == "C2 - C2_matched") & (t["metric"] == "terminal_wealth")]
            return float(t[["mean", "share_above_zero"][pick]].iloc[0])
        if "final five years" in item:
            path = ALL_THREE_SOURCES["retirement_timing" if band == "free" else "proportional_timing"]
            t = results_tables.read_table(path)
            t = t[t["variant"].isin(tagged) & (t["comparison"] == "C2 - A2") & (t["tc_bp"] == NET_BP)
                  & (t["metric"] == "worst_12m_drawdown_final20y") & (t["years_to_retirement"] == "0-5")]
            if "binned_by" in t.columns:
                t = t[t["binned_by"] == "A2"]
            if len(t) != 1:
                raise ValueError(f"{path.name}: {len(t)} rows for the final five years")
            return float(t[["mean", "share_above_zero"][pick]].iloc[0])
        comparison = item.split(",")[0]
        if band == "free":
            if comparison == "C2 - D2":
                return _paired(own("tables") / "control_d.csv", comparison, metric)[pick]
            return _paired(own("tables") / "paired_all.csv", comparison, metric)[pick]
        t = results_tables.read_table(ALL_THREE_SOURCES["proportional"])
        t = t[t["variant"].isin(tagged) & (t["comparison"] == comparison) & (t["metric"] == metric)
              & (t["tc_bp"] == NET_BP) & (t["band"] == "proportional")]
        return float(t[["mean", "share_above_zero"][pick]].iloc[0])
    if section.startswith("4 "):
        if item == "share of monthly labels changed":
            a, b = (s.strip() for s in detail.split(",")[0].split(" vs "))
            la, lb = (training_start.window(all_three_labels(x), *LABEL_MONTHS) for x in (a, b))
            return float((la != lb).mean())
        start = detail.removeprefix("training from ").split(",")[0]
        comparison = item.split(",")[0]
        t = results_tables.read_table(ALL_THREE_SOURCES["stability"])
        t = t[t["model"].isin(tagged) & (t["setting"] == ALL3_STARTS[start]) & (t["comparison"] == comparison)
              & (t["metric"] == metric)]
        return float(t[["mean", "share_above_zero"][pick]].iloc[0])
    if section.startswith("5 "):
        strategy, _, year = item.split(" ")
        t = results_tables.read_table(ALL_THREE_SOURCES["crisis"])
        t = t[(t["strategy"] == strategy) & (t["year"] == int(year))
              & t["variant"].isin([*tagged, "all"] if strategy in ("A", "A2") else tagged)]
        return float(t["return"].iloc[0])
    raise ValueError(f"unknown row {tuple(row[['section', 'item', 'detail', 'statistic']])}")


ALL3_NOTE = (f"Column {ALL3} (added 2026-10-08 with python -m src.diagnostics.candidate_models all3; the ensemble of "
             "lambda 5, 20 and 50 read as a binary label, stressed when all three are; consensus_3): "
             "its own tables/ and placebo/ in results/variants/consensus_3/; regime accuracy from the scaled "
             "ensemble's 3 of 3 rows of scores.csv (the same label); the band widths, the proportional band, the timing "
             "value of C2, the bootstrap placebo, the training starts (the 1937 and 1963 labels from the stored member fits) "
             "and the crises from the robustness runs tables all3_batch1_* and batch7_*. Blank: not run for it (the proportional "
             "band's timing value and placebo ranks).")


def all_three_column() -> pd.DataFrame:
    import math

    text = OUT.read_text(encoding="utf-8").splitlines(keepends=True)
    notes = [line[2:].rstrip("\n") for line in text if line.startswith("# ")]
    old = pd.read_csv(OUT, comment="#", dtype=str, keep_default_na=False)
    numbers = pd.read_csv(OUT, comment="#")
    if ALL3 in old.columns:
        raise ValueError(f"{OUT.name} already has the column {ALL3}")
    values = []
    for _, row in numbers.iterrows():
        value = all_three_value(row)
        values.append("" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.10g}")
    out = old.copy()
    out.insert(list(out.columns).index(CANDIDATES[-1]) + 1, ALL3, values)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        for note in [*notes, ALL3_NOTE]:
            f.write(f"# {note}\n")
        out.to_csv(f, index=False)
    check = pd.read_csv(OUT, comment="#", dtype=str, keep_default_na=False)
    if not check.drop(columns=ALL3).equals(old):
        raise AssertionError("gate: a column of main_candidates.csv other than the new one changed")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
        print(out[["section", "item", "detail", "statistic", CANDIDATES[0], ALL3]].to_string(index=False))
    return out


def _format(value: float, unit: str, statistic: str) -> str:
    if pd.isna(value):
        return ""
    if statistic == "share_above_zero" or unit == "share":
        return f"{value:.0%}"
    if unit == "DKK":
        return f"{value / 1e6:+.2f}m"
    if unit == "return":
        return f"{value * 100:+.1f}" + ("%" if statistic == "value" else " pts")
    if unit == "percent":
        return f"{value:.1f}"
    return f"{value:.2f}"


def print_table(out: pd.DataFrame) -> None:
    for section, group in out.groupby("section", sort=False):
        print(f"\n## {section}")
        lines = []
        for (item, detail), g in group.groupby(["item", "detail"], sort=False):
            stats = g.set_index("statistic")
            cells = []
            for m in MODELS:
                if "mean" in stats.index:
                    mean = _format(stats.loc["mean", m], stats.loc["mean", "unit"], "mean")
                    share = _format(stats.loc["share_above_zero", m], "share", "share_above_zero")
                    cells.append(f"{mean} ({share})" if mean else "")
                else:
                    row = stats.iloc[0]
                    cells.append(_format(row[m], row["unit"], row.name))
            lines.append([item, detail, *cells])
        shown = pd.DataFrame(lines, columns=["item", "detail", *MODELS])
        with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
            print(shown.to_string(index=False))


def save_hashes_before(path: str, target: str = HASHES_BEFORE.name) -> None:
    import json
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / target
    if out not in SNAPSHOTS:
        raise ValueError(f"{target} is not a snapshot of SNAPSHOTS")
    pd.DataFrame(sorted(found.items()), columns=["path", "sha256"]).to_csv(out, index=False)
    print(f"{out.relative_to(model_variants.ROOT).as_posix()}: {len(found)} files")


COMMANDS = {"splice": splice, "labels": labels, "crisis": crisis, "placebo": placebo_bands, "gate": gate, "table": table,
            "all3": all_three_column}


def main(argv: list[str]) -> None:
    if argv and argv[0] == "hashes_before":
        return save_hashes_before(*argv[1:])
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: python -m src.diagnostics.candidate_models {{{','.join(COMMANDS)}}} [args]")
    start = time.perf_counter()
    COMMANDS[argv[0]](*argv[1:])
    print(f"{argv[0]} in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
