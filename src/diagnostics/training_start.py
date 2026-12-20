"""Regime labels with training from 1963 against training from 1970: share of labels that change.
"""

from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src import portfolio, regime, shu_monthly_lambda, model_variants
from src.diagnostics import crash_reentry_rules, bond_signal_2022 as lim

NEW, OLD = model_variants.SENSITIVITY_TRAINING_START, model_variants.DEFAULT_TRAINING_START
LABEL_MONTHS = (shu_monthly_lambda.MONTHLY_START, shu_monthly_lambda.MONTHLY_END)
COMMON_TRAINING = ("1970-01", "2000-09")
TABLES = model_variants.DIAGNOSTICS_ROOT / "training_start" / "tables"
PHASE_FILES = shu_monthly_lambda.PHASE_FILES
PLACEBO_KEYS = shu_monthly_lambda.PLACEBO_KEYS


def monthly(name: str, start: str) -> pd.Series:
    path = model_variants.subdir("labels", name, start) / "labels_monthly.csv"
    if model_variants.scaled(name):
        n = len(model_variants.members(name))
        return (n * pd.read_csv(path, index_col="Date", parse_dates=True)["stressed_share"]).round().astype(int)
    return portfolio.load_labels(path).astype(int)


def window(labels: pd.Series, first: str, last: str) -> pd.Series:
    out = labels.loc[pd.Period(first, "M").start_time:pd.Period(last, "M").start_time]
    if len(out) != (pd.Period(last, "M") - pd.Period(first, "M")).n + 1:
        raise ValueError(f"labels missing in {first} to {last}")
    return out


def labels() -> pd.DataFrame:
    rows = []
    for name in model_variants.TRAINING_START_VARIANTS:
        new, old = monthly(name, NEW), monthly(name, OLD)
        a_new, a_old = window(new, *LABEL_MONTHS), window(old, *LABEL_MONTHS)
        t_new, t_old = window(new, *COMMON_TRAINING), window(old, *COMMON_TRAINING)
        row = {"variant": name, "n_months": len(a_new), "changed_2000_2026": float((a_new != a_old).mean()),
               "n_changed_2000_2026": int((a_new != a_old).sum()),
               "changed_training_1970_2000": float((t_new != t_old).mean())}
        for tag, a in (("1963", a_new), ("1970", a_old)):
            stats = shu_monthly_lambda.spell_stats(a)
            row[f"mean_spell_months_{tag}"] = stats["mean_spell_months"]
            row[f"switches_per_year_{tag}"] = stats["switches_per_year"]
            row[f"stressed_share_{tag}"] = (float(a.mean() / len(model_variants.members(name))) if model_variants.scaled(name)
                                            else stats["bear_share"])
        rows.append(row)
    return pd.DataFrame(rows)


def _refit(name: str) -> tuple[str, pd.DataFrame]:
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml", OLD)
    features, equity = regime.load_inputs(spec)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return name, regime.run_spec(spec, features, equity, jump_penalty=model_variants.jump_penalty(name)).labels_daily


def refit1970() -> pd.DataFrame:
    names = list(model_variants.REGIME_VARIANTS)
    with ProcessPoolExecutor(model_variants.workers(len(names))) as pool:
        fits = dict(pool.map(_refit, names))
    rows = []
    for name in names:
        stored = pd.read_csv(model_variants.subdir("labels", name, OLD) / "labels_daily.csv", parse_dates=["Date"],
                             index_col="Date")["label"].astype(int)
        daily = fits[name]["label"].astype(int)
        if not daily.index.equals(stored.index):
            raise ValueError(f"{name}: the refit has other dates than the stored labels")
        new_m, old_m = regime.monthly_labels(fits[name])["label"].astype(int), monthly(name, OLD)
        rows.append({"variant": name, "changed_days": float((daily != stored).mean()),
                     "n_changed_days": int((daily != stored).sum()),
                     "changed_months_all": float((new_m != old_m.reindex(new_m.index)).mean()),
                     "changed_months_2000_2026": float((window(new_m, *LABEL_MONTHS) != window(old_m, *LABEL_MONTHS)).mean()),
                     "changed_months_training": float((window(new_m, *COMMON_TRAINING) != window(old_m, *COMMON_TRAINING)).mean())})
    return pd.DataFrame(rows)


def _same(name: str, kind: str, file: str) -> int:
    paths = [model_variants.subdir(kind, name, s, design=model_variants.design(name, NEW)) for s in (NEW, OLD)]
    paths = [p / file for p in paths]
    if not paths[1].exists():
        print(f"  {name}: {kind}/{file} not in the {OLD} version, not compared")
        return 0
    if file.endswith(".parquet"):
        tables = [pd.read_parquet(p) for p in paths]
        if file == "sample_paths.parquet":
            tables = [t.drop(columns=list(crash_reentry_rules.LABEL_COLUMNS)) for t in tables]
        tables = [t.assign(**{c: t[c].astype(str) for c in t.select_dtypes("category")}) for t in tables]
    else:
        tables = [pd.read_csv(p, comment="#", dtype=str) for p in paths]
    mine, theirs = (lim._unchanged_rows(t) for t in tables)
    if len(mine) == 0 or not mine.equals(theirs):
        raise AssertionError(f"gate: A, B, A2 or B2 in {name}/{kind}/{file} differ between {NEW} and {OLD}")
    return len(mine)


def gate() -> pd.DataFrame:
    rows = []
    for name in model_variants.TRAINING_START_VARIANTS:
        n = sum(_same(name, kind, f) for kind, files in PHASE_FILES.items() for f in files)
        placebos = [pd.read_csv(model_variants.subdir("placebo", name, s, design=model_variants.design(name, NEW)) / "placebo.csv",
                                comment="#") for s in (NEW, OLD)]
        versions = sorted(set(placebos[0]["version"]) & set(placebos[1]["version"]))
        placebos = [t[t["version"].isin(versions)].sort_values(PLACEBO_KEYS).reset_index(drop=True) for t in placebos]
        refs = [t[PLACEBO_KEYS + ["reference_value"]] for t in placebos]
        real = [t.loc[t["strategy"].isin(["B", "B2"]), PLACEBO_KEYS + ["real"]].reset_index(drop=True) for t in placebos]
        if not (refs[0].equals(refs[1]) and real[0].equals(real[1])):
            raise AssertionError(f"gate: A, B, A2 or B2 in {name}'s placebo test differ between {NEW} and {OLD}")
        compared = sum((model_variants.subdir(k, name, OLD, design=model_variants.design(name, NEW)) / f).exists()
                       for k, fs in PHASE_FILES.items() for f in fs)
        rows.append({"variant": name, "files": compared, "rows": n,
                     "placebo_versions_compared": ", ".join(versions)})
        print(f"{name}: A, B, A2 and B2 identical at {NEW} and {OLD} in {rows[-1]['files']} files ({n:,} rows) and "
              f"in the placebo test's real and reference values ({rows[-1]['placebo_versions_compared']})")


    files = {**PHASE_FILES, "placebo": ("placebo.csv", "placebo_draws.csv")}
    active = model_variants.training_start_setting()
    checks = [(model_variants.ENSEMBLE, NEW), (model_variants.MACRO_ENSEMBLE, NEW), (model_variants.MACRO_ENSEMBLE, OLD)]
    try:
        for name, start in checks:
            model_variants.use_training_start(start)
            present = {k: tuple(f for f in fs if (model_variants.subdir(k, model_variants.base(name)) / f).exists())
                       for k, fs in files.items()}
            n = sum(crash_reentry_rules._same_outcomes(name, kind, f) for kind, fs in present.items() for f in fs)
            print(f"{name}: A, B, A2 and B2 identical to {model_variants.base(name)} at {start} in "
                  f"{sum(map(len, present.values()))} files ({n:,} rows), B's placebos included")
    finally:
        model_variants.use_training_start(active)
    return pd.DataFrame(rows)


def main(command: str) -> None:
    start = time.perf_counter()
    table = {"labels": labels, "refit1970": refit1970, "gate": gate}[command]()
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / {"labels": "label_changes.csv", "refit1970": "refit_1970.csv", "gate": "gate.csv"}[command]
    table.to_csv(out, index=False, float_format="%.6f")
    print(f"{out.relative_to(model_variants.ROOT)} in {time.perf_counter() - start:.0f} s")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    commands = ("labels", "refit1970", "gate")
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: python -m src.diagnostics.training_start {{{','.join(commands)}}}")
    main(sys.argv[1])
