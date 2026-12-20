"""Re-estimates every regime model on the current processed data and compares the labels with the stored ones.
"""

from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import model_variants

ARCHIVE = model_variants.RESULTS_ROOT / "archive" / "pre_refit_2026-10-15"
PRESENTATION = model_variants.ROOT / "presentation" / "2026-10-15"
OUT = model_variants.DIAGNOSTICS_ROOT / "refit" / "tables"
STALE = ("jump_lambda5", "jump_lambda20", "jump_lambda50", "jump_macro_lambda5", "jump_macro_lambda20",
         "jump_macro_lambda50", "hmm_returns", "hmm_macro")
RETURNS_ONLY = ("jump_lambda5", "jump_lambda20", "jump_lambda50")


PERIODS = {"before_1970": (None, "1969-12"), "1970_2000": ("1970-01", "2000-09"), "2000_2026": ("2000-10", "2026-08"),
           "allocation": ("2000-09", "2026-07")}
BOND_LAMBDAS = model_variants.BOND_LAMBDAS
PRICE_LABELS = model_variants.DIAGNOSTICS_ROOT / "total_return" / "price_labels_monthly.csv"


def _setting_paths(model: str, setting: str) -> dict:
    if setting in ("1970", "1963", "1937"):
        root = model_variants.subdir("labels", model, f"{setting}-01").parent
    elif setting in model_variants.WINDOW_SUFFIX.values():
        root = model_variants.results_dir(f"{model}_{setting}")
    elif setting == "bond":
        root = model_variants.bond_model_dir(float(model.removeprefix("bond_lambda")))
    elif setting == "rolling":
        root = model_variants.results_dir(model)
    else:
        raise ValueError(setting)
    return {"monthly": root / "labels" / "labels_monthly.csv", "daily": root / "labels" / "labels_daily.csv",
            "summary": root / "model" / "fit_summary.json"}


def fitted() -> list[tuple[str, str]]:
    out = [(m, s) for s in ("1970", "1963") for m in STALE]
    out += [(m, s) for s in ("1937", *model_variants.WINDOW_SUFFIX.values()) for m in RETURNS_ONLY]
    out += [(m, "price") for m in STALE]
    out += [(m, "rolling") for m in ("shu", *model_variants.SHU_VALIDATION_VARIANTS)]
    out += [(f"bond_lambda{lam:g}", "bond") for lam in BOND_LAMBDAS]
    return out


def archived(path: Path) -> Path:
    return ARCHIVE / path.relative_to(model_variants.RESULTS_ROOT)


def _monthly(path: Path, column: str = "label") -> pd.Series:
    return pd.read_csv(path, index_col="Date", parse_dates=True)[column]


def _window(series: pd.Series, first: str | None, last: str) -> pd.Series:
    lo = None if first is None else pd.Period(first, "M").start_time
    return series.loc[lo:pd.Period(last, "M").start_time]


def compare_monthly(model: str, setting: str, new: pd.Series, old: pd.Series) -> tuple[dict, list[dict]]:
    if not new.index.equals(old.index):
        raise ValueError(f"{model} ({setting}): the refitted monthly labels have other months than the archived ones")
    row, months = {"model": model, "setting": setting, "n_months": len(new),
                   "first_month": f"{new.index[0]:%Y-%m}", "last_month": f"{new.index[-1]:%Y-%m}"}, []
    for period, (first, last) in PERIODS.items():
        a, b = _window(new, first, last), _window(old, first, last)
        changed = a.index[a.to_numpy() != b.to_numpy()]
        row[f"n_{period}"] = len(a)
        row[f"changed_{period}"] = len(changed)
        row[f"months_{period}"] = " ".join(f"{d:%Y-%m}" for d in changed)
    for d in new.index[new.to_numpy() != old.to_numpy()]:
        months.append({"model": model, "setting": setting, "month": f"{d:%Y-%m}", "before": old[d], "after": new[d]})
    return row, months


def _daily(model: str, setting: str, paths: dict) -> dict:
    row = {}
    if not paths["daily"].exists():
        return {"daily_files": "none"}
    new = pd.read_csv(paths["daily"], index_col="Date", parse_dates=True)
    old = pd.read_csv(archived(paths["daily"]), index_col="Date", parse_dates=True)
    if not new.index.equals(old.index):
        raise ValueError(f"{model} ({setting}): the refitted daily labels have other dates than the archived ones")
    row["n_days"] = len(new)
    row["changed_days"] = int((new["label"].astype(int) != old["label"].astype(int)).sum())
    for column in ("distance_score", "p_stressed"):
        if column in new.columns:
            row["score"] = column
            row["max_abs_score_change"] = float(np.nanmax(np.abs(new[column].to_numpy(float) - old[column].to_numpy(float))))
    row["daily_file_identical"] = _sha(paths["daily"]) == _sha(archived(paths["daily"]))
    return row


def labels() -> pd.DataFrame:
    rows, months = [], []
    for model, setting in fitted():
        if setting == "price":
            new, old = (pd.read_csv(p, index_col="Date", parse_dates=True)[model] for p in (PRICE_LABELS, archived(PRICE_LABELS)))
            row, changed = compare_monthly(model, setting, new.astype(int), old.astype(int))
            row.update(daily_files="none", summary_identical=np.nan)
        else:
            paths = _setting_paths(model, setting)
            new, old = _monthly(paths["monthly"]).astype(int), _monthly(archived(paths["monthly"])).astype(int)
            row, changed = compare_monthly(model, setting, new, old)
            row.update(_daily(model, setting, paths))
            row["summary_identical"] = _sha(paths["summary"]) == _sha(archived(paths["summary"]))
            row["monthly_file_identical"] = _sha(paths["monthly"]) == _sha(archived(paths["monthly"]))
        rows.append(row)
        months += changed
    table = pd.DataFrame(rows)
    write(table, "label_changes.csv")
    write(pd.DataFrame(months, columns=["model", "setting", "month", "before", "after"]), "changed_months.csv")
    return table


ENSEMBLES = {"1970": (*model_variants.THRESHOLD_ENSEMBLES, model_variants.ENSEMBLE, model_variants.MACRO_ENSEMBLE, model_variants.MACRO_SCALED,
                      model_variants.MACRO_ALL_FIVE),
             "1963": (*model_variants.THRESHOLD_ENSEMBLES, model_variants.ENSEMBLE, model_variants.MACRO_ENSEMBLE, model_variants.MACRO_SCALED,
                      model_variants.MACRO_ALL_FIVE),
             "1937": (*model_variants.THRESHOLD_ENSEMBLES, model_variants.ENSEMBLE)}
PHASE_R_ENSEMBLES = (*(f"{m}_{s}" for m in (model_variants.ALL_FIVE, model_variants.BOTH_5_50) for s in ("price", "rolling30y", "frozen")),
                     model_variants.ALL_THREE_PRICE, *model_variants.ALL_THREE_STABILITY,
                     *(f"{model_variants.ENSEMBLE}_{s}" for s in ("price", "rolling30y", "frozen")), *model_variants.MACRO_ALL_THREE)


def ensemble_units(path: Path, name: str) -> pd.Series:
    if model_variants.scaled(name):
        return (len(model_variants.members(name)) * _monthly(path, "stressed_share")).round().astype(int)
    return _monthly(path).astype(int)


def ensembles() -> pd.DataFrame:
    rows, months = [], []
    jobs = [(n, s, model_variants.subdir("labels", n, f"{s}-01") / "labels_monthly.csv") for s, ns in ENSEMBLES.items() for n in ns]
    jobs += [(n, "phase_r", model_variants.results_dir(n) / "labels" / "labels_monthly.csv") for n in PHASE_R_ENSEMBLES]
    for name, setting, path in jobs:
        row, changed = compare_monthly(name, setting, ensemble_units(path, name), ensemble_units(archived(path), name))
        row["monthly_file_identical"] = _sha(path) == _sha(archived(path))
        daily = path.parent / "labels_daily.csv"
        if daily.exists():
            row["daily_file_identical"] = _sha(daily) == _sha(archived(daily))
        rows.append(row)
        months += changed
    table = pd.DataFrame(rows)
    write(table, "ensemble_changes.csv")
    stored = pd.read_csv(OUT / "changed_months.csv")
    stored = stored[~stored["model"].isin(table["model"])]
    write(pd.concat([stored, pd.DataFrame(months, columns=stored.columns)], ignore_index=True), "changed_months.csv")
    return table


def _sha(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tree(root: Path, skip: Path | None = None) -> dict[str, Path]:
    out = {}
    for folder, dirs, names in os.walk(root):
        if skip is not None and Path(folder) == skip.parent:
            dirs[:] = [d for d in dirs if Path(folder) / d != skip]
        for n in names:
            p = Path(folder) / n
            out[p.relative_to(root).as_posix()] = p
    return out


def files() -> pd.DataFrame:
    now = {f"results/{k}": v for k, v in _tree(model_variants.RESULTS_ROOT, model_variants.RESULTS_ROOT / "archive").items()}
    now.update({f"presentation/2026-10-15/{k}": v for k, v in _tree(PRESENTATION).items()})
    before = {f"results/{k}": v for k, v in _tree(ARCHIVE).items() if not k.startswith("presentation/")}
    before.update({f"presentation/2026-10-15/{k}": v for k, v in _tree(ARCHIVE / "presentation" / "2026-10-15").items()})
    keys = sorted(set(now) | set(before))

    def status(k: str) -> dict:
        a, b = now.get(k), before.get(k)
        if a is None:
            return {"path": k, "status": "removed"}
        if b is None:
            return {"path": k, "status": "new"}
        same = a.stat().st_size == b.stat().st_size and _sha(a) == _sha(b)
        return {"path": k, "status": "identical" if same else "changed"}

    with ThreadPoolExecutor(8) as pool:
        table = pd.DataFrame(list(pool.map(status, keys)))
    write(table, "file_changes.csv")
    print(table["status"].value_counts().to_string())
    return table


def write(table: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / name, index=False, float_format="%.6g")
    print(f"{(OUT / name).relative_to(model_variants.ROOT).as_posix()}: {len(table)} rows")


PORTFOLIO_MAIN = (model_variants.ALL_FIVE, model_variants.ALL_THREE, model_variants.ENSEMBLE, "jump_lambda20")
PORTFOLIO_CHANGED = ("hmm_returns", "jump_macro_lambda20", "jump_macro_lambda50", "hmm_macro", model_variants.MACRO_ALL_FIVE,
                     model_variants.MACRO_SCALED, model_variants.MACRO_ENSEMBLE, model_variants.MACRO_CONSENSUS)
PAIRS = ("C - A", "C - B", "C - D", "C2 - A2", "C2 - B2")


def portfolio() -> pd.DataFrame:
    from src import results_tables
    rows = []
    for name in (*PORTFOLIO_MAIN, *PORTFOLIO_CHANGED):
        path = model_variants.results_dir(name) / "tables" / "paired_all.csv"
        found = {tag: results_tables.read_table(p) for tag, p in (("before", archived(path)), ("after", path))}
        for comparison in PAIRS:
            for metric in ("terminal_wealth", "max_drawdown"):
                row = {"model": name, "display_name": model_variants.display_name(name), "labels_changed": name in PORTFOLIO_CHANGED,
                       "comparison": comparison, "metric": metric}
                for tag, table in found.items():
                    r = table[(table["comparison"] == comparison) & (table["metric"] == metric)
                              & (table["tc_bp"] == results_tables.NET_BP)].iloc[0]
                    row[f"mean_{tag}"], row[f"share_above_zero_{tag}"] = r["mean"], r["share_above_zero"]
                row["mean_change"] = row["mean_after"] - row["mean_before"]
                rows.append(row)
    table = pd.DataFrame(rows)
    write(table, "portfolio.csv")
    return table


COMMANDS = {"labels": labels, "ensembles": ensembles, "portfolio": portfolio, "files": files}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f"usage: python -m src.diagnostics.refit_models {{{','.join(COMMANDS)}}}")
    found = COMMANDS[sys.argv[1]]()
    if sys.argv[1] in ("labels", "ensembles"):
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 80):
            cols = [c for c in found.columns if c.startswith(("model", "setting", "changed_", "months_2000", "months_1970"))]
            print(found[cols].to_string(index=False))
