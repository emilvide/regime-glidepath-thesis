"""The two-state Gaussian hidden Markov model on the daily S&P 500 excess return (the HMM of tab:robust_models,
tab:models_pension and tab:validation_ba). The stressed state is the one with the higher variance.
"""

from __future__ import annotations

import filecmp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import build_data, data, results_slides, regime, model_variants
from src.diagnostics import regime_accuracy as rq, validation_periods as sp, selection_summary as ss
from src.diagnostics import training_start as ts

INPUT = "spx_tr_excess_ret"
COMPARE_FIRST = ("hmm_returns", "jump_lambda20", "consensus_5")
COMPARE = ("hmm_returns", "hmm_macro", "jump_lambda20", "jump_macro_lambda20", "consensus_5")


@dataclass(frozen=True)
class Model:
    spec: str
    display: str
    compare: tuple[str, ...]
    stored: bool = False


MODELS = {
    "hmm_raw_returns": Model("hmm_raw_returns_d", "HMM, raw daily excess return", COMPARE_FIRST, stored=True),
    "hmm_raw_returns_vol": Model("hmm_raw_returns_vol_d", "HMM, raw daily excess return, states by volatility",
                                 COMPARE),
    "hmm_raw_macro_vol": Model("hmm_raw_macro_vol_d", "HMM, raw excess return and macro series, states by volatility",
                               COMPARE),
}
NAME = "hmm_raw_returns"
OLD, NEW = model_variants.DEFAULT_TRAINING_START, model_variants.SENSITIVITY_TRAINING_START
RESULTS = model_variants.ROOT / "results"
OUT = model_variants.DIAGNOSTICS_ROOT / NAME / "tables"
SCRATCH = Path(os.environ.get("HMM_RAW_SCRATCH", "/tmp/hmm_raw_returns_check"))
TEST_NAME = "2000-2026 (test)"


def display(name: str) -> str:
    return MODELS[name].display if name in MODELS else sp.DISPLAY[name]


def rel(path: Path) -> str:
    return path.relative_to(model_variants.ROOT).as_posix()


class Paths:

    def __init__(self, name: str, root: Path = RESULTS):
        self.name = name
        diag = root / "diagnostics"
        self.full = {OLD: root / "variants" / name, NEW: root / "sensitivity" / "training_1963" / name}
        self.wf_pre = diag / "selection_pre2000" / "labels"
        self.wf_1963 = diag / "selection_storyline" / "labels"
        self.scores = diag / "selection_pre2000" / "tables" / f"scores_{name}.csv"
        self.persistence = diag / "selection_storyline" / "tables" / f"persistence_{name}.csv"
        self.stability = diag / "selection_storyline" / "tables" / f"stability_{name}.csv"

    def wf(self, start: str, daily: bool = False) -> Path:
        return self.wf_pre / f"walk_forward_labels_{start}_{self.name}{'_daily' if daily else ''}.csv"

    def wf63(self, daily: bool = False) -> Path:
        return self.wf_1963 / f"walk_forward_labels_1980_training1963_{self.name}{'_daily' if daily else ''}.csv"

    def label_files(self) -> list[Path]:
        return ([f / "labels" / n for f in self.full.values() for n in ("labels_daily.csv", "labels_monthly.csv")]
                + [f / "model" / "fit_summary.json" for f in self.full.values()]
                + [self.wf(s, d) for s in sp.STARTS for d in (False, True)] + [self.wf63(d) for d in (False, True)])


def raw_inputs(index: pd.DatetimeIndex) -> pd.DataFrame:
    market = data.load_training_daily_market_series()

    days = index.union(market.index[market.index < index[0]][-1:])
    as_of = lambda s: s.dropna().reindex(s.dropna().index.union(days)).ffill().reindex(days)
    dgs10, dtb3 = as_of(market["DGS10"]), as_of(market["DTB3"])
    wealth = (1 + build_data.treasury_10y_returns(market["DGS10"]).dropna()).cumprod()
    out = pd.DataFrame({"raw_dgs10_change": dgs10.diff(), "raw_term_spread_change": (dgs10 - dtb3).diff(),
                        "raw_ust10_ret": as_of(wealth).pct_change()}, index=days)
    return out.reindex(index)


def daily_features() -> pd.DataFrame:
    features = data.load_training_daily_regime_features().copy()
    features[INPUT] = data.load_training_spx_total_return()[INPUT].reindex(features.index)
    return features.join(raw_inputs(features.index))


def spec(start: str, training_end: str | None = None, name: str = "hmm_raw_returns_d") -> regime.Spec:
    s = regime.load_spec(regime.SPECS_DIR / f"{name}.yaml", start)
    return s if training_end is None else replace(s, training_end=training_end)


def fit(job: tuple) -> regime.RunResult:
    s, data_end = job
    features, ret = regime.load_inputs(s, daily_features())
    if data_end is not None:
        end = pd.Period(data_end, "M").end_time
        features, ret = features.loc[:end], ret.loc[:end]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return regime.run_spec(s, features, ret)


def wf_window(result: regime.RunResult, training_end: str) -> tuple[pd.DataFrame, pd.Series]:
    first = (pd.Period(training_end, "M") + 1).start_time
    last = pd.Period(sp.DATA_END, "M")
    daily = result.labels_daily.loc[first:last.end_time]
    monthly = result.labels_monthly["label"].astype(int).loc[first:last.start_time]
    return daily, monthly


def write(table: pd.DataFrame, path, notes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=False, float_format="%.6f")
    try:
        print(rel(path), len(table), "rows")
    except ValueError:
        print(path, len(table), "rows")


def write_labels(name: str, results: dict, paths: Paths) -> list[dict]:
    m = MODELS[name]
    for start, folder in paths.full.items():
        result = results[(name, "full", start)]
        result.summary["variant"] = name
        regime.write_outputs(result, folder)
    wf = {}
    for s, e in sp.STARTS.items():
        daily, monthly = wf_window(results[(name, "wf", s)], e)
        wf[s] = monthly
        note = (f"Walk-forward labels of {name} ({m.spec}; 1 stressed), first fit on {OLD} to {e}, refitted every "
                f"September on an expanding window from {OLD}, data to {sp.DATA_END} (src/diagnostics/hmm_benchmark.py).")
        write(monthly.rename(name).rename_axis("Date").reset_index(), paths.wf(s),
              [f"Monthly (the month's last daily label). {note}"])
        write(daily.reset_index(), paths.wf(s, True), [f"Daily. {note}"])
    for s in ("1985", "1990"):
        if not wf["1980"].loc[wf[s].index].equals(wf[s]):
            raise AssertionError(f"gate: {name}'s walk-forward labels at the {s} start differ from the 1980 start's")
    daily, monthly = wf_window(results[(name, "wf1963", "1980")], ss.FIRST_FIT_END)
    note = (f"Walk-forward labels of {name} ({m.spec}; 1 stressed), first fit on {NEW} to {ss.FIRST_FIT_END}, refitted "
            f"every September on an expanding window from {NEW}, data to {sp.DATA_END} (src/diagnostics/hmm_benchmark.py).")
    write(monthly.rename(name).rename_axis("Date").reset_index(), paths.wf63(),
          [f"Monthly (the month's last daily label). {note}"])
    write(daily.reset_index(), paths.wf63(True), [f"Daily. {note}"])
    return [{"check": f"{name}: walk-forward labels at the 1985 and 1990 starts = the 1980 start's in common months",
             "n_checked": len(wf["1985"]) + len(wf["1990"])}]


def naming(results: dict) -> pd.DataFrame:
    rows = []
    for name, m in MODELS.items():
        if regime.load_spec(regime.SPECS_DIR / f"{m.spec}.yaml").stressed_state == "lower_mean":
            continue
        for start, wf_key in ((OLD, (name, "wf", "1980")), (NEW, (name, "wf1963", "1980"))):
            refits = {}
            for key in (wf_key, (name, "full", start)):
                for r in results[key].summary["refits"]:
                    refits.setdefault(r["window_end"], r)
            differ = sorted(r["version"] for r in refits.values() if not r["rules_agree"])
            rows.append({"model": name, "training_start": start, "fits": len(refits),
                         "first_fit": min(refits), "last_fit": max(refits), "named_differently": len(differ),
                         "versions_named_differently": "; ".join(differ)})
    return pd.DataFrame(rows)


def labels() -> None:
    t0 = time.perf_counter()
    jobs = {("gate", "1990"): (spec(OLD, sp.STARTS["1990"], "hmm_returns_only_d"), sp.DATA_END)}
    for name, m in MODELS.items():
        jobs.update({(name, "full", OLD): (spec(OLD, None, m.spec), None), (name, "full", NEW): (spec(NEW, None, m.spec), None),
                     **{(name, "wf", s): (spec(OLD, e, m.spec), sp.DATA_END) for s, e in sp.STARTS.items()},
                     (name, "wf1963", "1980"): (spec(NEW, ss.FIRST_FIT_END, m.spec), sp.DATA_END)})
    workers = model_variants.workers(max(1, min(len(jobs), (os.cpu_count() or 2))))
    print(f"fitting {len(jobs)} runs on {workers} workers")
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(jobs, pool.map(fit, jobs.values())))
    print(f"fits done in {(time.perf_counter() - t0) / 60:.1f} min")

    gates = []
    _, mine = wf_window(results[("gate", "1990")], sp.STARTS["1990"])
    stored = ss.stored_labels("1990")["hmm_returns"].astype(int)
    if not mine.index.equals(stored.index) or not mine.equals(stored):
        raise AssertionError("gate: hmm_returns_only_d through this path differs from walk_forward_labels_1990.csv")
    gates.append({"check": "hmm_returns_only_d run through this module's fit = stored 1990 walk-forward labels of "
                           "hmm_returns (selection_pre2000/labels/walk_forward_labels_1990.csv)", "n_checked": len(mine)})
    for name, m in MODELS.items():
        if m.stored:
            stored_paths, scratch = Paths(name), Paths(name, SCRATCH)
            gates += write_labels(name, results, scratch)
            for a, b in zip(scratch.label_files(), stored_paths.label_files()):
                if not filecmp.cmp(a, b, shallow=False):
                    raise AssertionError(f"gate: {rel(b)} not reproduced")
            gates.append({"check": f"{name} refitted with the naming option at its default: its 16 stored label files "
                                   "and fit summaries reproduced byte for byte", "n_checked": 16})
        else:
            gates += write_labels(name, results, Paths(name))
    write(naming(results), OUT / "naming.csv",
          ["Fits (distinct estimation windows, walk-forward and full runs) in which the lower-mean rule and the "
           "higher-variance rule name different states stressed, per model named by volatility and training start "
           "(src/diagnostics/hmm_benchmark.py). For hmm_raw_returns_vol the fits are hmm_raw_returns'."])
    write(pd.DataFrame(gates), OUT / "gate_labels_parts_ab.csv",
          ["Gates of src/diagnostics/hmm_benchmark.py labels; every check passed."])
    print(naming(results).to_string())
    print(f"labels done in {(time.perf_counter() - t0) / 60:.1f} min")


def read_monthly(path, column: str) -> pd.Series:
    return pd.read_csv(path, comment="#", index_col="Date", parse_dates=True)[column].astype(int)


def score_rows(labels: dict[str, pd.Series], months: pd.DatetimeIndex, refs: dict, period: str) -> list[dict]:
    rows = []
    for name, lab in labels.items():
        if lab.reindex(months).isna().any():
            raise ValueError(f"{name}: labels missing in {period}")
        row = {"period": period, "candidate": name, "model": display(name),
               "months": len(months), "share_stressed": float(lab.reindex(months).mean())}
        for ref, phases in refs.items():
            agree = rq.agreement_scores(lab, phases, months)
            row.update({f"{ref}_f1": rq.phase_scores(lab, phases, months)["f1"],
                        f"{ref}_balanced_accuracy": agree["balanced_accuracy"],
                        f"{ref}_concordance": agree["concordance"],
                        f"{ref}_concordance_excess": agree["concordance"] - agree["concordance_independent"]})
        rows.append(row)
    return rows


def model_tables(name: str, ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    m, p = MODELS[name], Paths(name)
    compare, gates = m.compare, []
    periods, test_months = ctx["periods"], ctx["test_months"]
    wf_new = read_monthly(p.wf("1980"), name)
    wf_new_1963 = read_monthly(p.wf63(), name)
    full_new = read_monthly(p.full[OLD] / "labels" / "labels_monthly.csv", "label")
    test_stored = {n: ctx["test_stored"][n] for n in compare}

    rows = []
    for s in sp.STARTS:
        months = periods[sp.period_name(s)]
        lab = ss.stored_labels(s)
        labs = {name: read_monthly(p.wf(s), name), **{n: lab[n].astype(int) for n in compare}}
        rows += score_rows(labs, months, sp.references(f"{months[0]:%Y-%m}", f"{months[-1]:%Y-%m}"), sp.period_name(s))
    rows += score_rows({name: full_new, **test_stored}, test_months, sp.references(*sp.TEST), TEST_NAME)
    scores = pd.DataFrame(rows)
    stored = pd.read_csv(sp.OUT / "tables" / "scores.csv", comment="#").set_index(["period", "candidate"])
    value_cols = [c for c in scores.columns if c not in ("period", "candidate", "model", "months")]
    n = 0
    for _, r in scores[scores["candidate"] != name].iterrows():
        ref = stored.loc[(r["period"], r["candidate"])]
        for c in value_cols:
            if not np.isclose(r[c], ref[c], rtol=0, atol=1e-6):
                raise AssertionError(f"gate: {r['candidate']} {r['period']} {c} differs from selection_pre2000 scores.csv")
            n += 1
    gates.append({"check": f"{name}'s comparison models' scores = selection_pre2000/tables/scores.csv", "n_checked": n})

    rows = []
    spans = {**{q: (f"{x[0]:%Y-%m}", f"{x[-1]:%Y-%m}") for q, x in periods.items()}, TEST_NAME: sp.TEST}
    for period, (first, last) in spans.items():
        labs = ({name: wf_new, **{c: ctx["wf_stored"][c].astype(int) for c in compare}} if period != TEST_NAME
                else {name: full_new, **test_stored})
        for n_, lab in labs.items():
            x = results_slides.spell_row(lab, first, last)
            rows.append({"period": period, "candidate": n_, "model": display(n_),
                         "mean_stressed_spell_months": x["stressed"], "mean_calm_spell_months": x["calm"],
                         "mean_spell_months": x["all"], "share_stressed": x["share"], "switches_per_year": x["switches"]})
    pers = pd.DataFrame(rows)
    stored = pd.read_csv(ss.OUT / "tables" / "persistence.csv", comment="#").set_index(["period", "candidate"])
    n = 0
    for _, r in pers[(pers["candidate"] != name) & (pers["period"] != TEST_NAME)].iterrows():
        for c in ("mean_stressed_spell_months", "mean_calm_spell_months", "share_stressed", "switches_per_year"):
            if not np.isclose(r[c], stored.loc[(r["period"], r["candidate"]), c], rtol=0, atol=1e-6, equal_nan=True):
                raise AssertionError(f"gate: {r['candidate']} {r['period']} {c} differs from persistence.csv")
            n += 1
    gates.append({"check": f"{name}'s comparison models' validation-period persistence = selection_storyline/tables/"
                           "persistence.csv", "n_checked": n})

    rows = []
    stored_stab = pd.read_csv(ss.OUT / "tables" / "stability.csv", comment="#").set_index(["period", "candidate"])
    for period, months in periods.items():
        a, b = wf_new.loc[months], wf_new_1963.loc[months]
        rows.append({"period": period, "candidate": name, "model": display(name), "months": len(months),
                     "changed": float((a != b).mean()), "n_changed": int((a != b).sum()),
                     "source": "computed here from the walk-forward labels"})
        for c in compare:
            a, b = ctx["wf_stored"].loc[months, c], ctx["wf_stored_1963"].loc[months, c]
            if int((a != b).sum()) != int(stored_stab.loc[(period, c), "n_changed"]):
                raise AssertionError(f"gate: {c} {period} label changes differ from stability.csv")
            rows.append({"period": period, "candidate": c, "model": sp.DISPLAY[c], "months": len(months),
                         "changed": float((a != b).mean()), "n_changed": int((a != b).sum()),
                         "source": "computed here; = selection_storyline/tables/stability.csv"})
    gates.append({"check": f"{name}'s comparison models' validation-period label changes = selection_storyline/"
                           "tables/stability.csv", "n_checked": len(periods) * len(compare)})
    a = ts.window(full_new, *ts.LABEL_MONTHS)
    b = ts.window(read_monthly(p.full[NEW] / "labels" / "labels_monthly.csv", "label"), *ts.LABEL_MONTHS)
    rows.append({"period": TEST_NAME, "candidate": name, "model": display(name), "months": len(a),
                 "changed": float((a != b).mean()), "n_changed": int((a != b).sum()),
                 "source": f"computed here from the full fits, {ts.LABEL_MONTHS[0]} to {ts.LABEL_MONTHS[1]}"})
    stab2000 = pd.read_csv(ss.OUT / "tables" / "stability_2000_2026.csv", comment="#").set_index("variant")
    for c in compare:
        r = stab2000.loc[c]
        rows.append({"period": TEST_NAME, "candidate": c, "model": sp.DISPLAY[c], "months": int(r["n_months"]),
                     "changed": float(r["changed_2000_2026"]), "n_changed": int(r["n_changed_2000_2026"]),
                     "source": "read from selection_storyline/tables/stability_2000_2026.csv (1963 labels not in Git)"})
    return scores, pers, pd.DataFrame(rows), gates


def notes(name: str) -> tuple[list[str], list[str], list[str]]:
    m = MODELS[name]
    src = (f"The new model ({name}, specs/{m.spec}.yaml) beside {', '.join(m.compare[:-1])} and {m.compare[-1]} "
           "(their stored labels). Validation periods: walk-forward labels, data to 2000-09; 2000-2026: "
           "the 1970-start labels, out of sample.")
    return (["selection_pre2000.scores' columns (bear = Pagan-Sossounov, lt_bear = Lunde-Timmermann 20/15) per period "
             "(src/diagnostics/hmm_benchmark.py).", src],
            ["selection_storyline.persistence's columns per period (presentation.spell_row); 2000-2026 is 2000-10 to "
             "2026-08 (src/diagnostics/hmm_benchmark.py).", src],
            ["Share of monthly labels that differ between the 1963 and 1970 training starts: walk-forward labels per "
             f"validation period; 2000-2026 is {ts.LABEL_MONTHS[0]} to {ts.LABEL_MONTHS[1]} (src/diagnostics/"
             "hmm_raw_returns.py).", src])


def tables() -> None:
    t0 = time.perf_counter()
    ctx = {"periods": ss.periods(), "test_months": rq._months(*sp.TEST), "wf_stored": ss.check_nested(),
           "wf_stored_1963": pd.read_csv(ss.WF_1963, comment="#", index_col="Date", parse_dates=True),
           "test_stored": {n: rq.load_signal(n, OLD)[0].astype(int) for n in COMPARE}}
    gates, built = [], {}
    for name, m in MODELS.items():
        scores, pers, stab, g = model_tables(name, ctx)
        gates += g
        p = Paths(name)
        built[name] = (scores, pers, stab)
        if m.stored:
            scratch = Paths(name, SCRATCH)
            for table, path, stored_path, note in zip((scores, pers, stab), (scratch.scores, scratch.persistence,
                                                      scratch.stability), (p.scores, p.persistence, p.stability),
                                                      notes(name)):
                write(table, path, note)
                if not filecmp.cmp(path, stored_path, shallow=False):
                    raise AssertionError(f"gate: {rel(stored_path)} not reproduced")
            gates.append({"check": f"{name}: scores, persistence and stability tables reproduced byte for byte",
                          "n_checked": 3})
        else:
            for table, path, note in zip((scores, pers, stab), (p.scores, p.persistence, p.stability), notes(name)):
                write(table, path, note)


    keep = (sp.period_name(sp.MAIN), TEST_NAME)
    last = list(MODELS)[-1]
    sources = {**{n: n for n in MODELS}, **{c: last for c in COMPARE}}
    order = (*MODELS, *COMPARE)
    rows = []
    for period in keep:
        for name in order:
            scores, pers, stab = built[sources[name]]
            p = Paths(sources[name])
            sc = scores.set_index(["period", "candidate"]).loc[(period, name)]
            pe = pers.set_index(["period", "candidate"]).loc[(period, name)]
            st = stab.set_index(["period", "candidate"]).loc[(period, name)]
            rows.append({"period": period, "candidate": name, "model": sc["model"],
                         "ps_f1": sc["bear_f1"], "ps_balanced_accuracy": sc["bear_balanced_accuracy"],
                         "lt_f1": sc["lt_bear_f1"], "lt_balanced_accuracy": sc["lt_bear_balanced_accuracy"],
                         "share_stressed": pe["share_stressed"], "switches_per_year": pe["switches_per_year"],
                         "changed_1963_vs_1970": st["changed"], "file_scores": rel(p.scores),
                         "file_persistence": rel(p.persistence), "file_stability": rel(p.stability)})
    summary = pd.DataFrame(rows)

    stored = pd.read_csv(OUT / "summary.csv", comment="#").set_index(["period", "candidate"])
    n = 0
    for (period, cand), r in stored.iterrows():
        mine = summary.set_index(["period", "candidate"]).loc[(period, cand)]
        for c in ("ps_f1", "ps_balanced_accuracy", "lt_f1", "lt_balanced_accuracy", "share_stressed",
                  "switches_per_year", "changed_1963_vs_1970"):
            if not np.isclose(mine[c], r[c], rtol=0, atol=1e-6):
                raise AssertionError(f"gate: summary {cand} {period} {c} differs from the stored summary.csv")
            n += 1
    gates.append({"check": "the rows of the first summary.csv reproduced in the new one", "n_checked": n})
    write(summary, OUT / "summary.csv",
          ["The three raw-input HMMs beside hmm_returns, hmm_macro, jump_lambda20, jump_macro_lambda20 and consensus_5 "
           "on the validation period 1985-2000 and on 2000-2026, with the file of every number "
           "(src/diagnostics/hmm_benchmark.py).",
           "Validation period: walk-forward labels, data to 2000-09; 2000-2026: the 1970-start labels, out of sample. "
           "changed_1963_vs_1970: 1985-10 to 2000-09 walk-forward labels, 2000-09 to 2026-07 full fits."])
    write(pd.DataFrame(gates), OUT / "gate_parts_ab.csv",
          ["Gates of src/diagnostics/hmm_benchmark.py tables; every check passed."])
    print(summary.drop(columns=["file_scores", "file_persistence", "file_stability"]).to_string()
          .encode("ascii", "replace").decode())
    print(f"tables done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    {"labels": labels, "tables": tables}[sys.argv[1] if len(sys.argv) > 1 else "labels"]()
