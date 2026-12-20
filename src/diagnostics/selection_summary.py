"""Summary of the regime models' accuracy in the validation periods before 2000.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from src import portfolio, results_slides, thesis_exhibits, model_variants
from src.diagnostics import crash_reentry_rules as fc, regime_accuracy as rq, validation_periods as sp, training_start as ts

OUT = model_variants.DIAGNOSTICS_ROOT / "selection_storyline"
PRE = sp.OUT
NEW_START = model_variants.SENSITIVITY_TRAINING_START
FIRST_FIT_END = sp.STARTS["1980"]
WF_1963 = OUT / "labels" / "walk_forward_labels_1980_training1963.csv"
SHOWN = ("consensus_5", "consensus_3", "consensus_2", "scaled_ensemble", "macro_consensus_5", "macro_scaled_ensemble",
         *sp.RETURNS, "hmm_returns")
STORED_CHANGES = {"macro_scaled_ensemble": "macro_scaled_ensemble"}
BOOT = 10_000
SEED = 20261023
CRASH = "1987-10-01"
RETURNS_ENSEMBLES = ("consensus_5", "consensus_3", "consensus_2", "scaled_ensemble")
FIELDS = {"returns-only (10)": (*sp.RETURNS, "hmm_returns", *RETURNS_ENSEMBLES),
          "returns-only ensembles (4)": RETURNS_ENSEMBLES}

STEPS = {"1 family and features at lambda 20": ("jump_lambda20", "hmm_returns", "jump_macro_lambda20", "hmm_macro"),
         "2 single lambda, returns-only": sp.RETURNS,
         "3 combination rule": RETURNS_ENSEMBLES}

ACCURACY_TABLE = (*sp.RETURNS, "scaled_ensemble", "consensus_3", "consensus_5", "hmm_returns", "macro_consensus_5",
                  "hmm_macro")


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def stored_labels(start: str) -> pd.DataFrame:
    return pd.read_csv(PRE / "labels" / f"walk_forward_labels_{start}.csv", comment="#", index_col="Date",
                       parse_dates=True)


def periods() -> dict[str, pd.DatetimeIndex]:
    return {sp.period_name(s): rq._months((pd.Period(e, "M") + 1).strftime("%Y-%m"), sp.DATA_END)
            for s, e in sp.STARTS.items()}


def check_nested() -> pd.DataFrame:
    lab = {s: stored_labels(s) for s in sp.STARTS}
    for s in ("1985", "1990"):
        common = lab[s].index
        if not lab["1980"].loc[common].equals(lab[s]):
            raise AssertionError(f"walk-forward labels at the {s} start differ from the 1980 start's in common months")
    return lab["1980"]


def walkforward() -> None:
    t0 = time.perf_counter()
    fc.set_training_start(NEW_START)
    singles = sp.walk_forward(FIRST_FIT_END)
    labels = sp.candidate_labels(singles)
    sp.write(labels.rename_axis("Date").reset_index(), WF_1963,
             [f"Walk-forward monthly labels (1 stressed), first fit on {NEW_START} to {FIRST_FIT_END}, refitted every "
              f"September on an expanding window from {NEW_START}, data to {sp.DATA_END} "
              "(src/diagnostics/selection_summary.py). Scaled ensembles at their majority (3 of 5)."])
    print(f"walk-forward at {NEW_START} done in {(time.perf_counter() - t0) / 60:.1f} min")


def stability(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    changes = read(model_variants.DIAGNOSTICS_ROOT / "training_start" / "tables" / "label_changes.csv").set_index("variant")
    singles_old, singles_new = old[list(sp.SINGLES)], new[list(sp.SINGLES)]
    rows = []
    for period, months in periods().items():
        for name in sp.CANDIDATES:
            a, b = old.loc[months, name], new.loc[months, name]
            row = {"period": period, "candidate": name, "model": sp.DISPLAY[name], "months": len(months),
                   "changed": float((a != b).mean()), "n_changed": int((a != b).sum())}
            if name in ("scaled_ensemble", "macro_scaled_ensemble"):
                members = list(sp.ENSEMBLES[name][0])
                ca, cb = singles_old.loc[months, members].sum(axis=1), singles_new.loc[months, members].sum(axis=1)
                row["changed_members_stressed"] = float((ca != cb).mean())
            row["changed_2000_2026_stored"] = float(changes.loc[STORED_CHANGES.get(name, name), "changed_2000_2026"])
            rows.append(row)
    return pd.DataFrame(rows)


def persistence(old: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, months in periods().items():
        first, last = f"{months[0]:%Y-%m}", f"{months[-1]:%Y-%m}"
        for name in sp.CANDIDATES:
            s = results_slides.spell_row(old[name], first, last)
            rows.append({"period": period, "candidate": name, "model": sp.DISPLAY[name],
                         "mean_stressed_spell_months": s["stressed"], "mean_calm_spell_months": s["calm"],
                         "mean_spell_months": s["all"], "share_stressed": s["share"], "switches_per_year": s["switches"]})
    return pd.DataFrame(rows)


def accuracy() -> pd.DataFrame:
    scores = read(PRE / "tables" / "scores.csv")
    rank = read(PRE / "tables" / "ranking.csv")[["period", "candidate", "position", "first_places", "mean_rank"]]
    cols = [f"{r}_{m}" for r in sp.REFERENCES for m in ("f1", "balanced_accuracy", "concordance_excess")]
    out = scores[["period", "candidate", "model", "share_stressed", *cols]].merge(rank, on=["period", "candidate"])
    for m in ("f1", "balanced_accuracy", "concordance_excess"):
        out[f"mean_{m}"] = out[[f"{r}_{m}" for r in sp.REFERENCES]].mean(axis=1)

    comp = read(PRE / "tables" / "comparisons.csv").pivot_table(index=["period", "comparison"], columns="candidate",
                                                                 values="value").round(sp.DECIMALS)
    ahead = comp.gt(comp["consensus_5"], axis=0).groupby(level="period").sum()
    out["ahead_of_consensus"] = [int(ahead.loc[p, c]) for p, c in zip(out["period"], out["candidate"])]
    return out


def _moments(x: pd.Series) -> dict:
    n = len(x)
    mu, sigma = 12 * x.mean(), np.sqrt(12) * x.std(ddof=1)
    mu_se, sigma_se = np.sqrt(12) * sigma / np.sqrt(n), sigma / np.sqrt(2 * (n - 1))
    return {"months": n, "mu_excess": mu, "mu_se": mu_se, "mu_low": mu - 1.96 * mu_se, "mu_high": mu + 1.96 * mu_se,
            "sigma": sigma, "sigma_se": sigma_se, "sigma_low": sigma - 1.96 * sigma_se,
            "sigma_high": sigma + 1.96 * sigma_se}


def state_rows(returns: pd.Series, label_prev: pd.Series, sample: str) -> list[dict]:
    calm, stressed = returns[label_prev == 0], returns[label_prev == 1]
    rows = [{"sample": sample, "state": s, **_moments(x)} for s, x in (("calm", calm), ("stressed", stressed))]

    v1, v0, n1, n0 = stressed.var(), calm.var(), len(stressed), len(calm)
    se = np.sqrt(v1 / n1 + v0 / n0)
    dof = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    q = stats.t.ppf(0.975, dof)
    diff = stressed.mean() - calm.mean()

    ratio = v1 / v0
    f_low, f_high = ratio / stats.f.ppf(0.975, n1 - 1, n0 - 1), ratio / stats.f.ppf(0.025, n1 - 1, n0 - 1)
    rng = np.random.default_rng(SEED)
    a, b = stressed.to_numpy(), calm.to_numpy()
    boot = (np.var(a[rng.integers(0, n1, (BOOT, n1))], axis=1, ddof=1)
            / np.var(b[rng.integers(0, n0, (BOOT, n0))], axis=1, ddof=1))
    rows.append({"sample": sample, "state": "stressed - calm", "months": n1 + n0, "mu_excess": 12 * diff,
                 "mu_se": 12 * se, "mu_low": 12 * (diff - q * se), "mu_high": 12 * (diff + q * se),
                 "mu_welch_p": float(2 * stats.t.sf(abs(diff / se), dof)), "variance_ratio": ratio,
                 "variance_ratio_f_low": f_low, "variance_ratio_f_high": f_high,
                 "variance_ratio_f_p": float(stats.f.sf(ratio, n1 - 1, n0 - 1)),
                 "variance_ratio_boot_low": float(np.quantile(boot, 0.025)),
                 "variance_ratio_boot_high": float(np.quantile(boot, 0.975))})
    return rows


def states(wf: pd.DataFrame) -> pd.DataFrame:
    monthly = thesis_exhibits.equity_bond_monthly()
    first, last = rq.TRAINING
    ins = monthly.loc[first:last].dropna(subset=["label_prev"])
    rows = state_rows(ins["equity"], ins["label_prev"], "1970-2000, in-sample labels (Fig 3.3)")
    stored = pd.read_csv(model_variants.ROOT / "thesis" / "exhibit_data" / "fig_3_3_states.csv")
    stored = stored[stored["period"] == "1970-2000"].set_index("state")
    for r in rows[:2]:
        for c in ("months", "mu_excess", "mu_se", "sigma", "sigma_se"):
            if not np.isclose(r[c], stored.loc[r["state"], c], rtol=0, atol=1e-6):
                raise AssertionError(f"gate: {r['state']} {c} differs from fig_3_3_states.csv")
    prev = wf["consensus_5"].shift(1, freq="MS")
    oos = pd.DataFrame({"equity": monthly["equity"], "label_prev": prev}).loc["1980-11":sp.DATA_END].dropna()
    rows += state_rows(oos["equity"], oos["label_prev"], "1980-11 to 2000-09, walk-forward labels (1970 start)")

    for sample, t in (("1970-2000, in-sample labels, without 1987-10", ins),
                      ("1980-11 to 2000-09, walk-forward labels, without 1987-10", oos)):
        t = t.drop(pd.Timestamp(CRASH))
        rows += state_rows(t["equity"], t["label_prev"], sample)
    return pd.DataFrame(rows)


def in_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    months = rq._months(*rq.TRAINING)
    labels = sp.test_labels()
    table = sp.scores(labels, months, sp.references(*rq.TRAINING), "1970-2000 (in sample)")
    stored = read(model_variants.DIAGNOSTICS_ROOT / "consensus_membership" / "tables" / "ensembles.csv")
    stored = stored[(stored["ensemble"] == "Consensus (5 members)") & (stored["period"] == "1970-2000")].iloc[0]
    mine = table[table["candidate"] == "consensus_5"].iloc[0]
    for ref in sp.REFERENCES:
        for m in sp.RANKED:
            if not np.isclose(mine[f"{ref}_{m}"], stored[f"{ref}_{m}"], rtol=0, atol=1e-6):
                raise AssertionError(f"gate: Consensus' 1970-2000 {ref}_{m} differs from ensembles.csv")
    rank = sp.ranking(sp.comparisons(table))
    return table, rank


def field_ranking(in_sample_table: pd.DataFrame) -> pd.DataFrame:
    comp = pd.concat([read(PRE / "tables" / "comparisons.csv"), sp.comparisons(in_sample_table)], ignore_index=True)
    rows = []
    for field, members in FIELDS.items():
        c = comp[comp["candidate"].isin(members)].copy()
        c["rank"] = c.groupby(["period", "comparison"])["value"].transform(
            lambda v: v.round(sp.DECIMALS).rank(ascending=False, method="min"))
        g = c.groupby(["period", "candidate"], sort=False).agg(first_places=("rank", lambda r: int((r == 1).sum())),
                                                                mean_rank=("rank", "mean")).reset_index()
        g["members"] = [sp.members_of(n) for n in g["candidate"]]
        for period, t in g.groupby("period", sort=False):
            t = t.sort_values(["first_places", "members", "mean_rank"], ascending=[False, True, True])
            for pos, (_, r) in enumerate(t.iterrows(), 1):
                rows.append({"field": field, "period": period, "position": pos, "candidate": r["candidate"],
                             "model": sp.DISPLAY[r["candidate"]], "first_places": int(r["first_places"]),
                             "mean_rank": float(r["mean_rank"])})
    return pd.DataFrame(rows)


def steps() -> pd.DataFrame:
    comp = read(PRE / "tables" / "comparisons.csv")
    rank = read(PRE / "tables" / "ranking.csv").set_index(["period", "candidate"])
    stab = read(OUT / "tables" / "stability.csv").set_index(["period", "candidate"])
    pers = read(OUT / "tables" / "persistence.csv").set_index(["period", "candidate"])
    stored = stab.groupby(level="candidate")["changed_2000_2026_stored"].first()
    rows = []
    for step, members in STEPS.items():
        c = comp[comp["candidate"].isin(members)].copy()
        c["rank"] = c.groupby(["period", "comparison"])["value"].transform(
            lambda v: v.round(sp.DECIMALS).rank(ascending=False, method="min"))
        g = c.groupby(["period", "candidate"], sort=False).agg(first_places=("rank", lambda r: int((r == 1).sum())),
                                                                mean_rank=("rank", "mean")).reset_index()
        for _, r in g.iterrows():
            key = (r["period"], r["candidate"])
            row = {"step": step, "period": r["period"], "candidate": r["candidate"], "model": sp.DISPLAY[r["candidate"]],
                   "field_first_places": int(r["first_places"]), "field_mean_rank": float(r["mean_rank"]),
                   "position_of_18": int(rank.loc[key, "position"]), "mean_rank_of_18": float(rank.loc[key, "mean_rank"])}
            if key in stab.index:
                row["labels_changed_1963"] = float(stab.loc[key, "changed"])
                row.update({k: float(pers.loc[key, k]) for k in ("mean_stressed_spell_months", "mean_calm_spell_months",
                                                                 "share_stressed", "switches_per_year")})
            else:
                row["labels_changed_1963"] = float(stored[r["candidate"]])
            rows.append(row)
    return pd.DataFrame(rows)


def test_period() -> pd.DataFrame:
    scores = read(PRE / "tables" / "scores.csv")
    rank = read(PRE / "tables" / "ranking.csv")
    test = "2000-2026 (test)"
    row = scores[(scores["period"] == test) & (scores["candidate"] == "consensus_5")].iloc[0].to_dict()
    r = rank[(rank["period"] == test) & (rank["candidate"] == "consensus_5")].iloc[0]
    rqs = read(rq.OUT)
    rqs = rqs[(rqs["variant"] == "consensus_5") & (rqs["training_start"] == model_variants.DEFAULT_TRAINING_START)
              & rqs["threshold"].isna()].iloc[0]
    paired = read(model_variants.ROOT / "results" / "variants" / "consensus_5" / "tables" / "paired_all.csv")
    paired = paired[(paired["comparison"] == "C - A") & (paired["tc_bp"] == 10)].set_index("metric")
    row.update({"position": int(r["position"]), "first_places": int(r["first_places"]),
                "bear_recall": float(rqs["bear_recall_analysis"]), "lt_bear_recall": float(rqs["lt_bear_recall_analysis"]),
                "episodes_recall": float(rqs["episodes_recall_analysis"])})
    for metric in ("terminal_wealth", "max_drawdown", "worst_12m_drawdown_final20y"):
        row[f"c_minus_a_{metric}_mean"] = float(paired.loc[metric, "mean"])
        row[f"c_minus_a_{metric}_share_above_zero"] = float(paired.loc[metric, "share_above_zero"])
    return pd.DataFrame([row])


def tables() -> None:
    old = check_nested()
    new = pd.read_csv(WF_1963, comment="#", index_col="Date", parse_dates=True)
    if not new.index.equals(old.index):
        raise ValueError("the 1963 walk-forward labels have other months than the 1970 ones")
    out = OUT / "tables"
    src = "src/diagnostics/selection_summary.py"
    sp.write(stability(old, new), out / "stability.csv",
             ["Share of the monthly walk-forward labels that differ between the 1963 and the 1970 training start, per "
              "validation period (0/1 labels; scaled ensembles also by members stressed), and the stored 2000-2026 share "
              "(training_start/tables/label_changes.csv; scaled ensembles there by members stressed).", src])
    sp.write(persistence(old), out / "persistence.csv",
             ["Persistence of the 1970-start walk-forward labels per validation period (presentation.spell_row).", src])
    sp.write(accuracy(), out / "accuracy.csv",
             ["The 12 scores, first places and mean rank (of 18 candidates) per validation period and the test period, "
              "from selection_pre2000/tables/scores.csv and ranking.csv.", src])
    sp.write(states(old), out / "states.csv",
             ["S&P 500 excess return after a calm and a stressed Consensus month, annualised (12 x mean, sqrt(12) x "
              "s.d.), 95% intervals as Fig 3.3; stressed - calm: Welch interval of the mean difference, and the variance "
              "ratio with its F interval (normal returns), one-sided F p-value and a bootstrap interval (10,000 draws "
              "within each state). Gate: the in-sample moments reproduce thesis/exhibit_data/fig_3_3_states.csv.", src])
    table, rank = in_sample()
    sp.write(table, out / "in_sample.csv",
             ["Every candidate scored on 1970-01 to 2000-09 with its stored labels (1970 start), the period they were "
              "fitted on: in sample, a consistency check only. Gate: Consensus reproduces "
              "consensus_membership/tables/ensembles.csv.", src])
    sp.write(rank, out / "in_sample_ranking.csv", ["The ranking of in_sample.csv by the rule of selection_pre2000.", src])
    sp.write(field_ranking(table), out / "field_ranking.csv",
             ["The rule (first places, then fewer members, then mean rank) re-computed within the returns-only "
              "candidates and within the four returns-only ensembles, per period; written after the pre-2000 results "
              "were seen, so not a rule fixed in advance.", src])
    sp.write(test_period(), out / "test_period.csv",
             ["Consensus on 2000-10 to 2026-08 (stored): scores, first places, recall (share of reference months "
              "stressed, regime_quality/scores.csv) and C - A at 10bp (variants/consensus_5/tables/paired_all.csv).", src])


def reference_phases() -> pd.DataFrame:
    months = {"1970-01 to 2000-09 (training)": rq._months(*rq.TRAINING),
              f"{sp.period_name('1985')} (validation)": periods()[sp.period_name("1985")],
              "2000-10 to 2026-08 (analysis)": rq._months(*rq.ANALYSIS)}
    out = sp.episodes(months)
    out["mean_months_in_period"] = out["positive_months"] / out["phases"]
    return out


def accuracy_ranking() -> pd.DataFrame:
    scores = read(PRE / "tables" / "scores.csv")
    table = scores[(scores["period"] == "2000-2026 (test)") & scores["candidate"].isin(ACCURACY_TABLE)]
    if len(table) != len(ACCURACY_TABLE):
        raise ValueError("scores.csv lacks a model of tab:accuracy in the test period")
    comp = sp.comparisons(table)
    g = comp.groupby("candidate").agg(comparisons=("rank", "size"), mean_rank=("rank", "mean"))
    g = g.reindex(list(ACCURACY_TABLE))
    g.insert(0, "model", [sp.DISPLAY[n] for n in g.index])
    return g.rename_axis("candidate").reset_index()


def accuracy_table() -> None:
    sp.write(accuracy_ranking(), OUT / "tables" / "accuracy_ranking.csv",
             ["Mean rank (of 11) in thesis tab:accuracy: the table's 11 models ranked against each other in each of the "
              "12 comparisons of 2000-10 to 2026-08 (F1, balanced accuracy and excess concordance against the four "
              "references; 1 best, equal values to six decimals share the best rank; selection_pre2000.comparisons), "
              "from selection_pre2000/tables/scores.csv. Consensus (lambda 5, 50) is left out: its labels equal "
              "Consensus (lambda 5, 20, 50)'s in this period.", "src/diagnostics/selection_summary.py"])


def stability_2000() -> pd.DataFrame:
    changes = read(ts.TABLES / "label_changes.csv").set_index("variant")
    early = read(model_variants.DIAGNOSTICS_ROOT / "main_candidates" / "tables" / "label_changes.csv")
    early = early[early["comparison"] == f"{model_variants.EARLY_TRAINING_START} vs {ts.OLD}"].set_index("variant")

    def window(name: str, start: str, graded: bool = False) -> pd.Series:
        labels = (ts.monthly(name, start) if graded else
                  portfolio.load_labels(model_variants.subdir("labels", name, start) / "labels_monthly.csv").astype(int))
        return ts.window(labels, *ts.LABEL_MONTHS)

    rows = []
    for name in model_variants.TRAINING_START_VARIANTS:
        a, b = window(name, ts.NEW), window(name, ts.OLD)
        stored = changes.loc[name]
        row = {"variant": name, "model": model_variants.display_name(name), "n_months": len(a),
               "label": "majority" if model_variants.scaled(name) else "0/1",
               "changed_2000_2026": float((a != b).mean()), "n_changed_2000_2026": int((a != b).sum()),
               "changed_2000_2026_stored": float(stored["changed_2000_2026"])}
        check = (window(name, ts.NEW, True) != window(name, ts.OLD, True)) if model_variants.scaled(name) else a != b
        if len(a) != stored["n_months"] or int(check.sum()) != stored["n_changed_2000_2026"] or not np.isclose(
                float(check.mean()), stored["changed_2000_2026"], rtol=0, atol=1e-6):
            raise AssertionError(f"gate: {name} does not reproduce label_changes.csv")
        path_1937 = model_variants.subdir("labels", name, model_variants.EARLY_TRAINING_START) / "labels_monthly.csv"
        if path_1937.exists():
            c = window(name, model_variants.EARLY_TRAINING_START)
            row.update({"changed_1937_2000_2026": float((c != b).mean()), "n_changed_1937_2000_2026": int((c != b).sum())})
            if model_variants.scaled(name):
                graded = window(name, model_variants.EARLY_TRAINING_START, True) != window(name, ts.OLD, True)
                row["changed_1937_members_stressed"] = float(graded.mean())
            elif name in early.index and int((c != b).sum()) != int(early.loc[name, "n_changed_2000_2026"]):
                raise AssertionError(f"gate: {name} at 1937 does not reproduce main_candidates' label_changes.csv")
        rows.append(row)
    return pd.DataFrame(rows)


def stability_table() -> None:
    sp.write(stability_2000(), OUT / "tables" / "stability_2000_2026.csv",
             ["Share of the monthly labels of 2000-09 to 2026-07 (the allocations of 2000-10 to 2026-08) that differ "
              "between the 1963 and the 1970 training start (changed_2000_2026) and, for the variants with a 1937 "
              "version, between 1937 and 1970 (changed_1937_2000_2026), on the 0/1 label: scaled ensembles at their "
              "majority label (3 of 5), as in the step tables (stability.csv), thesis tab:persistence and tab:macro. "
              "changed_2000_2026_stored: training_start/tables/label_changes.csv, which compares a scaled ensemble's "
              "number of members stressed (changed_1937_members_stressed: the same at 1937). Gates: the other "
              "variants reproduce label_changes.csv (share and count), and so do the scaled ensembles' numbers of "
              "members stressed; at 1937, main_candidates/tables/label_changes.csv's variants.",
              "src/diagnostics/selection_summary.py"])


def steps_table() -> None:
    sp.write(reference_phases(), OUT / "tables" / "reference_phases.csv",
             ["Reference datings per period (thesis tab:references): phases with at least one month in the period, the "
              "months they cover, their share of the period and the mean months in the period per phase.",
              "src/diagnostics/selection_summary.py"])
    sp.write(steps(), OUT / "tables" / "steps.csv",
             ["The three steps of the choice (STEPS): first places and mean rank within each step's field, position and "
              "mean rank of 18, labels changed 1963 against 1970 start, persistence of the 1970-start walk-forward labels "
              "(validation periods). From the stored comparisons, ranking, stability and persistence tables; written "
              "after the pre-2000 results were seen.", "src/diagnostics/selection_summary.py"])


if __name__ == "__main__":
    commands = {"walkforward": walkforward, "tables": tables, "steps": steps_table, "accuracy": accuracy_table,
                "stability2000": stability_table}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: python -m src.diagnostics.selection_summary {{{','.join(commands)}}}")
    commands[sys.argv[1]]()
