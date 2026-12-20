"""The regime models scored on the validation periods 1980-2000, 1985-2000 and 1990-2000, each model estimated on
data up to the start of the period (tab:validation_ba).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import regime, model_variants
from src.diagnostics import consensus_membership as cm, crash_reentry_rules as fc, bond_signal_2022 as lim
from src.diagnostics import regime_accuracy as rq

OUT = model_variants.DIAGNOSTICS_ROOT / "selection_pre2000"
DATA_END = "2000-09"
STARTS = {"1985": "1985-09", "1980": "1980-09", "1990": "1990-09"}
MAIN = "1985"
LAMBDAS = (5, 10, 20, 35, 50)
RETURNS = tuple(f"jump_lambda{lam}" for lam in LAMBDAS)
MACRO = tuple(f"jump_macro_lambda{lam}" for lam in LAMBDAS)
SINGLES = (*RETURNS, *MACRO, "hmm_returns", "hmm_macro")

ENSEMBLES = {
    "consensus_5": (RETURNS, 5),
    "consensus_3": (("jump_lambda5", "jump_lambda20", "jump_lambda50"), 3),
    "consensus_2": (("jump_lambda5", "jump_lambda50"), 2),
    "scaled_ensemble": (RETURNS, 3),
    "macro_consensus_5": (MACRO, 5),
    "macro_scaled_ensemble": (MACRO, 3),
}
CANDIDATES = (*SINGLES, *ENSEMBLES)
DISPLAY = {**{f"jump_lambda{lam}": f"Jump model, λ = {lam}" for lam in LAMBDAS},
           **{f"jump_macro_lambda{lam}": f"Macro jump model, λ = {lam}" for lam in LAMBDAS},
           "hmm_returns": "HMM, returns-only", "hmm_macro": "HMM, macro", "consensus_5": "Consensus",
           "consensus_3": "Consensus (λ 5, 20, 50)", "consensus_2": "Consensus (λ 5, 50)",
           "scaled_ensemble": "Scaled ensemble (majority, 3 of 5)", "macro_consensus_5": "Macro Consensus",
           "macro_scaled_ensemble": "Macro scaled ensemble (majority, 3 of 5)"}
REFERENCES = cm.REFERENCES
RANKED = cm.RANKED
DECIMALS = cm.DECIMALS
TEST = rq.ANALYSIS
STORED_WF = model_variants.ROBUSTNESS_ROOT / "battery" / "checks" / "walk_forward_labels_members.csv"


def members_of(name: str) -> int:
    return len(ENSEMBLES[name][0]) if name in ENSEMBLES else 1


def candidate_labels(singles: pd.DataFrame) -> pd.DataFrame:
    out = singles[list(SINGLES)].astype(int).copy()
    for name, (members, need) in ENSEMBLES.items():
        out[name] = (singles[list(members)].sum(axis=1) >= need).astype(int)
    return out[list(CANDIDATES)]


def walk_forward(training_end: str) -> pd.DataFrame:
    jobs = [(fc.spec(n, training_end), model_variants.jump_penalty(n), DATA_END) for n in SINGLES]
    results = lim.parallel(jobs)
    table = pd.DataFrame({n: lim.monthly(r) for n, r in zip(SINGLES, results)})
    first = (pd.Period(training_end, "M") + 1).start_time
    return table.loc[first:pd.Period(DATA_END, "M").start_time]


def check_walk_forward(labels_1980: pd.DataFrame) -> dict:
    stored = pd.read_csv(STORED_WF, parse_dates=["Date"], index_col="Date")
    stored = stored.loc[labels_1980.index[0]:labels_1980.index[-1], list(RETURNS)].astype(int)
    mine = labels_1980[list(RETURNS)].astype(int)
    if not mine.index.equals(stored.index) or not mine.equals(stored):
        raise AssertionError("gate: the 1980 walk-forward labels differ from walk_forward_labels_members.csv")
    return {"check": "1980 walk-forward labels of the five returns-only members = battery's walk_forward_labels_members.csv",
            "n_checked": int(mine.size)}


def references(first: str, last: str) -> dict:
    phases, _ = rq.chronology()
    lt = rq.lt_phases(rq.lt_chronology(rq.LT_UP, rq.LT_DOWN)[1])
    episodes = rq._as_months(regime.TRAINING_EPISODES if pd.Period(last, "M") <= pd.Period(rq.TRAINING[1], "M")
                             else regime.ANALYSIS_EPISODES)
    return {"bear": phases, "lt_bear": lt, "episodes": episodes, "nber": rq.nber_phases()}


def scores(labels: pd.DataFrame, months: pd.DatetimeIndex, refs: dict, period: str) -> pd.DataFrame:
    rows = []
    for name in CANDIDATES:
        lab = labels[name]
        if lab.reindex(months).isna().any():
            raise ValueError(f"{name}: labels missing in {period}")
        row = {"period": period, "candidate": name, "model": DISPLAY[name], "members": members_of(name),
               "months": len(months), "share_stressed": float(lab.reindex(months).mean())}
        for ref, phases in refs.items():
            agree = rq.agreement_scores(lab, phases, months)
            row.update({f"{ref}_f1": rq.phase_scores(lab, phases, months)["f1"],
                        f"{ref}_balanced_accuracy": agree["balanced_accuracy"],
                        f"{ref}_concordance": agree["concordance"],
                        f"{ref}_concordance_excess": agree["concordance"] - agree["concordance_independent"]})
        rows.append(row)
    return pd.DataFrame(rows)


def comparisons(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, t in table.groupby("period", sort=False):
        t = t.set_index("candidate")
        for ref, ref_name in REFERENCES.items():
            for measure, measure_name in RANKED.items():
                values = t[f"{ref}_{measure}"].round(DECIMALS)
                ranks = values.rank(ascending=False, method="min")
                for name in t.index:
                    rows.append({"period": period, "comparison": f"{measure_name}, {ref_name}", "candidate": name,
                                 "value": float(t.loc[name, f"{ref}_{measure}"]), "rank": int(ranks[name]),
                                 "first": bool(ranks[name] == 1)})
    return pd.DataFrame(rows)


def ranking(comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, c in comp.groupby("period", sort=False):
        g = c.groupby("candidate").agg(first_places=("first", "sum"), mean_rank=("rank", "mean"))
        g["members"] = [members_of(n) for n in g.index]
        g = g.sort_values(["first_places", "members", "mean_rank"], ascending=[False, True, True])
        g["position"] = np.arange(1, len(g) + 1)
        top = g.iloc[0]
        g["tie_broken_by"] = ""
        tied = g[g["first_places"] == top["first_places"]]
        if len(tied) > 1:
            same = tied[tied["members"] == top["members"]]
            g.loc[g.index[0], "tie_broken_by"] = "mean rank" if len(same) > 1 else "fewer members"
        for name, r in g.iterrows():
            rows.append({"period": period, "position": int(r["position"]), "candidate": name, "model": DISPLAY[name],
                         "members": int(r["members"]), "first_places": int(r["first_places"]),
                         "mean_rank": float(r["mean_rank"]), "tie_broken_by": r["tie_broken_by"]})
    return pd.DataFrame(rows)


def winners(rank: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, r in rank.groupby("period", sort=False):
        r = r.set_index("position")
        w, u, third = r.loc[1], r.loc[2], r.loc[3]
        c = comp[comp["period"] == period].pivot(index="comparison", columns="candidate", values="value")
        diff = c[w["candidate"]] - c[u["candidate"]]
        rows.append({"period": period, "winner": w["model"], "winner_first_places": w["first_places"],
                     "winner_mean_rank": w["mean_rank"], "runner_up": u["model"],
                     "runner_up_first_places": u["first_places"], "runner_up_mean_rank": u["mean_rank"],
                     "third": third["model"], "third_first_places": third["first_places"],
                     "margin_first_places": int(w["first_places"] - u["first_places"]),
                     "winner_ahead_in_comparisons": int((diff.round(DECIMALS) > 0).sum()),
                     "runner_up_ahead_in_comparisons": int((diff.round(DECIMALS) < 0).sum()),
                     "mean_value_difference": float(diff.mean()), "largest_runner_up_lead": float(-diff.min()),
                     "tie_broken_by": w["tie_broken_by"]})
    return pd.DataFrame(rows)


def stability(rank: pd.DataFrame, validation: list[str]) -> pd.DataFrame:
    pos = rank.pivot(index="candidate", columns="period", values="position")
    rows = []
    for i, a in enumerate(validation):
        for b in [*validation[i + 1:], "2000-2026 (test)"]:
            rows.append({"period_a": a, "period_b": b,
                         "spearman_positions": float(pos[a].corr(pos[b], method="spearman")),
                         "same_winner": bool(pos[a].idxmin() == pos[b].idxmin()),
                         "top3_overlap": len(set(pos[a].nsmallest(3).index) & set(pos[b].nsmallest(3).index))})
    return pd.DataFrame(rows)


def episodes(periods: dict[str, pd.DatetimeIndex]) -> pd.DataFrame:
    rows = []
    for period, months in periods.items():
        refs = references(f"{months[0]:%Y-%m}", f"{months[-1]:%Y-%m}")
        for ref, phases in refs.items():
            inside = [(n, a, b) for n, a, b in phases if b >= months[0] and a <= months[-1]]
            covered = sum(((months >= a) & (months <= b)).sum() for _, a, b in inside)
            rows.append({"period": period, "reference": REFERENCES[ref], "phases": len(inside),
                         "positive_months": int(covered), "months": len(months),
                         "share_positive": covered / len(months),
                         "phase_dates": "; ".join(f"{a:%Y-%m} to {b:%Y-%m}" for _, a, b in inside)})
    return pd.DataFrame(rows)


def test_labels() -> pd.DataFrame:
    out = {}
    for name in CANDIDATES:
        lab, _ = rq.load_signal(name, model_variants.DEFAULT_TRAINING_START)
        out[name] = (lab >= ENSEMBLES[name][1]).astype(int) if model_variants.scaled(name) else lab.astype(int)
    return pd.DataFrame(out)


def check_test(table: pd.DataFrame) -> dict:
    stored = pd.read_csv(cm.OUT / "ensembles.csv", comment="#")
    stored = stored[(stored["ensemble"] == "Consensus (5 members)") & (stored["period"] == "2000-2026")].iloc[0]
    mine = table[table["candidate"] == "consensus_5"].iloc[0]
    n = 0
    for ref in REFERENCES:
        for measure in RANKED:
            if not np.isclose(mine[f"{ref}_{measure}"], stored[f"{ref}_{measure}"], rtol=0, atol=1e-6):
                raise AssertionError(f"gate: Consensus' 2000-2026 {ref}_{measure} differs from ensembles.csv")
            n += 1
    return {"check": "Consensus' 2000-2026 scores = consensus_membership ensembles.csv (12 comparisons)", "n_checked": n}


def write(table: pd.DataFrame, path, notes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=False, float_format="%.6f")
    print(path.relative_to(model_variants.ROOT).as_posix(), len(table), "rows")


def period_name(start: str) -> str:
    return f"{start}-10 to {DATA_END}"


def main() -> None:
    t0 = time.perf_counter()
    labels, gates = {}, []
    for start, training_end in STARTS.items():
        singles = walk_forward(training_end)
        labels[start] = candidate_labels(singles)
        write(labels[start].rename_axis("Date").reset_index(), OUT / "labels" / f"walk_forward_labels_{start}.csv",
              [f"Walk-forward monthly labels (1 stressed), first fit on 1970-01 to {training_end}, refitted every "
               f"September on an expanding window from 1970, data to {DATA_END} (src/diagnostics/validation_periods.py)."])
        print(f"{start}: walk-forward done, {(time.perf_counter() - t0) / 60:.1f} min")
    gates.append(check_walk_forward(labels["1980"]))
    periods = {period_name(s): rq._months((pd.Period(STARTS[s], "M") + 1).strftime("%Y-%m"), DATA_END) for s in STARTS}
    validation = list(periods)
    table = pd.concat([scores(labels[s], periods[period_name(s)], references(*(f"{m:%Y-%m}" for m in
                      (periods[period_name(s)][0], periods[period_name(s)][-1]))), period_name(s)) for s in STARTS])
    test_months = rq._months(*TEST)
    test = scores(test_labels(), test_months, references(*TEST), "2000-2026 (test)")
    gates.append(check_test(test))
    table = pd.concat([table, test], ignore_index=True)
    comp = comparisons(table)
    rank = ranking(comp)
    win = winners(rank, comp)
    stab = stability(rank, validation)
    eps = episodes({**periods, "2000-2026 (test)": test_months})
    top = win.set_index("period")
    picks = set()
    for p in validation:
        picks |= {top.loc[p, "winner"], top.loc[p, "runner_up"]}
    test_rank = rank[rank["period"] == "2000-2026 (test)"].set_index("model")
    tp = table[table["period"] == "2000-2026 (test)"].set_index("model")
    test_rows = []
    for model in sorted(picks, key=lambda m: test_rank.loc[m, "position"]):
        roles = [f"{'winner' if top.loc[p, 'winner'] == model else 'runner-up'} {p}" for p in validation
                 if model in (top.loc[p, "winner"], top.loc[p, "runner_up"])]
        test_rows.append({"model": model, "role_before_2000": "; ".join(roles),
                          "test_position": int(test_rank.loc[model, "position"]),
                          "test_first_places": int(test_rank.loc[model, "first_places"]),
                          **{c: tp.loc[model, c] for c in tp.columns if any(c.startswith(f"{r}_") for r in REFERENCES)}})
    test_table = pd.DataFrame(test_rows)

    rule = ("Rule: first in the most of the 12 comparisons (F1, balanced accuracy, concordance excess against the "
            "Pagan-Sossounov and Lunde-Timmermann (20/15) bear phases, our stress episodes and NBER recessions) wins; "
            "equal values to six decimals all count as first; ties go to fewer members, then (new here) to the lower "
            "mean rank over the 12 comparisons.")
    source = ("Validation periods: walk-forward labels (first fit 1970-01 to the September before, refitted every "
              "September, expanding window, data to 2000-09). Test period 2000-10 to 2026-08: the stored labels "
              "(1970 start). Scaled ensembles scored at their majority (3 of 5).")
    out = OUT / "tables"
    write(table, out / "scores.csv", ["Every candidate's scores per period; concordance_excess = concordance minus its "
                                      "value under independence.", source])
    write(comp, out / "comparisons.csv", ["The 12 comparisons per period: value, rank (1 best) and first place.",
                                          rule, source])
    write(rank, out / "ranking.csv", ["The full ranking per period by first places and mean rank.", rule, source])
    write(win, out / "winners.csv", ["Winner, runner-up and third per period, and the margins between winner and "
                                     "runner-up (value differences are winner minus runner-up over the 12 comparisons).",
                                     rule, source])
    write(stab, out / "stability.csv", ["Agreement of the rankings between periods: Spearman correlation of the "
                                        "positions of the 18 candidates, same winner, overlap of the top three.", rule])
    write(eps, out / "episodes.csv", ["Phases of each reference with at least one month in the period, the months "
                                      "they cover and their dates. Few phases make the ranking noisy.", source])
    write(test_table, out / "test_period.csv", ["The winners and runners-up of the validation periods on the test "
                                                "period 2000-2026: position and first places in the ranking, and the "
                                                "scores.", rule, source])
    write(pd.DataFrame(gates), out / "gate.csv", ["Gates of src/diagnostics/validation_periods.py; every check passed."])
    print(win.to_string().encode("ascii", "replace").decode())
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
