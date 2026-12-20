"""Accuracy of combinations of the five jump models (which members Consensus needs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import regime, model_variants
from src.diagnostics import regime_accuracy as rq

OUT = model_variants.DIAGNOSTICS_ROOT / "consensus_membership" / "tables"
START = model_variants.DEFAULT_TRAINING_START
LAMBDAS = (5, 10, 20, 35, 50)
ENSEMBLES = {"Consensus (λ 5, 20, 50)": (5, 20, 50), "Consensus (λ 5, 50)": (5, 50),
             "Consensus (5 members)": (5, 10, 20, 35, 50)}
CONSENSUS = "Consensus (λ 5, 20, 50)"
PERIODS = {"1970-2000": rq.TRAINING, "2000-2026": rq.ANALYSIS}
DECIDING = "2000-2026"
REFERENCES = {"bear": "Bear phases, Pagan–Sossounov rules", "lt_bear": "Bear phases, Lunde–Timmermann rules (20/15)", "episodes": "stress episodes",
              "nber": "NBER recessions"}
RANKED = {"f1": "F1", "balanced_accuracy": "balanced accuracy", "concordance_excess": "concordance excess"}
DECIMALS = 6


def members() -> pd.DataFrame:
    labels = {lam: rq.load_signal(f"jump_lambda{lam}", START)[0] for lam in LAMBDAS}
    return pd.DataFrame(labels).dropna().astype(int)


def ensemble(table: pd.DataFrame, lambdas: tuple[int, ...]) -> pd.Series:
    return table[list(lambdas)].min(axis=1).astype(int)


def references() -> dict[str, dict]:
    phases, _ = rq.chronology()
    lt = rq.lt_phases(rq.lt_chronology(rq.LT_UP, rq.LT_DOWN)[1])
    nber = rq.nber_phases()
    episodes = {"1970-2000": rq._as_months(regime.TRAINING_EPISODES), "2000-2026": rq._as_months(regime.ANALYSIS_EPISODES)}
    return {p: {"bear": phases, "lt_bear": lt, "episodes": episodes[p], "nber": nber} for p in PERIODS}


def months_of(period: str) -> pd.DatetimeIndex:
    return rq._months(*PERIODS[period])


def gate_labels(table: pd.DataFrame) -> int:
    stored = pd.read_csv(model_variants.labels_path(model_variants.ALL_THREE), parse_dates=["Date"], index_col="Date")["label"]
    mine = ensemble(table, ENSEMBLES[CONSENSUS]).reindex(stored.index)
    if mine.isna().any() or not mine.astype(int).equals(stored.astype(int)):
        raise AssertionError("gate: Consensus from the members differs from consensus_3's stored labels")
    return len(stored)


def lambda20_months(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period in PERIODS:
        t = table.reindex(months_of(period))
        hit = t[(t[5] == 1) & (t[50] == 1) & (t[20] == 0)]
        rows += [{"period": period, "month": f"{m:%Y-%m}", "lambda5": 1, "lambda20": 0, "lambda50": 1,
                  "lambda10": int(hit.loc[m, 10]), "lambda35": int(hit.loc[m, 35])} for m in hit.index]
    return pd.DataFrame(rows, columns=["period", "month", "lambda5", "lambda20", "lambda50", "lambda10", "lambda35"])


def nesting(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period in PERIODS:
        t = table.reindex(months_of(period))
        broken_50_20 = (t[50] == 1) & (t[20] == 0)
        broken_20_5 = (t[20] == 1) & (t[5] == 0)
        for m in t.index[broken_50_20 | broken_20_5]:
            rows.append({"period": period, "month": f"{m:%Y-%m}", "lambda5": int(t.loc[m, 5]),
                         "lambda20": int(t.loc[m, 20]), "lambda50": int(t.loc[m, 50]),
                         "breaks": "; ".join(b for b, f in (("λ50 stressed, λ20 calm", broken_50_20[m]),
                                                            ("λ20 stressed, λ5 calm", broken_20_5[m])) if f)})
    return pd.DataFrame(rows, columns=["period", "month", "lambda5", "lambda20", "lambda50", "breaks"])


def spells(labels: pd.Series) -> dict[str, float]:
    a = labels.to_numpy(dtype=int)
    durations = regime.spell_durations(a)
    state = np.concatenate(([a[0]], a[np.flatnonzero(np.diff(a)) + 1]))
    return {"mean_stressed_spell": float(durations[state == 1].mean()) if (state == 1).any() else np.nan,
            "mean_calm_spell": float(durations[state == 0].mean()) if (state == 0).any() else np.nan,
            "share_stressed": float(a.mean()), "switches_per_year": float((np.diff(a) != 0).sum() / (len(a) / 12))}


def ensembles(table: pd.DataFrame, refs: dict) -> pd.DataFrame:
    rows = []
    consensus = ensemble(table, ENSEMBLES[CONSENSUS])
    for name, lambdas in ENSEMBLES.items():
        labels = ensemble(table, lambdas)
        for period in PERIODS:
            months = months_of(period)
            row = {"ensemble": name, "members": len(lambdas), "period": period, "months": len(months),
                   "share_differs_from_consensus": float((labels.reindex(months) != consensus.reindex(months)).mean()),
                   "months_differ_from_consensus": int((labels.reindex(months) != consensus.reindex(months)).sum())}
            for ref, phases in refs[period].items():
                f1 = rq.phase_scores(labels, phases, months)["f1"]
                agree = rq.agreement_scores(labels, phases, months)
                row.update({f"{ref}_f1": f1, f"{ref}_balanced_accuracy": agree["balanced_accuracy"],
                            f"{ref}_concordance": agree["concordance"],
                            f"{ref}_concordance_independent": agree["concordance_independent"],
                            f"{ref}_concordance_excess": agree["concordance"] - agree["concordance_independent"],
                            f"{ref}_concordance_t": agree["concordance_t"]})
            row.update(spells(labels.reindex(months)))
            rows.append(row)
    return pd.DataFrame(rows)


def gate_scores(table: pd.DataFrame) -> int:

    key = lambda t: t[(t["variant"] == model_variants.ALL_THREE) & (t["training_start"] == START)].iloc[0]
    scores, conc, nber = (key(pd.read_csv(f)) for f in (rq.OUT, rq.CONCORDANCE_OUT, rq.NBER_OUT))
    mine = table[table["ensemble"] == CONSENSUS].set_index("period")
    checks = []
    for period, tag in (("1970-2000", "training"), ("2000-2026", "analysis")):
        r = mine.loc[period]
        for ref in ("bear", "lt_bear", "episodes"):
            checks += [(r[f"{ref}_f1"], scores[f"{ref}_f1_{tag}"]),
                       (r[f"{ref}_balanced_accuracy"], conc[f"{ref}_balanced_accuracy_{tag}"]),
                       (r[f"{ref}_concordance"], conc[f"{ref}_concordance_{tag}"]),
                       (r[f"{ref}_concordance_t"], conc[f"{ref}_concordance_t_{tag}"])]
        checks += [(r["nber_f1"], nber[f"nber_f1_{tag}"]), (r["nber_balanced_accuracy"], nber[f"nber_balanced_accuracy_{tag}"]),
                   (r["nber_concordance"], nber[f"nber_concordance_{tag}"]), (r["nber_concordance_t"], nber[f"nber_concordance_t_{tag}"])]
    for mine_v, stored_v in checks:
        if not np.isclose(mine_v, stored_v, rtol=0, atol=1e-6):
            raise AssertionError(f"gate: Consensus' score {mine_v} differs from the stored {stored_v}")
    return len(checks)


def ranking(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    rows, selected = [], {}
    for period in PERIODS:
        t = table[table["period"] == period].set_index("ensemble")
        firsts = dict.fromkeys(ENSEMBLES, 0)
        for ref, ref_name in REFERENCES.items():
            for measure, measure_name in RANKED.items():
                values = t[f"{ref}_{measure}"].round(DECIMALS)
                top = values[values == values.max()].index.tolist()
                for name in top:
                    firsts[name] += 1
                rows.append({"period": period, "comparison": f"{measure_name}, {ref_name}",
                             **{name: float(t.loc[name, f"{ref}_{measure}"]) for name in ENSEMBLES},
                             "first": "; ".join(top)})
        most = max(firsts.values())
        winner = min((n for n, k in firsts.items() if k == most), key=lambda n: len(ENSEMBLES[n]))
        selected[period] = winner
        rows.append({"period": period, "comparison": "first places (of 12)", **{n: float(k) for n, k in firsts.items()},
                     "first": f"most first places: {winner}"})
    return pd.DataFrame(rows), selected


def write(table: pd.DataFrame, name: str, notes: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        for note in notes:
            f.write(f"# {note}\n")
        table.to_csv(f, index=False, float_format="%.6f")
    print((OUT / name).relative_to(model_variants.ROOT).as_posix())


def main() -> None:
    table = members()
    n_labels = gate_labels(table)
    refs = references()
    l20, nest, ens = lambda20_months(table), nesting(table), ensembles(table, refs)
    n_scores = gate_scores(ens)
    rank, selected = ranking(ens)
    source = ("Stored monthly labels, 1970 start: jump_lambda5, 10, 20, 35, 50 (results/variants/; lambda 10 and 35 "
              "fitted in the robustness runs, unchanged); the month's own label (src/diagnostics/consensus_membership.py).")
    periods = "Periods: 1970-2000 is 1970-01 to 2000-09 (in sample), 2000-2026 is 2000-10 to 2026-08 (out of sample)."
    write(l20, "lambda20_months.csv", [
        "Months in which lambda 5 and lambda 50 are both stressed and lambda 20 is calm (Consensus calm only because of "
        "lambda 20), with lambda 10 and 35 for reference.", source, periods])
    write(nest, "nesting.csv", [
        "Months that are not nested (nested: lambda 50 stressed implies lambda 20 stressed implies lambda 5 stressed), "
        "with the link that breaks.", source, periods])
    write(ens, "ensembles.csv", [
        "Consensus (lambda 5, 20, 50; consensus_3), Consensus (lambda 5, 50: both stressed) and Consensus (5 "
        "members: lambda 5, 10, 20, 35, 50 all stressed). Against the bear phases (bear: Pagan-Sossounov rules; "
        "lt_bear: Lunde-Timmermann rules, 20/15; dated with the Pagan and Sossounov (2003) and Lunde and Timmermann "
        "(2004) rules, applied to the S&P 500 total return, 1970–2026), our stress episodes (episodes) and NBER "
        "recessions (nber): F1, balanced accuracy, concordance, its value under independence, concordance excess (concordance minus that value) and the Newey-West t of the "
        "slope of the phase indicator on the label (regime_quality). Spells cut by the period's ends counted as they "
        "are; switches a year: label changes within the period over its years.",
        f"Gates: Consensus from the members equals consensus_3's stored labels ({n_labels} months); its "
        f"scores reproduce scores.csv, concordance.csv and nber_scores.csv ({n_scores} values).", source, periods])
    write(rank, "ranking.csv", [
        "First places of the three ensembles in the 12 comparisons per period (F1, "
        "balanced accuracy and concordance excess against the four references); equal values to six decimals all "
        "count as first; ties in first places go to the ensemble with fewer members. A descriptive count, not "
        "the basis of the choice of model. No portfolio result is used.", periods])
    print(f"gates: {n_labels} Consensus labels, {n_scores} stored scores reproduced")
    report(table, l20, nest, ens, rank, selected)


def report(table, l20, nest, ens, rank, selected) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n1. lambda 5 and 50 stressed, lambda 20 calm")
    for period in PERIODS:
        months = l20[l20["period"] == period]["month"].tolist()
        n = len(months_of(period))
        print(f"  {period}: {len(months)} of {n} months ({len(months) / n:.1%}): {', '.join(months) or 'none'}")
    print("\n2. Nesting (lambda 50 => lambda 20 => lambda 5)")
    for period in PERIODS:
        n = len(months_of(period))
        broken = nest[nest["period"] == period]
        print(f"  {period}: nested in {n - len(broken)} of {n} months ({(n - len(broken)) / n:.1%}); not nested: "
              f"{len(broken)}")
        for _, r in broken.iterrows():
            print(f"    {r['month']}: λ5 {r['lambda5']}, λ20 {r['lambda20']}, λ50 {r['lambda50']} ({r['breaks']})")
    print("\n3. Ensembles")
    for period in PERIODS:
        t = ens[ens["period"] == period].set_index("ensemble")
        cols = {"share_differs_from_consensus": "differs", "share_stressed": "stressed",
                "mean_stressed_spell": "stressed spell", "mean_calm_spell": "calm spell",
                "switches_per_year": "switches/yr"}
        print(f"\n  {period}")
        print(t[list(cols)].rename(columns=cols).to_string(float_format=lambda v: f"{v:.3f}"))
        for ref, ref_name in REFERENCES.items():
            cells = t.apply(lambda r: f"{r[f'{ref}_f1']:.3f}; {r[f'{ref}_balanced_accuracy']:.3f}; "
                                      f"{r[f'{ref}_concordance']:.3f} (excess {r[f'{ref}_concordance_excess']:+.3f}, "
                                      f"t {r[f'{ref}_concordance_t']:.1f})", axis=1)
            print(f"    {ref_name} (F1; balanced accuracy; concordance):")
            for name, cell in cells.items():
                print(f"      {name:26s} {cell}")
    print("\nRanking")
    for period in PERIODS:
        print(f"\n  {period}")
        print(rank[rank["period"] == period].drop(columns="period").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nMost first places (2000-2026): {selected[DECIDING]}; 1970-2000: {selected['1970-2000']}")


if __name__ == "__main__":
    main()
