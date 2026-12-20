"""Band widths and results by distance to retirement for the regime models and the simple signals.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, portfolio, simulate_strategies, simulate_two_asset, model_variants, volatility_control
from src.simulate_strategies import BASE, DELTA_MAX

VARIANTS = (*model_variants.FINAL_MODELS, "jump_lambda50", "hmm_returns")
OUT = model_variants.DIAGNOSTICS_ROOT / "band_and_age" / "tables"
NET_BP = results_tables.NET_BP
TCS = results_tables.TC_BP
WEALTH_AGES = (45, 55, 67)
AGE_BANDS = (("25-44", 25, 44), ("45-54", 45, 54), ("55-67", 55, 66))
INSTITUTIONAL = ("B", "C", "D")
PRIVATE = ("B2", "C2", "D2")
REFERENCE = {"B": "A", "C": "A", "D": "A", "B2": "A2", "C2": "A2", "D2": "A2"}
SOURCE = {"A2": "A", "B2": "B", "C2": "C", "D2": "D"}
CONTROLS = ("A", "B", "D", "A2", "B2", "D2")


def wealth_at(sim: dict, ctx: dict, tc_bp: float, months) -> np.ndarray:
    turnover = sim["turnover"]
    drag = turnover.sum(axis=1) / (turnover.shape[1] / 12) * tc_bp / 1e4 / 12
    taxed = portfolio.pal_accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"],
                                     sim.get("initial_value", 0.0), sim.get("tax_year_end"),
                                     price_level=sim.get("price_level"))
    return taxed["wealth"][:, list(months)]


def age_months(ages=WEALTH_AGES) -> list[int]:
    return [(a - simulate_strategies.START_AGE) * 12 - 1 for a in ages]


class Simulator:

    def __init__(self, ctx: dict):
        self.ctx = ctx
        self.glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
        self.hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"],
                                                 ctx["unhedged"], ctx["rates"], self.glidepath.columns)
        self.private_hist, self.e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        self.tables = {}

    def table(self, private: bool, delta_max: float) -> dict:
        key = (private, delta_max)
        if key not in self.tables:
            self.tables[key] = (simulate_two_asset.state_weights(self.e2, self.ctx["ages"], delta_max) if private else
                                portfolio.tilt_state_weights(self.glidepath, self.ctx["ages"], delta_max))
        return self.tables[key]

    def run(self, strategy: str, delta_max: float) -> dict:
        private = strategy.endswith("2")
        table = self.table(private, delta_max)
        states = self.ctx["states"][SOURCE.get(strategy, strategy)]
        sim = portfolio.simulate_paths(self.private_hist if private else self.hist, self.ctx["indices"],
                                       table["weights"], states, self.ctx["contributions"], **portfolio.tax_inputs(self.ctx))
        return {"sim": sim, "achieved": results_tables.held(table, sim, "achieved"),
                "capped": results_tables.held(table, sim, "capped")}


def context(name: str, n_paths: int) -> dict:
    model_variants.use(name)
    model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
    ctx = simulate_strategies.setup(n_paths)
    ctx["states"]["D"] = volatility_control.d_states(ctx["hedged"].index)[ctx["indices"]]
    return ctx


def summarise(run: dict, ctx: dict) -> dict:
    out = {"paths": {tc: results_tables.path_table(run["sim"], run["achieved"], run["capped"], ctx, tc)
                     for tc in results_tables.COMPUTED_BP},
           "wealth": {tc: wealth_at(run["sim"], ctx, tc, age_months()) for tc in results_tables.COMPUTED_BP},
           "achieved": run["achieved"]}
    for tc in results_tables.COMPUTED_BP:
        if not np.array_equal(out["wealth"][tc][:, -1], out["paths"][tc]["terminal_wealth"].to_numpy()):
            raise AssertionError("gate: wealth at 67 differs from terminal wealth")
    return out


def simulate(ctx: dict, strategies) -> dict:
    sim = Simulator(ctx)
    results = {}
    for strategy in strategies:
        private = strategy.endswith("2")
        bands = (0.0,) if strategy in ("A", "A2") else (portfolio.PRIVATE_BAND,) if private else DELTA_MAX
        for delta_max in bands:
            results[(strategy, delta_max)] = summarise(sim.run(strategy, delta_max), ctx)
    return results


def stored_runs(name: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if name is None:
        runs, private = (pd.read_parquet(p) for p in volatility_control.runs_paths())
        volatility_control.check_tagged(runs, "D runs")
    else:
        runs = pd.read_parquet(model_variants.subdir("simulation", name) / "runs.parquet")
        private = pd.read_parquet(model_variants.subdir("simulation", name) / "runs_private.parquet")
        model_variants.check_tagged(runs, "runs.parquet", name)
        model_variants.check_tagged(private, "runs_private.parquet", name)
    out = []
    for table, grid in ((runs, {k: BASE[k] for k in ("split", "hedge", "alternatives")}),
                        (private, simulate_two_asset.PRIVATE_GRID)):
        keep = (table["rebal_freq"] == BASE["rebal_freq"]).to_numpy().copy()
        for col, value in grid.items():
            keep &= (table[col] == value).to_numpy()
        out.append(table[keep].rename(columns={"sharpe_gross": "sharpe"}))
    return out[0], out[1]


def check_stored(results: dict, runs: tuple[pd.DataFrame, pd.DataFrame], strategies) -> int:
    rows = 0
    for (strategy, delta_max), res in results.items():
        if strategy not in strategies:
            continue
        table = runs[1] if strategy.endswith("2") else runs[0]
        stored = table[(table["strategy"] == strategy) & (table["delta_max"] == delta_max)]
        stored = stored.set_index("path_id").sort_index()
        mine = res["paths"][0]
        if len(stored) == 0 or not stored.index.equals(mine.index):
            raise AssertionError(f"gate: no stored runs or other paths for {strategy} {delta_max}")
        for metric in results_tables.STORED_METRICS:
            if not np.array_equal(mine[metric].to_numpy(), stored[metric].to_numpy()):
                np.testing.assert_allclose(mine[metric], stored[metric], rtol=1e-12, atol=1e-15,
                                           err_msg=f"gate: {strategy} {delta_max} {metric} differs from its runs")
        rows += len(stored)
    return rows


def check_tables(name: str, results: dict) -> int:
    checked = 0
    band = results_tables.read_table(model_variants.subdir("tables", name) / "band_sensitivity.csv")
    for _, row in band[band["delta_max"] > 0].iterrows():
        s = results[(row["strategy"], row["delta_max"])]["paths"][row["tc_bp"]]
        a = results[("A", 0.0)]["paths"][row["tc_bp"]]
        for value, expected in (((s["terminal_wealth"] - a["terminal_wealth"]).mean(), row["wealth_diff_mean"]),
                                (s["sharpe"].mean() - a["sharpe"].mean(), row["sharpe_improvement"])):
            if not np.isclose(value, expected, rtol=1e-9, atol=1e-9):
                raise AssertionError(f"gate: {name} band_sensitivity {row['strategy']} {row['delta_max']}")
            checked += 1
    timing = results_tables.read_table(model_variants.subdir("tables", name) / "retirement_timing.csv")
    mine = retirement_timing(name, results).set_index(["comparison", "tc_bp", "years_to_retirement", "metric"])
    for _, row in timing[timing["comparison"].isin(["C - A", "B - A"])].iterrows():
        got = mine.loc[(row["comparison"], row["tc_bp"], row["years_to_retirement"], row["metric"])]
        if got["n_paths"] != row["n_paths"] or not np.isclose(got["mean"], row["mean"], rtol=1e-9, atol=1e-12):
            raise AssertionError(f"gate: {name} retirement_timing {row['comparison']} {row['years_to_retirement']}")
        checked += 1
    return checked


def paired(diff) -> dict:
    out = results_tables.paired(diff)
    diff = np.asarray(diff)
    sd = diff.std(ddof=1) if len(diff) > 1 else np.nan
    half = 1.96 * sd / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    return {**out, "std": sd, "ci95_low": out["mean"] - half, "ci95_high": out["mean"] + half}


def band_widths(name: str, results: dict, strategies=INSTITUTIONAL) -> pd.DataFrame:
    rows = []
    for strategy, delta_max, tc in [(s, d, t) for s in strategies for d in DELTA_MAX for t in TCS]:
        s, a = results[(strategy, delta_max)]["paths"][tc], results[("A", 0.0)]["paths"][tc]
        common = {"variant": name if strategy == "C" else "all", "strategy": strategy, "delta_max": delta_max,
                  "tc_bp": tc, "achieved_delta_mean": s["achieved_delta_mean"].mean(),
                  "share_capped": s["share_capped"].mean(), "sharpe_improvement": s["sharpe"].mean() - a["sharpe"].mean()}
        for metric in results_tables.PAIRED_METRICS:
            rows.append({**common, "metric": metric, **results_tables.paired(s[metric] - a[metric])})
    return pd.DataFrame(rows)


def timing_bins(paths: pd.DataFrame) -> pd.Series:
    return results_tables.timing_bins({("A", 0.0, BASE["rebal_freq"], 0): paths})


def base_band(strategy: str) -> float:
    return results_tables.DELTA_OF[strategy]


def retirement_timing(name: str, results: dict, strategies=INSTITUTIONAL + PRIVATE) -> pd.DataFrame:
    rows = []
    for strategy in strategies:
        ref = REFERENCE[strategy]
        bins = timing_bins(results[(ref, 0.0)]["paths"][0])
        for tc, metric in [(t, m) for t in TCS for m in results_tables.PAIRED_METRICS]:
            diff = results[(strategy, base_band(strategy))]["paths"][tc][metric] - results[(ref, 0.0)]["paths"][tc][metric]
            for label in bins.cat.categories:
                rows.append({"variant": name if strategy in ("C", "C2") else "all", "comparison": f"{strategy} - {ref}",
                             "binned_by": ref, "tc_bp": tc, "years_to_retirement": label, "metric": metric,
                             **paired(diff[bins == label])})
    return pd.DataFrame(rows)


def wealth_by_age(name: str, results: dict, strategies=INSTITUTIONAL + PRIVATE) -> pd.DataFrame:
    rows = []
    for strategy, tc in [(s, t) for s in strategies for t in TCS]:
        ref = REFERENCE[strategy]
        mine, theirs = results[(strategy, base_band(strategy))]["wealth"][tc], results[(ref, 0.0)]["wealth"][tc]
        for i, age in enumerate(WEALTH_AGES):
            rows.append({"variant": name if strategy in ("C", "C2") else "all", "comparison": f"{strategy} - {ref}",
                         "tc_bp": tc, "age": age, "median_wealth": np.median(mine[:, i]),
                         "median_wealth_reference": np.median(theirs[:, i]), **paired(mine[:, i] - theirs[:, i])})
    return pd.DataFrame(rows)


def tilt_by_age(name: str, results: dict, ages, strategies=INSTITUTIONAL + PRIVATE) -> pd.DataFrame:
    rows = []
    ages = np.asarray(ages)
    for strategy in strategies:
        achieved = results[(strategy, base_band(strategy))]["achieved"]
        for band, lo, hi in AGE_BANDS:
            months = (ages >= lo) & (ages <= hi)
            x = achieved[:, months]
            rows.append({"variant": name if strategy in ("C", "C2") else "all", "strategy": strategy,
                         "band": base_band(strategy), "age_band": band, "n_months": int(months.sum()),
                         "mean_tilt": x.mean(), "share_derisked": (x < 0).mean(), "share_raised": (x > 0).mean()})
    return pd.DataFrame(rows)


NOTES = {
    "common": [
        "Band widths and results by age under the current design (src/diagnostics/band_by_age.py): the tilt into "
        "government and mortgage bonds; the private investor in MSCI World and SBWGU, both unhedged in DKK. The simulation "
        "paths (5,000, seed 20261001), base split, hedge and alternatives, monthly rebalancing; 1% real wage growth; "
        "wealth in 2024 DKK. tc_bp 0 is gross, 20 net (analysis.path_table). variant all: B, D and their private "
        "versions, the same in every variant (gate).",
        results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE,
        "Gates: the gross per-path metrics of A, B, C, D, A2, B2, C2 and D2 equal the stored runs exactly (so the "
        "stored simulation outputs are those of the current design); band_sensitivity.csv and the C - A, B - A "
        "rows of retirement_timing.csv are reproduced.",
    ],
    "band_widths.csv": ["B, C and D against A at delta_max 2.5 to 30pp. achieved_delta_mean and share_capped: means over "
                        "paths of the per-path values of runs.parquet; sharpe_improvement: mean Sharpe minus A's."],
    "retirement_timing.csv": ["Paths grouped by the reference's gross months_to_retirement_at_worst (binned_by: A for B, "
                              "C, D at 5pp; A2 for B2, C2, D2 at the 100pp band), five-year bins over the final 20 "
                              "years. ci95_low, ci95_high: mean +/- 1.96 std / sqrt(n_paths), describing the spread across "
                              "paths; not a significance test."],
    "wealth_by_age.csv": ["Wealth at the birthday (after the last contribution before it; 67 is terminal wealth), "
                          "per path, then the paired statistics; median_wealth and median_wealth_reference are the "
                          "medians across paths."],
    "tilt_by_age.csv": ["Achieved tilt at the base band (B, C, D: 5pp; B2, C2, D2: equity weight minus E2(a), 100pp band "
                        "capped to [0, 1]), over all paths and months of the age band (55-67: ages 55 to 66). "
                        "share_derisked: months with an achieved tilt below zero."],
}


def main(n_paths: int = simulate_strategies.N_PATHS) -> dict[str, pd.DataFrame]:
    start = time.perf_counter()
    active, active_start = model_variants.current(), model_variants.training_start_setting()
    tables = {k: [] for k in ("band_widths.csv", "retirement_timing.csv", "wealth_by_age.csv", "tilt_by_age.csv")}
    gate_rows, gate_values = 0, 0
    try:
        controls, indices = None, None
        for name in VARIANTS:
            if model_variants.design(name) != model_variants.CURRENT_DESIGN:
                raise ValueError(f"{name} is not in the current design")
            ctx = context(name, n_paths)
            if indices is None:
                indices = ctx["indices"]
                controls = simulate(ctx, CONTROLS)
                gate_rows += check_stored(controls, stored_runs(None), ("A", "B", "D", "A2", "B2", "D2"))
            elif not np.array_equal(indices, ctx["indices"]):
                raise AssertionError(f"gate: the paths of {name} differ")
            mine = simulate(ctx, ("A", "A2", "C", "C2"))
            gate_rows += check_stored(mine, stored_runs(name), ("A", "B", "C", "A2", "B2", "C2"))
            for key in (("A", 0.0), ("A2", 0.0)):
                if not mine[key]["paths"][0].equals(controls[key]["paths"][0]):
                    raise AssertionError(f"gate: {key[0]} of {name} differs")
            results = {**controls, **{k: v for k, v in mine.items() if k[0] in ("C", "C2")}}
            gate_values += check_tables(name, results)
            first = name == VARIANTS[0]
            strategies = INSTITUTIONAL + PRIVATE if first else ("C", "C2")
            tables["band_widths.csv"].append(band_widths(name, results, [s for s in INSTITUTIONAL if s in strategies]))
            tables["retirement_timing.csv"].append(retirement_timing(name, results, strategies))
            tables["wealth_by_age.csv"].append(wealth_by_age(name, results, strategies))
            tables["tilt_by_age.csv"].append(tilt_by_age(name, results, ctx["ages"], strategies))
            print(f"  {name}: {time.perf_counter() - start:.0f} s")
    finally:
        model_variants.use(active)
        model_variants.use_training_start(active_start)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for file, frames in tables.items():
        out[file] = pd.concat(frames, ignore_index=True)
        results_tables.write_table(out[file], OUT / file, NOTES["common"] + NOTES[file])
    print(f"4 tables in {OUT.relative_to(model_variants.ROOT).as_posix()} in {time.perf_counter() - start:.0f} s; "
          f"gate: {gate_rows:,} stored rows reproduced, {gate_values} the summary tables values reproduced")
    return out


if __name__ == "__main__":
    main()
