"""The strategies at bands of up to the widest tilt the portfolio allows, 59.6pp (tab:band, tab:band_momentum,
fig:band).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, data, portfolio, simulate_strategies, model_variants
from src.diagnostics import band_by_age, robustness_runs, two_asset_calibration
from src.diagnostics.utility_comparison import GAMMAS, certainty_equivalent
from src.simulate_strategies import BASE, DELTA_MAX

OUT = model_variants.DIAGNOSTICS_ROOT / "band_extension" / "tables"
NET_BP = results_tables.NET_BP
METRICS = results_tables.PAIRED_METRICS
GLIDEPATH = simulate_strategies.split_glidepath(data.load_model_glidepath(), simulate_strategies.SPLITS[BASE["split"]])
LIMITS = pd.DataFrame([portfolio.tilt_limits(GLIDEPATH.loc[a]) for a in GLIDEPATH.index], index=GLIDEPATH.index,
                      columns=["up", "down"])
MAX_BAND = float(LIMITS.to_numpy().max())
EXTRA_BANDS = (0.40, 0.50, MAX_BAND)
CHECK_BAND = 1.0
BANDS = (*DELTA_MAX, *EXTRA_BANDS)
TILTED = ("B", "C", "D")
COMPARISONS = (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("C", "D"))
AGE_BANDS = (("25-51", 25, 51), ("52-59", 52, 59), ("60-66", 60, 66))
CALIBRATED_PAIRED = two_asset_calibration.out("paired.csv")
NOTES = ["Strategy C against A, Consensus (variant.MAIN_MODEL) as the signal, its stored labels; B (momentum) and D "
         "(volatility control, src/volatility_control.py) as controls; the 5,000 the simulation "
         "paths (seed 20261001, 36-month blocks); base parameters (50/50 split, MSCI World, EM and high yield hedged 75%, listed "
         "alternatives, monthly rebalancing, PAL tax); terminal wealth at 67 in real 2024 DKK, net of 10bp. The tilt is "
         "capped at the portfolio's limits (alternatives and the loan fixed, no shorting or extra borrowing); "
         f"MAX_BAND = {MAX_BAND:.4f}, the largest limit at any age (all tradable equities at 25 to 51).",
         results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE]


def write(table: pd.DataFrame, file: str, notes: list[str]) -> None:
    robustness_runs.write(table, OUT / file, [*NOTES, *notes])


def band_label(band: float) -> str:
    return "max" if band == MAX_BAND else f"{100 * band:g}pp"


def simulate(ctx: dict) -> dict:
    sim = band_by_age.Simulator(ctx)
    keys = [("A", 0.0), *[(s, b) for s in TILTED for b in (*BANDS, CHECK_BAND)], ("A2", 0.0),
            ("C2", portfolio.PRIVATE_BAND)]
    out = {}
    for key in keys:
        run = sim.run(*key)
        out[key] = {"run": run, "summary": band_by_age.summarise(run, ctx)}
    return out


def gates(results: dict) -> list[dict]:
    summaries = {k: v["summary"] for k, v in results.items()
                 if k[0] in ("A", "A2", "C2") or (k[0] in TILTED and k[1] in DELTA_MAX)}
    rows = band_by_age.check_stored(summaries, band_by_age.stored_runs(model_variants.MAIN_MODEL),
                                     ("A", "B", "C", "A2", "C2"))
    rows_d = band_by_age.check_stored(summaries, band_by_age.stored_runs(None), ("D",))
    out = [{"check": "A, B, C (2.5 to 30pp), A2, C2 gross = stored runs (per path, every metric)", "n_rows": rows},
           {"check": "D (2.5 to 30pp) gross = its stored runs (per path, every metric)", "n_rows": rows_d}]
    for strategy in TILTED:
        wide, check = (results[(strategy, b)]["summary"]["paths"][NET_BP] for b in (MAX_BAND, CHECK_BAND))
        for metric in (*METRICS, "ann_vol", "avg_annual_turnover"):
            if not np.array_equal(wide[metric].to_numpy(), check[metric].to_numpy()):
                raise AssertionError(f"gate: {strategy} at 100pp differs from the widest feasible band ({metric})")
        out.append({"check": f"{strategy} at 100pp = {strategy} at {MAX_BAND:.4f} (per path, net)",
                    "n_rows": len(wide)})
    return out


def paths(results: dict, key) -> pd.DataFrame:
    return results[key]["summary"]["paths"][NET_BP]


def paired_rows(a: pd.DataFrame, b: pd.DataFrame, label: dict) -> list[dict]:
    rows = [{**label, "metric": m, **results_tables.paired(a[m] - b[m])} for m in METRICS]
    rows += [{**label, "metric": f"ce_gamma{g:g}", "n_paths": np.nan,
              "mean": certainty_equivalent(a["terminal_wealth"], g) - certainty_equivalent(b["terminal_wealth"], g),
              "median": np.nan, "share_above_zero": np.nan} for g in GAMMAS]
    return rows


def bands_table(results: dict) -> pd.DataFrame:
    rows = []
    for (s, ref), band in [(c, b) for c in COMPARISONS for b in BANDS]:
        rows += paired_rows(paths(results, (s, band)), paths(results, (ref, 0.0 if ref == "A" else band)),
                            {"comparison": f"{s} - {ref}", "band": band_label(band), "delta_max": band})
    return pd.DataFrame(rows)


def levels_table(results: dict, ctx: dict) -> pd.DataFrame:
    months_age = ctx["ages"]
    b_eq = GLIDEPATH.loc[months_age, list(portfolio.EQUITY_TICKERS)].sum(axis=1).to_numpy()
    e2 = portfolio.private_equity_weight().loc[months_age].to_numpy()
    rows = []
    for key in [("A", 0.0), *[(s, b) for s in TILTED for b in BANDS], ("A2", 0.0), ("C2", portfolio.PRIVATE_BAND)]:
        t = paths(results, key)
        w = t["terminal_wealth"].to_numpy()
        achieved = results[key]["run"]["achieved"]
        base = e2 if key[0].endswith("2") else b_eq
        rows.append({"strategy": key[0], "band": band_label(key[1]) if key[0] in TILTED else f"{100 * key[1]:g}pp",
                     "mean_wealth": w.mean(), "median_wealth": np.median(w), "p5_wealth": np.percentile(w, 5),
                     "mean_max_drawdown": t["max_drawdown"].mean(),
                     "mean_worst_12m_final20y": t["worst_12m_drawdown_final20y"].mean(),
                     **{f"ce_gamma{g:g}": certainty_equivalent(w, g) for g in GAMMAS},
                     "mean_ann_vol": t["ann_vol"].mean(), "mean_sharpe": t["sharpe"].mean(),
                     "mean_turnover": t["avg_annual_turnover"].mean(),
                     "mean_equity_share": (base[None, :] + achieved).mean(),
                     "mean_abs_tilt": np.abs(achieved).mean()})
    return pd.DataFrame(rows)


def binding_table(results: dict, ctx: dict) -> pd.DataFrame:
    ages = ctx["ages"]
    rows = []
    for strategy, band in [(s, b) for s in TILTED for b in BANDS]:
        run = results[(strategy, band)]["run"]
        requested = portfolio.STATE_SIGN[run["sim"]["held_states"]] * band
        achieved, capped = run["achieved"], run["capped"]
        up, down = requested > 0, requested < 0
        row = {"strategy": strategy, "band": band_label(band), "delta_max": band, "share_capped": capped.mean(),
               "share_up": up.mean(), "share_down": down.mean(),
               "share_up_capped": capped[up].mean() if up.any() else np.nan,
               "share_down_capped": capped[down].mean() if down.any() else np.nan,
               "mean_tilt_up": achieved[up].mean() if up.any() else np.nan,
               "mean_tilt_down": achieved[down].mean() if down.any() else np.nan}
        for name, lo, hi in AGE_BANDS:
            in_band = (ages >= lo) & (ages <= hi)
            row[f"share_capped_{name}"] = capped[:, in_band].mean()
            row[f"share_up_capped_{name}"] = capped[:, in_band][up[:, in_band]].mean()
            row[f"share_down_capped_{name}"] = capped[:, in_band][down[:, in_band]].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def private_table(results: dict) -> pd.DataFrame:
    a, c_max = paths(results, ("A", 0.0)), paths(results, ("C", MAX_BAND))
    a2, c2 = paths(results, ("A2", 0.0)), paths(results, ("C2", portfolio.PRIVATE_BAND))
    rows = paired_rows(c_max, a, {"comparison": "C (max) - A"})
    rows += paired_rows(paths(results, ("C", 0.05)), a, {"comparison": "C (5pp) - A"})
    rows += paired_rows(c2, a2, {"comparison": "C2 - A2 (E2 base)"})
    calibrated = results_tables.read_table(CALIBRATED_PAIRED)
    calibrated = calibrated[(calibrated["case"] == "calibrated") & (calibrated["comparison"] == "C2 - A2")]
    rows += [{"comparison": "C2 - A2 (E2 calibrated)", **{k: r[k] for k in
              ("metric", "n_paths", "mean", "median", "share_above_zero")}} for _, r in calibrated.iterrows()]
    rows += paired_rows(c_max, c2, {"comparison": "C (max) - C2"})
    rows += paired_rows(a, a2, {"comparison": "A - A2 (E2 base)"})
    return pd.DataFrame(rows)


def main() -> None:
    start = time.perf_counter()
    ctx = band_by_age.context(model_variants.MAIN_MODEL, simulate_strategies.N_PATHS)
    results = simulate(ctx)
    print(f"simulated: {time.perf_counter() - start:.0f} s")
    gate = gates(results)
    write(bands_table(results), "bands.csv", ["Paired per path at the same band (A: 0pp), net of 10bp; ce_gamma<g> rows: the difference of the "
                                              "two certainty equivalents (no value per path)."])
    write(levels_table(results, ctx), "levels.csv", [
        "Levels net of 10bp; ce_gamma<g>: CRRA certainty equivalent (src/diagnostics/utility_comparison.py). mean_equity_share: "
        "tradable equities (MSCI World and EM; A2, C2: E2(a)) plus the achieved tilt, mean over path-months; "
        "mean_abs_tilt: the mean absolute achieved tilt."])
    write(binding_table(results, ctx), "binding.csv", [
        "Path-months of B, C and D (504 per path). share_capped: the achieved tilt is smaller than the requested one (the "
        "portfolio's limit binds); share_up_capped and share_down_capped: among the months with a tilt up or down; "
        "mean_tilt_up and mean_tilt_down: the mean achieved tilt in those months; by age band, the same shares."])
    write(private_table(results), "private.csv", [
        "C at the widest feasible band against the private investor (A2, C2: MSCI World and SBWGU unhedged in DKK, the "
        "100pp band). C2 - A2 (E2 calibrated): from results/sensitivity/private_investor_calibrated/tables/paired.csv "
        "(the same paths, signal and costs)."])
    write(pd.DataFrame(gate), "gate.csv", ["Gates of src/diagnostics/wide_bands.py; every check passed (the run "
                                           "stops on a failure)."])
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
