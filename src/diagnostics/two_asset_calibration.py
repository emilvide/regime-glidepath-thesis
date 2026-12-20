"""Calibrates a two-asset portfolio (MSCI World and bonds) to the benchmark. Not reported in the thesis.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import results_tables, data, portfolio, simulate_strategies, simulate_two_asset, model_variants
from src.diagnostics import robustness_runs
from src.diagnostics import portfolio_assumptions as ps
from src.simulate_strategies import BASE

NAME = "private_investor_calibrated"
TABLES = model_variants.SENSITIVITY_ROOT / NAME / "tables"
SPLIT_MONTH = pd.Timestamp("2013-09-01")
SAMPLES = ("full", "first", "second")
METHODS = ("beta", "min_te", "vol_match")
MAPPINGS = {"current": portfolio.E2_CATEGORIES, "with_hy_em_debt": portfolio.E2_CATEGORIES_WITH_CREDIT}
CHOSEN = ("min_te", "full")
NOTES = ["Strategy A's monthly return before tax and costs at the base parameters (50/50 split, MSCI World and EM "
         "hedged 75%, listed alternatives, the CIBOR loan), replicated with MSCI World (GDDUWI) and SBWGU (FTSE WGBI), "
         "both unhedged in DKK. Samples: full 2000-10 to 2026-08, first 2000-10 to 2013-08, second 2013-09 to "
         "2026-08. Annualised: tracking error and volatility x sqrt(12), return gap 12 x the mean monthly difference."]


def out(file: str):
    return TABLES / file


def inputs() -> dict:
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    glidepath = simulate_strategies.split_glidepath(data.load_model_glidepath(), simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], hedged, unhedged, rates,
                                        glidepath.columns)
    assets = pd.DataFrame(hist, index=hedged.index, columns=glidepath.columns)
    private = portfolio.private_asset_returns(unhedged, rates["usd_dkk"])
    if not private.index.equals(assets.index):
        raise AssertionError("gate: the private and benchmark months differ")
    benchmark = pd.DataFrame(hist @ glidepath.to_numpy().T, index=hedged.index, columns=glidepath.index)
    return {"assets": assets, "glidepath": glidepath, "benchmark": benchmark,
            "equity": private[portfolio.PRIVATE_EQUITY], "bonds": private[portfolio.private_bond()]}


def masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    return {"full": np.ones(len(index), dtype=bool), "first": index < SPLIT_MONTH, "second": index >= SPLIT_MONTH}


def loadings(y: pd.DataFrame, e: pd.Series, b: pd.Series) -> dict[str, pd.Series]:
    d = e - b
    yc, ec, dc = y - y.mean(), e - e.mean(), d - d.mean()
    beta = (yc.mul(ec, axis=0)).sum() / (ec ** 2).sum()
    min_te = ((y.sub(b, axis=0) - (y.sub(b, axis=0)).mean()).mul(dc, axis=0)).sum() / (dc ** 2).sum()
    return {"beta": beta, "min_te": min_te}


def vol_match(target: pd.Series, e: pd.Series, b: pd.Series) -> pd.Series:
    d = e - b
    a2, a1, a0 = d.var(), 2 * np.cov(b, d)[0, 1], b.var()
    disc = a1 ** 2 - 4 * a2 * (a0 - target ** 2)
    root = (-a1 + np.sqrt(np.maximum(disc, 0.0))) / (2 * a2)
    return pd.Series(np.clip(root, 0.0, 1.0), index=target.index)


def tracking(y: pd.Series, e: pd.Series, b: pd.Series, w: float) -> dict:
    replica = w * e + (1 - w) * b
    diff = y - replica
    return {"tracking_error": diff.std() * np.sqrt(12), "return_gap": 12 * diff.mean(),
            "vol_benchmark": y.std() * np.sqrt(12), "vol_replica": replica.std() * np.sqrt(12),
            "beta_benchmark": np.cov(y, e)[0, 1] / e.var(), "beta_replica": np.cov(replica, e)[0, 1] / e.var(),
            "correlation": np.corrcoef(y, replica)[0, 1]}


def calibrate() -> dict[str, pd.DataFrame]:
    x = inputs()
    benchmark, assets, glidepath, e, b = x["benchmark"], x["assets"], x["glidepath"], x["equity"], x["bonds"]
    sample = masks(benchmark.index)
    shares, load_rows, gates = [], [], []
    for s in SAMPLES:
        m = sample[s]
        direct = loadings(benchmark[m], e[m], b[m])
        per_asset = loadings(assets[m], e[m], b[m])
        for method in ("beta", "min_te"):
            linear = glidepath[per_asset[method].index].to_numpy() @ per_asset[method].to_numpy()
            if method == "min_te":
                d = e[m] - b[m]
                linear = linear + (glidepath.sum(axis=1).to_numpy() - 1) * np.cov(b[m], d)[0, 1] / d.var()
            err = np.abs(linear - direct[method].to_numpy()).max()
            if err > 1e-12:
                raise AssertionError(f"gate: {method} ({s}) is not the weighted sum of the asset loadings ({err})")
            gates.append({"check": f"{method} share = sum_j g_j(a) b_j ({s})", "max_abs_error": err})
            load_rows += [{"method": method, "sample": s, "asset": k, "loading": v}
                          for k, v in per_asset[method].items()]
        raw = {"beta": direct["beta"], "min_te": direct["min_te"],
               "vol_match": vol_match(benchmark[m].std(), e[m], b[m])}
        for method in METHODS:
            for age, value in raw[method].items():
                shares.append({"age": age, "mapping": method, "fit_sample": s, "share_unclipped": value,
                               "share": float(np.clip(value, 0.0, 1.0))})
    bench_cats = data.load_benchmark_glidepath()
    for name, cats in MAPPINGS.items():
        for age, value in portfolio.private_equity_weight(bench_cats, cats).items():
            shares.append({"age": age, "mapping": name, "fit_sample": "", "share_unclipped": value, "share": value})
    shares = pd.DataFrame(shares)

    rows = []
    for r in shares.itertuples():
        for s in SAMPLES:
            m = sample[s]
            rows.append({"age": r.age, "mapping": r.mapping, "fit_sample": r.fit_sample, "share": r.share,
                         "eval_sample": s, **tracking(benchmark.loc[m, r.age], e[m], b[m], r.share)})
    track = pd.DataFrame(rows)

    ins = track[(track["fit_sample"] == track["eval_sample"]) & track["mapping"].isin(METHODS)]
    best = ins.loc[ins.groupby(["age", "eval_sample"])["tracking_error"].idxmin(), "mapping"]
    if not (best == "min_te").all():
        raise AssertionError("gate: min_te does not have the lowest in-sample tracking error at every age")
    gates.append({"check": "min_te has the lowest in-sample tracking error (every age, sample)", "max_abs_error": 0.0})

    summary = []
    for (mapping, fit), g in track.groupby(["mapping", "fit_sample"], sort=False):
        row = {"mapping": mapping, "fit_sample": fit}
        for s in SAMPLES:
            row[f"mean_te_{s}"] = g.loc[g["eval_sample"] == s, "tracking_error"].mean()
            row[f"mean_gap_{s}"] = g.loc[g["eval_sample"] == s, "return_gap"].mean()
        oos = {"first": "second", "second": "first"}.get(fit)
        row["mean_te_out_of_sample"] = row[f"mean_te_{oos}"] if oos else np.nan
        summary.append(row)
    return {"shares": shares, "tracking": track, "loadings": pd.DataFrame(load_rows),
            "summary": pd.DataFrame(summary), "currency": currency(x), "gate_calibration": pd.DataFrame(gates)}


def currency(x: dict) -> pd.DataFrame:
    hedged_equity = data.load_returns_hedged()[portfolio.PRIVATE_EQUITY]
    hedged_bonds = data.load_sbwgu()["SBWGU_hedged"].reindex(hedged_equity.index)
    cases = {"unhedged": (x["equity"], x["bonds"]), "hedged": (hedged_equity, hedged_bonds),
             "equity_hedged_75": (BASE["hedge"] * hedged_equity + (1 - BASE["hedge"]) * x["equity"], x["bonds"])}
    rows = []
    for case, (e, b) in cases.items():
        shares = np.clip(loadings(x["benchmark"], e, b)["min_te"], 0.0, 1.0)
        for age, w in shares.items():
            rows.append({"age": age, "case": case, "share": w, **tracking(x["benchmark"][age], e, b, w)})
    return pd.DataFrame(rows)


def chosen_share() -> pd.Series:
    shares = calibrate()["shares"]
    method, fit = CHOSEN
    picked = shares[(shares["mapping"] == method) & (shares["fit_sample"] == fit)].set_index("age")["share"]
    return picked.rename("E2")


def write_calibration() -> None:
    tables = calibrate()
    notes = {
        "shares": "share: the equity share by age (capped to [0, 1]; share_unclipped before the cap); mapping: beta, "
                  "min_te, vol_match (fitted on fit_sample), current (E2: MSCI World, EM and private equity) or "
                  "with_hy_em_debt (E2 with high yield and EM debt).",
        "tracking": "Each share evaluated in each sample (eval_sample): a share fitted on one half has an "
                    "out-of-sample tracking error in the other. beta_replica: the replica's beta on MSCI World in DKK.",
        "loadings": "b_j per asset: the beta on MSCI World in DKK and the unconstrained minimum-tracking-error equity "
                    "share of the asset alone (the loan at cibor_md); a method's share at age a is sum_j g_j(a) b_j.",
        "summary": "Mean over the 43 ages of the glide path (25 to 67) of the tracking error and return gap in each "
                   "evaluation sample; mean_te_out_of_sample: in the half the share was not fitted on.",
        "currency": "Full-sample min_te share (capped) and its tracking error with the private assets unhedged in DKK "
                    "(the design), hedged to DKK (GDDUWI hedged, SBWGU_hedged with the USD carry), and with MSCI World "
                    "hedged 75% as in the benchmark (bonds unhedged).",
        "gate_calibration": "Gates of the calibration; every check passed (the run stops on a failure).",
    }
    for name, table in tables.items():
        robustness_runs.write(table, out(f"{name}.csv"), [*NOTES, notes[name]])


def run() -> None:
    start = time.perf_counter()
    calibrated = chosen_share()
    with robustness_runs.setting(model_variants.MAIN_MODEL):
        ctx = simulate_strategies.setup(simulate_strategies.N_PATHS)
        base_all = robustness_runs.all_pairs_tables(ctx)
        base = {s: base_all[(s, ps.NET_BP)] for s in ps.PRIVATE}
        print(f"base and gates: {time.perf_counter() - start:.0f} s")
        states = robustness_runs.base_states(ctx)
        hist, _ = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        sens = {}
        for strategy in ps.PRIVATE:
            table = simulate_two_asset.state_weights(calibrated, ctx["ages"], results_tables.DELTA_OF[strategy])
            sens[strategy] = ps._sim(ctx, hist, table, states[strategy[0]])
        print(f"calibrated: {time.perf_counter() - start:.0f} s")
    method, fit = CHOSEN
    what = (f"The private investor's equity share E2(a) calibrated to the Sampension benchmark ({method}, fitted on "
            f"{fit}; src/diagnostics/two_asset_calibration.py), A2, B2, C2, D2; base: E2 of MSCI World, MSCI EM and "
            f"private equity. E2 at 25: {calibrated.loc[25]:.4f}, at 66: {calibrated.loc[66]:.4f}.")
    notes = [what, *ps.NOTES]
    levels = pd.DataFrame(ps.level_rows("base", base, ps.PRIVATE) + ps.level_rows("calibrated", sens, ps.PRIVATE))
    paired = pd.DataFrame(ps.paired_rows("base", base, ps.PAIRS[ps.PRIVATE])
                          + ps.paired_rows("calibrated", sens, ps.PAIRS[ps.PRIVATE]))
    against = pd.DataFrame(ps.against_base_rows(base, sens, ps.PRIVATE))
    robustness_runs.write(levels, out("levels.csv"), [*notes, "Levels net of 10bp (portfolio_sensitivities.level_rows)."])
    robustness_runs.write(paired, out("paired.csv"), [*notes, "ce_gamma<g> rows: the difference of the two certainty "
                                              "equivalents (a property of the distribution, no value per path)."])
    robustness_runs.write(against, out("against_base.csv"), [*notes, "Each strategy calibrated minus itself in the base case, "
                                                     "per path."])
    gates = [{"check": "base A-D, A2-D2 gross = stored runs (per path)", "n_checked": 8}]
    robustness_runs.write(pd.DataFrame(gates), out("gate.csv"), ["Gates of the run; every check passed (the run stops on a "
                                                         "failure)."])
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")


COMMANDS = {"calibrate": write_calibration, "run": run}

if __name__ == "__main__":
    commands = sys.argv[1:] or ["all"]
    for c in commands:
        for f in (COMMANDS.values() if c == "all" else [COMMANDS[c]]):
            f()
