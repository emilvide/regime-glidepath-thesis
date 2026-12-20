"""Certainty equivalents for CRRA utility and CVaR 5% of wealth at retirement (tab:wealth, tab:strategies_results).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import results_tables, portfolio, two_asset_band, simulate_strategies, simulate_two_asset, model_variants
from src.diagnostics import candidate_models, robustness_runs

MODELS = (*model_variants.FINAL_MODELS, "jump_lambda50")
OUT = model_variants.DIAGNOSTICS_ROOT / "utility" / "tables"
HASHES_BEFORE = OUT / "hashes_before.csv"
NET_BP = results_tables.NET_BP
GAMMAS = (2.0, 5.0, 10.0)
GAMMA_GRID = tuple(np.arange(1.0, 15.0 + 1e-9, 0.5))
CVAR_LEVEL = 0.05
SCALE = 1e6
PORTFOLIOS = {"institutional": ("A", "B", "C", "D"), "free": ("A2", "B2", "C2", "D2"),
              "proportional": ("A2", "B2", "C2", "D2")}
CONTROLS = ("A", "B", "D")


def certainty_equivalent(wealth, gamma: float) -> float:
    w = np.asarray(wealth, dtype=float) / SCALE
    if (w <= 0).any():
        raise ValueError("certainty_equivalent: wealth must be positive")
    if np.isclose(gamma, 1.0):
        return float(np.exp(np.log(w).mean()) * SCALE)
    return float(np.mean(w ** (1 - gamma)) ** (1 / (1 - gamma)) * SCALE)


def cvar(wealth, level: float = CVAR_LEVEL) -> float:
    w = np.sort(np.asarray(wealth, dtype=float))
    k = int(round(level * len(w)))
    return float(w[:k].mean())


def shortfall(wealth, threshold: float) -> float:
    return float((np.asarray(wealth, dtype=float) < threshold).mean())


def crossover(c, b, grid=GAMMA_GRID) -> tuple[float, bool]:
    ahead = np.array([certainty_equivalent(c, g) > certainty_equivalent(b, g) for g in grid])
    if not ahead.any():
        return float("nan"), False
    first = int(np.argmax(ahead))
    return float(grid[first]), bool(ahead[first:].all())


def _model_job(name: str) -> dict:
    t0 = time.perf_counter()
    with robustness_runs.setting(name):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        ctx = simulate_strategies.setup(n)
        out = robustness_runs.all_pairs_tables(ctx)
        wealth = {("institutional", s): out[(s, NET_BP)]["terminal_wealth"].to_numpy() for s in PORTFOLIOS["institutional"]}
        wealth.update({("free", s): out[(s, NET_BP)]["terminal_wealth"].to_numpy() for s in PORTFOLIOS["free"]})
        states = robustness_runs.base_states(ctx)
        hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
        n_states = portfolio.N_STATES if model_variants.scaled() else 3
        table = two_asset_band.band_weights(e2, ctx["ages"], portfolio.STATE_SIGN[:n_states], "proportional")
        for strategy in PORTFOLIOS["proportional"]:
            source = strategy[0]
            sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states[source], ctx["contributions"],
                                           rebalance_every=simulate_strategies.REBALANCING[simulate_strategies.BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
            paths = results_tables.path_table(sim, results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped"),
                                        ctx, NET_BP)
            wealth[("proportional", strategy)] = paths["terminal_wealth"].to_numpy()
    print(f"  {name}: {(time.perf_counter() - t0) / 60:.1f} min")
    return wealth


def check_proportional(results: dict[str, dict]) -> int:
    stored = results_tables.read_table(two_asset_band.OUT_BANDS / "tables" / "paired.csv")
    stored = stored[(stored["band"] == "proportional") & (stored["tc_bp"] == NET_BP)
                    & (stored["metric"] == "terminal_wealth")]
    checked = 0
    for name, wealth in results.items():
        for strategy in ("B2", "C2", "D2"):
            scope = name if strategy == "C2" else "all"
            found = stored[(stored["variant"] == scope) & (stored["comparison"] == f"{strategy} - A2")]
            if len(found) == 0:
                continue
            diff = wealth[("proportional", strategy)] - wealth[("proportional", "A2")]
            for k, value in (("mean", diff.mean()), ("median", np.median(diff)), ("share_above_zero", (diff > 0).mean())):
                if not np.isclose(value, float(found[k].iloc[0]), **two_asset_band.TOLERANCE):
                    raise AssertionError(f"gate: {name} proportional {strategy} - A2 {k} differs from paired.csv")
            checked += 1
    return checked


def check_controls(results: dict[str, dict]) -> int:
    first = results[MODELS[0]]
    checked = 0
    for name in MODELS[1:]:
        for key, w in first.items():
            if key[1].rstrip("2") in CONTROLS:
                if not np.array_equal(w, results[name][key]):
                    raise AssertionError(f"gate: {key} differs between {MODELS[0]} and {name}")
                checked += 1
    return checked


def label(name: str | None, strategy: str) -> str:
    return strategy if strategy.rstrip("2") in CONTROLS else f"{strategy} {name}"


def tables(results: dict[str, dict]) -> dict[str, pd.DataFrame]:
    levels, differences, cross = [], [], []
    for portfolio_name, strategies in PORTFOLIOS.items():
        reference = strategies[0]
        threshold = float(np.median(results[MODELS[0]][(portfolio_name, reference)]))
        rows = [(None, s) for s in strategies if s.rstrip("2") in CONTROLS]
        rows += [(name, strategies[2]) for name in MODELS]
        for name, strategy in rows:
            w = results[name or MODELS[0]][(portfolio_name, strategy)]
            levels.append({"portfolio": portfolio_name, "variant": name or "all", "strategy": strategy,
                           "mean_wealth": w.mean(), "median_wealth": float(np.median(w)),
                           **{f"ce_gamma{g:g}": certainty_equivalent(w, g) for g in GAMMAS},
                           "cvar5": cvar(w), "shortfall_threshold": threshold, "p_shortfall": shortfall(w, threshold)})
        for name in MODELS:
            c = results[name][(portfolio_name, strategies[2])]
            a = results[name][(portfolio_name, strategies[0])]
            b = results[name][(portfolio_name, strategies[1])]
            for g in GAMMA_GRID:
                ce_c, ce_a, ce_b = (certainty_equivalent(x, g) for x in (c, a, b))
                differences.append({"portfolio": portfolio_name, "variant": name, "strategy": strategies[2], "gamma": g,
                                    "ce": ce_c, "ce_minus_a": ce_c - ce_a, "ce_minus_b": ce_c - ce_b})
            gamma, stays = crossover(c, b)
            ahead_at_1 = certainty_equivalent(c, 1.0) > certainty_equivalent(b, 1.0)
            cross.append({"portfolio": portfolio_name, "variant": name, "strategy": strategies[2],
                          "gamma_c_overtakes_b": gamma, "ahead_from_gamma_1": ahead_at_1, "stays_ahead_to_15": stays,
                          "ce_minus_b_gamma1": certainty_equivalent(c, 1.0) - certainty_equivalent(b, 1.0),
                          "ce_minus_b_gamma15": certainty_equivalent(c, 15.0) - certainty_equivalent(b, 15.0)})
    return {"utility.csv": pd.DataFrame(levels), "differences.csv": pd.DataFrame(differences),
            "crossover.csv": pd.DataFrame(cross)}


NOTES = [
    "Utility-based comparison (src/diagnostics/utility_comparison.py): the "
    "5,000 simulated paths, base parameters (A, B, C, D at 5pp; the private investor's A2, B2, C2, D2 under free "
    "switching, E2(a) + f x 100pp, and the proportional band, E2(a) + f x E2(a), both capped to [0, 1]), monthly "
    "rebalancing, terminal wealth net of 10bp (analysis.path_table), 2024 DKK, 1% real wage growth. variant all: A, B, D "
    "and their private versions, the same for every model (a gate).",
    "ce_gamma<g>: CRRA certainty equivalent (mean W^(1 - g))^(1 / (1 - g)) (g = 1: exp(mean log W)); cvar5: mean of the "
    "worst 5% of paths (250); p_shortfall: share of paths with W below shortfall_threshold, the median of A (A2 for "
    "both private bands; A2 is the same under both).",
    "Gates: A, B, C, D and the free-band private strategies reproduce the stored runs per path; the proportional band "
    "reproduces private_band's paired.csv for the models it has; every file of results/ and data/ hashed before the run "
    "unchanged except the README files.",
]


def files_unchanged() -> dict:
    before = pd.read_csv(HASHES_BEFORE).set_index("path")["sha256"]
    after = candidate_models.file_hashes()
    missing = [p for p in before.index if p not in after]
    own = OUT.relative_to(model_variants.ROOT).as_posix() + "/"
    changed = [p for p in before.index if p in after and after[p] != before[p] and not p.endswith("README.md")
               and not p.startswith(own)]
    if missing or changed:
        raise AssertionError(f"gate: files removed {missing[:5]} or changed {changed[:5]} since hashes_before.csv")
    added = [p for p in after if p not in before.index]
    outside = [p for p in added if not p.startswith(OUT.relative_to(model_variants.ROOT).as_posix())]
    if outside:
        raise AssertionError(f"gate: files added outside {OUT.relative_to(model_variants.ROOT)}: {outside[:5]}")
    return {"files_before": len(before), "added": len(added)}


def snapshot() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    found = candidate_models.file_hashes()
    pd.DataFrame(sorted(found.items()), columns=["path", "sha256"]).to_csv(HASHES_BEFORE, index=False)
    print(f"{HASHES_BEFORE.relative_to(model_variants.ROOT).as_posix()}: {len(found)} files")


def main() -> dict[str, pd.DataFrame]:
    start = time.perf_counter()
    if not HASHES_BEFORE.exists():
        raise FileNotFoundError("take the hash snapshot first: python -m src.diagnostics.utility_comparison snapshot")
    with ProcessPoolExecutor(model_variants.workers(len(MODELS))) as pool:
        results = dict(zip(MODELS, pool.map(_model_job, MODELS)))
    gates = [{"gate": "stored_runs_reproduced", "subject": "A, B, C, D, A2, B2, C2, D2 (free band), every model",
              "count": len(MODELS)},
             {"gate": "proportional_band_reproduces_private_band", "subject": "B2, C2, D2 - A2",
              "count": check_proportional(results)},
             {"gate": "controls_identical_across_models", "subject": "A, B, D, A2, B2, D2", "count": check_controls(results)}]
    out = tables(results)
    for file, table in out.items():
        results_tables.write_table(table, OUT / file, NOTES)
    counts = files_unchanged()
    gates.append({"gate": "existing_files_unchanged", "subject": "results/ and data/ since hashes_before.csv",
                  "count": counts["files_before"]})
    results_tables.write_table(pd.DataFrame(gates), OUT / "gate.csv", NOTES[:1] + [
        "count: models checked, comparisons reproduced, per-path arrays compared, or files hashed before the run."])
    print(f"gate: {counts['files_before']} files unchanged except README files; {counts['added']} added, all in "
          f"{OUT.relative_to(model_variants.ROOT).as_posix()}")
    print_tables(out)
    print(f"utility in {(time.perf_counter() - start) / 60:.1f} min")
    return out


def print_tables(out: dict[str, pd.DataFrame]) -> None:
    levels, differences, cross = out["utility.csv"], out["differences.csv"], out["crossover.csv"]
    titles = {"institutional": "Institutional portfolio, 5pp", "free": "Private investor, free switching",
              "proportional": "Private investor, proportional band"}
    for portfolio_name, title in titles.items():
        lv = levels[levels["portfolio"] == portfolio_name]
        shown = pd.DataFrame({"strategy": [model_variants.former(label(None if v == "all" else v, s)).replace("returns_", "")
                                           for v, s in zip(lv["variant"], lv["strategy"])]})
        for col in ("mean_wealth", "median_wealth", *(f"ce_gamma{g:g}" for g in GAMMAS), "cvar5"):
            shown[col.replace("_wealth", "")] = [f"{v / 1e6:.2f}m" for v in lv[col]]
        shown["P(shortfall)"] = [f"{v:.1%}" for v in lv["p_shortfall"]]
        d = differences[(differences["portfolio"] == portfolio_name) & differences["gamma"].isin(GAMMAS)]
        for g in GAMMAS:
            for ref in ("a", "b"):
                values = d[d["gamma"] == g].set_index("variant")[f"ce_minus_{ref}"]
                shown[f"CE{g:g}-{ref.upper()}"] = [f"{values[v] / 1e6:+.2f}m" if v in values.index else ""
                                                   for v in lv["variant"]]
        cr = cross[cross["portfolio"] == portfolio_name].set_index("variant")
        shown["gamma C>B"] = ["" if v not in cr.index else (
            "never" if np.isnan(cr.loc[v, "gamma_c_overtakes_b"]) else
            f"{cr.loc[v, 'gamma_c_overtakes_b']:g}" + ("" if cr.loc[v, "stays_ahead_to_15"] else " (not after)"))
            for v in lv["variant"]]
        threshold = lv["shortfall_threshold"].iloc[0]
        print(f"\n{title} (net of 10bp; shortfall below {threshold / 1e6:.2f}m, the median of "
              f"{'A' if portfolio_name == 'institutional' else 'A2'})")
        with pd.option_context("display.width", 320, "display.max_columns", 30):
            print(shown.to_string(index=False))


def grid() -> pd.DataFrame:
    name = model_variants.MAIN_MODEL
    with robustness_runs.setting(name):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        ctx = simulate_strategies.setup(n)
        out = robustness_runs.all_pairs_tables(ctx)
    wealth = {s: out[(s, NET_BP)]["terminal_wealth"].to_numpy() for s in PORTFOLIOS["institutional"]}
    table = pd.DataFrame([{"gamma": g, **{f"ce_{s}": certainty_equivalent(w, g) for s, w in wealth.items()}}
                          for g in GAMMA_GRID])
    for s in "BCD":
        table[f"ce_{s}_minus_a"] = table[f"ce_{s}"] - table["ce_A"]
    stored = results_tables.read_table(OUT / "differences.csv")
    stored = stored[(stored["portfolio"] == "institutional") & (stored["variant"] == name)].set_index("gamma")
    mine = table.set_index("gamma")
    for col, expected in (("ce_C", stored["ce"]), ("ce_A", stored["ce"] - stored["ce_minus_a"]),
                          ("ce_B", stored["ce"] - stored["ce_minus_b"])):
        if not np.allclose(mine.loc[expected.index, col], expected, rtol=1e-9, atol=1e-3):
            raise AssertionError(f"gate: {col} differs from differences.csv")
    levels = results_tables.read_table(OUT / "utility.csv")
    d = levels[(levels["portfolio"] == "institutional") & (levels["strategy"] == "D")].iloc[0]
    for g in GAMMAS:
        if not np.isclose(mine.loc[g, "ce_D"], d[f"ce_gamma{g:g}"], rtol=1e-9, atol=1e-3):
            raise AssertionError(f"gate: D's CE at gamma {g:g} differs from utility.csv")
    results_tables.write_table(table, OUT / "grid.csv", [
        f"Institutional portfolio, Consensus ({name}) as C's signal, A, B, D at 5pp; the 5,000 simulated paths, net of "
        f"{NET_BP}bp. ce_<s>: CRRA certainty equivalent of terminal wealth (DKK) at gamma 1 to 15 in steps of 0.5 "
        "(gamma 1: exp(mean log W)); ce_<s>_minus_a: against A. D was stored at gamma 2, 5 and 10 only (utility.csv).",
        "Gates: A, B and C reproduce differences.csv at every gamma; D reproduces utility.csv at gamma 2, 5 and 10.",
        "src/diagnostics/utility_comparison.py, command grid."])
    return table


COMMANDS = {"snapshot": snapshot, "run": main, "grid": grid}

if __name__ == "__main__":
    import sys
    args = sys.argv[1:] or ["run"]
    COMMANDS[args[0]]()
