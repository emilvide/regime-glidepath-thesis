"""One row per simulated path with wealth at retirement, maximum drawdown, worst 12 months and Sharpe ratio
(fig:wealth_difference, tab:paths_better).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, simulate_strategies, model_variants
from src.diagnostics import band_by_age
from src.diagnostics.wide_bands import MAX_BAND

OUT = model_variants.DIAGNOSTICS_ROOT / "path_summary" / "tables"
BAND_EXTENSION = model_variants.DIAGNOSTICS_ROOT / "band_extension" / "tables"
NET_BP = results_tables.NET_BP
SETTINGS = {"band_5pp": (0.05, ("A", "B", "C", "D")), "band_30pp": (0.30, ("A", "C")),
            "band_50pp": (0.50, ("A", "C")), "band_max": (MAX_BAND, ("A", "C"))}


COLUMNS = (("wealth_m", "terminal_wealth", 1e-6, 4), ("max_drawdown", "max_drawdown", 1, 5),
           ("worst_12m_final20y", "worst_12m_drawdown_final20y", 1, 5), ("sharpe", "sharpe", 1, 4))
LEVELS = {"terminal_wealth": "mean_wealth", "max_drawdown": "mean_max_drawdown",
          "worst_12m_drawdown_final20y": "mean_worst_12m_final20y", "sharpe": "mean_sharpe"}


def band_label(band: float) -> str:
    return "max" if band == MAX_BAND else f"{100 * band:g}pp"


def simulate(ctx: dict) -> dict:
    sim = band_by_age.Simulator(ctx)
    keys = {("A", 0.0), *((s, band) for band, strategies in SETTINGS.values() for s in strategies if s != "A")}
    return {key: band_by_age.summarise(sim.run(*key), ctx) for key in sorted(keys)}


def table(results: dict, band: float, strategies) -> tuple[pd.DataFrame, pd.DataFrame]:
    full, rounded = {}, {}
    for s in strategies:
        paths = results[(s, 0.0 if s == "A" else band)]["paths"][NET_BP]
        for suffix, metric, scale, decimals in COLUMNS:
            full[f"{s}_{suffix}"] = paths[metric] * scale
            rounded[f"{s}_{suffix}"] = (paths[metric] * scale).round(decimals)
    return pd.DataFrame(full), pd.DataFrame(rounded)


def check_means(name: str, band: float, strategies, full: pd.DataFrame, rounded: pd.DataFrame) -> list[dict]:
    levels = results_tables.read_table(BAND_EXTENSION / "levels.csv").set_index(["strategy", "band"])
    bands = results_tables.read_table(BAND_EXTENSION / "bands.csv").set_index(["comparison", "band", "metric"])
    rows = []
    for s in strategies:
        level = levels.loc[(s, "0pp" if s == "A" else band_label(band))]
        for suffix, metric, scale, decimals in COLUMNS:
            rows.append({"file": name, "check": f"mean {s}_{suffix}", "stored": level[LEVELS[metric]] * scale,
                         "full": full[f"{s}_{suffix}"].mean(), "rounded": rounded[f"{s}_{suffix}"].mean(),
                         "tolerance": 0.5 * 10 ** -decimals})
            if s != "A" and metric != "sharpe":
                diff = bands.loc[(f"{s} - A", band_label(band), metric), "mean"] * scale
                rows.append({"file": name, "check": f"mean {s} - A {suffix}", "stored": diff,
                             "full": (full[f"{s}_{suffix}"] - full[f"A_{suffix}"]).mean(),
                             "rounded": (rounded[f"{s}_{suffix}"] - rounded[f"A_{suffix}"]).mean(),
                             "tolerance": 10 ** -decimals})
    for row in rows:
        if not np.isclose(row["full"], row["stored"], rtol=1e-9, atol=0):
            raise AssertionError(f"gate: {row['file']} {row['check']} {row['full']} != stored {row['stored']}")
        if abs(row["rounded"] - row["stored"]) > row["tolerance"]:
            raise AssertionError(f"gate: {row['file']} {row['check']} rounded {row['rounded']} != {row['stored']}")
    return rows


def main() -> pd.DataFrame:
    start = time.perf_counter()
    ctx = band_by_age.context(model_variants.MAIN_MODEL, simulate_strategies.N_PATHS)
    results = simulate(ctx)
    print(f"simulated: {time.perf_counter() - start:.0f} s")
    stored = {key: results[key] for key in results if key[1] <= 0.30}
    n = band_by_age.check_stored(stored, band_by_age.stored_runs(model_variants.MAIN_MODEL), ("A", "B", "C"))
    n_d = band_by_age.check_stored(stored, band_by_age.stored_runs(None), ("D",))
    print(f"gross = stored runs per path: {n} rows (A, B, C), {n_d} rows (D)")
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    for name, (band, strategies) in SETTINGS.items():
        full, rounded = table(results, band, strategies)
        checks += check_means(name, band, strategies, full, rounded)
        rounded.rename_axis("path_id").to_csv(OUT / f"{name}.csv", lineterminator="\n")
        print(f"{name}.csv: {(OUT / f'{name}.csv').stat().st_size / 1e3:.0f} kB")
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")
    return pd.DataFrame(checks)


if __name__ == "__main__":
    print(main().to_string())
