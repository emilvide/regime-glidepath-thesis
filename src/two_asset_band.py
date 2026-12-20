"""Band designs for a two-asset portfolio. Not reported in the thesis.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from src import results_tables, placebo_reorderings, portfolio, regime_wealth_strategies as rs, simulate_strategies, simulate_two_asset, shu_monthly_lambda, model_variants
from src import volatility_control
from src.diagnostics import band_by_age as ba
from src.simulate_strategies import BASE

OUT_BANDS = model_variants.SENSITIVITY_ROOT / "private_investor_proportional_band"
OUT_C2MV = model_variants.ROBUSTNESS_ROOT / "c2_mv"
BANDS = ("free", "proportional")


VARIANTS = (*model_variants.FINAL_MODELS, *(v for v in rs.VARIANTS if v not in model_variants.FINAL_MODELS))
NET_BP = results_tables.NET_BP
TCS = results_tables.TC_BP
METRICS = results_tables.PAIRED_METRICS

PRIVATE = {"A": "A2", "B": "B2", "C": "C2", "D": "D2", "C_mv": "C2_mv", "C_conf": "C2_conf", "C_k3": "C2_k3"}
REFERENCES = ("A2", "B2", "C2", "D2")
COMMON = ("A2", "B2", "D2")
REGIME = ("C2", "C2_mv", "C2_conf", "C2_k3")
SENSITIVITY_START = model_variants.SENSITIVITY_TRAINING_START

CASES = {
    "scaled_ensemble": ("scaled_ensemble", model_variants.DEFAULT_TRAINING_START),
    "jump_lambda20": ("jump_lambda20", model_variants.DEFAULT_TRAINING_START),
    "jump_lambda5": ("jump_lambda5", model_variants.DEFAULT_TRAINING_START),
    "jump_macro_lambda20": ("jump_macro_lambda20", model_variants.DEFAULT_TRAINING_START),
    "macro_scaled_ensemble_3": ("macro_scaled_ensemble_3", model_variants.DEFAULT_TRAINING_START),
    "shu": ("shu", None),
    "scaled_ensemble_1963": ("scaled_ensemble", SENSITIVITY_START),
    "jump_lambda20_1963": ("jump_lambda20", SENSITIVITY_START),
}
PLACEBO_CASES = ("scaled_ensemble", "jump_lambda20")
TOLERANCE = {"rtol": 1e-8, "atol": 1e-12}
SHU_TOLERANCE = 1e-5


MOMENT_TOLERANCE = 1e-5


def proportional_fraction_weights(e2: pd.Series, ages, fractions, scale: float = 1.0) -> dict:
    base = e2.loc[np.asarray(ages)].to_numpy(dtype=float)
    requested = np.asarray(fractions, dtype=float)[None, :] * (scale * base)[:, None]
    equity = np.clip(base[:, None] + requested, 0.0, 1.0)
    achieved = equity - base[:, None]
    return {"weights": np.stack([equity, 1 - equity], axis=2), "achieved": achieved, "capped": achieved != requested}


def band_weights(e2: pd.Series, ages, fractions, band: str, scale: float = 1.0) -> dict:
    if band == "free":
        return rs.private_fraction_weights(e2, ages, fractions, scale * portfolio.PRIVATE_BAND)
    if band == "proportional":
        return proportional_fraction_weights(e2, ages, fractions, scale)
    raise ValueError(f"unknown band {band!r}")


class BandEngine(rs.Engine):

    def __init__(self, ctx: dict, fractions: dict[str, np.ndarray]):
        super().__init__(ctx, fractions)
        returns = portfolio.private_asset_returns(ctx["unhedged"], ctx["rates"]["usd_dkk"], design=model_variants.CURRENT_DESIGN)
        self.private_hist = returns.to_numpy(dtype=float)
        self._band_tables = {}

    def band_table(self, strategy: str, band: str, scale: float) -> dict:
        key = (strategy, band, scale)
        if key not in self._band_tables:
            self._band_tables[key] = band_weights(self.e2, self.ctx["ages"], self.levels[strategy], band, scale)
        return self._band_tables[key]

    def run_band(self, strategy: str, band: str, scale: float = 1.0, states=None) -> dict:
        table = self.band_table(strategy, band, scale)
        states = self.states[strategy] if states is None else states
        indices = self.ctx["indices"] if len(states) == len(self.ctx["indices"]) else np.tile(
            self.ctx["indices"], (len(states) // len(self.ctx["indices"]), 1))
        sim = portfolio.simulate_paths(self.private_hist, indices, table["weights"], states, self.ctx["contributions"], **portfolio.tax_inputs(self.ctx))
        return {"sim": sim, "achieved": results_tables.held(table, sim, "achieved"), "capped": results_tables.held(table, sim, "capped")}


class setting:

    def __init__(self, name: str, start: str | None):
        self.name, self.start = name, start or model_variants.DEFAULT_TRAINING_START

    def __enter__(self):
        self.saved = (model_variants.current(), model_variants.training_start_setting(), model_variants.design_setting(),
                      model_variants.sensitivity_design_setting())
        model_variants.use(self.name)
        model_variants.use_training_start(self.start)
        model_variants.use_design(model_variants.CURRENT_DESIGN)
        model_variants.use_sensitivity_design(model_variants.CURRENT_DESIGN)

    def __exit__(self, *exc):
        model_variants.use(self.saved[0])
        model_variants.use_training_start(self.saved[1])
        model_variants.use_design(self.saved[2])
        model_variants.use_sensitivity_design(self.saved[3])


def paths_hash(ctx: dict) -> str:
    return hashlib.sha256(np.ascontiguousarray(ctx["indices"]).tobytes()).hexdigest()


def gate_row(gate: str, subject: str, rows: int, max_abs_diff: float = 0.0) -> dict:
    return {"gate": gate, "subject": subject, "rows": int(rows), "max_abs_diff": float(max_abs_diff)}


def check_zero_band(engine: BandEngine, source: str, band: str, a2: dict) -> int:
    zero = engine.run_band(source, band, 0.0)
    if not np.array_equal(zero["sim"]["monthly_returns"], a2["sim"]["monthly_returns"]):
        raise AssertionError(f"gate: {PRIVATE[source]} at a zero {band} band differs from A2")
    mine, theirs = engine.metrics(zero), engine.metrics(a2)
    for metric in results_tables.STORED_METRICS:
        key = "sharpe_gross" if metric == "sharpe" else metric
        if not np.array_equal(mine[key], theirs[key]):
            raise AssertionError(f"gate: {PRIVATE[source]} at a zero {band} band: {metric} differs from A2")
    return zero["sim"]["monthly_returns"].size


def summarise(engine: BandEngine, run: dict) -> dict:
    ctx = engine.ctx
    return {"paths": {tc: results_tables.path_table(run["sim"], run["achieved"], run["capped"], ctx, tc)
                      for tc in results_tables.COMPUTED_BP},
            "achieved": run["achieved"], "capped": run["capped"]}


def stored_private(name: str) -> dict[str, pd.DataFrame]:
    d_private = rs.stored(None)[1]
    out = {label: d_private for label in COMMON}
    out["C2"] = rs.stored(name)[1]
    for folder, strategy in rs.STRATEGIES.items():
        if (folder, name) in rs.COMBOS:
            table = pd.read_parquet(rs.folder(folder, name, "simulation") / "runs_private.parquet")
            rs.check_tag(table, folder, name, "runs_private")
            out[PRIVATE[strategy]] = table
    return out


def check_private_stored(engine: BandEngine, run: dict, table: pd.DataFrame, label: str, what: str) -> int:
    band = 0.0 if label == "A2" else portfolio.PRIVATE_BAND
    rows = rs.stored_rows(table, label, band, BASE["rebal_freq"], simulate_two_asset.PRIVATE_GRID)
    return rs.check_equal(engine.metrics(run), rows, what)


def variant_fractions(ctx: dict, name: str) -> dict[str, np.ndarray]:
    out = rs.reference_fractions(ctx, name)
    for folder, strategy in rs.STRATEGIES.items():
        if (folder, name) in rs.COMBOS:
            out[strategy] = rs.calendar_fractions(rs.read_signal(folder, name)["tilt"], ctx["hedged"].index)
    return out


def simulate_bands(name: str, ctx: dict, engine: BandEngine, sources, stored: dict | None, gates: list) -> dict:
    results = {}
    for band in BANDS:
        a2 = engine.run_band("A", band, 0.0)
        for source in sources:
            label = PRIVATE[source]
            run = a2 if source == "A" else engine.run_band(source, band, 1.0)
            if band == "free" and stored is not None and label in stored:
                n = check_private_stored(engine, run, stored[label], label, f"{name} {label}")
                gates.append(gate_row("free_band_equals_stored_runs", f"{name} {label}", n))
            if source != "A":
                n = check_zero_band(engine, source, band, a2)
                gates.append(gate_row("zero_band_equals_A2", f"{name} {label} {band}", n))
            results[(band, label)] = summarise(engine, run)
            if source != "A":
                tilt = results_tables.tilt_by_age(run["achieved"], ctx["ages"])
                sim, achieved, capped = results_tables.matched_sim(ctx, "C2", tilt)
                results[(band, f"{label}_matched")] = summarise(engine, {"sim": sim, "achieved": achieved, "capped": capped})
    return results


def scope(*labels: str) -> str:
    return "all" if all(x in COMMON for x in labels) else "variant"


def paired_rows(name: str, results: dict, labels) -> list[dict]:
    rows = []
    for band, s, ref, tc, metric in product(BANDS, labels, REFERENCES, TCS, METRICS):
        if s == "A2" or s == ref or (band, s) not in results:
            continue
        diff = results[(band, s)]["paths"][tc][metric] - results[(band, ref)]["paths"][tc][metric]
        rows.append({"band": band, "variant": name if scope(s, ref) == "variant" else "all", "strategy": s,
                     "reference": ref, "comparison": f"{s} - {ref}", "tc_bp": tc, "metric": metric,
                     **results_tables.paired(diff)})
    return rows


def retirement_rows(name: str, results: dict, labels) -> list[dict]:
    bins = ba.timing_bins(results[("free", "A2")]["paths"][0])
    if not bins.equals(ba.timing_bins(results[("proportional", "A2")]["paths"][0])):
        raise AssertionError("gate: A2 differs between the bands")
    rows = []
    for band, s, tc, metric in product(BANDS, labels, TCS, METRICS):
        if s == "A2" or (band, s) not in results:
            continue
        diff = results[(band, s)]["paths"][tc][metric] - results[(band, "A2")]["paths"][tc][metric]
        for label in bins.cat.categories:
            rows.append({"band": band, "variant": name if scope(s) == "variant" else "all", "comparison": f"{s} - A2",
                         "binned_by": "A2", "tc_bp": tc, "years_to_retirement": label, "metric": metric,
                         **ba.paired(diff[bins == label])})
    return rows


def age_rows(name: str, results: dict, labels, ctx: dict, e2: pd.Series) -> list[dict]:
    ages = np.asarray(ctx["ages"])
    base = e2.loc[ages].to_numpy()
    rows = []
    for band, s in product(BANDS, labels):
        if (band, s) not in results:
            continue
        achieved, capped = results[(band, s)]["achieved"], results[(band, s)]["capped"]
        for age_band, lo, hi in ba.AGE_BANDS:
            months = (ages >= lo) & (ages <= hi)
            x = achieved[:, months]
            rows.append({"band": band, "variant": name if scope(s) == "variant" else "all", "strategy": s,
                         "age_band": age_band, "n_months": int(months.sum()), "mean_e2": base[months].mean(),
                         "mean_equity_share": (base[None, months] + x).mean(), "mean_tilt": x.mean(),
                         "share_derisked": (x < 0).mean(), "share_raised": (x > 0).mean(),
                         "share_capped": capped[:, months].mean()})
    return rows


def timing_rows(name: str, results: dict, labels) -> list[dict]:
    rows = []
    for band, s, tc, metric in product(BANDS, labels, TCS, METRICS):
        if s == "A2" or (band, s) not in results:
            continue
        strat, matched, ref = (results[(band, x)]["paths"][tc][metric] for x in (s, f"{s}_matched", "A2"))
        achieved = results[(band, s)]["achieved"]
        for component, diff, text in (("total", strat - ref, f"{s} - A2"), ("exposure", matched - ref, f"{s}_matched - A2"),
                                      ("timing", strat - matched, f"{s} - {s}_matched")):
            rows.append({"band": band, "variant": name if scope(s) == "variant" else "all", "strategy": s,
                         "mean_tilt": achieved.mean(), "share_negative_tilt": (achieved < 0).mean(),
                         "component": component, "comparison": text, "tc_bp": tc, "metric": metric,
                         **results_tables.paired(diff)})
    return rows


def check_institutional(name: str, engine: BandEngine, first: bool) -> list[dict]:
    runs, d_runs = rs.stored(name), rs.stored(None)
    out = []
    for s, source in (("A", runs), ("B", runs), ("C", runs), *((("D", d_runs),) if first else ())):
        delta = 0.0 if s == "A" else BASE["delta_max"]
        rows = rs.stored_rows(source[0], s, delta, BASE["rebal_freq"], rs.INSTITUTIONAL_GRID)
        n = rs.check_equal(engine.metrics(engine.run(s, delta)), rows, f"{name} {s}")
        out.append(gate_row("institutional_equals_stored_runs", f"{name if s == 'C' else 'all'} {s}", n))
    return out


def _bands_job(args: tuple) -> dict:
    name, first = args
    t0 = time.perf_counter()
    ctx = rs.context(name)
    engine = BandEngine(ctx, variant_fractions(ctx, name))
    gates = check_institutional(name, engine, first)
    stored = stored_private(name)
    sources = [s for s in PRIVATE if s in engine.levels]
    with rs.active(name):
        results = simulate_bands(name, ctx, engine, sources, stored, gates)
    labels = [PRIVATE[s] for s in sources]
    out = {"name": name, "hash": paths_hash(ctx), "gates": gates,
           "paired": paired_rows(name, results, labels), "retirement": retirement_rows(name, results, labels),
           "age": age_rows(name, results, labels, ctx, engine.e2), "timing": timing_rows(name, results, labels),
           "minutes": (time.perf_counter() - t0) / 60}
    return out


def check_tables(name: str, out: dict) -> list[dict]:
    gates = []

    def compare(mine: pd.DataFrame, theirs: pd.DataFrame, keys: list[str], values: list[str], what: str) -> None:
        joined = mine.merge(theirs, on=keys, how="inner", suffixes=("", "_stored"))
        expected = len(theirs)
        if len(joined) != expected or expected == 0:
            raise AssertionError(f"gate: {what}: {len(joined)} of {expected} stored rows matched")
        worst = 0.0
        for v in values:
            a, b = joined[v].to_numpy(dtype=float), joined[f"{v}_stored"].to_numpy(dtype=float)
            if not np.allclose(a, b, equal_nan=True, **TOLERANCE):
                raise AssertionError(f"gate: {what}: {v} differs from the stored table")
            worst = max(worst, float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1.0))))
        gates.append(gate_row("free_band_reproduces_stored_table", what, len(joined), worst))

    stats = ["n_paths", "mean", "median", "share_above_zero"]
    paired = pd.DataFrame(out["paired"]).query("band == 'free'")
    timing = pd.DataFrame(out["timing"]).query("band == 'free'")
    for folder, strategy in rs.STRATEGIES.items():
        if (folder, name) not in rs.COMBOS:
            continue
        s2 = PRIVATE[strategy]
        theirs = results_tables.read_table(rs.folder(folder, name, "tables") / "paired.csv")
        theirs = theirs[theirs["comparison"].str.startswith(f"{s2} - ") & theirs["tc_bp"].isin(TCS)]
        compare(paired, theirs, ["comparison", "tc_bp", "metric"], stats, f"{name} {s2} paired.csv")
        theirs = results_tables.read_table(rs.folder(folder, name, "tables") / "timing_decomposition.csv")
        theirs = theirs[(theirs["strategy"] == s2) & theirs["tc_bp"].isin(TCS)]
        compare(timing, theirs, ["strategy", "component", "tc_bp", "metric"], stats + ["mean_tilt", "share_negative_tilt"],
                f"{name} {s2} timing_decomposition.csv")
    theirs = results_tables.read_table(model_variants.subdir("tables", name, design=model_variants.CURRENT_DESIGN) / "timing_decomposition.csv")
    theirs = theirs[theirs["strategy"].isin(["B2", "C2"]) & theirs["tc_bp"].isin(TCS)]
    compare(timing, theirs, ["strategy", "component", "tc_bp", "metric"], stats + ["mean_tilt", "share_negative_tilt"],
            f"{name} B2, C2 timing_decomposition.csv")
    theirs = results_tables.read_table(volatility_control.subdir("tables", model_variants.CURRENT_DESIGN) / "timing_decomposition.csv")
    theirs = theirs[(theirs["strategy"] == "D2") & theirs["tc_bp"].isin(TCS)]
    compare(timing, theirs, ["strategy", "component", "tc_bp", "metric"], stats + ["mean_tilt", "share_negative_tilt"],
            f"{name} D2 timing_decomposition.csv (strategy_d)")
    band_age = model_variants.DIAGNOSTICS_ROOT / "band_and_age" / "tables"
    retirement = pd.DataFrame(out["retirement"]).query("band == 'free'").drop(columns="variant")
    theirs = results_tables.read_table(band_age / "retirement_timing.csv")
    theirs = theirs[theirs["comparison"].isin(["B2 - A2", "C2 - A2", "D2 - A2"]) & theirs["variant"].isin([name, "all"])]
    theirs = theirs.drop_duplicates(["comparison", "tc_bp", "years_to_retirement", "metric"])
    compare(retirement, theirs, ["comparison", "tc_bp", "years_to_retirement", "metric"], stats + ["std"],
            f"{name} band_and_age retirement_timing.csv")
    age = pd.DataFrame(out["age"]).query("band == 'free'").drop(columns="variant")
    theirs = results_tables.read_table(band_age / "tilt_by_age.csv")
    theirs = theirs[theirs["strategy"].isin(["B2", "C2", "D2"]) & theirs["variant"].isin([name, "all"])]
    theirs = theirs.drop_duplicates(["strategy", "age_band"])
    compare(age, theirs.drop(columns="band"), ["strategy", "age_band"], ["mean_tilt", "share_derisked", "share_raised"],
            f"{name} band_and_age tilt_by_age.csv")
    return gates


def merge_common(frames: list[pd.DataFrame], keys: list[str], what: str) -> pd.DataFrame:
    table = pd.concat(frames, ignore_index=True)
    common = table[table["variant"] == "all"]
    values = [c for c in common.columns if c not in keys and c != "variant"]
    for _, group in common.groupby(keys, sort=False):
        if len(group.drop_duplicates(values)) != 1:
            raise AssertionError(f"gate: {what}: a strategy common to every variant differs between them")
    return pd.concat([common.drop_duplicates(keys), table[table["variant"] != "all"]], ignore_index=True)


BANDS_NOTES = [
    "The private investor's band (src/two_asset_band.py): free "
    "(the main case), equity E2(a) + f x 100pp capped to [0, 1]; proportional (a sensitivity), E2(a) + f x E2(a) "
    "capped to [0, 1], so a full stressed tilt holds no equities and a full calm tilt min(2 E2(a), 100%); the rest "
    "in SBWGU, both unhedged in DKK. f: the tilt fraction of A, B, C, D (-1, 0, +1; the ensemble's C in thirds) and "
    "of C_mv, C_conf, C_k3 (src/regime_wealth_strategies.py). The simulation paths (5,000, seed 20261001), monthly rebalancing; "
    "tc_bp 0 is gross, 20 net (analysis.path_table). Each band against its own A2, B2, C2, D2 (A2 is the same).",
    results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE,
    "Gates (gate.csv): A, B, C, D equal their stored runs; under the free band every private strategy equals its "
    "stored runs exactly and reproduces the stored paired, timing, retirement timing and tilt-by-age values; with a "
    "zero band every private strategy equals A2 under both bands; variant all: identical in every variant.",
]
BANDS_FILE_NOTES = {
    "paired.csv": [],
    "retirement_timing.csv": ["Paths grouped by A2's gross months_to_retirement_at_worst in five-year bins over the final "
                              "20 years; ci95_low, ci95_high: mean +/- 1.96 std / sqrt(n_paths), describing the spread "
                              "across paths, not a significance test."],
    "age_profile.csv": ["Over all paths and months of the age band (55-67: ages 55 to 66): mean_e2, E2(a); "
                        "mean_equity_share, E2(a) + the achieved tilt; share_capped: months where the cap at 0 or 1 "
                        "binds."],
    "timing.csv": [results_tables.TIMING_NOTE],
}


def bands(workers: int = 4) -> dict[str, pd.DataFrame]:
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        outs = list(pool.map(_bands_job, [(name, i == 0) for i, name in enumerate(VARIANTS)]))
    gates = []
    hashes = {o["hash"] for o in outs}
    if len(hashes) != 1:
        raise AssertionError("gate: the paths differ between the variants")
    for o in outs:
        gates += o["gates"] + check_tables(o["name"], o)
        print(f"  {o['name']}: {o['minutes']:.1f} min")
    gates.append(gate_row("same_paths", ", ".join(VARIANTS), len(VARIANTS)))
    tables = {
        "paired.csv": merge_common([pd.DataFrame(o["paired"]) for o in outs], ["band", "comparison", "tc_bp", "metric"],
                                   "paired"),
        "retirement_timing.csv": merge_common([pd.DataFrame(o["retirement"]) for o in outs],
                                              ["band", "comparison", "tc_bp", "years_to_retirement", "metric"],
                                              "retirement_timing"),
        "age_profile.csv": merge_common([pd.DataFrame(o["age"]) for o in outs], ["band", "strategy", "age_band"],
                                        "age_profile"),
        "timing.csv": merge_common([pd.DataFrame(o["timing"]) for o in outs],
                                   ["band", "strategy", "component", "tc_bp", "metric"], "timing"),
    }
    gates.append(gate_row("common_strategies_identical_in_every_variant", "A2, B2, D2", len(VARIANTS)))
    out = OUT_BANDS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for file, table in tables.items():
        results_tables.write_table(table, out / file, BANDS_NOTES + BANDS_FILE_NOTES[file])
    results_tables.write_table(pd.DataFrame(gates), out / "gate.csv", [BANDS_NOTES[0], BANDS_NOTES[3]])
    print(f"bands: {len(gates)} gates passed, {(time.perf_counter() - start) / 60:.1f} min")
    return tables


def members(name: str) -> tuple[str, ...]:
    return model_variants.members(name) or (name,)


def model_key(labels: pd.DataFrame, shu_model: bool) -> pd.Series:
    version = labels["model_version"].astype(str)
    if shu_model:
        version = version + "@" + labels["lambda"].map(lambda x: f"{float(x):g}")
    return version


def shu_moments() -> tuple[pd.DataFrame, dict]:
    from jumpmodels.jump import JumpModel
    from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

    features, excess, _ = shu_monthly_lambda.load_inputs("jumpmodels")
    index, X, eq = features.index, features.to_numpy(dtype=float), excess.to_numpy(dtype=float)
    refits = pd.read_csv(model_variants.subdir("model", "shu") / "refits.csv")
    labels = pd.read_csv(model_variants.labels_path("shu"), index_col="Date", parse_dates=True)
    pairs = sorted(set(zip(labels["model_version"].astype(str), labels["lambda"].astype(float))))
    worst = {"scaler": 0.0, "cumret": 0.0, "bear_share": 0.0, "switches": 0}
    assignments = []
    for refit, lam in pairs:
        rec = refits[(refits["refit"] == refit) & (refits["lambda"] == lam)]
        if len(rec) != 1:
            raise AssertionError(f"gate: shu has {len(rec)} refits {refit} at lambda {lam:g}")
        rec = rec.iloc[0]
        p = index.get_loc(pd.Timestamp(refit))
        window = slice(p - shu_monthly_lambda.WINDOW + 1, p + 1)
        if str(index[window.start].date()) != rec["window_start"]:
            raise AssertionError(f"gate: shu refit {refit} has another window")
        clipper = DataClipperStd(mul=shu_monthly_lambda.CLIP_MUL).fit(X[window])
        scaler = StandardScalerPD().fit(clipper.transform(X[window]))
        Z = scaler.transform(clipper.transform(X[window]))
        jm = JumpModel(n_components=shu_monthly_lambda.K, jump_penalty=lam)
        jm.centers_ = np.array(json.loads(rec["centroids"]))
        jm.jump_penalty_mx = jm.check_jump_penalty_mx()
        states = np.asarray(jm.predict(Z), dtype=int)
        cumret = [eq[window][states == s].sum() for s in range(shu_monthly_lambda.K)]
        worst["scaler"] = max(worst["scaler"], float(np.max(np.abs(scaler.scaler.mean_ - json.loads(rec["scaler_mean"])))),
                              float(np.max(np.abs(scaler.scaler.scale_ - json.loads(rec["scaler_std"])))))
        worst["cumret"] = max(worst["cumret"], abs(cumret[shu_monthly_lambda.BULL] - rec["cumret_bull"]),
                              abs(cumret[shu_monthly_lambda.BEAR] - rec["cumret_bear"]))
        worst["bear_share"] = max(worst["bear_share"], abs(states.mean() - rec["fit_bear_share"]))
        worst["switches"] = max(worst["switches"], abs(int(np.sum(np.diff(states) != 0)) - int(rec["fit_switches"])))
        assignments.append((f"{refit}@{lam:g}", index[window], states))
    if worst["switches"] or worst["bear_share"] > 1e-12 or worst["cumret"] > SHU_TOLERANCE or worst["scaler"] > SHU_TOLERANCE:
        raise AssertionError(f"gate: shu's stored fits not reproduced: {worst}")
    return rs.moments(assignments, shu_monthly_lambda.K, rs.equity_over_bonds(index)), worst


def _moments_job(args: tuple) -> tuple:
    name, start = args
    if name == "shu":
        table, worst = shu_moments()
        return name, start, table, worst
    table, worst = rs.stored_moments(name, start)
    return name, start, table, {"state_means": worst}


def stored_precision(table: pd.DataFrame) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(table.to_csv(index=False, float_format="%.10g"))).astype({"version": str})


def member_tilt(member: str, start: str | None, moments: pd.DataFrame) -> pd.Series:
    with setting(member, start):
        labels = pd.read_csv(model_variants.labels_path(member), index_col="Date", parse_dates=True)
    f = rs.mv_fractions(moments.astype({"version": str})).set_index(["version", "state"])["fraction"]
    keys = list(zip(model_key(labels, member == "shu"), labels["label"].astype(int)))
    out = pd.Series(f.reindex(keys).to_numpy(), index=labels.index)
    window = out.loc[pd.Period(rs.ANALYSIS_LABELS[0], "M").start_time:pd.Period(rs.ANALYSIS_LABELS[1], "M").start_time]
    if len(window) != 311 or window.isna().any():
        raise ValueError(f"C_mv of {member} ({start}): a label month of 2000-09 to 2026-07 has no fraction")
    return out


def case_signal(case: str, moments: dict) -> pd.DataFrame:
    name, start = CASES[case]
    with setting(name, start):
        labels = pd.read_csv(model_variants.labels_path(name), index_col="Date", parse_dates=True)
    tilts = {f"tilt_{m}": member_tilt(m, start, moments[(m, start)]) for m in members(name)}
    if model_variants.scaled(name):
        out = pd.DataFrame(tilts)
        out.insert(0, "tilt", out.mean(axis=1))
        out.insert(1, "key", labels["stressed_share"])
    else:
        out = pd.DataFrame({"tilt": tilts[f"tilt_{name}"], "key": labels["label"].astype(float),
                            "model_version": model_key(labels, name == "shu")})
    if ((out["tilt"].abs() > 1 + 1e-12) | out["tilt"].isna()).any():
        raise ValueError(f"{case}: tilt fractions outside [-1, 1] or missing")
    out.index.name = "Date"
    return out


def signals(workers: int = 6) -> None:
    start = time.perf_counter()
    jobs = sorted({(m, CASES[c][1]) for c in CASES for m in members(CASES[c][0])}, key=str)
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        found = {(name, s): (table, worst) for name, s, table, worst in pool.map(_moments_job, jobs)}
    gates = []
    for (name, s), (table, worst) in found.items():
        if name != "shu" and worst["state_means"] > MOMENT_TOLERANCE:
            raise AssertionError(f"gate: {name} ({s}): the stored model gives state means {worst['state_means']:.2e} away")
        for k, v in worst.items():
            gates.append(gate_row(f"stored_model_{k}", f"{name} {s or 'rolling'}", len(table) // 2, v))
        if s == model_variants.DEFAULT_TRAINING_START and (rs.MOMENTS_DIR / name / "moments.csv").exists():
            stored = results_tables.read_table(rs.MOMENTS_DIR / name / "moments.csv")
            if not np.allclose(table[["mean", "variance", "ratio"]].to_numpy(), stored[["mean", "variance", "ratio"]].to_numpy(),
                               **TOLERANCE) or not table["n_obs"].equals(stored["n_obs"]):
                raise AssertionError(f"gate: the moments of {name} differ from regime_strategies'")
            gates.append(gate_row("moments_equal_regime_strategies", name, len(table)))
    moments = {k: stored_precision(v[0]) for k, v in found.items()}
    for case in CASES:
        table = case_signal(case, moments)
        out = OUT_C2MV / "signals" / case
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "labels_monthly.csv", float_format="%.17g")
        name, s = CASES[case]
        frames = [moments[(m, s)].assign(model=m) for m in members(name)]
        results_tables.write_table(rs.mv_fractions(pd.concat(frames, ignore_index=True)), out / "moments.csv",
                             [rs.MOMENTS_NOTE, f"Case {case}: {name}, training start {s or 'none (rolling)'}; fraction: "
                              "ratio / max over the version's states of |ratio| (regime_strategies.mv_fractions)."])
        if case in PLACEBO_CASES:
            stored = pd.read_csv(rs.folder("c_mv", name, "labels") / "labels_monthly.csv", index_col="Date",
                                 parse_dates=True, float_precision="round_trip")
            if not (np.array_equal(table["tilt"].to_numpy(), stored["tilt"].to_numpy())
                    and table.index.equals(stored.index) and np.array_equal(table["key"], stored["key"])):
                raise AssertionError(f"gate: the C_mv signal of {name} differs from regime_strategies'")
            gates.append(gate_row("signal_equals_regime_strategies", name, len(table)))
        window = table.loc[pd.Period(rs.ANALYSIS_LABELS[0], "M").start_time:pd.Period(rs.ANALYSIS_LABELS[1], "M").start_time]
        print(f"  {case}: mean f {window['tilt'].mean():+.3f}, f < 0 in {(window['tilt'] < 0).mean():.0%}, "
              f"stressed f {window.loc[window['tilt'] < 0, 'tilt'].mean():+.3f}")
    (OUT_C2MV / "tables").mkdir(parents=True, exist_ok=True)
    results_tables.write_table(pd.DataFrame(gates), OUT_C2MV / "tables" / "gate_signals.csv", [ROBUSTNESS_NOTES[0]])
    print(f"signals in {(time.perf_counter() - start) / 60:.1f} min")


def read_case_signal(case: str) -> pd.DataFrame:

    return pd.read_csv(OUT_C2MV / "signals" / case / "labels_monthly.csv", index_col="Date", parse_dates=True,
                       float_precision="round_trip")


def case_context(case: str, n_paths: int = simulate_strategies.N_PATHS) -> tuple[dict, dict]:
    name, start = CASES[case]
    with setting(name, start):
        ctx = simulate_strategies.setup(n_paths)
        series = ctx["series"]
        dates = ctx["hedged"].index
        fractions = {"A": np.zeros(len(dates)),
                     "B": portfolio.STATE_SIGN[portfolio.tilt_states(portfolio.strategy_b_deltas(series["signal_b"], 1.0))],
                     "C": portfolio.STATE_SIGN[portfolio.c_states(series["signal_c"], series)],
                     "C_mv": rs.calendar_fractions(read_case_signal(case)["tilt"], dates)}
    return ctx, fractions


def _case_job(case: str) -> dict:
    t0 = time.perf_counter()
    name, start = CASES[case]
    ctx, fractions = case_context(case)
    engine = BandEngine(ctx, fractions)
    stored = rs.stored(None)[1]
    references = {"A2": stored, "B2": stored}
    with setting(name, start):
        references["C2"] = rs.stored(name)[1]
    if case in PLACEBO_CASES:
        references["C2_mv"] = pd.read_parquet(rs.folder("c_mv", name, "simulation") / "runs_private.parquet")
    gates, rows, summary = [], [], {}
    for band in BANDS:
        a2 = engine.run_band("A", band, 0.0)
        runs = {"A2": a2, **{PRIVATE[s]: engine.run_band(s, band, 1.0) for s in ("B", "C", "C_mv")}}
        for label, run in runs.items():
            if band == "free" and label in references:
                n = check_private_stored(engine, run, references[label], label, f"{case} {label}")
                gates.append(gate_row("free_band_equals_stored_runs", f"{case} {label}", n))
        n = check_zero_band(engine, "C_mv", band, a2)
        gates.append(gate_row("zero_band_equals_A2", f"{case} C2_mv {band}", n))
        paths = {label: {tc: results_tables.path_table(r["sim"], r["achieved"], r["capped"], ctx, tc)
                         for tc in results_tables.COMPUTED_BP}
                 for label, r in runs.items()}
        achieved = runs["C2_mv"]["achieved"]
        for ref, tc, metric in product(("B2", "A2", "C2"), TCS, METRICS):
            diff = paths["C2_mv"][tc][metric] - paths[ref][tc][metric]
            rows.append({"case": case, "variant": name, "training_start": start or "rolling", "band": band,
                         "comparison": f"C2_mv - {ref}", "mean_tilt": achieved.mean(),
                         "share_negative_tilt": (achieved < 0).mean(), "tc_bp": tc, "metric": metric,
                         **results_tables.paired(diff)})
        summary[band] = {label: paths[label][NET_BP]["terminal_wealth"].to_numpy() for label in ("A2", "B2")}
    return {"case": case, "hash": paths_hash(ctx), "gates": gates, "rows": rows, "summary": summary,
            "minutes": (time.perf_counter() - t0) / 60}


def robustness(workers: int = 4) -> pd.DataFrame:
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        outs = list(pool.map(_case_job, CASES))
    gates = []
    if len({o["hash"] for o in outs}) != 1:
        raise AssertionError("gate: the paths differ between the cases")
    reference = outs[0]["summary"]
    for o in outs:
        for band, label in product(BANDS, ("A2", "B2")):
            if not np.array_equal(o["summary"][band][label], reference[band][label]):
                raise AssertionError(f"gate: {label} under the {band} band differs for {o['case']}")
        gates += o["gates"]
        print(f"  {o['case']}: {o['minutes']:.1f} min")
    gates.append(gate_row("same_paths_and_A2_B2", ", ".join(CASES), len(CASES)))
    table = pd.DataFrame([r for o in outs for r in o["rows"]])
    out = OUT_C2MV / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, out / "robustness.csv", ROBUSTNESS_NOTES + [results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE])
    results_tables.write_table(pd.DataFrame(gates), out / "gate.csv", [ROBUSTNESS_NOTES[0]])
    print(f"robustness: {len(gates)} gates passed, {(time.perf_counter() - start) / 60:.1f} min")
    return table


def placebo_draws(name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    hctx = rs.historical_context(name)
    dates = hctx["hedged"].index
    signal = rs.read_signal("c_mv", name)
    previous = pd.DatetimeIndex(dates) - pd.DateOffset(months=1)
    key, f = signal["key"].reindex(previous).to_numpy(), signal["tilt"].reindex(previous).to_numpy()
    if np.isnan(key).any() or np.isnan(f).any():
        raise ValueError("placebo: a label month is missing")
    rng = np.random.default_rng(rs.PLACEBO_SEED)
    draws = np.stack([rs.shuffle_blocks(key, f, rng) for _ in range(placebo_reorderings.N_PLACEBO)])
    return draws, f, hctx


def check_historical_draws(name: str, draws: np.ndarray, f: np.ndarray, hctx: dict) -> int:
    engine = BandEngine(hctx, {"A": np.zeros(len(f)), "C_mv": f})
    states = rs.level_states(engine.levels["C_mv"], draws)
    m = engine.metrics(engine.run_band("C_mv", "free", 1.0, states=states), np.tile(hctx["cibor_paths"], (len(draws), 1)))
    stored = pd.read_csv(rs.folder("c_mv", name, "placebo") / "placebo_draws.csv")
    for metric in placebo_reorderings.METRICS["historical"]:
        theirs = stored[(stored["strategy"] == "C2_mv") & (stored["metric"] == metric)].sort_values("placebo")["value"]
        if len(theirs) != len(draws) or not np.allclose(m[metric], theirs.to_numpy(), rtol=1e-9, atol=1e-12):
            raise AssertionError(f"gate: the historical C2_mv placebo of {name} ({metric}) differs from the stored draws")
    return 2 * len(draws)


def _placebo_job(args: tuple) -> dict:
    name, band = args
    t0 = time.perf_counter()
    draws, f, hctx = placebo_draws(name)
    gates = []
    if band == "free":
        gates.append(gate_row("historical_placebo_equals_stored_draws", f"{name} C2_mv", check_historical_draws(name, draws, f, hctx)))
    ctx = rs.context(name, placebo_reorderings.N_PATHS)
    fractions = {"A": np.zeros(len(f)), "B": rs.reference_fractions(ctx, name)["B"],
                 "C_mv": rs.calendar_fractions(rs.read_signal("c_mv", name)["tilt"], ctx["hedged"].index)}
    if not np.array_equal(fractions["C_mv"], f):
        raise AssertionError("gate: the calendar-month f of the bootstrap differs from the historical")
    engine = BandEngine(ctx, fractions)
    metrics = placebo_reorderings.METRICS["bootstrap"]
    real = {label: engine.metrics(engine.run_band(s, band, 0.0 if s == "A" else 1.0))
            for s, label in (("A", "A2"), ("B", "B2"), ("C_mv", "C2_mv"))}
    if band == "free":
        stored = {"A2": rs.stored(None)[1], "B2": rs.stored(None)[1],
                  "C2_mv": pd.read_parquet(rs.folder("c_mv", name, "simulation") / "runs_private.parquet")}
        for label, table in stored.items():
            rows = rs.stored_rows(table, label, 0.0 if label == "A2" else portfolio.PRIVATE_BAND, BASE["rebal_freq"],
                                  simulate_two_asset.PRIVATE_GRID)
            rows = rows[rows.index < placebo_reorderings.N_PATHS]
            for metric in metrics:
                if len(rows) != placebo_reorderings.N_PATHS or not np.isclose(real[label][metric].mean(), rows[metric].mean(),
                                                                  rtol=1e-12, atol=0):
                    raise AssertionError(f"gate: bootstrap {label} {metric} differs from the stored runs")
            gates.append(gate_row("bootstrap_real_equals_stored_runs", f"{name} {label}", len(rows)))
    states = rs.level_states(engine.levels["C_mv"], draws)
    n_paths, n_months = ctx["indices"].shape
    values = {k: np.empty(len(draws)) for k in metrics}
    for lo in range(0, len(draws), placebo_reorderings.CHUNK):
        chunk = states[lo:lo + placebo_reorderings.CHUNK]
        run = engine.run_band("C_mv", band, 1.0, states=chunk[:, ctx["indices"]].reshape(-1, n_months))
        m = engine.metrics(run, np.tile(ctx["cibor_paths"], (len(chunk), 1)))
        for k in metrics:
            values[k][lo:lo + len(chunk)] = m[k].reshape(len(chunk), n_paths).mean(axis=1)
    rows, frames = [], []
    for k in metrics:
        v = values[k]
        r, a2, b2 = (real[x][k].mean() for x in ("C2_mv", "A2", "B2"))
        rows.append({"case": name, "band": band, "strategy": "C2_mv", "metric": k, "statistic": "mean over paths",
                     "real": r, "a2": a2, "b2": b2, "placebo_mean": v.mean(), "placebo_p5": np.percentile(v, 5),
                     "placebo_p95": np.percentile(v, 95), "percentile_rank": placebo_reorderings.percentile_rank(r, v),
                     "share_placebos_above_b2": (v > b2).mean(), "share_placebos_above_a2": (v > a2).mean(),
                     "n_placebo": len(v), "n_paths": n_paths})
        frames.append(pd.DataFrame({"case": name, "band": band, "metric": k, "placebo": np.arange(len(v)), "value": v}))
    return {"rows": rows, "draws": pd.concat(frames, ignore_index=True), "gates": gates,
            "minutes": (time.perf_counter() - t0) / 60, "job": f"{name} {band}"}


def placebo_test(workers: int = 4) -> pd.DataFrame:
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        outs = list(pool.map(_placebo_job, list(product(PLACEBO_CASES, BANDS))))
    for o in outs:
        print(f"  {o['job']}: {o['minutes']:.1f} min")
    table = pd.DataFrame([r for o in outs for r in o["rows"]])
    out = OUT_C2MV / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, out / "placebo.csv", ROBUSTNESS_NOTES[:1] + [PLACEBO_NOTE])
    pd.concat([o["draws"] for o in outs], ignore_index=True).to_csv(out / "placebo_draws.csv", index=False,
                                                                     float_format="%.10g")
    results_tables.write_table(pd.DataFrame([g for o in outs for g in o["gates"]]), out / "gate_placebo.csv",
                         [ROBUSTNESS_NOTES[0]])
    print(f"placebo in {(time.perf_counter() - start) / 60:.1f} min")
    return table


ROBUSTNESS_NOTES = [
    "Robustness of C2_mv under both private bands (src/two_asset_band.py; free: E2(a) + f x 100pp, proportional: E2(a) + "
    "f x E2(a), both capped to [0, 1]): C_mv's f per model version and state is mu_k / sigma2_k of the S&P 500 total "
    "return over the synthetic 10-year Treasury over the observations assigned to the state by the stored model in its "
    "estimation window, scaled so the larger absolute value is 1; an ensemble's f is the mean of its members'. Gates "
    "(gate*.csv): the stored models reproduced, the stored C_mv signals and runs reproduced, a zero band equal to A2, "
    "the same paths, A2 and B2 for every case.",
    "Cases: scaled_ensemble, jump_lambda20 (as src/regime_wealth_strategies.py), jump_lambda5, jump_macro_lambda20, "
    "macro_scaled_ensemble_3 (jump_macro_lambda5, 20, 50), shu (the version in force: a refit and the lambda chosen that month), "
    "and scaled_ensemble and jump_lambda20 with the 1963 training start (results/sensitivity/training_1963/; the "
    "private investor of the current design, SBWGU unhedged). The simulation paths (5,000), monthly rebalancing; tc_bp 0 "
    "gross, 20 net. C2 is the case's own C2 (each band); B2 and A2 are the same in every case (gate).",
]
PLACEBO_NOTE = (f"Bootstrap placebo: the {placebo_reorderings.N_PLACEBO} reorderings of src/regime_wealth_strategies.py placebo_test (seed "
                f"{rs.PLACEBO_SEED}; spells of the key, the binary label or the ensemble's stressed share, permuted within "
                "each key value and interleaved, each spell carrying its months' f) on the first 1,000 simulated paths, "
                "gross; per placebo the mean over paths. percentile_rank: percent of placebos below real, ties counted "
                "half; share_placebos_above_b2 (a2): share of placebos whose mean exceeds B2's (A2's) on the same paths. "
                "Gate: under the free band the historical placebo values reproduce regime_strategies' placebo_draws.csv "
                "and the real strategies the stored runs.")


def _cell(row, scale: float, digits: int) -> str:
    return f"{row['mean'] * scale:+.{digits}f} ({row['share_above_zero']:.0%})"


METRIC_SCALE = {"terminal_wealth": (1e-6, 2), "max_drawdown": (100, 1), "worst_12m_drawdown_final20y": (100, 1)}
SHORT = {"terminal_wealth": "wealth (m)", "max_drawdown": "max DD (pts)", "worst_12m_drawdown_final20y": "worst 12m (pts)"}
ORDER = {"all": 0, **{v: i + 1 for i, v in enumerate(VARIANTS)}}


def report() -> None:
    tables = OUT_BANDS / "tables"
    paired = results_tables.read_table(tables / "paired.csv").query("tc_bp == @NET_BP")
    lines = ["### Part 1a. Paired differences, net of 10bp: mean (share of paths above zero)", "",
             "| variant | comparison | " + " | ".join(f"{SHORT[m]} {b}" for m in METRICS for b in BANDS) + " |",
             "|---|---|" + "---:|" * (2 * len(METRICS))]
    paired = paired.assign(order=paired["variant"].map(ORDER))
    keys = paired[["order", "variant", "strategy", "reference", "comparison"]].drop_duplicates()
    strategy_order = {s: i for i, s in enumerate(("B2", "D2") + REGIME)}
    keys = keys.assign(so=keys["strategy"].map(strategy_order), ro=keys["reference"].map({r: i for i, r in enumerate(REFERENCES)}))
    for _, k in keys.sort_values(["order", "so", "ro"]).iterrows():
        cells = []
        for m, b in product(METRICS, BANDS):
            row = paired[(paired["variant"] == k["variant"]) & (paired["comparison"] == k["comparison"])
                         & (paired["metric"] == m) & (paired["band"] == b)].iloc[0]
            cells.append(_cell(row, *METRIC_SCALE[m]))
        lines.append(f"| {k['variant']} | {k['comparison']} | " + " | ".join(cells) + " |")
    retirement = results_tables.read_table(tables / "retirement_timing.csv").query(
        "tc_bp == @NET_BP and metric == 'worst_12m_drawdown_final20y'")
    bins = list(dict.fromkeys(retirement["years_to_retirement"]))
    lines += ["", "### Part 1b. Worst 12 months, S - A2 by years to retirement at A2's worst 12 months, net (points; share above zero)", "",
              "| variant | comparison | " + " | ".join(f"{y} yrs {b}" for y in bins for b in BANDS) + " |",
              "|---|---|" + "---:|" * (2 * len(bins))]
    retirement = retirement.assign(order=retirement["variant"].map(ORDER))
    for (_, v, c), group in retirement.groupby(["order", "variant", "comparison"], sort=True):
        cells = [_cell(group[(group["years_to_retirement"] == y) & (group["band"] == b)].iloc[0], 100, 1)
                 for y in bins for b in BANDS]
        lines.append(f"| {v} | {c} | " + " | ".join(cells) + " |")
    age = results_tables.read_table(tables / "age_profile.csv")
    age = age.assign(order=age["variant"].map(ORDER))
    bands_ = [b for b, *_ in ba.AGE_BANDS]
    lines += ["", "### Part 1c. Mean equity share and mean tilt by age band (equity % / tilt pp)", "",
              "| variant | strategy | " + " | ".join(f"{a} {b}" for a in bands_ for b in BANDS) + " |",
              "|---|---|" + "---:|" * (2 * len(bands_))]
    strategy_order = {s: i for i, s in enumerate(("A2", "B2", "D2") + REGIME)}
    age = age.assign(so=age["strategy"].map(strategy_order))
    for (_, v, _, s), group in age.groupby(["order", "variant", "so", "strategy"], sort=True):
        cells = []
        for a, b in product(bands_, BANDS):
            row = group[(group["age_band"] == a) & (group["band"] == b)].iloc[0]
            cells.append(f"{100 * row['mean_equity_share']:.1f} / {100 * row['mean_tilt']:+.1f}")
        lines.append(f"| {v} | {s} | " + " | ".join(cells) + " |")
    timing = results_tables.read_table(tables / "timing.csv").query("tc_bp == @NET_BP and metric == 'terminal_wealth'")
    timing = timing.assign(order=timing["variant"].map(ORDER), so=timing["strategy"].map(strategy_order))
    lines += ["", "### Part 1d. Timing value, wealth net of 10bp (m): total S - A2, exposure, timing S - S_matched (share above zero)", "",
              "| variant | strategy | " + " | ".join(f"{c} {b}" for c in ("total", "exposure", "timing") for b in BANDS) + " |",
              "|---|---|" + "---:|" * 6]
    for (_, v, _, s), group in timing.groupby(["order", "variant", "so", "strategy"], sort=True):
        cells = [_cell(group[(group["component"] == c) & (group["band"] == b)].iloc[0], 1e-6, 2)
                 for c in ("total", "exposure", "timing") for b in BANDS]
        lines.append(f"| {v} | {s} | " + " | ".join(cells) + " |")
    rob = results_tables.read_table(OUT_C2MV / "tables" / "robustness.csv").query("tc_bp == @NET_BP")
    lines += ["", "### Part 2a. C2_mv across cases, net of 10bp: mean (share of paths above zero); median of C2_mv - B2 wealth", "",
              "| case | " + " | ".join(f"{h} {b}" for h in ("- B2 wealth (m)", "- B2 median (m)", "- A2 wealth (m)",
                                                         "- C2 wealth (m)", "- B2 max DD (pts)") for b in BANDS) + " |",
              "|---|" + "---:|" * 10]
    for case in CASES:
        g = rob[rob["case"] == case]
        pick = lambda ref, m, b: g[(g["comparison"] == f"C2_mv - {ref}") & (g["metric"] == m) & (g["band"] == b)].iloc[0]
        cells = [_cell(pick("B2", "terminal_wealth", b), 1e-6, 2) for b in BANDS]
        cells += [f"{pick('B2', 'terminal_wealth', b)['median'] * 1e-6:+.2f}" for b in BANDS]
        cells += [_cell(pick("A2", "terminal_wealth", b), 1e-6, 2) for b in BANDS]
        cells += [_cell(pick("C2", "terminal_wealth", b), 1e-6, 2) for b in BANDS]
        cells += [_cell(pick("B2", "max_drawdown", b), 100, 1) for b in BANDS]
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    plc = results_tables.read_table(OUT_C2MV / "tables" / "placebo.csv")
    lines += ["", "### Part 2b. Bootstrap placebo of C2_mv (1,000 placebos, first 1,000 paths, gross)", "",
              "| case | band | metric | C2_mv | A2 | B2 | placebo mean | placebo p5-p95 | rank | placebos above B2 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in plc.iterrows():
        scale, digits, unit = (1e-6, 2, "m") if r["metric"] == "terminal_wealth" else (100, 1, "%")
        f = lambda x: f"{x * scale:.{digits}f}{unit}"
        lines.append(f"| {r['case']} | {r['band']} | {SHORT[r['metric']].split(' (')[0]} | {f(r['real'])} | {f(r['a2'])} | "
                     f"{f(r['b2'])} | {f(r['placebo_mean'])} | {f(r['placebo_p5'])} to {f(r['placebo_p95'])} | "
                     f"{r['percentile_rank']:.1f} | {r['share_placebos_above_b2']:.1%} |")
    print("\n".join(lines))


COMMANDS = {"signals": signals, "bands": bands, "robustness": robustness, "placebo": placebo_test, "report": report}


def main(argv: list[str]) -> None:
    if len(argv) != 1 or argv[0] not in (*COMMANDS, "all"):
        raise SystemExit(f"usage: python -m src.two_asset_band {{{','.join(COMMANDS)},all}}")
    for command in (COMMANDS if argv[0] == "all" else (argv[0],)):
        print(command)
        COMMANDS[command]()


if __name__ == "__main__":
    main(sys.argv[1:])
