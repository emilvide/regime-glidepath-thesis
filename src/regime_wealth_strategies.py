"""Regime strategies with a tilt that scales with the strength of the signal. Not reported in the thesis.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from src import results_tables, bootstrap, data, placebo_reorderings, portfolio, regime, simulate_strategies, simulate_two_asset, model_variants
from src import volatility_control
from src.diagnostics import historical_sanity_check
from src.simulate_strategies import ALTERNATIVES, BASE, DELTA_MAX, HEDGES, REBALANCING, SPLITS

ROOT = model_variants.RESULTS_ROOT / "regime_strategies"
K3_DIR = ROOT / "k3_models"
MOMENTS_DIR = ROOT / "k2_moments"
GATE_DIR = ROOT / "gate" / "tables"
COMPARISON_DIR = ROOT / "comparison" / "tables"
K3_LAMBDAS = model_variants.MEMBER_LAMBDAS
K3_SPEC = "jump_returns_only_d"
K3_LAMBDA = 20.0
STATE_NAMES = ("bull", "normal", "bear")
K3_FRACTION = np.array([1.0, 0.0, -1.0])
VARIANTS = ("scaled_ensemble", "jump_lambda50", "jump_lambda20", "hmm_returns")
STRATEGIES = {"c_k3": "C_k3", "c_mv": "C_mv", "c_conf": "C_conf"}
COMBOS = (("c_k3", "jump_lambda20"), ("c_k3", "scaled_ensemble"),
          *(("c_mv", v) for v in VARIANTS), *(("c_conf", v) for v in VARIANTS))
K3_VARIANT_LAMBDAS = {"jump_lambda20": (K3_LAMBDA,), "scaled_ensemble": K3_LAMBDAS}
PLACEBO_SEED = 8020264
CRISIS_YEARS = volatility_control.CRISIS_YEARS
NET_BP = results_tables.NET_BP
TCS = results_tables.TC_BP
ANALYSIS_LABELS = ("2000-09", "2026-07")
TRAINING_END = "2000-09"


def private_name(strategy: str) -> str:
    return strategy.replace("C_", "C2_")


def folder(strategy: str, name: str, kind: str):
    return ROOT / strategy / name / kind


def equity_over_bonds(index: pd.DatetimeIndex) -> pd.Series:
    equity = regime.equity_series()[0].reindex(index)
    return (equity - regime.bond_series().reindex(index)).rename("eq_minus_bond")


def fit_model(spec_name: str, lam: float, k: int, start: str = model_variants.DEFAULT_TRAINING_START) -> dict:
    spec = dataclasses.replace(regime.load_spec(regime.SPECS_DIR / f"{spec_name}.yaml", start), k=k)
    if spec.model != "jump":
        raise ValueError("fit_model: jump models only")
    features, equity = regime.load_inputs(spec)
    index = features.index
    X = features.to_numpy(dtype=float)
    eq = equity.reindex(index).to_numpy(dtype=float)
    label = pd.Series(np.nan, index=index)
    version = pd.Series(None, index=index, dtype=object)
    versions, records = [], []
    for v in regime.model_versions(spec, index):
        in_window = (index >= v.window_start) & (index <= v.window_end)
        scaler = regime.Scaler.fit(X[in_window])
        through = (index >= v.window_start) & (index <= v.classify_to)
        Z_fit, Z_run = scaler.transform(X[in_window]), scaler.transform(X[through])
        target = index[through] >= v.classify_from
        fit = regime.fit_jump(Z_fit, float(lam), k, eq[in_window], regime.N_INIT, regime.SEED)
        path = regime.jump_online(Z_run, fit.centroids, float(lam))
        dates = index[through][target]
        label[dates] = path[target]
        version[dates] = v.name
        versions.append({"version": v.name, "window": index[in_window], "assignment": fit.states})
        records.append({"version": v.name, "window_start": str(v.window_start.date()),
                        "window_end": str(v.window_end.date()), "n_obs": int(in_window.sum()),
                        "classifies_from": str(v.classify_from.date()), "classifies_to": str(v.classify_to.date()),
                        "scaler_mean": scaler.mean.tolist(), "scaler_std": scaler.std.tolist(),
                        "centroids": fit.centroids.tolist(), "objective": fit.objective,
                        "fit_switches": int(np.sum(np.diff(fit.states) != 0)),
                        "state_mean_return": [float(np.nanmean(eq[in_window][fit.states == s])) for s in range(k)],
                        "state_share_obs": [float((fit.states == s).mean()) for s in range(k)]})
    out = pd.DataFrame({"label": label.astype("Int64"), "model_version": version}, index=index)
    out.index.name = "Date"
    if out["label"].isna().any():
        raise ValueError(f"{spec_name}: unlabelled observations")
    summary = {"spec": spec_name, "k": k, "lambda": float(lam), "training_start": spec.training_start,
               "training_end": spec.training_end, "state_names": list(STATE_NAMES), "n_init": regime.N_INIT,
               "seed": regime.SEED, "z_clip": regime.Z_CLIP, "feature_order": list(features.columns),
               "refits": records}
    return {"labels_daily": out, "versions": versions, "summary": summary, "equity": equity}


def moments(assignments, k: int, r: pd.Series) -> pd.DataFrame:
    rows = []
    for name, window, assignment in assignments:
        x_all = r.reindex(window).to_numpy()
        for state in range(k):
            x = x_all[(assignment == state) & np.isfinite(x_all)]
            mean, var = x.mean(), x.var(ddof=1)
            rows.append({"version": name, "state": state, "n_obs": len(x), "mean": mean, "variance": var,
                         "ratio": mean / var})
    return pd.DataFrame(rows)


def stored_moments(name: str, start: str = model_variants.DEFAULT_TRAINING_START) -> tuple[pd.DataFrame, float]:
    summary = json.loads((model_variants.subdir("model", name, start=start) / "fit_summary.json").read_text(encoding="utf-8"))
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml", start)
    features, equity = regime.load_inputs(spec)
    index, X = features.index, features.to_numpy(dtype=float)
    eq = equity.reindex(index).to_numpy(dtype=float)
    lam = summary["lambda"]
    assignments, worst = [], 0.0
    for rec in summary["refits"]:
        window = (index >= pd.Timestamp(rec["window_start"])) & (index <= pd.Timestamp(rec["window_end"]))
        if window.sum() != rec["n_obs"]:
            raise AssertionError(f"gate: {name} version {rec['version']} has another estimation window")
        Z = regime.Scaler(np.array(rec["scaler_mean"]), np.array(rec["scaler_std"])).transform(X[window])
        if spec.model == "jump":
            assignment = regime._fit_states(regime._loss_matrix(Z, np.array(rec["centroids"])), lam)
        else:
            params = regime.HMMParams(np.array(rec["startprob"]), np.array(rec["transmat"]), np.array(rec["means"]),
                                      np.array(rec["covars"]), rec["log_likelihood"])
            assignment = regime.hmm_filtered(Z, params).argmax(axis=1)
        means = [np.nanmean(eq[window][assignment == s]) for s in range(2)]
        worst = max(worst, float(np.max(np.abs(np.array(means) - np.array(rec["state_mean_return"])))))
        assignments.append((rec["version"], index[window], assignment))
    return moments(assignments, 2, equity_over_bonds(index)), worst


MOMENT_TOLERANCE = 1e-6


def training_states(lam: float, fit: dict) -> pd.DataFrame:
    first = fit["versions"][0]
    eq = fit["equity"].reindex(first["window"]).to_numpy()
    over = equity_over_bonds(first["window"]).to_numpy()
    monthly = regime.monthly_labels(fit["labels_daily"])["label"].astype(int)
    train = monthly[monthly.index <= pd.Period(TRAINING_END, "M").start_time]
    analysis_months = monthly.loc[pd.Period(ANALYSIS_LABELS[0], "M").start_time:pd.Period(ANALYSIS_LABELS[1], "M").start_time]
    rows = []
    for s, state in enumerate(STATE_NAMES):
        x, y = eq[first["assignment"] == s], over[first["assignment"] == s]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        rows.append({"lambda": lam, "state": state, "share_training_months": float((train == s).mean()),
                     "share_training_obs": float((first["assignment"] == s).mean()),
                     "ann_mean_excess": 252 * x.mean(), "ann_vol_excess": np.sqrt(252) * x.std(ddof=1),
                     "ann_mean_over_bonds": 252 * y.mean(), "ann_vol_over_bonds": np.sqrt(252) * y.std(ddof=1),
                     "share_analysis_months": float((analysis_months == s).mean()),
                     "training_spells": int(np.sum(np.diff(train.to_numpy()) != 0) + 1)})
    return pd.DataFrame(rows)


def _k3_job(lam: float) -> tuple[float, dict, float]:
    t0 = time.perf_counter()
    fit = fit_model(K3_SPEC, lam, 3)
    return lam, fit, (time.perf_counter() - t0) / 60


def _moments_job(name: str):
    return name, *stored_moments(name)


def fit(workers: int = 7) -> None:
    start = time.perf_counter()
    members = model_variants.ENSEMBLE_MEMBERS + ("hmm_returns",)
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        k3 = pool.map(_k3_job, K3_LAMBDAS)
        k2 = pool.map(_moments_job, members)
        tables = []
        for lam, result, minutes in k3:
            out = k3_dir(lam)
            for kind in ("labels", "model"):
                (out / kind).mkdir(parents=True, exist_ok=True)
            result["labels_daily"].to_csv(out / "labels" / "labels_daily.csv")
            regime.monthly_labels(result["labels_daily"]).to_csv(out / "labels" / "labels_monthly.csv")
            (out / "model" / "fit_summary.json").write_text(json.dumps(result["summary"], indent=1), encoding="utf-8")
            tables.append(training_states(lam, result))
            print(f"  K = 3, lambda {lam:g}: {minutes:.1f} min")
        rows = []
        for name, table, worst in k2:
            if worst > MOMENT_TOLERANCE:
                raise AssertionError(f"gate: {name}'s stored model gives state means {worst:.2e} from the stored")
            MOMENTS_DIR.joinpath(name).mkdir(parents=True, exist_ok=True)
            results_tables.write_table(table, MOMENTS_DIR / name / "moments.csv", [MOMENTS_NOTE])
            rows.append({"gate": "stored_model_state_means", "subject": name, "rows": len(table) // 2,
                         "max_abs_diff": worst})
            print(f"  moments of {name}: state means within {worst:.1e} of the stored")
    (K3_DIR / "tables").mkdir(parents=True, exist_ok=True)
    results_tables.write_table(pd.concat(tables, ignore_index=True), K3_DIR / "tables" / "training_states.csv", [K3_NOTE])
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(GATE_DIR / "moments_gate.csv", index=False, float_format="%.10g")
    print(f"fit in {(time.perf_counter() - start) / 60:.1f} min")


def k3_dir(lam: float):
    return K3_DIR / f"lambda{lam:g}"


MOMENTS_NOTE = ("Per version of the stored model (model/fit_summary.json: scaler, centroids or HMM parameters, on the "
                "current features) and state (0 calm, 1 stressed): mean, variance (ddof 1) and ratio of the daily S&P "
                "500 total return over the synthetic 10-year Treasury (excess return over DTB3 less the Treasury's), "
                "over the observations assigned to the state in the estimation window (fitted path; HMM: most "
                "probable filtered state). src/regime_wealth_strategies.py, C_mv.")
K3_NOTE = ("The returns-only jump model with K = 3 (jump_returns_only_d; src/regime_wealth_strategies.py, fit_model), training "
           "fit on 1970-01 to 2000-09: share of training months (monthly labels) and of observations (fitted path) "
           "per state, annualised mean (252 x daily) and volatility (sqrt(252) x daily sd) of the daily S&P 500 "
           "total return excess return over DTB3 and of the return over the synthetic 10-year Treasury over the "
           "fitted path's observations; share_analysis_months: monthly labels 2000-09 to 2026-07; "
           "training_spells: spells of the training months' labels.")


def stored_monthly(name: str) -> pd.DataFrame:
    return pd.read_csv(model_variants.labels_path(name), index_col="Date", parse_dates=True)


def k3_monthly(lam: float) -> pd.DataFrame:
    return pd.read_csv(k3_dir(lam) / "labels" / "labels_monthly.csv", index_col="Date", parse_dates=True)


def mv_fractions(table: pd.DataFrame) -> pd.DataFrame:
    scale = table.groupby("version")["ratio"].transform(lambda r: r.abs().max())
    return table.assign(fraction=table["ratio"] / scale)


def read_moments(name: str) -> pd.DataFrame:
    return mv_fractions(results_tables.read_table(MOMENTS_DIR / name / "moments.csv").astype({"version": str}))


def mv_signal(name: str) -> pd.Series:
    labels = stored_monthly(name)
    f = read_moments(name).set_index(["version", "state"])["fraction"]
    keys = list(zip(labels["model_version"].astype(str), labels["label"].astype(int)))
    return pd.Series(f.reindex(keys).to_numpy(), index=labels.index)


def signal_table(strategy: str, name: str) -> pd.DataFrame:
    if strategy == "c_k3":
        members = {lam: k3_monthly(lam)["label"].astype(int) for lam in K3_VARIANT_LAMBDAS[name]}
        out = pd.DataFrame({f"state_lambda{lam:g}": s for lam, s in members.items()})
        out.insert(0, "tilt", np.mean([K3_FRACTION[s.to_numpy()] for s in members.values()], axis=0))
        out.insert(1, "key", out["tilt"])
    elif strategy == "c_mv":
        if model_variants.scaled(name):
            labels = stored_monthly(name)
            out = pd.DataFrame({f"tilt_{m}": mv_signal(m) for m in model_variants.members(name)})
            out.insert(0, "tilt", out.mean(axis=1))
            out.insert(1, "key", labels["stressed_share"])
        else:
            labels = stored_monthly(name)
            out = pd.DataFrame({"tilt": mv_signal(name), "key": labels["label"].astype(float),
                                "model_version": labels["model_version"]})
    elif strategy == "c_conf":
        labels = stored_monthly(name)
        if model_variants.scaled(name):
            share = labels["stressed_share"]
            states = portfolio.scaled_states(share.to_numpy())
            out = pd.DataFrame({"tilt": portfolio.STATE_SIGN[states], "key": share}, index=labels.index)
        elif "p_stressed" in labels.columns:
            out = pd.DataFrame({"tilt": 1 - 2 * labels["p_stressed"], "key": labels["label"].astype(float),
                                "p_stressed": labels["p_stressed"]})
        else:
            out = pd.DataFrame({"tilt": -labels["distance_score"], "key": labels["label"].astype(float),
                                "distance_score": labels["distance_score"]})
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    if ((out["tilt"].abs() > 1 + 1e-12) | out["tilt"].isna()).any():
        raise ValueError(f"{strategy} {name}: tilt fractions outside [-1, 1] or missing")
    out.index.name = "Date"
    return out


def signals() -> None:
    for strategy, name in COMBOS:
        table = signal_table(strategy, name)
        out = folder(strategy, name, "labels")
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "labels_monthly.csv", float_format="%.17g")
        window = table.loc[pd.Period(ANALYSIS_LABELS[0], "M").start_time:pd.Period(ANALYSIS_LABELS[1], "M").start_time]
        print(f"  {strategy} {name}: {table.index[0]:%Y-%m} to {table.index[-1]:%Y-%m}; 2000-09 to 2026-07: mean f "
              f"{window['tilt'].mean():+.3f}, f < 0 in {(window['tilt'] < 0).mean():.0%}, "
              f"{window['tilt'].nunique()} distinct values")
    if model_variants.scaled(VARIANTS[0]):
        name = VARIANTS[0]
        dates = data.load_returns_hedged().index
        with active(name):
            series = bootstrap.calendar_month_series(labels=portfolio.load_labels())
            c = portfolio.STATE_SIGN[portfolio.c_states(series["signal_c"], series)]
        conf = calendar_fractions(read_signal("c_conf", name)["tilt"], dates)
        if not np.array_equal(c, conf):
            raise AssertionError("gate: the ensemble's C_conf differs from its C")


def read_signal(strategy: str, name: str) -> pd.DataFrame:


    return pd.read_csv(folder(strategy, name, "labels") / "labels_monthly.csv", index_col="Date", parse_dates=True,
                       float_precision="round_trip")


def calendar_fractions(tilt: pd.Series, dates) -> np.ndarray:
    out = portfolio.signal_labels(tilt.astype(float), dates)
    return np.where(np.isnan(out), 0.0, out)


def fraction_weights(glidepath: pd.DataFrame, ages, fractions, delta_max: float) -> dict[str, np.ndarray]:
    columns = list(glidepath.columns)
    eq, cr, gv = ([columns.index(t) for t in group] for group in
                  (portfolio.EQUITY_TICKERS, portfolio.CREDIT_TICKERS, portfolio.GOVT_TICKERS))
    fractions = np.asarray(fractions, dtype=float)
    requested = fractions * delta_max
    ages = np.asarray(ages)
    unique_ages = np.unique(ages)
    weights = np.empty((len(unique_ages), len(fractions), len(columns)))
    achieved = np.empty((len(unique_ages), len(fractions)))
    for i, age in enumerate(unique_ages):
        row = glidepath.loc[age]
        b = row.to_numpy(dtype=float)
        b_eq = row[list(portfolio.EQUITY_TICKERS)].sum()
        b_credit = row[list(portfolio.CREDIT_TICKERS)].sum()
        b_govt = row[list(portfolio.GOVT_TICKERS)].sum()
        up, down = portfolio.tilt_limits(row)
        delta = np.where(requested > 0, np.minimum(requested, up), np.where(requested < 0, np.maximum(requested, -down),
                                                                             requested))
        w = np.broadcast_to(b, (len(fractions), len(b))).copy()
        moved = delta != 0
        w[:, eq] = np.where(moved[:, None], b[eq] * (b_eq + delta)[:, None] / b_eq, b[eq])
        credit_offset = np.where(delta > 0, delta - np.minimum(delta, b_govt), 0.0)
        w[:, cr] = np.where((credit_offset != 0)[:, None], b[cr] * (1 - credit_offset / b_credit)[:, None], b[cr])
        govt_offset = delta - credit_offset
        w[:, gv] = np.where((govt_offset != 0)[:, None], b[gv] * (1 - govt_offset / b_govt)[:, None], b[gv])
        weights[i], achieved[i] = w, delta
    rows = np.searchsorted(unique_ages, ages)
    return {"weights": weights[rows], "achieved": achieved[rows], "capped": (achieved != requested)[rows]}


def check_fraction_weights(glidepath: pd.DataFrame, fractions, delta_max: float) -> int:
    ages = glidepath.index.to_numpy()
    mine = fraction_weights(glidepath, ages, fractions, delta_max)
    checked = 0
    for i, age in enumerate(ages):
        for j, f in enumerate(np.asarray(fractions, dtype=float)):
            achieved = portfolio.achievable_delta(glidepath.loc[age], f * delta_max)
            expected = portfolio.tilted_weights(glidepath.loc[age], achieved).to_numpy()
            if achieved != mine["achieved"][i, j] or not np.array_equal(expected, mine["weights"][i, j]):
                raise AssertionError(f"gate: fraction_weights differs at age {age}, f {f}, delta_max {delta_max}")
            checked += 1
    return checked


def private_fraction_weights(e2: pd.Series, ages, fractions, band: float = portfolio.PRIVATE_BAND) -> dict:
    base = e2.loc[np.asarray(ages)].to_numpy(dtype=float)
    requested = np.asarray(fractions, dtype=float) * band
    equity = np.clip(base[:, None] + requested[None, :], 0.0, 1.0)
    achieved = equity - base[:, None]
    return {"weights": np.stack([equity, 1 - equity], axis=2), "achieved": achieved,
            "capped": achieved != requested[None, :]}


def levels(fractions) -> np.ndarray:
    f = np.asarray(fractions, dtype=float)
    nonzero = np.unique(f[f != 0])
    first = nonzero[:1] if len(nonzero) else np.zeros(1)
    out = np.concatenate((first, [0.0], nonzero[1:]))
    if portfolio.NO_TILT != 1 or out[portfolio.NO_TILT] != 0:
        raise AssertionError("levels: the zero tilt must be state NO_TILT")
    return out


def level_states(levels_: np.ndarray, values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    unique, inverse = np.unique(values, return_inverse=True)
    lookup = {float(v): i for i, v in enumerate(levels_) if i != 0 or v != 0}
    lookup[0.0] = portfolio.NO_TILT
    states = np.array([lookup[float(v)] for v in unique], dtype=int)
    return states[inverse.reshape(values.shape)]


class Engine:

    def __init__(self, ctx: dict, fractions: dict[str, np.ndarray]):
        self.ctx = ctx
        self.levels, self.states = {}, {}
        for strategy, f in fractions.items():
            self.levels[strategy] = levels(f)
            self.states[strategy] = level_states(self.levels[strategy], f)[ctx["indices"]]
        self.glidepaths = {split: simulate_strategies.split_glidepath(ctx["glidepath"], share) for split, share in SPLITS.items()}
        self.private_hist, self.e2 = simulate_two_asset.private_inputs(ctx, False)
        self._hist, self._tables = {}, {}

    def hist(self, hedge: float, alternatives: str) -> np.ndarray:
        if (hedge, alternatives) not in self._hist:
            columns = self.ctx["glidepath"].columns
            self._hist[(hedge, alternatives)] = simulate_strategies.asset_returns(
                hedge, alternatives, self.ctx["hedged"], self.ctx["unhedged"], self.ctx["rates"], columns)
        return self._hist[(hedge, alternatives)]

    def table(self, strategy: str, delta_max: float, split: str = BASE["split"], private: bool = False) -> dict:
        key = (strategy, delta_max, split, private)
        if key not in self._tables:
            levels = self.levels[strategy]
            self._tables[key] = (private_fraction_weights(self.e2, self.ctx["ages"], levels, delta_max) if private
                                 else fraction_weights(self.glidepaths[split], self.ctx["ages"], levels, delta_max))
        return self._tables[key]

    def run(self, strategy: str, delta_max: float, private: bool = False, every: int = 1, split: str = BASE["split"],
            hedge: float = BASE["hedge"], alternatives: str = BASE["alternatives"], states=None) -> dict:
        table = self.table(strategy, delta_max, split, private)
        hist = self.private_hist if private else self.hist(hedge, alternatives)
        states = self.states[strategy] if states is None else states
        indices = self.ctx["indices"] if len(states) == len(self.ctx["indices"]) else np.tile(
            self.ctx["indices"], (len(states) // len(self.ctx["indices"]), 1))
        sim = portfolio.simulate_paths(hist, indices, table["weights"], states, self.ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(self.ctx))
        return {"sim": sim, "achieved": results_tables.held(table, sim, "achieved"), "capped": results_tables.held(table, sim, "capped")}

    def metrics(self, run: dict, cibor=None) -> dict[str, np.ndarray]:
        cibor = self.ctx["cibor_paths"] if cibor is None else cibor
        return simulate_strategies.path_metrics(run["sim"]["monthly_returns"], cibor, run["sim"]["turnover"],
                                           run["sim"]["end_value"], run["achieved"], run["capped"],
                                           run["sim"]["tax_paid"], run["sim"]["pal_credit_unused"])


def reference_fractions(ctx: dict, name: str) -> dict[str, np.ndarray]:
    series = ctx["series"]
    dates = ctx["hedged"].index
    with active(name):
        c = portfolio.c_states(series["signal_c"], series)
    return {"A": np.zeros(len(dates)),
            "B": portfolio.STATE_SIGN[portfolio.tilt_states(portfolio.strategy_b_deltas(series["signal_b"], 1.0))],
            "C": portfolio.STATE_SIGN[c], "D": portfolio.STATE_SIGN[volatility_control.d_states(dates)]}


class active:

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.saved = (model_variants.current(), model_variants.training_start_setting(), model_variants.design_setting())
        model_variants.use(self.name)
        model_variants.use_training_start(model_variants.DEFAULT_TRAINING_START)
        model_variants.use_design(model_variants.CURRENT_DESIGN)

    def __exit__(self, *exc):
        model_variants.use(self.saved[0])
        model_variants.use_training_start(self.saved[1])
        model_variants.use_design(self.saved[2])


def context(name: str, n_paths: int = simulate_strategies.N_PATHS) -> dict:
    with active(name):
        return simulate_strategies.setup(n_paths)


def stored(name: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if name is None:
        runs, private = (pd.read_parquet(p) for p in volatility_control.runs_paths())
        volatility_control.check_tagged(runs, "D runs")
        return runs, private
    out = []
    for file in ("runs.parquet", "runs_private.parquet"):
        table = pd.read_parquet(model_variants.subdir("simulation", name, design=model_variants.CURRENT_DESIGN) / file)
        model_variants.check_tagged(table, file, name)
        out.append(table)
    return out[0], out[1]


def stored_rows(table: pd.DataFrame, strategy: str, delta_max: float, rebal_freq: str, grid: dict) -> pd.DataFrame:
    keep = ((table["strategy"] == strategy) & (table["delta_max"] == delta_max)
            & (table["rebal_freq"] == rebal_freq)).to_numpy().copy()
    for col, value in grid.items():
        keep &= (table[col] == value).to_numpy()
    return table[keep].set_index("path_id").sort_index()


def check_equal(metrics: dict, rows: pd.DataFrame, what: str) -> int:
    if len(rows) != len(metrics["terminal_wealth"]):
        raise AssertionError(f"gate: {what}: {len(rows)} stored rows")
    for metric in results_tables.STORED_METRICS:
        mine = metrics["sharpe_gross" if metric == "sharpe" else metric]
        theirs = rows["sharpe_gross" if metric == "sharpe" else metric].to_numpy()
        if not np.array_equal(np.asarray(mine, dtype=theirs.dtype), theirs):
            raise AssertionError(f"gate: {what} {metric} differs from the stored runs")
    return len(rows)


INSTITUTIONAL_GRID = {k: BASE[k] for k in ("split", "hedge", "alternatives")}


def gate() -> pd.DataFrame:
    start = time.perf_counter()
    rows = []
    glidepath = simulate_strategies.split_glidepath(data.load_model_glidepath(), SPLITS[BASE["split"]])
    checked = sum(check_fraction_weights(glidepath, f, d) for f in (np.linspace(-1, 1, 41), portfolio.STATE_SIGN)
                  for d in (0.0, *DELTA_MAX))
    rows.append({"gate": "fraction_weights_equal_tilted_weights", "subject": "every age, 48 fractions, every band",
                 "rows": checked})
    d_runs = stored(None)
    for i, name in enumerate(VARIANTS):
        ctx = context(name)
        engine = Engine(ctx, reference_fractions(ctx, name))
        runs = stored(name)
        sources = {"C": runs, **({"A": d_runs, "B": d_runs, "D": d_runs} if i == 0 else {"A": runs, "B": runs})}
        for strategy, source in sources.items():
            n = 0
            for (freq, every), private in product(REBALANCING.items(), (False, True)):
                bands = (portfolio.PRIVATE_BAND,) if private else DELTA_MAX
                bands = (0.0,) if strategy == "A" else bands
                for delta_max in bands:
                    name_s = f"{strategy}2" if private else strategy
                    table = source[1] if private else source[0]
                    grid = simulate_two_asset.PRIVATE_GRID if private else INSTITUTIONAL_GRID
                    m = engine.metrics(engine.run(strategy, delta_max, private, every))
                    n += check_equal(m, stored_rows(table, name_s, delta_max, freq, grid), f"{name} {name_s} {delta_max}")
            rows.append({"gate": "engine_reproduces_stored_runs", "subject": f"{strategy}, {strategy}2: "
                         + (name if strategy == "C" or i > 0 else "strategy_d"), "rows": n})
        print(f"  {name}: {time.perf_counter() - start:.0f} s")
    table = pd.DataFrame(rows)
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(table, GATE_DIR / "gate.csv", [GATE_NOTE])
    print(table.to_string(index=False))
    return table


GATE_NOTE = ("Gates of src/regime_wealth_strategies.py: fraction_weights (the tilt fraction engine) equals "
             "portfolio.tilted_weights with achievable_delta exactly at every age; A, B, C, D (5,000 simulated paths, base "
             "split, hedge and alternatives, every band, monthly and annual rebalancing) and A2, B2, C2, D2 run "
             "through the engine equal their stored runs exactly in every stored metric (C, C2 of each variant "
             "against its runs.parquet and runs_private.parquet; A, B, D and their private versions against "
             "results/control/strategy_d/simulation/, and A, B, A2, B2 also against each variant's).")


def label_spec(strategy: str, name: str) -> str:
    if strategy == "c_k3":
        return f"k3({K3_SPEC};" + ",".join(f"{lam:g}" for lam in K3_VARIANT_LAMBDAS[name]) + ")"
    return {"c_mv": "mv", "c_conf": "conf"}[strategy] + f"({model_variants.label_spec(name)})"


def tag(table: pd.DataFrame, strategy: str, name: str) -> pd.DataFrame:
    out = table.copy()
    for column, value in (("label_spec", label_spec(strategy, name)), ("lambda", model_variants.lam(name)), ("variant", name)):
        out.insert(0, column, value)
    return out


def check_tag(table: pd.DataFrame, strategy: str, name: str, what: str) -> None:
    if set(table["variant"].astype(str)) != {name} or set(table["label_spec"].astype(str)) != {label_spec(strategy, name)}:
        raise ValueError(f"{what} was not produced by {strategy} {name}")


def combo_fractions(ctx: dict, strategy: str, name: str) -> dict[str, np.ndarray]:
    out = reference_fractions(ctx, name)
    out[STRATEGIES[strategy]] = calendar_fractions(read_signal(strategy, name)["tilt"], ctx["hedged"].index)
    return out


def historical_context(name: str) -> dict:
    with active(name):
        ctx = placebo_reorderings.historical_context()
        labels = portfolio.load_labels()
        ctx["series"] = bootstrap.calendar_month_series(ctx["hedged"], ctx["rates"], labels, **portfolio.rule_inputs())
    return ctx


def sanity(strategy: str, name: str) -> pd.DataFrame:
    ctx = historical_context(name)
    engine = Engine(ctx, combo_fractions(ctx, strategy, name))
    dates = ctx["hedged"].index
    rows = {}
    for s in ("A", "B", "C", STRATEGIES[strategy]):
        run = engine.run(s, 0.0 if s == "A" else historical_sanity_check.DELTA_MAX)
        rows[s] = historical_sanity_check.metrics(pd.Series(run["sim"]["monthly_returns"][0], index=dates),
                                          run["sim"]["turnover"][0])
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("strategy")
    stored_sanity = pd.read_csv(model_variants.subdir("diagnostics", name) / "strategy_sanity.csv", index_col="strategy")
    for s in ("A", "B", "C"):
        for col in table.columns:
            if abs(table.loc[s, col] - stored_sanity.loc[s, col]) > 1e-6:
                raise AssertionError(f"gate: {name} {s} {col} differs from strategy_sanity.csv")
    out = folder(strategy, name, "diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    tag(table.reset_index(), strategy, name).to_csv(out / "strategy_sanity.csv", index=False, float_format="%.6f")
    return table


def run(strategy: str, name: str, n_paths: int = simulate_strategies.N_PATHS) -> tuple[int, int]:
    ctx = context(name, n_paths)
    s = STRATEGIES[strategy]
    engine = Engine(ctx, {s: calendar_fractions(read_signal(strategy, name)["tilt"], ctx["hedged"].index)})
    frames = []
    for hedge, alternatives, split, (freq, every), delta_max in product(HEDGES, ALTERNATIVES, SPLITS, REBALANCING.items(),
                                                                       DELTA_MAX):
        m = engine.metrics(engine.run(s, delta_max, False, every, split, hedge, alternatives))
        frames.append(pd.DataFrame({"path_id": np.arange(n_paths, dtype=np.int32), "strategy": s, "delta_max": delta_max,
                                    "rebal_freq": freq, "split": split, "hedge": hedge, "alternatives": alternatives, **m}))
    private = []
    for freq, every in REBALANCING.items():
        m = engine.metrics(engine.run(s, portfolio.PRIVATE_BAND, True, every))
        private.append(pd.DataFrame({"path_id": np.arange(n_paths, dtype=np.int32), "strategy": private_name(s),
                                     "delta_max": portfolio.PRIVATE_BAND, "rebal_freq": freq, **simulate_two_asset.PRIVATE_GRID,
                                     **m}))
    out = folder(strategy, name, "simulation")
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    for frames_, file in ((frames, "runs.parquet"), (private, "runs_private.parquet")):
        table = pd.concat(frames_, ignore_index=True)
        for col in ("strategy", "rebal_freq", "split", "alternatives"):
            table[col] = table[col].astype("category")
        table["months_to_retirement_at_worst"] = table["months_to_retirement_at_worst"].astype(np.int32)
        if file == "runs.parquet":
            institutional = table["delta_max"] <= simulate_strategies.INSTITUTIONAL_MAX
            if (table.loc[institutional, "share_capped"] != 0).any():
                raise AssertionError("gate: the tilt is capped at a delta_max of 10pp or less")
        tag(table, strategy, name).to_parquet(out / file, index=False)
        counts.append(len(table))
    return counts[0], counts[1]


def path_results(strategy: str, name: str, ctx: dict) -> dict:
    s, s2 = STRATEGIES[strategy], private_name(STRATEGIES[strategy])
    engine = Engine(ctx, combo_fractions(ctx, strategy, name))
    own = [pd.read_parquet(folder(strategy, name, "simulation") / f) for f in ("runs.parquet", "runs_private.parquet")]
    for table in own:
        check_tag(table, strategy, name, "runs")
    runs, d_runs = stored(name), stored(None)
    sources = {"A": runs, "B": runs, "C": runs, "D": d_runs, s: own}
    results = {"tilt": {}, "achieved": {}, "engine": engine}
    for source, private in product(("A", "B", "C", "D", s), (False, True)):
        label = (s2 if source == s else f"{source}2") if private else source
        bands = (0.0,) if source == "A" else (portfolio.PRIVATE_BAND,) if private else (
            DELTA_MAX if source == s else (BASE["delta_max"],))
        for delta_max in bands:
            r = engine.run(source, delta_max, private)
            grid = simulate_two_asset.PRIVATE_GRID if private else INSTITUTIONAL_GRID
            check_equal(engine.metrics(r), stored_rows(sources[source][int(private)], label, delta_max,
                                                       BASE["rebal_freq"], grid), f"{strategy} {name} {label}")
            for tc in results_tables.COMPUTED_BP:
                results[(label, delta_max, tc)] = results_tables.path_table(r["sim"], r["achieved"], r["capped"], ctx, tc)
            if delta_max in (BASE["delta_max"], portfolio.PRIVATE_BAND):
                results["tilt"][label] = results_tables.tilt_by_age(r["achieved"], ctx["ages"])
                results["achieved"][label] = r["achieved"]
    for label, kind in ((s, "C"), (s2, "C2")):
        with active(name):
            sim, achieved, capped = results_tables.matched_sim(ctx, kind, results["tilt"][label])
        for tc in results_tables.COMPUTED_BP:
            results[(f"{label}_matched", band_of(label), tc)] = results_tables.path_table(sim, achieved, capped, ctx, tc)
    return results


def band_of(label: str) -> float:
    head = label.split("_")[0]
    if head in ("A", "A2"):
        return 0.0
    return portfolio.PRIVATE_BAND if head.endswith("2") else BASE["delta_max"]


def at(results: dict, label: str, tc: float) -> pd.DataFrame:
    return results[(label, band_of(label.removesuffix("_matched")), tc)]


def paired_table(results: dict, s: str) -> pd.DataFrame:
    s2 = private_name(s)
    pairs = [(s, r) for r in ("A", "B", "C", "D")] + [(s2, r) for r in ("A2", "B2", "C2", "D2")]
    rows = []
    for (a, b), tc, metric in product(pairs, TCS, results_tables.PAIRED_METRICS):
        rows.append({"comparison": f"{a} - {b}", "tc_bp": tc, "metric": metric,
                     **results_tables.paired(at(results, a, tc)[metric] - at(results, b, tc)[metric])})
    return pd.DataFrame(rows)


def timing_table(results: dict, s: str) -> pd.DataFrame:
    rows = []
    for (label, ref), tc, metric in product(((s, "A"), (private_name(s), "A2")), TCS, results_tables.PAIRED_METRICS):
        strat, matched, reference = (at(results, x, tc)[metric] for x in (label, f"{label}_matched", ref))
        achieved = results["achieved"][label]
        for component, diff, text in (("total", strat - reference, f"{label} - {ref}"),
                                      ("exposure", matched - reference, f"{label}_matched - {ref}"),
                                      ("timing", strat - matched, f"{label} - {label}_matched")):
            rows.append({"strategy": label, "mean_tilt": achieved.mean(), "share_negative_tilt": (achieved < 0).mean(),
                         "component": component, "comparison": text, "tc_bp": tc, "metric": metric,
                         **results_tables.paired(diff)})
    return pd.DataFrame(rows)


def headline_table(results: dict, s: str) -> pd.DataFrame:
    labels = ("A", "B", "C", "D", s, "A2", "B2", "C2", "D2", private_name(s))
    return pd.DataFrame([{"strategy": x, "delta_max": band_of(x), "tc_bp": tc, **results_tables.levels(at(results, x, tc))}
                         for x in labels for tc in TCS])


def band_table(results: dict, s: str) -> pd.DataFrame:
    rows = []
    for delta_max, tc in product(DELTA_MAX, results_tables.REPORT_BP):
        x, a = results[(s, delta_max, tc)], results[("A", 0.0, tc)]
        common = {"strategy": s, "delta_max": delta_max, "tc_bp": tc,
                  "achieved_delta_mean": x["achieved_delta_mean"].mean(), "share_capped": x["share_capped"].mean(),
                  "sharpe_improvement": x["sharpe"].mean() - a["sharpe"].mean()}
        rows += [{**common, "metric": m, **results_tables.paired(x[m] - a[m])} for m in results_tables.PAIRED_METRICS]
    return pd.DataFrame(rows)


SHARE_BINS = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)


def tilt_categories(f: np.ndarray, discrete: bool) -> np.ndarray:
    if discrete:
        return np.array([f"{v:+.4f}" for v in np.round(f, 9)])
    edges = SHARE_BINS
    names = [f"[{edges[0]:+.1f}, {edges[1]:+.1f})", f"[{edges[1]:+.1f}, {edges[2]:+.1f})",
             f"[{edges[2]:+.1f}, {edges[3]:+.1f}]", f"({edges[3]:+.1f}, {edges[4]:+.1f}]", f"({edges[4]:+.1f}, {edges[5]:+.1f}]"]
    which = np.select([f < edges[1], f < edges[2], f <= edges[3], f <= edges[4]], [0, 1, 2, 3], 4)
    return np.array(names)[which]


def tilt_shares(strategy: str, name: str, ctx: dict) -> pd.DataFrame:
    f = calendar_fractions(read_signal(strategy, name)["tilt"], ctx["hedged"].index)
    discrete = len(np.unique(np.round(f, 9))) <= 7
    hist, paths = tilt_categories(f, discrete), tilt_categories(f, discrete)[ctx["indices"]].ravel()
    rows = []
    for category in sorted(set(hist) | set(paths), key=lambda c: float(c.split(",")[0].strip("[(")) if not discrete else float(c)):
        inside = hist == category
        rows.append({"strategy": STRATEGIES[strategy], "tilt": category, "discrete": discrete,
                     "share_months_2000_2026": inside.mean(), "share_path_months": (paths == category).mean(),
                     "mean_f": f[inside].mean() if inside.any() else np.nan,
                     "state": k3_state_name(category) if strategy == "c_k3" and name == "jump_lambda20" else ""})
    return pd.DataFrame(rows)


def k3_state_name(category: str) -> str:
    return {1.0: "bull", 0.0: "normal", -1.0: "bear"}.get(float(category), "")


def crisis_table(strategy: str, name: str) -> pd.DataFrame:
    ctx = historical_context(name)
    engine = Engine(ctx, combo_fractions(ctx, strategy, name))
    dates = ctx["hedged"].index
    s = STRATEGIES[strategy]
    rows = []
    for source, private in product(("A", "B", "C", "D", s), (False, True)):
        label = (private_name(s) if source == s else f"{source}2") if private else source
        band = portfolio.PRIVATE_BAND if private else (0.0 if source == "A" else BASE["delta_max"])
        r = pd.Series(engine.run(source, band, private)["sim"]["monthly_returns"][0], index=dates)
        rows += [{"strategy": label, "year": y, "return": float((1 + r[r.index.year == y]).prod() - 1)} for y in CRISIS_YEARS]
    table = pd.DataFrame(rows)
    stored_crisis = results_tables.read_table(volatility_control.subdir("tables", model_variants.CURRENT_DESIGN) / "crisis_returns.csv")
    expected = stored_crisis.set_index(["variant", "strategy", "year"])["return"]
    checked = 0
    for _, row in table.iterrows():
        key = ("all" if row["strategy"] in ("A", "A2", "B", "B2", "D", "D2") else name, row["strategy"], row["year"])
        if key in expected.index:
            if abs(expected[key] - row["return"]) > 1e-9:
                raise AssertionError(f"gate: crisis {key} differs from the stored crisis test")
            checked += 1
    return table, checked


def tables(strategy: str, name: str) -> dict:
    s = STRATEGIES[strategy]
    n_paths = pd.read_parquet(folder(strategy, name, "simulation") / "runs.parquet", columns=["path_id"])["path_id"].nunique()
    ctx = context(name, n_paths)
    results = path_results(strategy, name, ctx)
    crisis, checked = crisis_table(strategy, name)
    out = {
        "headline.csv": (headline_table(results, s), [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE]),
        "paired.csv": (paired_table(results, s), [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE,
                                                  results_tables.DRAWDOWN_NOTE]),
        "timing_decomposition.csv": (timing_table(results, s), [NOTE, results_tables.BASE_NOTE, results_tables.COST_NOTE,
                                                                results_tables.PAIRED_NOTE, results_tables.DRAWDOWN_NOTE,
                                                                results_tables.TIMING_NOTE]),
        "band_sensitivity.csv": (band_table(results, s), [NOTE, results_tables.COST_NOTE, results_tables.PAIRED_NOTE,
                                                          results_tables.DRAWDOWN_NOTE]),
        "tilt_shares.csv": (tilt_shares(strategy, name, ctx), [NOTE, SHARES_NOTE]),
        "crisis_returns.csv": (crisis, [NOTE, CRISIS_NOTE.format(checked=checked)]),
    }
    path = folder(strategy, name, "tables")
    path.mkdir(parents=True, exist_ok=True)
    for file, (table, notes) in out.items():
        results_tables.write_table(tag(table, strategy, name), path / file, notes)
    return {k: v[0] for k, v in out.items()}


NOTE = ("Regime strategies aimed at wealth (src/regime_wealth_strategies.py): "
        "the strategy's tilt fraction f per month, the institutional tilt f x delta_max (5pp at the base) with the tilt "
        "mechanics of B, C and D, the private investor's equity weight E2(a) + f x 100pp capped to [0, 1]. The simulation "
        "paths (5,000, seed 20261001), base split, hedge and alternatives, monthly rebalancing.")
SHARES_NOTE = ("tilt: the value of f when the strategy has at most seven (C_k3, the ensemble's C_conf), else a bin. "
               "share_months_2000_2026: the 311 analysis months 2000-10 to 2026-08 (f of the label month before); "
               "share_path_months: all months of the 5,000 simulated paths.")
CRISIS_NOTE = ("Calendar-year returns on the historical path, saver aged 50 in 2000-10 (age-67 allocation from 2017-10), "
               "base parameters (5pp; private versions at the 100pp band), monthly rebalancing, gross. Gate: {checked} "
               "values reproduce results/control/strategy_d/tables/crisis_returns.csv (A, A2, B, B2, D, D2 and the C, C2 "
               "of its variants).")


def shuffle_blocks(key, values, rng: np.random.Generator) -> np.ndarray:
    key, values = np.asarray(key, dtype=float), np.asarray(values, dtype=float)
    starts = np.concatenate(([0], np.flatnonzero(key[1:] != key[:-1]) + 1))
    ends = np.concatenate((starts[1:], [len(key)]))
    kinds = key[starts]
    levels = [float(v) for v in np.unique(kinds)]
    if len(levels) == 1:
        return values.copy()
    pools = {v: list(rng.permutation(np.flatnonzero(kinds == v))) for v in levels}
    order = []
    if len(levels) == 2:
        counts = {v: len(pools[v]) for v in levels}
        first = levels[rng.integers(2)] if counts[levels[0]] == counts[levels[1]] else max(levels, key=counts.get)
        second = levels[1] if first == levels[0] else levels[0]
        for i in range(len(kinds)):
            order.append(pools[(first, second)[i % 2]][i // 2])
    else:
        last = None
        for _ in range(len(kinds)):
            counts = {v: len(pools[v]) for v in levels}
            rest = sum(counts.values()) - 1
            feasible = [v for v in levels if v != last and counts[v] > 0
                        and counts[v] - 1 <= rest // 2 and all(c <= (rest + 1) // 2 for c in {**counts, v: counts[v] - 1}.values())]
            weights = np.array([counts[v] for v in feasible], dtype=float)
            last = feasible[rng.choice(len(feasible), p=weights / weights.sum())]
            order.append(pools[last].pop())
    return np.concatenate([values[starts[i]:ends[i]] for i in order])


def placebo_test(strategy: str, name: str, n: int = placebo_reorderings.N_PLACEBO) -> pd.DataFrame:
    ctx = historical_context(name)
    dates = ctx["hedged"].index
    signal = read_signal(strategy, name)
    previous = pd.DatetimeIndex(dates) - pd.DateOffset(months=1)
    key, f = signal["key"].reindex(previous).to_numpy(), signal["tilt"].reindex(previous).to_numpy()
    if np.isnan(key).any() or np.isnan(f).any():
        raise ValueError("placebo: a label month is missing")
    rng = np.random.default_rng(PLACEBO_SEED)
    draws = np.stack([shuffle_blocks(key, f, rng) for _ in range(n)])
    if not np.allclose(np.sort(draws, axis=1), np.sort(f)[None, :], rtol=0, atol=0):
        raise AssertionError("placebo: a reordering changed the tilts")
    s = STRATEGIES[strategy]
    engine = Engine(ctx, {"A": np.zeros(len(dates)), s: f})
    states = level_states(engine.levels[s], draws)
    rows, frames = [], []
    for label, private, ref in ((s, False, "A"), (private_name(s), True, "A2")):
        band = portfolio.PRIVATE_BAND if private else BASE["delta_max"]
        real = engine.metrics(engine.run(s, band, private))
        reference = engine.metrics(engine.run("A", band if private else 0.0, private))
        m = engine.metrics(engine.run(s, band, private, states=states), np.tile(ctx["cibor_paths"], (n, 1)))
        for metric in placebo_reorderings.METRICS["historical"]:
            v = m[metric]
            rows.append({"version": "historical", "strategy": label, "reference": ref, "metric": metric,
                         "statistic": "value", "real": real[metric][0], "reference_value": reference[metric][0],
                         "placebo_mean": v.mean(), "placebo_p5": np.percentile(v, 5), "placebo_p95": np.percentile(v, 95),
                         "percentile_rank": placebo_reorderings.percentile_rank(real[metric][0], v), "n_placebo": n})
            frames.append(pd.DataFrame({"version": "historical", "strategy": label, "metric": metric,
                                        "placebo": np.arange(n), "value": v}))
    table = pd.DataFrame(rows)
    sanity_table = pd.read_csv(folder(strategy, name, "diagnostics") / "strategy_sanity.csv", index_col="strategy")
    for _, row in table[table["strategy"] == s].iterrows():
        if abs(row["real"] - sanity_table.loc[s, row["metric"]]) > 1e-6:
            raise AssertionError(f"gate: placebo real {s} {row['metric']} differs from strategy_sanity.csv")
    out = folder(strategy, name, "placebo")
    out.mkdir(parents=True, exist_ok=True)
    results_tables.write_table(tag(table, strategy, name), out / "placebo.csv", [NOTE, PLACEBO_NOTE])
    tag(pd.concat(frames, ignore_index=True), strategy, name).to_csv(out / "placebo_draws.csv", index=False,
                                                                     float_format="%.10g")
    return table


PLACEBO_NOTE = (f"Historical placebo: {placebo_reorderings.N_PLACEBO} reorderings (seed {PLACEBO_SEED}) of the strategy's f over the 311 "
                "label months 2000-09 to 2026-07: the spells of the key (C_k3: the state, or the ensemble's mean tilt; C_mv "
                "and C_conf: the binary label, or the ensemble's stressed share) permuted within each key value and "
                "interleaved, adjacent spells differing, each spell carrying its months' f as a block. Saver aged 50 in "
                "2000-10, base parameters, gross; percentile_rank: percent of placebos below real, ties counted half. "
                "Gate: the real strategy equals strategy_sanity.csv.")


def _combo_job(job: tuple) -> tuple:
    strategy, name, steps = job
    t0 = time.perf_counter()
    done = []
    if "sanity" in steps:
        sanity(strategy, name)
        done.append("sanity")
    if "run" in steps:
        rows = run(strategy, name)
        done.append(f"run ({rows[0]:,} + {rows[1]:,} rows)")
    if "tables" in steps:
        tables(strategy, name)
        done.append("tables")
    if "placebo" in steps:
        placebo_test(strategy, name)
        done.append("placebo")
    return strategy, name, done, (time.perf_counter() - t0) / 60


def phases(steps=("sanity", "run", "tables", "placebo"), combos=COMBOS, workers: int = 5) -> None:
    start = time.perf_counter()
    with ProcessPoolExecutor(model_variants.workers(workers)) as pool:
        for strategy, name, done, minutes in pool.map(_combo_job, [(s, n, steps) for s, n in combos]):
            print(f"  {strategy} {name}: {', '.join(done)} in {minutes:.1f} min")
    print(f"phases in {(time.perf_counter() - start) / 60:.1f} min")


def compare() -> dict[str, pd.DataFrame]:
    paired_rows, timing_rows, placebo_rows, crisis_rows, share_rows = [], [], [], [], []
    for strategy, name in COMBOS:
        base = {"family": STRATEGIES[strategy], "variant": name}
        read = lambda kind, file: results_tables.read_table(folder(strategy, name, kind) / file)
        for table, rows in ((read("tables", "paired.csv"), paired_rows), (read("placebo", "placebo.csv"), placebo_rows),
                            (read("tables", "crisis_returns.csv"), crisis_rows),
                            (read("tables", "tilt_shares.csv"), share_rows)):
            check_tag(table, strategy, name, f"{strategy} {name}")
            rows.append(table.drop(columns=["variant", "lambda", "label_spec"]).assign(**base))
        timing = read("tables", "timing_decomposition.csv")
        timing_rows.append(timing[timing["component"] != "exposure"].drop(columns=["variant", "lambda", "label_spec"])
                           .assign(**base))
    out = {"paired.csv": pd.concat(paired_rows), "timing.csv": pd.concat(timing_rows),
           "placebo.csv": pd.concat(placebo_rows), "crisis_returns.csv": pd.concat(crisis_rows),
           "tilt_shares.csv": pd.concat(share_rows)}
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    for file, table in out.items():
        cols = ["family", "variant"] + [c for c in table.columns if c not in ("family", "variant")]
        out[file] = table[cols]
        results_tables.write_table(out[file].reset_index(drop=True), COMPARISON_DIR / file,
                             [NOTE, "The tables of every (strategy, variant) of src/regime_wealth_strategies.py COMBOS side by side."])
    return out


COMMANDS = {"fit": fit, "signals": signals, "gate": gate, "phases": phases, "compare": compare}


def main(argv: list[str]) -> None:
    if len(argv) != 1 or argv[0] not in (*COMMANDS, "all"):
        raise SystemExit(f"usage: python -m src.regime_wealth_strategies {{{','.join(COMMANDS)},all}}")
    for command in (COMMANDS if argv[0] == "all" else (argv[0],)):
        print(command)
        COMMANDS[command]()


if __name__ == "__main__":
    main(sys.argv[1:])
