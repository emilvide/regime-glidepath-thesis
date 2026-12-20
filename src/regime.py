"""Regime models from the specifications in specs/ (section 5.1).

Standardises and clips the features, estimates a statistical jump model or a hidden Markov model on the training
period, re-estimates it every September on an expanding window, and labels each day online with the information
available that day. The label of a month is the label of its last trading day.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from hmmlearn.hmm import GaussianHMM
from scipy import stats
from threadpoolctl import threadpool_limits

from src import build_data, data, model_variants

ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT / "specs"

MODELS = ("hmm", "jump")
FREQUENCIES = ("daily", "weekly", "monthly")
WINDOWS = ("expanding", "rolling_30y", "frozen")
LABEL_ASSETS = ("equity", "bond")


STATE_RULES = ("lower_mean", "higher_variance")
REFITS = ("annual",)
ROLLING_YEARS = 30
REFIT_MONTH = 9

Z_CLIP = 3.0
SEED = 0
N_INIT = 10
MAX_ITER = 50
HMM_N_ITER = 500
HMM_TOL = 1e-6


HMM_REG_COVAR = 1e-6


ORIGINAL_LAMBDA_GRID = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
LAMBDA_GRID = [0.1, 0.2, 0.5, *ORIGINAL_LAMBDA_GRID]
HMM_THRESHOLD = 0.5
OBS_PER_MONTH = {"daily": build_data.TRADING_DAYS / 12, "weekly": 52 / 12, "monthly": 1.0}


TRAINING_EPISODES = [
    ("Oil shock", "1973-01", "1974-12"),
    ("Volcker", "1979-10", "1982-08"),
    ("1987 crash", "1987-10", "1987-12"),
    ("Gulf war", "1990-07", "1990-10"),
    ("1994 bonds", "1994-02", "1994-11"),
    ("LTCM", "1998-08", "1998-10"),
]
ANALYSIS_EPISODES = [
    ("Dot-com", "2000-10", "2002-09"),
    ("GFC", "2007-11", "2009-02"),
    ("Euro debt", "2011-05", "2011-09"),
    ("China/oil", "2015-08", "2016-02"),
    ("Q4 2018", "2018-10", "2018-12"),
    ("COVID", "2020-02", "2020-03"),
    ("2022 rates", "2022-01", "2022-10"),
]
MIN_STRESSED_MONTHS = 2


@dataclass(frozen=True)
class Spec:
    name: str
    model: str
    features: tuple[str, ...]
    frequency: str
    training_start: str
    training_end: str
    refit: str
    window: str
    k: int


    label_asset: str = "equity"
    stressed_state: str = "lower_mean"


def load_spec(path: str | Path, training_start: str | None = None) -> Spec:
    """Read a model specification from specs/<name>.yaml (model type, features, half-lives, number of states)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "training_start" in raw:
        raise ValueError(f"{path.name}: training_start is a setting (variant.training_start_setting), not part of "
                         "the specification")
    start = model_variants.training_start_setting() if training_start is None else str(pd.Period(training_start, "M"))
    spec = Spec(**{**raw, "features": tuple(raw["features"]), "training_start": start,
                   "training_end": str(raw["training_end"])})
    checks = {
        "name matches the file name": spec.name == path.stem,
        f"model in {MODELS}": spec.model in MODELS,
        f"frequency in {FREQUENCIES}": spec.frequency in FREQUENCIES,
        f"window in {WINDOWS}": spec.window in WINDOWS,
        f"label_asset in {LABEL_ASSETS}": spec.label_asset in LABEL_ASSETS,
        f"stressed_state in {STATE_RULES}": spec.stressed_state in STATE_RULES,
        "stressed_state higher_variance only for an HMM": spec.stressed_state == "lower_mean" or spec.model == "hmm",
        f"refit in {REFITS}": spec.refit in REFITS,
        "k >= 2": spec.k >= 2,
        f"training_end is a {REFIT_MONTH:02d} month": pd.Period(spec.training_end, "M").month == REFIT_MONTH,
    }
    failed = [c for c, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"{path.name}: {', '.join(failed)}")
    return spec


def spec_paths(names: list[str] | None = None) -> list[Path]:
    if names:
        return [SPECS_DIR / f"{n}.yaml" for n in names]
    return sorted(SPECS_DIR.glob("*.yaml"))


def sample(df: pd.DataFrame | pd.Series, frequency: str):
    """Keep the rows at the last trading day of each week or month; daily data are returned unchanged."""
    if frequency == "daily":
        return df
    period = {"weekly": "W-FRI", "monthly": "M"}[frequency]
    last = df.index.to_series().groupby(df.index.to_period(period)).max()
    return df.loc[last.to_numpy()]


def equity_series(source: str | None = None) -> tuple[pd.Series, pd.Series]:
    """The daily S&P 500 total return in excess of the three-month T-bill rate, with the index level."""
    if build_data.equity_source(source) == "total_return":
        tr = data.load_training_spx_total_return()
        return tr["spx_tr_excess_ret"].dropna(), tr["SPX_TR"]
    market = data.load_training_daily_market_series()
    return build_data.spx_excess_returns(market["SPX"], market["DTB3"]), market["SPX"].dropna()


def bond_series() -> pd.Series:
    market = data.load_training_daily_market_series()
    ust = build_data.treasury_10y_returns(market["DGS10"]).dropna()
    tr = data.load_training_spx_total_return()
    wealth = (1 + ust).cumprod()
    wealth = wealth.reindex(wealth.index.union(tr.index)).ffill().reindex(tr.index)
    rf = tr["spx_tr_ret"] - tr["spx_tr_excess_ret"]
    return (wealth.pct_change() - rf).dropna().rename("ust10_excess_ret")


def early_start(start: str) -> bool:
    return pd.Period(start, "M").start_time < pd.Timestamp(build_data.DAILY_FEATURES_START)


def load_inputs(spec: Spec, daily_features: pd.DataFrame | None = None,
                source: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """The model's features from the start of the training period, and the S&P 500 excess return over each
    observation interval, used to name the calm and stressed states."""
    early = early_start(spec.training_start)
    if early and (spec.label_asset != "equity" or build_data.equity_source(source) != "total_return"):
        raise ValueError(f"{spec.name}: a training start before {build_data.DAILY_FEATURES_START[:7]} has only the "
                         "total return equity features")
    if daily_features is None:
        daily_features = (data.load_training_daily_regime_features_1937() if early
                          else data.load_training_daily_regime_features())
    columns = [build_data.regime_feature(f, source) for f in spec.features]
    if early and not set(columns) <= set(daily_features.columns):
        raise ValueError(f"{spec.name}: the {spec.training_start} training start has only the features "
                         f"{', '.join(build_data.EARLY_FEATURES)}")
    features = daily_features[columns]
    features = sample(features.loc[pd.Period(spec.training_start, "M").start_time:], spec.frequency)
    if features.isna().any().any():
        raise ValueError(f"{spec.name}: NaN features from {spec.training_start}")
    if early:
        daily = data.load_training_spx_excess_return_spliced()["spx_tr_excess_ret"]
    else:
        daily = equity_series(source)[0] if spec.label_asset == "equity" else bond_series()
    wealth = (1 + daily).cumprod().reindex(features.index)
    equity = wealth.pct_change() if spec.frequency != "daily" else daily.reindex(features.index)
    return features, equity.rename("eq_ret" if spec.label_asset == "equity" else "ust10_ret")


@dataclass
class Scaler:
    """Standardises each feature with its mean and standard deviation over the estimation window, clipped at
    three standard deviations (section 5.1.1)."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Scaler:
        std = X.std(axis=0)
        if np.any(std == 0):
            raise ValueError("a feature is constant over the estimation window")
        return cls(X.mean(axis=0), std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean) / self.std, -Z_CLIP, Z_CLIP)


def _kmeans_plusplus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Starting centroids by k-means++, spread out so that coordinate descent starts from different points."""
    n = X.shape[0]
    centroids = np.empty((k, X.shape[1]))
    centroids[0] = X[rng.integers(n)]
    closest = np.sum((X - centroids[0]) ** 2, axis=1)
    for i in range(1, k):
        total = closest.sum()
        centroids[i] = X[rng.choice(n, p=closest / total if total > 0 else np.full(n, 1.0 / n))]
        closest = np.minimum(closest, np.sum((X - centroids[i]) ** 2, axis=1))
    return centroids


def _loss_matrix(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """The misfit of each observation in each state: half the squared distance to the state's centroid."""
    return 0.5 * np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)


def _value_function(loss: np.ndarray, jump_penalty: float) -> list[list[float]]:
    """The forward recursion of the jump model (eq:value_function): the lowest cost of any path up to day t that
    ends in each state, using no data after day t."""
    rows = loss.tolist()
    k = loss.shape[1]
    v = rows[0]
    out = [v]
    for row in rows[1:]:
        switch = min(v) + jump_penalty
        v = [row[s] + min(v[s], switch) for s in range(k)]
        out.append(v)
    return out


def _argmin(v: list[float]) -> int:
    return min(range(len(v)), key=v.__getitem__)


def _fit_states(loss: np.ndarray, jump_penalty: float) -> np.ndarray:
    """The best state path for fixed centroids, traced back from the forward recursion (dynamic programming)."""
    value = _value_function(loss, jump_penalty)
    k = loss.shape[1]
    states = np.empty(len(value), dtype=int)
    states[-1] = _argmin(value[-1])
    for t in range(len(value) - 2, -1, -1):
        nxt = states[t + 1]
        states[t] = _argmin([value[t][s] + jump_penalty * (s != nxt) for s in range(k)])
    return states


def jump_online(Z: np.ndarray, centroids: np.ndarray, jump_penalty: float) -> np.ndarray:
    """Online labels: each day gets the state in which the cheapest path up to that day ends (eq:online)."""
    return np.array([_argmin(v) for v in _value_function(_loss_matrix(Z, centroids), jump_penalty)])


def distance_score(Z: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    d = 2 * _loss_matrix(Z, centroids)
    return (d[:, 0] - d[:, 1]) / (d[:, 0] + d[:, 1])


def _objective(loss: np.ndarray, states: np.ndarray, jump_penalty: float) -> float:
    return float(loss[np.arange(len(states)), states].sum() + jump_penalty * np.sum(states[1:] != states[:-1]))


@dataclass
class JumpFit:
    centroids: np.ndarray
    states: np.ndarray
    objective: float


def order_by_return(assignment: np.ndarray, equity: np.ndarray, k: int) -> np.ndarray:
    """Order the fitted states so that state 0 is calm and the last is stressed, by the mean excess return of the
    days assigned to each state."""
    means = [np.nanmean(equity[assignment == s]) if np.isfinite(equity[assignment == s]).any() else np.inf
             for s in range(k)]
    return np.argsort(-np.array(means), kind="stable")


def order_by_variance(assignment: np.ndarray, equity: np.ndarray, k: int) -> np.ndarray:
    """Order the fitted states by variance of the excess return, for the HMM, whose stressed state is the more
    volatile one."""
    variances = [np.nanvar(equity[assignment == s], ddof=1) if np.isfinite(equity[assignment == s]).sum() > 1
                 else -np.inf for s in range(k)]
    return np.argsort(np.array(variances), kind="stable")


def _remap(states: np.ndarray, order: np.ndarray) -> np.ndarray:
    remap = np.empty(len(order), dtype=int)
    remap[order] = np.arange(len(order))
    return remap[states]


def fit_jump(Z: np.ndarray, jump_penalty: float, k: int, equity: np.ndarray | None = None, n_init: int = N_INIT,
             seed: int = SEED) -> JumpFit:
    """Estimate a jump model by coordinate descent from several k-means++ starts, alternating between the centroids
    and the state path, and keep the fit with the lowest objective (eq:jump)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centroids = _kmeans_plusplus_init(Z, k, rng)
        states = _fit_states(_loss_matrix(Z, centroids), jump_penalty)
        for _ in range(MAX_ITER):
            centroids = np.array([Z[states == s].mean(axis=0) if (states == s).any() else Z.mean(axis=0)
                                  for s in range(k)])
            new = _fit_states(_loss_matrix(Z, centroids), jump_penalty)
            if np.array_equal(new, states):
                break
            states = new
        obj = _objective(_loss_matrix(Z, centroids), states, jump_penalty)
        if best is None or obj < best.objective:
            best = JumpFit(centroids, states, obj)
    if equity is None:
        return best
    order = order_by_return(best.states, equity, k)
    return JumpFit(best.centroids[order], _remap(best.states, order), best.objective)


@dataclass
class HMMParams:
    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    log_likelihood: float


def fit_hmm(Z: np.ndarray, k: int, equity: np.ndarray | None = None, n_init: int = N_INIT,
            seed: int = SEED, stressed_state: str = "lower_mean") -> HMMParams:
    """Estimate a Gaussian hidden Markov model by expectation-maximisation, best of several starts."""
    best = None
    with threadpool_limits(1):
        for i in range(n_init):
            model = GaussianHMM(n_components=k, covariance_type="full", n_iter=HMM_N_ITER, tol=HMM_TOL,
                                covars_prior=HMM_REG_COVAR * np.eye(Z.shape[1]), random_state=seed + i)
            model.fit(Z)
            ll = float(model.score(Z))
            if best is None or ll > best[1]:
                best = (model, ll)
    model, ll = best
    params = HMMParams(model.startprob_, model.transmat_, model.means_, model.covars_, ll)
    if equity is None:
        return params
    order_of = order_by_return if stressed_state == "lower_mean" else order_by_variance
    order = order_of(hmm_filtered(Z, params).argmax(axis=1), equity, k)
    return HMMParams(params.startprob[order], params.transmat[np.ix_(order, order)], params.means[order],
                     params.covars[order], ll)


def _gaussian_logpdf(Z: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    precision = np.linalg.inv(cov)
    d = Z - mean
    dim = Z.shape[1]
    quad = sum(d[:, i] * precision[i, j] * d[:, j] for i in range(dim) for j in range(dim))
    return -0.5 * (dim * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1] + quad)


def hmm_filtered(Z: np.ndarray, params: HMMParams) -> np.ndarray:
    """Filtered state probabilities of the HMM, using data up to each day only."""
    log_b = np.column_stack([_gaussian_logpdf(Z, m, c) for m, c in zip(params.means, params.covars)])
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    out = np.empty_like(b)
    p = params.startprob * b[0]
    out[0] = p / p.sum()
    A = params.transmat
    for t in range(1, len(b)):
        p = (out[t - 1] @ A) * b[t]
        out[t] = p / p.sum()
    return out


def spell_durations(states: np.ndarray) -> np.ndarray:
    change = np.flatnonzero(np.diff(states)) + 1
    return np.diff(np.concatenate(([0], change, [len(states)])))


def separation_t(states: np.ndarray, equity: np.ndarray) -> float:
    ok = ~np.isnan(equity)
    calm, stressed = equity[ok & (states == 0)], equity[ok & (states == 1)]
    if len(calm) < 2 or len(stressed) < 2:
        return float("nan")
    return float(stats.ttest_ind(calm, stressed, equal_var=False).statistic)


@dataclass
class Version:
    """One estimated model: the window it was fitted on and the period it labels."""
    name: str
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    classify_from: pd.Timestamp
    classify_to: pd.Timestamp


def _end_of_month(index: pd.DatetimeIndex, month: pd.Period) -> pd.Timestamp | None:
    inside = index[(index >= month.start_time) & (index <= month.end_time)]
    return inside[-1] if len(inside) else None


def model_versions(spec: Spec, index: pd.DatetimeIndex) -> list[Version]:
    """The estimation schedule: the model fitted on the training period, then re-estimated every September on all
    data since the training start (or on a rolling window, or never), each version labelling the year after it."""
    first = pd.Period(spec.training_end, "M")
    years = 0 if spec.window == "frozen" else (index[-1].to_period("M") - first).n // 12
    months = [first + 12 * i for i in range(years + 1)]
    ends = [e for e in (_end_of_month(index, m) for m in months) if e is not None]
    versions = []
    for i, end in enumerate(ends):
        after = index[index > end]
        if i > 0 and not len(after):
            break
        window_start = index[0]
        if spec.window == "rolling_30y" and i > 0:
            window_start = max(index[0], end - pd.DateOffset(years=ROLLING_YEARS) + pd.Timedelta(days=1))
        classify_to = ends[i + 1] if i + 1 < len(ends) else index[-1]
        versions.append(Version(end.strftime("%Y-%m"), window_start, end, index[0] if i == 0 else after[0], classify_to))
    return versions


@dataclass
class RunResult:
    spec: Spec
    labels_daily: pd.DataFrame
    summary: dict = field(default_factory=dict)

    @property
    def labels_monthly(self) -> pd.DataFrame:
        return monthly_labels(self.labels_daily)


def run_spec(spec: Spec, features: pd.DataFrame, equity: pd.Series, n_init: int = N_INIT, seed: int = SEED,
             jump_penalty: float | None = None) -> RunResult:
    """Estimate a model on its schedule and label every day online with the latest version, so each label uses only
    the data available that day. Returns the daily labels and a summary of each fit."""
    index = features.index
    X = features.to_numpy(dtype=float)
    eq = equity.reindex(index).to_numpy(dtype=float)
    train_end = _end_of_month(index, pd.Period(spec.training_end, "M"))
    if (spec.model == "jump") != (jump_penalty is not None):
        raise ValueError(f"{spec.name}: a jump model needs a jump_penalty and an HMM takes none")
    lam = None if jump_penalty is None else float(jump_penalty)
    described = {k: v for k, v in spec.__dict__.items() if not (k == "label_asset" and v == "equity")
                 and not (k == "stressed_state" and v == "lower_mean")}
    summary = {"spec": {**described, "features": list(spec.features)}, "n_init": n_init, "seed": seed,
               "z_clip": Z_CLIP, "feature_order": list(features.columns), "lambda": lam}
    if spec.k != 2:
        raise ValueError("p_stressed and the stressed-state tracking assume k = 2")

    label = pd.Series(np.nan, index=index)
    p_stressed = pd.Series(np.nan, index=index)
    score = pd.Series(np.nan, index=index)
    version = pd.Series(None, index=index, dtype=object)
    refits = []
    previous = None
    previous_monthly = None
    for v in model_versions(spec, index):
        in_window = (index >= v.window_start) & (index <= v.window_end)
        scaler = Scaler.fit(X[in_window])
        through = (index >= v.window_start) & (index <= v.classify_to)
        Z_fit, Z_run = scaler.transform(X[in_window]), scaler.transform(X[through])
        target = (index[through] >= v.classify_from)
        record = {"version": v.name, "window_start": str(v.window_start.date()), "window_end": str(v.window_end.date()),
                  "n_obs": int(in_window.sum()), "classifies_from": str(v.classify_from.date()),
                  "classifies_to": str(v.classify_to.date()), "scaler_mean": scaler.mean.tolist(),
                  "scaler_std": scaler.std.tolist()}
        if spec.model == "jump":
            fit = fit_jump(Z_fit, lam, spec.k, eq[in_window], n_init, seed)
            assignment = fit.states
            path = jump_online(Z_run, fit.centroids, lam)
            score[index[through][target]] = distance_score(Z_run, fit.centroids)[target]
            record.update(centroids=fit.centroids.tolist(), objective=fit.objective,
                          fit_switches=int(np.sum(np.diff(fit.states) != 0)))
        else:
            params = fit_hmm(Z_fit, spec.k, eq[in_window], n_init, seed, spec.stressed_state)
            assignment = hmm_filtered(Z_fit, params).argmax(axis=1)
            probs = hmm_filtered(Z_run, params)
            path = (probs[:, 1] > HMM_THRESHOLD).astype(int)
            p_stressed[index[through][target]] = probs[target, 1:].sum(axis=1)
            record.update(startprob=params.startprob.tolist(), transmat=params.transmat.tolist(),
                          means=params.means.tolist(), covars=params.covars.tolist(),
                          log_likelihood=params.log_likelihood)
        assigned = pd.Series(assignment, index=index[in_window])
        record["state_mean_return"] = [float(np.nanmean(eq[in_window][assignment == s])) for s in range(spec.k)]
        if spec.stressed_state != "lower_mean":
            record["state_variance_return"] = [float(np.nanvar(eq[in_window][assignment == s], ddof=1))
                                               for s in range(spec.k)]
            record["rules_agree"] = bool(np.argmin(record["state_mean_return"])
                                         == np.argmax(record["state_variance_return"]))
        if previous is not None:
            common = previous.index.intersection(assigned.index)
            agreement = float((previous[common] == assigned[common]).mean())
            record["agreement_with_previous"] = agreement
            record["stressed_state_changed"] = agreement < 0.5
        previous = assigned
        online = pd.Series(path, index=index[through])
        online = online[online.index > train_end]
        monthly = online.groupby(online.index.to_period("M")).last()
        if previous_monthly is not None:
            new = monthly[monthly.index <= v.window_end.to_period("M")]
            record["stability"] = float((new == previous_monthly.reindex(new.index)).mean())
        previous_monthly = monthly
        dates = index[through][target]
        label[dates] = path[target]
        version[dates] = v.name
        refits.append(record)
    summary["refits"] = refits
    stability = [r["stability"] for r in refits if "stability" in r]
    summary["stability_pct"] = 100 * float(np.mean(stability)) if stability else None

    out = pd.DataFrame({"label": label.astype("Int64")}, index=index)
    if spec.model == "hmm":
        out["p_stressed"] = p_stressed
    else:
        out["distance_score"] = score
    out["model_version"] = version
    out.index.name = "Date"
    if out["label"].isna().any():
        raise ValueError(f"{spec.name}: unlabelled observations")
    monthly = monthly_labels(out)["label"].astype(int)
    split = pd.Period(spec.training_end, "M").start_time
    summary["properties"] = {"training": persistence(monthly[monthly.index <= split]),
                             "analysis": persistence(monthly[monthly.index > split])}
    return RunResult(spec, out, summary)


def persistence(monthly: pd.Series) -> dict | None:
    """Mean spell length, switches a year and share of months labelled stressed."""
    if monthly.empty:
        return None
    states = monthly.to_numpy(dtype=int)
    switches = int(np.sum(np.diff(states) != 0))
    return {"first_month": str(monthly.index[0].date()), "last_month": str(monthly.index[-1].date()),
            "n_months": len(states), "mean_spell_months": float(spell_durations(states).mean()),
            "switches": switches, "switches_per_year": switches / (len(states) / 12),
            "stressed_share": float(states.mean())}


def monthly_labels(daily: pd.DataFrame) -> pd.DataFrame:
    """The label of each month: the label of its last trading day."""
    last = daily.groupby(daily.index.to_period("M")).tail(1)
    out = last.copy()
    out.index = last.index.to_period("M").to_timestamp()
    out.index.name = "Date"
    return out


def switches_and_duration(labels: pd.Series) -> tuple[int, float]:
    states = labels.to_numpy(dtype=int)
    return int(np.sum(np.diff(states) != 0)), float(spell_durations(states).mean())


def episodes_flagged(monthly: pd.Series, episodes) -> dict[str, bool]:
    stressed = (monthly == 1).to_numpy()
    run_id = np.cumsum(np.concatenate(([True], stressed[1:] != stressed[:-1])))
    run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    long_run = pd.Series(stressed & (run_len >= MIN_STRESSED_MONTHS), index=monthly.index)
    return {name: bool(long_run.loc[start:end].any()) for name, start, end in episodes}


def output_dir(name: str | None = None) -> Path:
    model_variants.spec(name)
    return model_variants.results_dir(name)


def run_variant(name: str | None = None) -> RunResult:
    """Run one regime model (variant) with its specification, jump penalty and training start."""
    spec = load_spec(SPECS_DIR / f"{model_variants.spec(name)}.yaml", model_variants.training_start(name))
    features, equity = load_inputs(spec)
    result = run_spec(spec, features, equity, jump_penalty=model_variants.jump_penalty(name))
    result.summary["variant"] = model_variants.resolve(name)
    return result


def write_outputs(result: RunResult, out_dir: Path | None = None) -> Path:
    """Write the labels and the fit summary of a model to its results folder."""
    out_dir = output_dir() if out_dir is None else out_dir
    labels, model = out_dir / "labels", out_dir / "model"
    for folder in (labels, model):
        folder.mkdir(parents=True, exist_ok=True)
    if result.spec.frequency != "monthly":
        result.labels_daily.to_csv(labels / f"labels_{result.spec.frequency}.csv", float_format="%.10f")
    result.labels_monthly.to_csv(labels / "labels_monthly.csv", float_format="%.10f")
    (model / "fit_summary.json").write_text(json.dumps(result.summary, indent=1, default=str), encoding="utf-8")
    return out_dir


def report(result: RunResult) -> dict:
    spec, daily, monthly = result.spec, result.labels_daily["label"], result.labels_monthly["label"]
    split = pd.Period(spec.training_end, "M").end_time
    out = {"lambda": result.summary.get("lambda"),
           "stressed_state_changes": sum(r.get("stressed_state_changed", False) for r in result.summary["refits"]),
           "n_refits": len(result.summary["refits"]) - 1}
    for period, obs, months, episodes in (
        ("training", daily[daily.index <= split], monthly[monthly.index <= split], TRAINING_EPISODES),
        ("analysis", daily[daily.index > split], monthly[monthly.index > split], ANALYSIS_EPISODES),
    ):
        out[period] = {"switches": switches_and_duration(obs)[0], "mean_spell_obs": switches_and_duration(obs)[1],
                       "switches_monthly": switches_and_duration(months)[0],
                       "mean_spell_months": switches_and_duration(months)[1],
                       "flagged": episodes_flagged(months, episodes)}
    return out


def _run_and_write(name: str) -> tuple[str, RunResult, float]:
    t0 = time.perf_counter()
    result = run_variant(name)
    write_outputs(result, output_dir(name))
    return name, result, (time.perf_counter() - t0) / 60


def main(names: list[str] | None = None, figures: bool = True) -> None:
    """Estimate the regime models named on the command line (all by default) and write their labels."""
    from concurrent.futures import ProcessPoolExecutor

    from src import regime_figure

    names = list(model_variants.REGIME_VARIANTS) if not names else [model_variants.resolve(n) for n in names]
    with ProcessPoolExecutor(model_variants.workers(min(len(names), os.cpu_count() or 1))) as pool:
        runs = list(pool.map(_run_and_write, names))
    for name, result, minutes in runs:
        r = report(result)
        lam = "n/a (HMM)" if r["lambda"] is None else f"{r['lambda']:g}"
        print(f"{name} ({result.spec.name}): {minutes:.1f} min, lambda {lam}; stressed state changed at "
              f"{r['stressed_state_changes']} of {r['n_refits']} refits")
        for period in ("training", "analysis"):
            p = r[period]
            flagged = [n for n, f in p["flagged"].items() if f]
            missed = [n for n, f in p["flagged"].items() if not f]
            print(f"  {period}: {p['switches']} switches, mean spell {p['mean_spell_obs']:.0f} obs; monthly labels "
                  f"{p['switches_monthly']} switches, {p['mean_spell_months']:.1f} months; flagged: "
                  f"{', '.join(flagged) or 'none'}; not: {', '.join(missed) or 'none'}")
    if figures:
        for name in names:
            regime_figure.plot_variant(name)


if __name__ == "__main__":
    import sys

    args = model_variants.parse_cli(sys.argv[1:])
    main([a for a in args if a != "--no-figures"] or None, figures="--no-figures" not in args)
