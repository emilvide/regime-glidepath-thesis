import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM

from src import regime, model_variants

SPEC_NAMES = ["hmm_returns_only_d", "jump_returns_only_d", "hmm_long_macro_d", "jump_long_macro_d"]
ALL_SPEC_NAMES = SPEC_NAMES
SHORT = dict(training_start="1985-01", training_end="1994-09")
SHORT_DATA_END = "1997-12-31"
SHORT_LAMBDA = 50.0
SHORT_N_INIT = 2
CUTS = ["1995-06-15", "1996-09-30"]


def _spec(name: str) -> regime.Spec:
    return regime.load_spec(regime.SPECS_DIR / f"{name}.yaml")


def _short_inputs(name: str):
    spec = replace(_spec(name), **SHORT)
    features, equity = regime.load_inputs(spec)
    return spec, features.loc[:SHORT_DATA_END], equity.loc[:SHORT_DATA_END]


def _run(spec, features, equity):
    return regime.run_spec(spec, features, equity, n_init=SHORT_N_INIT,
                           jump_penalty=SHORT_LAMBDA if spec.model == "jump" else None)


@pytest.fixture(scope="module")
def short_runs():
    out = {}
    for name in ALL_SPEC_NAMES:
        spec, features, equity = _short_inputs(name)
        out[name] = (spec, features, equity, _run(spec, features, equity))
    return out


def test_the_daily_specifications_exist_and_validate():
    specs = {p.stem: regime.load_spec(p) for p in regime.spec_paths()}


    benchmarks = {"hmm_raw_returns_d": "lower_mean", "hmm_raw_returns_vol_d": "higher_variance",
                  "hmm_raw_macro_vol_d": "higher_variance"}
    assert set(SPEC_NAMES) | {"jump_bond_d"} | set(benchmarks) == set(specs)
    assert {n: specs[n].stressed_state for n in benchmarks} == benchmarks
    assert all(specs[n].stressed_state == "lower_mean" for n in (*SPEC_NAMES, "jump_bond_d"))
    bond = specs["jump_bond_d"]
    assert (bond.model, bond.features, bond.label_asset) == ("jump", ("bond_dd_10", "yield_trend_21"), "bond")
    assert (bond.frequency, bond.training_start, bond.training_end, bond.window) == ("daily", "1970-01", "2000-09",
                                                                                     "expanding")
    assert all(specs[n].label_asset == "equity" for n in SPEC_NAMES)
    for name in SPEC_NAMES:
        s = specs[name]
        assert (s.frequency, s.training_start, s.training_end, s.refit, s.window, s.k) == (
            "daily", "1970-01", "2000-09", "annual", "expanding", 2)
    assert specs["hmm_returns_only_d"].model == "hmm"
    assert specs["jump_returns_only_d"].features == specs["hmm_returns_only_d"].features == (
        "eq_dd_10", "eq_sortino_20", "eq_sortino_60")
    assert specs["jump_long_macro_d"].features == specs["hmm_long_macro_d"].features == (
        "eq_dd_10", "eq_sortino_20", "eq_sortino_60", "bond_dd_10", "yield_trend_21", "term_spread_21",
        "credit_spread_21")
    assert specs["hmm_long_macro_d"].model == "hmm" and specs["jump_long_macro_d"].model == "jump"


@pytest.mark.parametrize("frequency", ["weekly", "monthly"])
def test_sampling_takes_the_last_trading_day_of_each_period(frequency):
    _, features, _ = _short_inputs("jump_returns_only_d")
    sampled = regime.sample(features, frequency)
    period = {"weekly": "W-FRI", "monthly": "M"}[frequency]
    last = features.index.to_series().groupby(features.index.to_period(period)).max()
    assert list(sampled.index) == list(last)
    pd.testing.assert_frame_equal(sampled, features.loc[last.to_numpy()])


def test_invalid_specification_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: bad\nmodel: svm\nfeatures: [eq_dd_10]\nfrequency: daily\n"
                    "training_end: '2000-09'\nrefit: annual\nwindow: expanding\nk: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        regime.load_spec(path)


def test_the_training_start_is_a_setting_not_part_of_a_specification(tmp_path, monkeypatch):

    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.DEFAULT_TRAINING_START)
    path = regime.SPECS_DIR / "jump_returns_only_d.yaml"
    assert regime.load_spec(path).training_start == model_variants.DEFAULT_TRAINING_START == "1970-01"
    assert regime.load_spec(path, "1963-01").training_start == "1963-01"
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, "1963-01")
    assert regime.load_spec(path).training_start == "1963-01"
    bad = tmp_path / "jump_returns_only_d.yaml"
    bad.write_text(path.read_text(encoding="utf-8") + "training_start: '1970-01'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="training_start"):
        regime.load_spec(bad)


def test_scaler_clips_z_scores_at_three():
    X = np.concatenate([np.zeros((99, 1)), [[1000.0]]])
    Z = regime.Scaler.fit(X).transform(X)
    assert Z.max() == regime.Z_CLIP


def test_sampling_takes_the_last_trading_day_of_each_period():
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    df = pd.DataFrame({"x": np.arange(len(idx))}, index=idx)
    assert list(regime.sample(df, "monthly").index) == [pd.Timestamp(d) for d in ("2020-01-31", "2020-02-28", "2020-03-31")]
    weekly = regime.sample(df, "weekly")
    assert (weekly.index.dayofweek[:-1] == 4).all()
    assert regime.sample(df, "daily") is df


@pytest.fixture(scope="module")
def short_training():
    _, features, equity = _short_inputs("jump_returns_only_d")
    X = features.loc[:"1994-09"].to_numpy()
    return regime.Scaler.fit(X).transform(X), equity.loc[:"1994-09"].to_numpy()


@pytest.fixture(scope="module")
def z_short(short_training):
    return short_training[0]


def test_zero_jump_penalty_is_nearest_centroid(z_short):
    fit = regime.fit_jump(z_short, 0.0, 2, n_init=1)
    np.testing.assert_array_equal(fit.states, regime._loss_matrix(z_short, fit.centroids).argmin(axis=1))


def test_higher_jump_penalty_switches_less(z_short):
    switches = [np.sum(np.diff(regime.fit_jump(z_short, lam, 2, n_init=1).states) != 0) for lam in (1.0, 20.0, 500.0)]
    assert switches[0] >= switches[1] >= switches[2]


def _state_means(states, equity):
    return [equity[states == s].mean() for s in range(2)]


def test_order_by_return_puts_the_lowest_mean_return_last():
    assignment = np.array([0, 0, 1, 1, 2, 2])
    equity = np.array([0.0, 0.0, -1.0, -1.0, 1.0, np.nan])
    assert list(regime.order_by_return(assignment, equity, 3)) == [2, 0, 1]


def test_jump_stressed_state_has_the_lower_mean_return_on_its_fitted_path(short_training):
    Z, equity = short_training
    fit = regime.fit_jump(Z, 50.0, 2, equity, n_init=2)
    calm, stressed = _state_means(fit.states, equity)
    assert stressed < calm
    unordered = regime.fit_jump(Z, 50.0, 2, n_init=2)
    assert fit.objective == unordered.objective


def test_hmm_stressed_state_has_the_lower_mean_return_on_its_filtered_states(short_training):
    Z, equity = short_training
    params = regime.fit_hmm(Z, 2, equity, n_init=1)
    calm, stressed = _state_means(regime.hmm_filtered(Z, params).argmax(axis=1), equity)
    assert stressed < calm


def test_online_jump_classification_uses_no_later_rows(z_short):
    centroids = regime.fit_jump(z_short, 50.0, 2, n_init=1).centroids
    full = regime.jump_online(z_short, centroids, 50.0)
    for t in (10, 500, 1700):
        np.testing.assert_array_equal(regime.jump_online(z_short[: t + 1], centroids, 50.0), full[: t + 1])


@pytest.fixture(scope="module")
def hmm_short(z_short):
    return regime.fit_hmm(z_short, 2, n_init=1)


def test_filtered_probability_equals_smoothed_at_the_last_observation(z_short, hmm_short):

    model = GaussianHMM(n_components=2, covariance_type="full")
    model.startprob_, model.transmat_ = hmm_short.startprob, hmm_short.transmat
    model.means_, model.covars_ = hmm_short.means, hmm_short.covars
    filtered = regime.hmm_filtered(z_short, hmm_short)
    for t in (50, 900, len(z_short) - 1):
        np.testing.assert_allclose(filtered[t], model.predict_proba(z_short[: t + 1])[-1], atol=1e-8)


def test_filtered_probability_uses_no_later_rows(z_short, hmm_short):
    full = regime.hmm_filtered(z_short, hmm_short)
    np.testing.assert_array_equal(regime.hmm_filtered(z_short[:801], hmm_short), full[:801])


def test_every_regime_variant_names_its_specification_and_lambda():
    for name in model_variants.REGIME_VARIANTS:
        spec = _spec(model_variants.spec(name))
        lam = model_variants.jump_penalty(name)
        assert (lam is None) == (spec.model == "hmm")
        if lam is not None:
            assert name == f"{'jump' if 'returns_only' in spec.name else 'jump_macro'}_lambda{lam:g}"

            assert lam in (model_variants.MEMBER_LAMBDAS if "returns_only" in spec.name else model_variants.MACRO_LAMBDAS)


@pytest.mark.parametrize("window", ["expanding", "rolling_30y", "frozen"])
def test_versions_classify_every_observation_once_and_only_after_their_fit(window):
    spec = replace(_spec("jump_returns_only_d"), window=window)
    index = pd.bdate_range("1970-01-01", "2026-08-31")
    versions = regime.model_versions(spec, index)
    covered = pd.Series(0, index=index)
    for i, v in enumerate(versions):
        covered[v.classify_from:v.classify_to] += 1
        assert v.window_end.month == 9
        if i:
            assert v.classify_from > v.window_end
    assert (covered == 1).all()
    assert versions[0].window_end == pd.Timestamp("2000-09-29")
    if window == "frozen":
        assert len(versions) == 1
    else:
        assert [v.name for v in versions] == [f"{y}-09" for y in range(2000, 2026)]
    if window == "rolling_30y":
        assert versions[-1].window_start == pd.Timestamp("1995-10-01")
    else:
        assert all(v.window_start == index[0] for v in versions)


def test_episode_flag_needs_two_consecutive_stressed_months_overlapping_it():
    idx = pd.date_range("2020-01-01", periods=6, freq="MS")
    episodes = [("A", "2020-03", "2020-03"), ("B", "2020-05", "2020-06")]
    assert regime.episodes_flagged(pd.Series([0, 0, 1, 1, 0, 1], index=idx), episodes) == {"A": True, "B": False}


def _corrupt_after(df, t, rng):
    out = df.copy()
    after = out.index > t
    out[after] = rng.normal(0, 1e3, (after.sum(),) + out.shape[1:])
    return out


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_corrupting_data_after_t_leaves_every_classification_up_to_t_unchanged(short_runs, name, cut):
    spec, features, equity, clean = short_runs[name]
    t = pd.Timestamp(cut)
    rng = np.random.default_rng(0)
    corrupted = _run(spec, _corrupt_after(features, t, rng), _corrupt_after(equity, t, rng))
    pd.testing.assert_frame_equal(corrupted.labels_daily.loc[:t], clean.labels_daily.loc[:t], check_exact=True)
    known = [r for r in clean.summary["refits"] if pd.Timestamp(r["window_end"]) <= t]
    assert [r for r in corrupted.summary["refits"] if pd.Timestamp(r["window_end"]) <= t] == known
    assert corrupted.summary["lambda"] == clean.summary["lambda"]
    assert corrupted.summary["refits"] != clean.summary["refits"]


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_rerun_reproduces_labels_and_fits_exactly(short_runs, name):
    spec, features, equity, clean = short_runs[name]
    again = _run(spec, features, equity)
    pd.testing.assert_frame_equal(again.labels_daily, clean.labels_daily, check_exact=True)
    assert json.dumps(again.summary, default=str) == json.dumps(clean.summary, default=str)


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_every_month_after_training_has_the_last_classification_of_the_month(short_runs, name):
    spec, features, _, result = short_runs[name]
    daily, monthly = result.labels_daily, result.labels_monthly
    months = pd.period_range(features.index[0], features.index[-1], freq="M").to_timestamp()
    assert list(monthly.index) == list(months)
    assert monthly["label"].notna().all()
    last = daily.groupby(daily.index.to_period("M")).tail(1)
    np.testing.assert_array_equal(monthly.to_numpy(), last.to_numpy())
    assert set(monthly.loc["1994-10":"1995-09", "model_version"]) == {"1994-09"}
    assert monthly.loc[pd.Timestamp("1995-10-01"), "model_version"] == "1995-09"
    assert ("p_stressed" in daily) == (spec.model == "hmm")
    assert ("distance_score" in daily) == (spec.model == "jump")


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_score_columns_are_consistent_with_the_labels(short_runs, name):
    spec, _, _, result = short_runs[name]
    daily = result.labels_daily
    if spec.model == "hmm":
        p = daily["p_stressed"]
        assert p.between(0, 1).all()
        np.testing.assert_array_equal((p > 0.5).astype(int).to_numpy(), daily["label"].to_numpy())
    else:
        s = daily["distance_score"]
        assert s.notna().all() and s.between(-1, 1).all()
        agree = ((s > 0).astype(int) == daily["label"]).mean()
        assert 0.5 < agree < 1


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_stability_is_recorded_per_refit_and_averaged(short_runs, name):
    summary = short_runs[name][3].summary
    refits = summary["refits"]
    assert "stability" not in refits[0]
    shares = [r["stability"] for r in refits[1:]]
    assert len(shares) == len(refits) - 1 and all(0 <= x <= 1 for x in shares)
    assert summary["stability_pct"] == pytest.approx(100 * np.mean(shares))


def test_stability_compares_the_new_and_previous_model_on_analysis_months_up_to_the_refit():
    spec, features, equity = _short_inputs("jump_returns_only_d")
    result = _run(spec, features, equity)
    lam = result.summary["lambda"]
    r0, r1 = result.summary["refits"][:2]
    X = features.to_numpy(dtype=float)
    idx = features.index

    def online_monthly(r):
        window = (idx >= r["window_start"]) & (idx <= r["window_end"])
        through = (idx >= r["window_start"]) & (idx <= r["classifies_to"])
        z = regime.Scaler(np.array(r["scaler_mean"]), np.array(r["scaler_std"])).transform(X[through])
        path = pd.Series(regime.jump_online(z, np.array(r["centroids"]), lam), index=idx[through])
        assert window.sum() == r["n_obs"]
        path = path[(path.index > pd.Timestamp(r0["window_end"])) & (path.index <= pd.Timestamp(r1["window_end"]))]
        return path.groupby(path.index.to_period("M")).last()

    old, new = online_monthly(r0), online_monthly(r1)
    assert list(old.index) == list(new.index) == list(pd.period_range("1994-10", "1995-09", freq="M"))
    assert r1["stability"] == pytest.approx(float((old == new).mean()))


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_persistence_is_recorded_per_period(short_runs, name):
    spec, _, _, result = short_runs[name]
    monthly = result.labels_monthly["label"].astype(int)
    split = pd.Period(spec.training_end, "M").start_time
    for period, labels in (("training", monthly[monthly.index <= split]), ("analysis", monthly[monthly.index > split])):
        p = result.summary["properties"][period]
        switches = int((labels.diff().fillna(0) != 0).sum())
        assert p["n_months"] == len(labels) and p["switches"] == switches
        assert p["switches_per_year"] == pytest.approx(switches / (len(labels) / 12))
        assert p["mean_spell_months"] == pytest.approx(len(labels) / (switches + 1))
        assert p["stressed_share"] == pytest.approx(labels.mean())


@pytest.mark.parametrize("name", ALL_SPEC_NAMES)
def test_every_refit_labels_the_lower_return_state_stressed(short_runs, name):
    refits = short_runs[name][3].summary["refits"]
    assert all(r["state_mean_return"][1] < r["state_mean_return"][0] for r in refits)
    assert all("stressed_state_changed" in r for r in refits[1:])


@pytest.mark.parametrize("name", model_variants.REGIME_VARIANTS)
def test_full_run_outputs(name):
    labels, model, figures = (model_variants.subdir(kind, name) for kind in ("labels", "model", "figures"))
    assert regime.output_dir(name) == model_variants.results_dir(name)
    if not (labels / "labels_monthly.csv").exists():
        pytest.skip(f"{name} has not been run (python -m src.regime)")
    summary = json.loads((model / "fit_summary.json").read_text(encoding="utf-8"))
    assert summary["variant"] == name and summary["lambda"] == model_variants.jump_penalty(name)
    assert summary["spec"]["name"] == model_variants.spec(name)
    assert summary["spec"]["training_start"] == model_variants.training_start(name) == "1970-01"
    assert summary["refits"][0]["window_start"] == "1970-01-02"
    assert set(summary["properties"]) == {"training", "analysis"}
    name = model_variants.spec(name)
    frequency = _spec(name).frequency
    daily = pd.read_csv(labels / f"labels_{frequency}.csv", parse_dates=["Date"], index_col="Date")
    monthly = pd.read_csv(labels / "labels_monthly.csv", parse_dates=["Date"], index_col="Date")
    analysis = pd.date_range("2000-10-01", "2026-08-01", freq="MS")
    assert monthly.loc[analysis, "label"].notna().all()
    assert len(monthly.loc["2000-10":]) == 311
    last = daily.groupby(daily.index.to_period("M")).tail(1)
    np.testing.assert_array_equal(monthly["label"].to_numpy(), last["label"].to_numpy())
    assert (monthly["model_version"].to_numpy() == last["model_version"].to_numpy()).all()
    assert ("p_stressed" in daily) == (_spec(name).model == "hmm")
    assert ("distance_score" in daily) == (_spec(name).model == "jump")
    assert summary["stability_pct"] is not None
    for fig in ("regime_training.png", "regime_analysis.png"):
        assert (figures / fig).exists()
