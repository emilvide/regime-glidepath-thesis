import numpy as np
import pandas as pd
import pytest
from jumpmodels.jump import JumpModel
from scipy.spatial.distance import cdist

from src import portfolio, regime, shu_monthly_lambda, model_variants


@pytest.mark.parametrize("window, n, lam", [(5, 20, 1.0), (50, 300, 0.7), (1, 10, 2.0), (30, 31, 0.0)])
def test_windowed_online_inference_equals_the_dp_on_each_window(window, n, lam):
    rng = np.random.default_rng(3)
    Z, centroids = rng.standard_normal((n, 3)), rng.standard_normal((2, 3))
    first = min(window + 3, n - 1)
    got = shu_monthly_lambda.online_windowed(regime._loss_matrix(Z, centroids), first, lam, window)
    expected = [regime.jump_online(Z[t - window + 1:t + 1], centroids, lam)[-1] for t in range(first, n)]
    assert np.array_equal(got, expected)


def test_windowed_online_inference_equals_the_package_predict_online():
    rng = np.random.default_rng(4)
    Z = np.cumsum(rng.standard_normal((400, 3)), axis=0) * 0.1
    window, lam = 60, 3.0
    jm = JumpModel(n_components=2, jump_penalty=lam, random_state=0).fit(Z[:window], rng.standard_normal(window))
    package = [int(jm.predict_online(Z[t - window + 1:t + 1])[-1]) for t in range(window, len(Z))]
    ours = shu_monthly_lambda.online_windowed(0.5 * cdist(Z, jm.centers_, "sqeuclidean"), window, lam, window)
    assert np.array_equal(package, ours)


def test_features_follow_the_example_code_and_match_the_processed_ones():
    features, excess, rf = shu_monthly_lambda.load_inputs("jumpmodels")
    stored, _, _ = shu_monthly_lambda.load_inputs("repo")
    assert list(features.columns) == list(shu_monthly_lambda.FEATURES)


    assert (features - stored).loc["1975":].abs().max().max() < 1e-6
    r = excess.iloc[:300]
    dd = np.sqrt(np.minimum(r, 0).pow(2).ewm(halflife=10).mean())
    assert np.allclose(shu_monthly_lambda.jumpmodels_features(r)["eq_dd_10_tr"], np.log(dd), equal_nan=True)
    assert (rf > -1e-5).all()


def test_refits_are_june_and_december_ends_with_a_full_window():
    index = pd.bdate_range("1970-01-01", "1984-12-31")
    positions = shu_monthly_lambda.refit_positions(index)
    assert positions[0] >= shu_monthly_lambda.WINDOW - 1
    assert all(index[p].month in (6, 12) for p in positions)
    assert all(index[p + 1].month != index[p].month for p in positions if p + 1 < len(index))


def test_strategy_has_a_one_day_delay_and_costs_per_switch():
    index = pd.bdate_range("2000-01-03", periods=6)
    excess = pd.Series(0.01, index=index)
    labels = pd.Series([shu_monthly_lambda.BULL, shu_monthly_lambda.BEAR, shu_monthly_lambda.BEAR, shu_monthly_lambda.BULL, shu_monthly_lambda.BULL, shu_monthly_lambda.BULL], index=index)
    r = shu_monthly_lambda.strategy_excess(labels, excess)
    assert r.iloc[:2].isna().all()

    assert np.allclose(r.iloc[2:], [0.01, -shu_monthly_lambda.COST, 0.0, 0.01 - shu_monthly_lambda.COST])


def test_selection_picks_the_highest_sharpe_and_lambda_timing_follows_the_paper():
    index = pd.bdate_range("2000-01-03", "2009-03-31")
    rng = np.random.default_rng(0)
    excess = pd.Series(rng.normal(0, 0.01, len(index)), index=index)
    good = pd.Series(np.where(excess.shift(-2) > 0, shu_monthly_lambda.BULL, shu_monthly_lambda.BEAR), index=index)
    labels = pd.DataFrame({"0": shu_monthly_lambda.BEAR, "5": good}, index=index).loc["2000-06-01":]
    selection = shu_monthly_lambda.select_lambdas(labels, excess)

    assert selection.index[0] == "2008-06" and selection.index[-1] == "2009-04"
    assert (selection["lambda"] == 5.0).all()
    refits = pd.DataFrame({"refit": ["1999-12-31"]})
    daily = shu_monthly_lambda.final_labels(labels, selection, refits, "paper")
    assert daily.index[0] == pd.Timestamp("2008-05-30")
    month = shu_monthly_lambda.final_labels(labels, selection, refits, "month")
    assert month.index[0] == pd.Timestamp("2008-06-02")


def test_variant_paths_of_the_standalone_variant(monkeypatch):
    monkeypatch.setenv(model_variants.VARIANT_ENV, model_variants.current())
    model_variants.use("shu")
    try:
        assert model_variants.standalone() and model_variants.label_spec() == "shu"
        assert model_variants.results_dir() == model_variants.VARIANTS_ROOT / "shu" == shu_monthly_lambda.OUT_DIR
        assert portfolio.preferred_labels() == model_variants.VARIANTS_ROOT / "shu" / "labels" / "labels_monthly.csv"
        assert shu_monthly_lambda.out_dir("repo") == shu_monthly_lambda.OUT_DIR / "own_implementation"
        assert np.isnan(model_variants.lam())
        tagged = model_variants.tag(pd.DataFrame({"x": [1.0]}))
        assert np.isnan(tagged["lambda"]).all() and (tagged["label_spec"] == "shu").all()
        model_variants.check_tagged(tagged, "t")
        with pytest.raises(ValueError):
            model_variants.check_tagged(tagged.assign(label_spec="jump_returns_only_d"), "t")
    finally:
        model_variants.use(model_variants.DEFAULT)
    with pytest.raises(ValueError):
        model_variants.check_tagged(tagged, "t")


@pytest.fixture(scope="module")
def stored():
    path = shu_monthly_lambda.OUT_DIR / "labels" / "labels_monthly.csv"
    if not path.exists():
        pytest.skip("results/variants/shu/ not produced yet (python -m src.shu_monthly_lambda jumpmodels)")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def test_monthly_labels_cover_the_signal_months(stored):
    assert stored.index[0] == pd.Timestamp("2000-09-01") and stored.index[-1] == pd.Timestamp("2026-07-01")
    assert len(stored) == 311 and stored["label"].isin([0, 1]).all()
    assert stored["lambda"].isin(shu_monthly_lambda.GRID).all()
    daily = pd.read_csv(shu_monthly_lambda.OUT_DIR / "labels" / "labels_daily.csv", index_col="Date", parse_dates=True)
    assert stored["label"].equals(shu_monthly_lambda.monthly(daily)["label"])


def test_sharpe_se_is_lo_2002_iid_annualised():

    s, n = 0.8, 2016
    assert shu_monthly_lambda.sharpe_se(s, n) == pytest.approx(np.sqrt(252 * (1 + (s / np.sqrt(252)) ** 2 / 2) / n))
    assert shu_monthly_lambda.sharpe_se(0.0, 252) == pytest.approx(1.0)
    assert np.isnan(shu_monthly_lambda.sharpe_se(float("nan"), 100))


def test_validation_versions_are_the_grid_fixed_in_advance():
    assert shu_monthly_lambda.VALIDATION_VERSIONS == {"shu_val3": (3, "best"), "shu_val5": (5, "best"), "shu": (8, "best"),
                                       "shu_val12": (12, "best"), "shu_1se": (8, "one_se")}
    assert set(shu_monthly_lambda.VALIDATION_VERSIONS) == {"shu", *model_variants.SHU_VALIDATION_VARIANTS}


def test_one_se_rule_takes_the_largest_lambda_within_one_standard_error_of_the_best():
    index = pd.bdate_range("2000-01-03", "2004-03-31")
    rng = np.random.default_rng(1)
    excess = pd.Series(rng.normal(0.0004, 0.01, len(index)), index=index)
    good = pd.Series(np.where(excess.shift(-2) > 0, shu_monthly_lambda.BULL, shu_monthly_lambda.BEAR), index=index)
    near = good.where(rng.random(len(index)) > 0.02, shu_monthly_lambda.BULL)
    labels = pd.DataFrame({"0": shu_monthly_lambda.BEAR, "5": good, "50": near, "150": shu_monthly_lambda.BEAR}, index=index).loc["2000-02-01":]
    best = shu_monthly_lambda.select_lambdas(labels, excess, 3, "best")
    one_se = shu_monthly_lambda.select_lambdas(labels, excess, 3, "one_se")
    assert best.index[0] == "2003-02" and one_se.index.equals(best.index)
    assert (best["lambda"] == 5.0).all() and (one_se["best_lambda"] == 5.0).all()
    row = one_se.iloc[0]
    n = shu_monthly_lambda.strategy_excess(labels["5"], excess).loc[row["window_start"]:row["window_end"]].notna().sum()
    assert row["se_5"] == pytest.approx(shu_monthly_lambda.sharpe_se(row["5"], n))
    threshold = one_se["5"] - one_se["se_5"]
    expected = np.where(one_se["50"] >= threshold, 50.0, 5.0)
    assert np.array_equal(one_se["lambda"], expected) and (one_se["lambda"] == 50.0).any()
    assert list(best.columns) == ["window_start", "window_end", "n_days", "lambda", "0", "5", "50", "150"]
    with pytest.raises(ValueError):
        shu_monthly_lambda.select_lambdas(labels, excess, 3, "largest")


def test_the_eight_year_version_reproduces_shu_exactly(stored):
    labels, refits = shu_monthly_lambda.stored_online()
    _, excess, _ = shu_monthly_lambda.load_inputs("jumpmodels")
    shu_monthly_lambda.gate_main_version(shu_monthly_lambda.validation_variant("shu", labels, refits, excess))


@pytest.fixture(scope="module")
def sensitivity_table():
    path = shu_monthly_lambda.SENSITIVITY_DIR / "tables" / "validation_window.csv"
    if not path.exists():
        pytest.skip("validation_window.csv not produced yet (python -m src.shu_monthly_lambda validation)")
    return pd.read_csv(path, comment="#").set_index("variant")


def test_sensitivity_table_matches_the_stored_labels(stored, sensitivity_table):
    assert list(sensitivity_table.index) == list(shu_monthly_lambda.VALIDATION_VERSIONS)
    for name, row in sensitivity_table.iterrows():
        monthly = pd.read_csv(model_variants.subdir("labels", name) / "labels_monthly.csv", index_col="Date", parse_dates=True)
        assert monthly.index.equals(stored.index)
        assert row["agree_with_shu"] == pytest.approx((monthly["label"] == stored["label"]).mean())
        spells = shu_monthly_lambda.spell_stats(monthly["label"])
        assert row["switches"] == spells["switches"] and row["mean_spell_months"] == pytest.approx(
            spells["mean_spell_months"])
        path = pd.read_csv(model_variants.subdir("model", name) / "lambda_path.csv", index_col="month")
        counts = shu_monthly_lambda.count_window(path)["lambda"].value_counts().reindex(shu_monthly_lambda.GRID, fill_value=0)
        assert [row[f"n_lambda_{lam:g}"] for lam in shu_monthly_lambda.GRID] == counts.tolist()
        assert row["n_selections"] == counts.sum() and row["validation_years"] == shu_monthly_lambda.VALIDATION_VERSIONS[name][0]
    assert sensitivity_table.loc["shu", "agree_with_shu"] == 1.0


def test_gate_a_b_a2_b2_identical_to_shu():
    if not all((model_variants.subdir("placebo", n) / "placebo.csv").exists() for n in model_variants.SHU_VALIDATION_VARIANTS):
        pytest.skip("the validation window versions have not been run through phases 6 to 8")
    shu_monthly_lambda.gate_unchanged()
