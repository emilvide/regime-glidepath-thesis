import json
import os

import numpy as np
import pandas as pd
import pytest

from src import results_tables, build_data, data, placebo_reorderings, portfolio, regime, simulate_two_asset, model_variants
from src.diagnostics import candidate_models as mc

SENSITIVITY = model_variants.SENSITIVITY_ROOT


@pytest.fixture(autouse=True)
def _restore_settings():
    saved = {key: os.environ.get(key) for key in mc.SETTINGS}
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def test_the_french_rf_is_read_as_a_daily_decimal_return():
    rf = build_data.read_french_rf()
    assert rf.index[0] == pd.Timestamp("1926-07-01") and rf.index.is_monotonic_increasing
    assert (rf >= 0).all() and rf.max() < 0.001

    np.testing.assert_allclose(rf * 1e4, np.round(rf * 1e4), atol=1e-9)
    assert (rf.index.dayofweek == 5).any()


def test_french_interval_rates_compound_every_day_in_the_interval():
    rf = pd.Series([0.001, 0.002, 0.003, 0.004], index=pd.to_datetime(["2000-01-03", "2000-01-04", "2000-01-05",
                                                                        "2000-01-06"]))
    dates = pd.to_datetime(["2000-01-03", "2000-01-05", "2000-01-06"])
    out = build_data.french_interval_rates(rf, dates)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(1.002 * 1.003 - 1, rel=1e-12)
    assert out.iloc[2] == pytest.approx(0.004, rel=1e-12)


def test_the_spliced_excess_return_is_dtb3s_from_1954_and_french_before():
    spliced = data.load_training_spx_excess_return_spliced()
    stored = data.load_training_spx_total_return()["spx_tr_excess_ret"].dropna()
    assert spliced.index[0] == pd.Timestamp("1936-01-02")
    pd.testing.assert_series_equal(spliced.loc[stored.index, "spx_tr_excess_ret"], stored, check_names=False)
    before = spliced.loc[:data.TOTAL_RETURN_EXCESS_START].iloc[:-1]
    assert (before["rf_source"] == "FF_RF").all() and before["rf_dtb3"].isna().all()
    np.testing.assert_allclose(before["spx_tr_excess_ret"], before["spx_tr_ret"] - before["rf_french"], atol=1e-8)
    assert (spliced.loc[data.TOTAL_RETURN_EXCESS_START:, "rf_source"] == "DTB3").all()


def test_the_1937_features_equal_the_stored_ones_from_1963():
    early = data.load_training_daily_regime_features_1937()
    main = data.load_training_daily_regime_features()
    assert early.index[0] == pd.Timestamp("1937-01-04") and tuple(early.columns) == build_data.EARLY_FEATURES
    pd.testing.assert_frame_equal(early.loc[main.index], main[list(build_data.EARLY_FEATURES)])


def test_the_1937_features_use_no_future_data():
    tr = build_data.read_spx_total_return()["SPX_TR"]
    spliced = build_data.build_spx_excess_return_spliced(tr, build_data.read_fred("DTB3"), build_data.read_french_rf())
    full = build_data.daily_regime_features_early(tr, spliced["spx_tr_excess_ret"])
    cut = pd.Timestamp("1940-06-14")
    corrupted = spliced["spx_tr_excess_ret"].copy()
    corrupted[corrupted.index > cut] *= 1.5
    other = build_data.daily_regime_features_early(tr, corrupted)
    pd.testing.assert_frame_equal(full.loc[:cut], other.loc[:cut])
    assert not full.loc[cut:].iloc[1:].equals(other.loc[cut:].iloc[1:])


def test_the_1937_start_has_its_own_folder_and_the_current_design_only(monkeypatch):
    monkeypatch.delenv(model_variants.DESIGN_ENV, raising=False)
    assert model_variants.EARLY_TRAINING_START == "1937-01"
    for name in model_variants.CURRENT_DESIGN_STARTS[model_variants.EARLY_TRAINING_START]:
        assert model_variants.design(name, "1937-01") == model_variants.CURRENT_DESIGN
        for kind in ("labels", "simulation", "placebo"):
            assert model_variants.subdir(kind, name, "1937-01") == SENSITIVITY / "training_1937" / name / kind
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.PRE_DESIGN)
    with pytest.raises(ValueError, match="only the current design"):
        model_variants.design("scaled_ensemble", "1937-01")


def test_the_1963_rerun_is_chosen_by_its_own_setting(monkeypatch):
    monkeypatch.delenv(model_variants.SENSITIVITY_DESIGN_ENV, raising=False)
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    for name in model_variants.MAIN_CANDIDATES:
        assert model_variants.design(name, "1963-01") == model_variants.PRE_DESIGN
        assert model_variants.subdir("simulation", name, "1963-01") == SENSITIVITY / "training_1963" / name / "simulation"
    monkeypatch.setenv(model_variants.SENSITIVITY_DESIGN_ENV, model_variants.CURRENT_DESIGN)
    for name in model_variants.MAIN_CANDIDATES:
        assert model_variants.design(name, "1963-01") == model_variants.CURRENT_DESIGN
        assert model_variants.subdir("simulation", name, "1963-01") == (
            SENSITIVITY / "training_1963_current_design" / name / "simulation")

        assert model_variants.subdir("labels", name, "1963-01") == SENSITIVITY / "training_1963" / name / "labels"
    assert model_variants.design("jump_lambda20", "1963-01") == model_variants.CURRENT_DESIGN


    assert model_variants.design("hmm_returns", "1963-01") == model_variants.CURRENT_DESIGN
    monkeypatch.delenv(model_variants.SENSITIVITY_DESIGN_ENV)
    assert model_variants.subdir("simulation", "hmm_returns", "1963-01") == SENSITIVITY / "training_1963" / "hmm_returns" / "simulation"
    with pytest.raises(ValueError):
        model_variants.use_sensitivity_design(model_variants.CARRY_DESIGN)


def test_the_cli_sets_the_sensitivity_design(monkeypatch):
    monkeypatch.delenv(model_variants.SENSITIVITY_DESIGN_ENV, raising=False)
    assert model_variants.parse_cli(["--sensitivity-design", "current", "x"]) == ["x"]
    assert model_variants.sensitivity_design_setting() == model_variants.CURRENT_DESIGN


def test_load_inputs_reads_the_1937_files_before_1963():
    assert regime.early_start("1937-01") and not regime.early_start("1963-01")
    spec = regime.load_spec(regime.SPECS_DIR / "jump_returns_only_d.yaml", "1937-01")
    features, equity = regime.load_inputs(spec)
    assert features.index[0] == pd.Timestamp("1937-01-04") and not features.isna().any().any()
    spliced = data.load_training_spx_excess_return_spliced()["spx_tr_excess_ret"]
    pd.testing.assert_series_equal(equity, spliced.reindex(features.index), check_names=False)

    default = regime.load_inputs(regime.load_spec(regime.SPECS_DIR / "jump_returns_only_d.yaml", "1970-01"))
    later = features.index >= default[0].index[0]
    pd.testing.assert_frame_equal(features.loc[later], default[0])
    pd.testing.assert_series_equal(equity.loc[later].iloc[1:], default[1].iloc[1:], check_names=False)
    with pytest.raises(ValueError, match="1937-01"):
        regime.load_inputs(regime.load_spec(regime.SPECS_DIR / "jump_long_macro_d.yaml", "1937-01"))


def test_the_bootstrap_placebo_list_by_setting(monkeypatch):
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, "1970-01")
    monkeypatch.delenv(model_variants.DESIGN_ENV, raising=False)
    assert placebo_reorderings.bootstrap_variants() == placebo_reorderings.BOOTSTRAP_VARIANTS_FINAL
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CARRY_DESIGN)
    assert placebo_reorderings.bootstrap_variants() == placebo_reorderings.BOOTSTRAP_VARIANTS
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, "1963-01")
    monkeypatch.delenv(model_variants.SENSITIVITY_DESIGN_ENV, raising=False)
    assert placebo_reorderings.bootstrap_variants() == placebo_reorderings.BOOTSTRAP_VARIANTS_1963
    monkeypatch.setenv(model_variants.SENSITIVITY_DESIGN_ENV, model_variants.CURRENT_DESIGN)

    assert placebo_reorderings.bootstrap_variants() == (*model_variants.FINAL_MODELS, *model_variants.MACRO_FINAL_MODELS)
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, "1937-01")
    assert placebo_reorderings.bootstrap_variants() == model_variants.FINAL_MODELS


def test_setting_restores_the_environment_exactly(monkeypatch):
    for key in mc.SETTINGS:
        monkeypatch.delenv(key, raising=False)
    with mc.setting("jump_lambda50", "1963-01"):
        assert model_variants.current() == "jump_lambda50" and model_variants.design() == model_variants.CURRENT_DESIGN
        assert model_variants.subdir("tables") == SENSITIVITY / "training_1963_current_design" / "jump_lambda50" / "tables"
    assert all(key not in os.environ for key in mc.SETTINGS)
    with pytest.raises(ValueError, match="no current-design results"):
        with mc.setting("hmm_returns", "1937-01"):
            pass
    assert all(key not in os.environ for key in mc.SETTINGS)


@pytest.mark.parametrize("name", ["jump_lambda50", "scaled_ensemble"])
def test_the_proportional_band_weights_equal_free_switching_until_58(name):
    model_variants.use(name)
    e2 = portfolio.private_equity_weight()
    ages = np.arange(25, 67)
    free, proportional = (mc.band_weights(e2, ages, band) for band in ("free", "proportional"))
    early = ages <= 58
    full = [portfolio.TILT_DOWN, portfolio.NO_TILT, portfolio.TILT_UP]
    np.testing.assert_allclose(free[early][:, full], proportional[early][:, full], atol=1e-15)
    assert not np.allclose(free[~early][:, portfolio.TILT_UP], proportional[~early][:, portfolio.TILT_UP])
    np.testing.assert_allclose(proportional.sum(axis=2), 1, atol=1e-15)
    assert free.shape[1] == (portfolio.N_STATES if model_variants.scaled() else 3)
    np.testing.assert_array_equal(free, simulate_two_asset.state_weights(e2, ages, portfolio.PRIVATE_BAND)["weights"])


def test_the_comparison_table_has_every_model_and_section():
    if not mc.OUT.exists():
        pytest.skip("main_candidates.csv not produced yet (python -m src.diagnostics.candidate_models table)")
    table = results_tables.read_table(mc.OUT)

    models = [*mc.CANDIDATES, mc.ALL3, *mc.CONTEXT] if mc.ALL3 in table.columns else list(mc.MODELS)
    assert list(table.columns) == ["section", "item", "detail", "statistic", "unit", *models]
    assert list(table["section"].unique()) == ["1 Regime accuracy", "2 Sampension's portfolio (5pp)",
                                               "3 Private investor", "4 Stability across training starts",
                                               "5 Crises (saver aged 50 in 2000-10, gross)"]

    candidates = table[~table["detail"].str.contains("ensemble", na=False)]
    assert not candidates.loc[~candidates["item"].str.startswith("F1") & ~candidates["item"].str.startswith("volatility"),
                              list(mc.CANDIDATES)].isna().any().any()
    stability = table[table["section"].str.startswith("4")]
    assert not stability[list(mc.RERUN)].isna().any().any()
    assert stability["hmm_returns"].notna().sum() < len(stability)
    if mc.ALL3 in table.columns:
        blank = table[table[mc.ALL3].isna()]
        assert ((blank["detail"].str.contains(r"ensemble \d of 3 stressed")) | blank["detail"].str.contains("proportional")).all()
        assert not stability[mc.ALL3].isna().any()


def test_the_1937_runs_are_tagged_and_trained_from_1937():
    for name in ("jump_lambda5", "jump_lambda20", "jump_lambda50"):
        path = model_variants.subdir("model", name, "1937-01") / "fit_summary.json"
        if not path.exists():
            pytest.skip("the 1937 models have not been fitted (python -m src.regime --training-start 1937-01)")
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary["spec"]["training_start"] == "1937-01"
        assert summary["refits"][0]["window_start"] == "1937-01-04"
