import os

import numpy as np
import pandas as pd
import pytest

from src import bootstrap, placebo_reorderings, simulate_strategies, selection_by_validation_period, model_variants, volatility_control
from src.diagnostics import robustness_runs


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    for env in robustness_runs.ENV:
        monkeypatch.setenv(env, os.environ.get(env, ""))


def test_phase_r_label_sets_are_outside_the_registry_of_variants():
    assert not set(model_variants.PHASE_R_VARIANTS) & set(model_variants.VARIANTS)
    for name in model_variants.PHASE_R_VARIANTS:
        assert model_variants.phase_r(name) and model_variants.training_start(name) == "1970-01"
        assert model_variants.results_dir(name) == model_variants.PHASE_R_ROOT / model_variants.PHASE_R_GROUPS[name] / name
        assert model_variants.design(name) == model_variants.CURRENT_DESIGN
        assert name not in placebo_reorderings.bootstrap_variants()
    assert model_variants.label_spec("jump_lambda20_price") == "jump_returns_only_d[price]"
    assert model_variants.lam("jump_lambda20_price") == 20
    assert model_variants.label_spec("scaled_ensemble_atleast2") == (
        "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)>=2")
    assert model_variants.scaled("scaled_ensemble_price") and model_variants.base("scaled_ensemble_price") == "jump_lambda20"
    assert model_variants.labels_path("scaled_ensemble_price") == (
        model_variants.PHASE_R_ROOT / "price_labels" / "scaled_ensemble_price" / "labels" / "labels_monthly.csv")
    assert not model_variants.scaled("scaled_ensemble_atleast1") and model_variants.threshold(model_variants.ALL_THREE) == 3


def test_phase_r_label_sets_need_the_current_design(monkeypatch):
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.PRE_DESIGN)
    with pytest.raises(ValueError):
        model_variants.design("jump_lambda20_price")


def test_a_case_moves_only_its_variants_phase_6_to_8_outputs(monkeypatch):
    monkeypatch.setenv(model_variants.CASE_ENV, "")
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    stored = model_variants.subdir("tables", "jump_lambda20")
    assert stored == model_variants.VARIANTS_ROOT / "jump_lambda20" / "tables"
    assert model_variants.bootstrap_seed() is None and model_variants.block_length() is None and model_variants.tilt_setting() is None
    model_variants.use_case("block12")
    assert model_variants.subdir("tables", "jump_lambda20") == model_variants.PHASE_R_ROOT / "bootstrap" / "block12" / \
        "jump_lambda20" / "tables"
    assert model_variants.subdir("labels", "scaled_ensemble") == model_variants.VARIANTS_ROOT / "scaled_ensemble" / "labels"
    assert model_variants.subdir("tables", "hmm_returns") == model_variants.VARIANTS_ROOT / "hmm_returns" / "tables"
    assert model_variants.block_length() == 12 and volatility_control.root_dir() == model_variants.PHASE_R_ROOT / "bootstrap" / \
        "block12" / "strategy_d"
    assert placebo_reorderings.bootstrap_variants() == ()

    assert volatility_control.labels_path() == volatility_control.ROOT_DIR / "labels" / "labels_monthly.csv"
    model_variants.use_case("design_tests")
    assert model_variants.design("jump_lambda20_cash") == model_variants.CURRENT_DESIGN
    assert model_variants.subdir("simulation", "jump_lambda20_cash") == model_variants.PHASE_R_ROOT / "design_tests" / \
        "jump_lambda20_cash" / "simulation"
    assert model_variants.base_dir("tables", "jump_lambda20_cash") == stored
    assert model_variants.labels_path("jump_lambda20_cash") == model_variants.VARIANTS_ROOT / "jump_lambda20" / "labels" / \
        "labels_monthly.csv"
    assert volatility_control.root_dir() == volatility_control.ROOT_DIR
    model_variants.use_case(None)
    assert model_variants.design("jump_lambda20_cash") == model_variants.PRE_DESIGN
    with pytest.raises(ValueError):
        model_variants.use_case("block36")


def test_the_case_sets_the_bootstrap_seed_and_block_length(monkeypatch):
    monkeypatch.setenv(model_variants.CASE_ENV, "")
    monkeypatch.setenv(model_variants.VARIANT_ENV, "jump_lambda20")
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    base = simulate_strategies.setup(3)
    np.testing.assert_array_equal(base["indices"], bootstrap.sample_month_indices(311, 3, seed=simulate_strategies.SEED))
    model_variants.use_case("block24")
    blocks = simulate_strategies.setup(3)["indices"]
    np.testing.assert_array_equal(blocks, bootstrap.sample_month_indices(311, 3, block_length=24,
                                                                         seed=simulate_strategies.SEED))
    model_variants.use_case("seed2")
    np.testing.assert_array_equal(simulate_strategies.setup(3)["indices"],
                                  bootstrap.sample_month_indices(311, 3, seed=model_variants.SECOND_SEED))


def test_batch7_label_sets_and_cases_of_the_final_models(monkeypatch):

    assert model_variants.ALL_THREE_STABILITY == tuple(f"consensus_3_{s}" for s in ("rolling30y", "frozen"))
    for name in model_variants.ALL_THREE_STABILITY:
        assert model_variants.threshold(name) == 3 and not model_variants.scaled(name)
        assert model_variants.labels_path(name) == model_variants.PHASE_R_ROOT / "ensemble_all3" / name / "labels" / "labels_monthly.csv"
    assert model_variants.label_spec("consensus_3_frozen") == (
        "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)[frozen]>=3")

    assert model_variants.label_spec("consensus_5_frozen") == (
        "ensemble(jump_lambda5,jump_lambda10,jump_lambda20,jump_lambda35,jump_lambda50)[frozen]>=5")
    assert model_variants.label_spec("consensus_2_price") == "ensemble(jump_lambda5,jump_lambda50)[price]>=2"
    assert model_variants.labels_path("consensus_5_rolling30y") == (
        model_variants.PHASE_R_ROOT / "consensus_versions" / "consensus_5_rolling30y" / "labels" / "labels_monthly.csv")
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    for case in (*model_variants.STABILITY_CASES, *model_variants.RISK_CASES):
        assert model_variants.CASES[case].variants == model_variants.FINAL_MODELS
    assert [c for c in model_variants.CASES if model_variants.CASES[c].bootstrap_placebo] == ["seed2"]
    model_variants.use_case("block60")

    assert model_variants.subdir("tables", model_variants.ALL_THREE) == model_variants.PHASE_R_ROOT / "bootstrap" / "block60" /         "consensus_3" / "tables"
    assert model_variants.labels_path(model_variants.ALL_THREE) == model_variants.VARIANTS_ROOT / model_variants.ALL_THREE / "labels" /         "labels_monthly.csv"
    assert model_variants.subdir("tables", model_variants.ALL_FIVE) == model_variants.PHASE_R_ROOT / "bootstrap" / "block60" /         model_variants.ALL_FIVE / "tables"
    assert model_variants.subdir("tables", "jump_lambda5") == model_variants.VARIANTS_ROOT / "jump_lambda5" / "tables"
    assert volatility_control.root_dir() == model_variants.PHASE_R_ROOT / "bootstrap" / "block60" / "strategy_d"
    assert placebo_reorderings.bootstrap_variants() == ()


def test_derisked_spells():
    np.testing.assert_array_equal(robustness_runs.derisked_spells(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1])), [2, 1, 3])


def test_the_scaled_validation_score_equals_the_binary_one_on_a_binary_share():
    series = selection_by_validation_period.monthly_series()
    months = pd.date_range("1989-10-01", "2000-09-01", freq="MS")
    labels = pd.Series((np.arange(len(months)) // 7) % 2, index=months)
    binary = selection_by_validation_period.switching_returns(labels, series)
    scaled = robustness_runs.scaled_switching_returns(labels.astype(float), series)
    np.testing.assert_allclose(scaled["r"], binary["r"], rtol=0, atol=1e-15)
    assert (scaled["switch"] == binary["switch"]).all()


def test_the_scaled_tilt_of_five_members_moves_in_fifths_of_the_band():
    from src import portfolio
    states = portfolio.scaled_states([0, 0.2, 0.4, 0.6, 0.8, 1.0, np.nan])
    np.testing.assert_allclose(portfolio.STATE_SIGN[states], [1, 0.6, 0.2, -0.2, -0.6, -1, 0])
    thirds = portfolio.scaled_states([0, 1 / 3, 2 / 3, 1])
    assert list(thirds) == list(portfolio.SCALED_STATES)
    with pytest.raises(ValueError):
        portfolio.scaled_states([0.25])
    glidepath = __import__("src.data", fromlist=["data"]).load_model_glidepath()
    table = portfolio.tilt_state_weights(glidepath, np.array([25, 66]), 0.05)
    for state in portfolio.SCALED_STATES_FIFTHS:
        for i, age in enumerate((25, 66)):
            expected = portfolio.tilted_weights(glidepath.loc[age], portfolio.STATE_SIGN[state] * 0.05)
            np.testing.assert_array_equal(table["weights"][i, state], expected.to_numpy())


def test_batch3_variants_and_windows():
    assert model_variants.members(model_variants.WIDE_ENSEMBLE) == model_variants.WIDE_ENSEMBLE_MEMBERS
    assert robustness_runs.fit_window("jump_lambda20_rolling30y") == "rolling_30y"
    assert robustness_runs.fit_window("jump_lambda20_frozen") == "frozen"
    assert robustness_runs.fit_window("jump_lambda35") == "expanding"
    assert model_variants.members("scaled_ensemble_frozen") == tuple(f"jump_lambda{lam:g}_frozen"
                                                               for lam in model_variants.MEMBER_LAMBDAS)


@pytest.mark.parametrize("risk", ["risk_a", "risk_b"])
def test_the_risk_bucket_tilt_moves_the_buckets_pro_rata_and_is_capped_by_them(risk):
    from src import data, portfolio
    glidepath = data.load_model_glidepath()
    for age in (25, 52, 66):
        b = glidepath.loc[age]
        assert portfolio.tilted_weights(b, 0.0, risk=risk).equals(b)
        up, down = portfolio.tilt_limits(b, risk)
        for delta in (0.02, -0.02, up, -down):
            w = portfolio.tilted_weights(b, delta, risk=risk)
            assert abs(w.sum() - b.sum()) < 1e-15
            others = [c for c in b.index if c not in portfolio.RISK_TICKERS + portfolio.SAFE_TICKERS]
            assert w[others].equals(b[others])
            assert (w >= -1e-15)[list(portfolio.RISK_TICKERS + portfolio.SAFE_TICKERS)].all()
            ratio = w[list(portfolio.RISK_TICKERS)] / b[list(portfolio.RISK_TICKERS)]
            assert np.allclose(ratio, ratio.iloc[0], rtol=0, atol=1e-12)
            equity = (w - b)[list(portfolio.EQUITY_TICKERS)].sum()
            moved = (w - b)[list(portfolio.RISK_TICKERS)].sum()
            assert np.isclose(moved if risk == "risk_a" else equity, delta, rtol=0, atol=1e-12)
        assert portfolio.achievable_delta(b, up + 0.01, risk) == up


    young = glidepath.loc[25]
    assert portfolio.achievable_delta(young, 0.05 if risk == "risk_b" else 0.06, risk) < (0.05 if risk == "risk_b" else 0.06)
    assert portfolio.achievable_delta(young, 0.05) == 0.05


def test_the_risk_bucket_cases_set_the_tilt(monkeypatch):
    from src import portfolio
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    monkeypatch.setenv(model_variants.CASE_ENV, "")
    assert portfolio.risk_tilt() is None
    model_variants.use_case("risk_b")
    assert portfolio.risk_tilt() == "risk_b"
    assert model_variants.subdir("simulation", "scaled_ensemble") == model_variants.PHASE_R_ROOT / "risk_bucket" / "b" / \
        "scaled_ensemble" / "simulation"


def test_the_ensemble_destinations_act_on_the_sign_of_the_net_tilt():
    from src import portfolio
    shares = np.array([0, 1 / 3, 2 / 3, 1, np.nan])
    bonds = portfolio.strategy_c_states(shares, scaled=True)
    cash = portfolio.strategy_c_states(shares, "cash", scaled=True)
    assert list(cash) == [portfolio.TILT_UP, portfolio.TILT_UP_THIRD, portfolio.TILT_DOWN_THIRD_CASH,
                          portfolio.TILT_DOWN_CASH, portfolio.NO_TILT]
    np.testing.assert_array_equal(portfolio.STATE_SIGN[cash], portfolio.STATE_SIGN[bonds])
    signal = portfolio.strategy_c_states(shares, "bond_signal", bond_signals=[1, 1, 0, 1, 1], scaled=True)
    assert list(signal) == [portfolio.TILT_UP_GOVT_FIRST, portfolio.TILT_UP_THIRD, portfolio.TILT_DOWN_THIRD,
                            portfolio.TILT_DOWN_CASH, portfolio.NO_TILT]
    infl = portfolio.strategy_c_states(shares, "inflation_3pct", inflation_signals=[1, 1, 1, 0, 1], scaled=True)
    assert list(infl) == [portfolio.TILT_UP, portfolio.TILT_UP_THIRD, portfolio.TILT_DOWN_THIRD_CASH,
                          portfolio.TILT_DOWN, portfolio.NO_TILT]
    e2 = pd.Series([0.6], index=[50])
    table = portfolio.private_state_weights(e2, np.array([50]), cash=True, thirds=True)
    np.testing.assert_allclose(table["weights"][0, portfolio.TILT_DOWN_THIRD_CASH], [0.6 - 1 / 3, 0, 1 - 0.6 + 1 / 3])


def test_the_re_entry_rules_on_a_share_are_the_member_rules_for_nested_members():
    from src import portfolio
    rng = np.random.default_rng(0)
    for rule in (portfolio.reentry_signals, portfolio.trend_stress_signals):
        for _ in range(20):

            m1 = (rng.random(60) < 0.5).astype(float)
            m2 = m1 * (rng.random(60) < 0.7)
            m3 = m2 * (rng.random(60) < 0.7)
            positive = (rng.random(60) < 0.5).astype(float)
            share = (m1 + m2 + m3) / 3
            members = np.mean([rule(m, positive) for m in (m1, m2, m3)], axis=0)
            np.testing.assert_allclose(portfolio.unit_rule(share, positive, rule), members, atol=1e-12)

            stacked = portfolio.unit_rule(np.vstack([share, share[::-1]]), positive, rule)
            np.testing.assert_allclose(stacked[0], members, atol=1e-12)
    assert model_variants.labels_path("scaled_ensemble_cash") == model_variants.labels_path("scaled_ensemble")
    assert model_variants.label_spec("scaled_ensemble_bondsignal").endswith("+jump_bond_d")
