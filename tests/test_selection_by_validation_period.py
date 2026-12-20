from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import results_tables, regime, selection_by_validation_period as vs, model_variants


def _series(months):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"GDDUWI": rng.normal(0.01, 0.04, len(months)), "ust10": rng.normal(0.005, 0.02, len(months)),
                         "rf": np.full(len(months), 0.003)}, index=months)


@pytest.fixture
def months():
    return pd.date_range("1989-10-01", "2000-09-01", freq="MS")


def test_there_are_24_candidates():
    cands = vs.candidates()
    assert vs.GRID == regime.ORIGINAL_LAMBDA_GRID
    assert len(cands) == 2 * len(vs.GRID) + 2 == 24
    assert {lam for name, lam in cands if name.startswith("hmm")} == {None}


def test_validation_specs_differ_only_in_the_training_end():
    for name in vs.SPECS:
        spec = regime.load_spec(regime.SPECS_DIR / f"{name}.yaml", vs.TRAINING_START)
        assert vs.validation_spec(name) == replace(spec, training_end=vs.TRAINING_END)
        assert vs.TRAINING_START == "1970-01"
        assert spec.frequency == "daily"


def test_switching_strategy_uses_the_previous_label_and_charges_switches(months):
    series = _series(months)
    labels = pd.Series(0, index=months)
    labels.loc["1995-03-01":"1995-06-01"] = 1
    out = vs.switching_returns(labels, series)
    assert out.index[0] == pd.Timestamp("1990-01-01") and out.index[-1] == pd.Timestamp("2000-09-01")
    assert len(out) == 129
    stressed = out.index[out["stressed"]]
    assert stressed.min() == pd.Timestamp("1995-04-01") and stressed.max() == pd.Timestamp("1995-07-01")
    assert out.index[out["switch"]].tolist() == [pd.Timestamp("1995-04-01"), pd.Timestamp("1995-08-01")]
    s = series.loc[out.index]
    expected = np.where(out["stressed"], s["ust10"], s["GDDUWI"]) - vs.SWITCH_COST * out["switch"]
    np.testing.assert_allclose(out["r"], expected, rtol=0, atol=1e-15)


def test_a_switch_into_the_first_score_month_is_charged(months):
    labels = pd.Series(0, index=months)
    labels.loc["1989-12-01"] = 1
    out = vs.switching_returns(labels, _series(months))
    assert out["stressed"].iloc[0] and out["switch"].iloc[0] and out["switch"].iloc[1]


def test_switching_needs_labels_from_1989_11(months):
    labels = pd.Series(0, index=months[months >= "1989-12-01"])
    with pytest.raises(ValueError):
        vs.switching_returns(labels, _series(months))


def test_score_is_the_run_experiment_sharpe():
    r = pd.DataFrame({"r": [0.02, -0.01, 0.03, 0.0], "rf": [0.001] * 4, "stressed": [False, True, False, False],
                      "switch": [False, True, True, False]})
    out = vs.score(r)
    assert out["sharpe"] == pytest.approx(12 * (r["r"] - r["rf"]).mean() / (r["r"].std(ddof=1) * np.sqrt(12)))
    assert out["n_switches"] == 2 and out["share_stressed"] == 0.25


def test_monthly_series_cover_the_score_window():
    s = vs.monthly_series().loc[vs.SCORE_START:vs.DATA_END]
    assert len(s) == 129 and not s.isna().any().any()
    assert (s["rf"] > 0).all()

    annual = (1 + s["ust10"]).groupby(s.index.year).prod() - 1
    assert annual[1994] < -0.05 and annual[1995] > 0.2


def test_a_jump_model_needs_a_jump_penalty_and_an_hmm_takes_none():
    for name, lam in (("jump_returns_only_d", None), ("hmm_returns_only_d", 5.0)):
        spec = replace(regime.load_spec(regime.SPECS_DIR / f"{name}.yaml"), training_start="1985-01",
                       training_end="1994-09")
        features, equity = regime.load_inputs(spec)
        with pytest.raises(ValueError, match="jump_penalty"):
            regime.run_spec(spec, features.loc[:"1996-12-31"], equity.loc[:"1996-12-31"], n_init=1, jump_penalty=lam)


def test_output_file():
    if not vs.OUT.exists():
        pytest.skip("validation_selection.csv not produced yet (python -m src.selection_by_validation_period)")
    table = results_tables.read_table(vs.OUT)
    assert len(table) == len(vs.candidates())
    assert table["rank"].tolist() == list(range(1, len(table) + 1))
    assert table["sharpe"].is_monotonic_decreasing
    named = table["variant"].fillna("")

    jump_variants = [v for v in model_variants.REGIME_VARIANTS if model_variants.jump_penalty(v) in vs.GRID]
    assert sorted(named[named != ""]) == sorted([*jump_variants, "hmm_returns", "hmm_macro"])
    assert (table["fits_with_empty_state"] >= 0).all()
    labels = pd.read_csv(vs.LABELS_OUT, index_col="Date", parse_dates=True)
    assert labels.index[0] == pd.Timestamp("1989-10-01") and labels.index[-1] == pd.Timestamp("2000-09-01")
    assert labels.isin([0, 1]).all().all()
