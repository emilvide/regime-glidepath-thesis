import os

import pytest

from src import placebo_reorderings, model_variants
from src.diagnostics import robustness_runs, robustness_runs_consensus3


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    for env in robustness_runs.ENV:
        monkeypatch.setenv(env, os.environ.get(env, ""))


def test_the_price_based_3_of_3_label_set():
    name = model_variants.ALL_THREE_PRICE
    assert name == "consensus_3_price" and model_variants.phase_r(name)
    assert model_variants.threshold(name) == 3 and not model_variants.scaled(name) and model_variants.base(name) == name
    assert model_variants.counted(name) == model_variants.THREE_MEMBERS
    assert model_variants.label_spec(name) == "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)[price]>=3"
    assert model_variants.results_dir(name) == model_variants.PHASE_R_ROOT / "ensemble_all3_battery" / name
    assert model_variants.labels_path(name) == model_variants.results_dir(name) / "labels" / "labels_monthly.csv"
    assert model_variants.design(name) == model_variants.CURRENT_DESIGN and name not in placebo_reorderings.bootstrap_variants()


def test_the_existing_threshold_label_specs_are_unchanged():
    assert model_variants.label_spec(model_variants.ALL_THREE) == "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)>=3"
    assert model_variants.label_spec("scaled_ensemble_atleast1") == (
        "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)>=1")
    assert model_variants.label_spec("consensus_3_rolling30y") == (
        "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)[rolling_30y]>=3")


def test_the_battery_compares_three_models_and_writes_into_phase_r():
    assert robustness_runs_consensus3.MODELS == ("consensus_3", "scaled_ensemble", "jump_lambda20")
    assert robustness_runs_consensus3.table_path(1, "summary") == model_variants.PHASE_R_ROOT / "tables" / "all3_batch1_summary.csv"
    assert robustness_runs_consensus3.hashes_path(2).parent == model_variants.PHASE_R_ROOT / "gate"


def test_the_compositions_count_their_own_members():
    narrow, narrow2, wide = model_variants.ALL_THREE_COMPOSITIONS
    assert model_variants.counted(narrow) == model_variants.counted(narrow2) == ("jump_lambda10", "jump_lambda20",
                                                                    "jump_lambda35")
    assert (model_variants.threshold(narrow), model_variants.threshold(narrow2), model_variants.threshold(wide)) == (3, 2, 5)
    assert model_variants.counted(wide) == model_variants.WIDE_ENSEMBLE_MEMBERS
    assert model_variants.label_spec(narrow) == "ensemble(jump_lambda10,jump_lambda20,jump_lambda35)>=3"
    for name in model_variants.ALL_THREE_COMPOSITIONS:
        assert not model_variants.scaled(name) and model_variants.results_dir(name).parent.name == "ensemble_all3_battery"


def test_counting_the_members_reproduces_the_stored_3_of_3_label():
    import pandas as pd
    stored = pd.read_csv(model_variants.labels_path(model_variants.ALL_THREE), index_col="Date", parse_dates=True)
    count = sum(robustness_runs_consensus3.member_labels(m) for m in model_variants.THREE_MEMBERS)
    assert count.equals(stored["members_stressed"].astype(int))
    narrow = robustness_runs_consensus3.count_labels("scaled_ensemble_narrow_atleast3")
    assert (narrow["label"] == (narrow["members_stressed"] == 3)).all()
    assert narrow["members_stressed"].between(0, 3).all()


def test_the_risk_bucket_cases_of_the_3_of_3_label(monkeypatch):
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    for case in model_variants.RISK_CASES:
        assert model_variants.ALL_THREE in model_variants.CASES[case].variants
        model_variants.use_case(case)
        assert model_variants.subdir("tables", model_variants.ALL_THREE) == model_variants.PHASE_R_ROOT / model_variants.CASES[case].folder / \
            model_variants.ALL_THREE_FORMER / "tables"
        assert model_variants.labels_path(model_variants.ALL_THREE).parent.parent == model_variants.results_dir(model_variants.ALL_THREE)
        assert placebo_reorderings.bootstrap_variants() == ()
    model_variants.use_case(None)


def test_the_design_tests_of_the_3_of_3_label_read_its_labels():
    names = model_variants.ALL_THREE_DESIGN_TESTS
    assert [n.removeprefix("consensus_3_") for n in names] == [
        "cash", "bondsignal", "inflation3pct", "inflationrising", "reentry1m", "reentry3m", "trendstress1m",
        "trendstress3m"]
    for name in names:
        assert model_variants.labels_path(name) == model_variants.labels_path(model_variants.ALL_THREE)
        assert model_variants.threshold(name) == 3 and not model_variants.scaled(name)
    assert model_variants.label_spec("consensus_3_bondsignal").endswith(">=3+jump_bond_d")
    assert set(robustness_runs_consensus3.DESIGN_VERSIONS) == {"current", *robustness_runs.B5_IDEAS}


def test_the_3_of_3_label_of_the_checks_needs_every_member():
    import numpy as np
    import pandas as pd
    members = pd.DataFrame({"a": [1, 1, 0, np.nan], "b": [1, 0, 0, 1], "c": [1, 1, 1, 1]},
                           index=pd.date_range("1980-01-01", periods=4, freq="MS"))
    out = robustness_runs_consensus3.all_three(members)["all3"]
    assert out.iloc[:3].tolist() == [1, 0, 0] and np.isnan(out.iloc[3])


def test_stressed_spans_of_a_monthly_label():
    import pandas as pd
    labels = pd.Series([1, 1, 0, 1, 0, 0, 1], index=pd.date_range("2000-01-01", periods=7, freq="MS"))
    assert robustness_runs_consensus3.phase_r_spans(labels) == "2000-01 to 2000-02; 2000-04 to 2000-04; 2000-07 to 2000-07"


def test_the_macro_ensemble_at_3_of_3():
    base, early = model_variants.MACRO_ALL_THREE
    assert (base, early) == ("macro_consensus_3", "macro_consensus_3_training1963")
    for name in (base, early):
        assert model_variants.threshold(name) == 3 and not model_variants.scaled(name) and model_variants.phase_r(name)
        assert model_variants.counted(name) == model_variants.MACRO_ENSEMBLE_MEMBERS and model_variants.spec(name) == "jump_long_macro_d"
        assert model_variants.results_dir(name).parent.name == "macro_ensemble_all3"
    assert model_variants.label_spec(early) == "ensemble(jump_macro_lambda5,jump_macro_lambda20,jump_macro_lambda50)[training_1963]>=3"
