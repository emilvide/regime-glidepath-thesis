import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src import portfolio, regime, simulate_strategies, simulate_two_asset, model_variants

ROOT = model_variants.RESULTS_ROOT / "variants"
SENSITIVITY_1963 = model_variants.RESULTS_ROOT / "sensitivity" / "training_1963"


def test_the_grid_of_fixed_lambdas_the_hmms_and_shu():
    expected = {
        "jump_lambda5": ("jump_returns_only_d", 5.0), "jump_lambda10": ("jump_returns_only_d", 10.0),
        "jump_lambda20": ("jump_returns_only_d", 20.0), "jump_lambda35": ("jump_returns_only_d", 35.0),
        "jump_lambda50": ("jump_returns_only_d", 50.0), "jump_macro_lambda5": ("jump_long_macro_d", 5.0),
        "jump_macro_lambda10": ("jump_long_macro_d", 10.0), "jump_macro_lambda20": ("jump_long_macro_d", 20.0),
        "jump_macro_lambda35": ("jump_long_macro_d", 35.0), "jump_macro_lambda50": ("jump_long_macro_d", 50.0),
        "hmm_returns": ("hmm_returns_only_d", None), "hmm_macro": ("hmm_long_macro_d", None),
    }
    assert {n: (model_variants.spec(n), model_variants.jump_penalty(n)) for n in model_variants.REGIME_VARIANTS} == expected
    derived = [f"{b}_{s}" for b in ("jump_lambda20", "hmm_returns", "shu") for s in ("cash", "bondsignal")]
    part3 = ["jump_lambda20_reentry1m", "jump_lambda20_reentry3m", "scaled_ensemble",
             "jump_lambda20_inflation3pct", "jump_lambda20_inflationrising"]
    followups = ["jump_lambda20_trendstress1m", "jump_lambda20_trendstress3m"]
    shu_versions = ["shu_val3", "shu_val5", "shu_val12", "shu_1se"]
    assert list(model_variants.VARIANTS) == [*expected, "shu", *derived, *part3, *followups, *shu_versions,
                                      "macro_scaled_ensemble_3", "consensus_3", "consensus_5", "consensus_2",
                                      "macro_scaled_ensemble", "macro_consensus_5"]
    assert list(model_variants.SHU_VALIDATION_VARIANTS) == shu_versions
    assert all(model_variants.standalone(n) and model_variants.label_spec(n) == n and np.isnan(model_variants.lam(n)) for n in shu_versions)
    assert list(model_variants.DERIVED_VARIANTS) == derived
    assert list(model_variants.PART3_VARIANTS) == part3
    assert list(model_variants.PART3_FOLLOWUP_VARIANTS) == followups

    assert model_variants.ENSEMBLE == "scaled_ensemble" and model_variants.members("scaled_ensemble") == (
        "jump_lambda5", "jump_lambda10", "jump_lambda20", "jump_lambda35", "jump_lambda50")
    assert model_variants.MACRO_ENSEMBLE == "macro_scaled_ensemble_3" and model_variants.members("macro_scaled_ensemble_3") == (
        "jump_macro_lambda5", "jump_macro_lambda20", "jump_macro_lambda50")
    assert model_variants.base("macro_scaled_ensemble_3") == "jump_macro_lambda20" and model_variants.scaled("macro_scaled_ensemble_3")
    assert model_variants.label_spec("macro_scaled_ensemble_3") == "ensemble(jump_macro_lambda5,jump_macro_lambda20,jump_macro_lambda50)"
    assert list(model_variants.TRAINING_START_VARIANTS) == [*expected, "scaled_ensemble", "macro_scaled_ensemble_3",
                                                     *model_variants.THRESHOLD_ENSEMBLES, "macro_scaled_ensemble",
                                                     "macro_consensus_5"]

    five = tuple(f"jump_macro_lambda{lam}" for lam in (5, 10, 20, 35, 50))
    assert model_variants.members("macro_scaled_ensemble") == five and model_variants.base("macro_scaled_ensemble") == "jump_macro_lambda20"
    assert (model_variants.threshold("macro_consensus_5"), model_variants.counted("macro_consensus_5")) == (5, five)
    assert not model_variants.scaled("macro_consensus_5") and model_variants.original_rule("macro_consensus_5")
    assert model_variants.label_spec("macro_consensus_5") == "ensemble(" + ",".join(five) + ")>=5"
    assert model_variants.tagged_names("macro_scaled_ensemble_3") == ("macro_scaled_ensemble_3", "macro_ensemble")
    assert model_variants.tagged_names("macro_scaled_ensemble") == ("macro_scaled_ensemble",)
    assert model_variants.renamed("macro_ensemble") == "macro_scaled_ensemble_3" and model_variants.former("macro_scaled_ensemble_3") == (
        "macro_ensemble")
    assert model_variants.renamed("macro_ensemble_all3") == "macro_ensemble_all3"
    assert model_variants.display_name("macro_consensus_5") == "Macro Consensus"
    assert model_variants.display_name("macro_consensus_5", full=True) == "Macro Consensus (λ 5, 10, 20, 35, 50)"
    assert model_variants.display_name("consensus_5", full=True) == "Consensus (λ 5, 10, 20, 35, 50)"
    assert model_variants.display_name("consensus_3", full=True) == model_variants.display_name("consensus_3")
    assert list(model_variants.FIXED_VARIANTS) == []
    assert list(model_variants.DESIGN_TEST_VARIANTS) == [*derived, *(p for p in part3 if p != "scaled_ensemble"), *followups]
    assert model_variants.standalone("shu") and model_variants.label_spec("shu") == "shu"
    with pytest.raises(ValueError):
        model_variants.spec("shu")
    assert np.isnan(model_variants.lam("hmm_returns")) and np.isnan(model_variants.lam("shu")) and model_variants.lam("jump_macro_lambda20") == 20


def test_default_and_use_set_the_active_variant(monkeypatch):
    monkeypatch.delenv(model_variants.VARIANT_ENV, raising=False)
    monkeypatch.delenv(model_variants.TRAINING_START_ENV, raising=False)
    assert model_variants.current() == model_variants.DEFAULT == "jump_lambda5"
    assert model_variants.results_dir() == ROOT / "jump_lambda5"
    model_variants.use("jump_macro_lambda20")
    assert model_variants.current() == "jump_macro_lambda20"
    assert regime.output_dir() == ROOT / "jump_macro_lambda20"
    assert portfolio.preferred_labels() == ROOT / "jump_macro_lambda20" / "labels" / "labels_monthly.csv"
    assert simulate_strategies.output_paths()[0] == ROOT / "jump_macro_lambda20" / "simulation" / "runs.parquet"
    assert simulate_strategies.output_paths(0.0)[1] == ROOT / "jump_macro_lambda20" / "simulation" / "sample_paths_wage0.parquet"
    assert simulate_two_asset.output_path(0.0) == ROOT / "jump_macro_lambda20" / "simulation" / "runs_private_wage0.parquet"
    for name in model_variants.VARIANTS:
        own = name if model_variants.scaled(name) else model_variants.base(name)
        assert model_variants.labels_path(name) == ROOT / own / "labels" / "labels_monthly.csv"
    assert model_variants.subdir("tables", "hmm_macro") == ROOT / "hmm_macro" / "tables"
    with pytest.raises(ValueError):
        model_variants.subdir("figurer")
    with pytest.raises(ValueError):
        regime.output_dir("shu")


@pytest.mark.parametrize("name", model_variants.DERIVED_VARIANTS)
def test_derived_variants_of_the_2022_fix_use_their_base_labels(name):
    base = model_variants.base(name)
    assert name.startswith(f"{base}_") and base in model_variants.DERIVED_BASES and model_variants.base(base) == base
    assert model_variants.lam(name) == model_variants.lam(base) or (np.isnan(model_variants.lam(name)) and np.isnan(model_variants.lam(base)))
    assert model_variants.standalone(name) == model_variants.standalone(base)
    assert model_variants.results_dir(name) == ROOT / name
    if name.endswith("_cash"):
        assert model_variants.destination(name) == "cash" and model_variants.label_spec(name) == model_variants.label_spec(base)
        assert model_variants.bond_labels_path(name) is None
    else:
        assert model_variants.destination(name) == "bond_signal"
        assert model_variants.label_spec(name) == f"{model_variants.label_spec(base)}+{model_variants.BOND_SPEC}"
        assert model_variants.bond_labels_path(name) == (model_variants.BOND_MODEL_ROOT / "lambda20" / "labels" /
                                                  "labels_monthly.csv")
    assert name not in model_variants.REGIME_VARIANTS and model_variants.destination(base) == "bonds"


@pytest.mark.parametrize("bad", ["spell4", "macro_comparison", "jump_lambda7", "x", ""])
def test_unknown_variants_are_rejected(bad):
    with pytest.raises(ValueError):
        model_variants.use(bad)


def test_cli_flag_sets_the_variant_and_returns_the_rest(monkeypatch):
    monkeypatch.delenv(model_variants.VARIANT_ENV, raising=False)
    monkeypatch.delenv(model_variants.TRAINING_START_ENV, raising=False)
    assert model_variants.parse_cli(["--reuse"]) == ["--reuse"]
    assert model_variants.current() == model_variants.DEFAULT
    assert model_variants.parse_cli(["x", "--variant", "hmm_macro", "--no-figures"]) == ["x", "--no-figures"]
    assert model_variants.current() == "hmm_macro"
    assert model_variants.training_start_setting() == "1970-01"
    assert model_variants.parse_cli(["--training-start", "1963-01"]) == []
    assert model_variants.training_start_setting() == "1963-01"


def test_the_training_start_setting_and_its_folders(monkeypatch):


    monkeypatch.delenv(model_variants.TRAINING_START_ENV, raising=False)
    assert model_variants.training_start_setting() == model_variants.DEFAULT_TRAINING_START == "1970-01"
    assert model_variants.DESIGN_TEST_TRAINING_START == "1970-01" and model_variants.SENSITIVITY_TRAINING_START == "1963-01"
    for name in model_variants.VARIANTS:
        expected = ("1970-01" if name in model_variants.TRAINING_START_VARIANTS + model_variants.DESIGN_TEST_VARIANTS
                    + model_variants.FIXED_VARIANTS else None)
        assert model_variants.training_start(name) == expected, name
        assert model_variants.results_dir(name) == ROOT / name
    model_variants.use_training_start("1963-01")
    for name in model_variants.VARIANTS:
        if name in model_variants.TRAINING_START_VARIANTS:
            assert model_variants.training_start(name) == "1963-01"
            assert model_variants.results_dir(name) == SENSITIVITY_1963 / name
        else:
            assert model_variants.results_dir(name) == ROOT / name
    assert model_variants.labels_path("scaled_ensemble") == SENSITIVITY_1963 / "scaled_ensemble" / "labels" / "labels_monthly.csv"
    assert model_variants.labels_path("jump_lambda20_cash") == ROOT / "jump_lambda20" / "labels" / "labels_monthly.csv"
    assert model_variants.results_dir("hmm_returns", "1970-01") == ROOT / "hmm_returns"
    assert model_variants.sensitivity_dir("1975-01") == model_variants.SENSITIVITY_ROOT / "training_1975"


def test_tag_puts_the_variant_first_and_check_tagged_matches_it():
    table = pd.DataFrame({"strategy": ["A", "C"], "value": [1.0, 2.0]})
    tagged = model_variants.tag(table, name="jump_macro_lambda20")
    assert list(tagged.columns) == ["variant", "lambda", "label_spec", "strategy", "value"]
    assert (tagged["variant"] == "jump_macro_lambda20").all() and (tagged["lambda"] == 20.0).all()
    assert (tagged["label_spec"] == "jump_long_macro_d").all()
    model_variants.check_tagged(tagged, "t", name="jump_macro_lambda20")
    for other in ("jump_macro_lambda5", "jump_lambda20", "shu"):
        with pytest.raises(ValueError):
            model_variants.check_tagged(tagged, "t", name=other)
    with pytest.raises(ValueError):
        model_variants.check_tagged(table, "t", name="jump_macro_lambda20")
    with pytest.raises(ValueError):
        model_variants.tag(tagged, name="jump_macro_lambda20")
    hmm = model_variants.tag(table, name="hmm_returns")
    assert hmm["lambda"].isna().all() and (hmm["label_spec"] == "hmm_returns_only_d").all()
    shu = model_variants.tag(table, name="shu")
    assert shu["lambda"].isna().all() and (shu["label_spec"] == "shu").all()
    model_variants.check_tagged(shu, "t", name="shu")


def test_the_3_of_3_label_is_a_variant_with_its_phase_r_name_in_its_stored_outputs():
    name = model_variants.ALL_THREE
    assert name == "consensus_3" and name in model_variants.VARIANTS and not model_variants.phase_r(name)
    assert model_variants.ALL_THREE_FORMER not in model_variants.PHASE_R_VARIANTS
    assert model_variants.threshold(name) == 3 and model_variants.counted(name) == model_variants.THREE_MEMBERS
    assert not model_variants.scaled(name) and model_variants.original_rule(name) and "all three" in model_variants.rule(name)
    assert model_variants.label_spec(name) == "ensemble(jump_lambda5,jump_lambda20,jump_lambda50)>=3"
    assert name not in model_variants.REGIME_VARIANTS

    assert name in model_variants.TRAINING_START_VARIANTS and name in model_variants.DESIGN_VARIANTS
    assert (model_variants.threshold(model_variants.ALL_FIVE), model_variants.counted(model_variants.ALL_FIVE)) == (5, model_variants.FIVE_MEMBERS)
    assert (model_variants.threshold(model_variants.BOTH_5_50), model_variants.counted(model_variants.BOTH_5_50)) == (
        2, ("jump_lambda5", "jump_lambda50"))
    assert model_variants.MAIN_MODEL == model_variants.ALL_FIVE and model_variants.FINAL_MODELS == (
        model_variants.ALL_FIVE, model_variants.ALL_THREE, model_variants.BOTH_5_50, model_variants.ENSEMBLE, "jump_lambda20")
    assert model_variants.results_dir(name) == ROOT / name
    assert model_variants.labels_path(name) == ROOT / name / "labels" / "labels_monthly.csv"
    for design_test in model_variants.ALL_THREE_DESIGN_TESTS:
        assert model_variants.labels_path(design_test) == model_variants.labels_path(name)
    stored = model_variants.tag(pd.DataFrame({"x": [1]}), name).assign(variant="returns_ensemble_atleast3")
    model_variants.check_tagged(stored, "t", name=name)
    old = model_variants.tag(pd.DataFrame({"x": [1]}), name).assign(
        variant="returns_ensemble_all3", label_spec="ensemble(returns_lambda5,returns_lambda20,returns_lambda50)>=3")
    model_variants.check_tagged(old, "t", name=name)
    model_variants.check_tagged(model_variants.tag(pd.DataFrame({"x": [1]}), name), "t", name=name)
    with pytest.raises(ValueError):
        model_variants.check_tagged(stored, "t", name="scaled_ensemble")
    assert model_variants.tagged_names("scaled_ensemble") == ("scaled_ensemble", "returns_ensemble")
    assert model_variants.tagged_names(name) == (name, "returns_ensemble_all3", "returns_ensemble_atleast3")
    assert model_variants.tagged_names("hmm_returns") == ("hmm_returns",)


@pytest.fixture(autouse=True)
def _restore_variant(monkeypatch):
    monkeypatch.setenv(model_variants.VARIANT_ENV, model_variants.current())
    monkeypatch.setenv(model_variants.TRAINING_START_ENV, model_variants.training_start_setting())
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.design_setting())


def test_the_design_is_current_for_the_rerun_variants_at_1970_only(monkeypatch):
    monkeypatch.delenv(model_variants.DESIGN_ENV, raising=False)
    assert model_variants.design_setting() == model_variants.CURRENT_DESIGN
    assert set(model_variants.DESIGN_VARIANTS) == {*model_variants.TRAINING_START_VARIANTS, "shu", *model_variants.SHU_VALIDATION_VARIANTS}
    for name in model_variants.VARIANTS:
        expected = (model_variants.CURRENT_DESIGN if name in model_variants.DESIGN_VARIANTS + model_variants.FIXED_VARIANTS
                    else model_variants.PRE_DESIGN)
        assert model_variants.design(name, model_variants.DEFAULT_TRAINING_START) == expected, name
    for name in model_variants.TRAINING_START_VARIANTS:
        assert model_variants.design(name, model_variants.SENSITIVITY_TRAINING_START) == model_variants.PRE_DESIGN
    with pytest.raises(ValueError):
        model_variants.use_design("credit_first")


def test_the_old_design_of_the_rerun_variants_is_in_the_copy(monkeypatch):
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CURRENT_DESIGN)
    assert model_variants.results_dir("jump_lambda20") == model_variants.VARIANTS_ROOT / "jump_lambda20"
    assert model_variants.results_dir("jump_lambda20", design=model_variants.PRE_DESIGN) == model_variants.PRE_DESIGN_DIR / "jump_lambda20"

    for design in model_variants.DESIGNS:
        assert model_variants.results_dir("jump_lambda20_cash", design=design) == model_variants.VARIANTS_ROOT / "jump_lambda20_cash"
    assert model_variants.base_dir("labels", "jump_lambda20_cash") == model_variants.VARIANTS_ROOT / "jump_lambda20" / "labels"
    assert model_variants.base_dir("tables", "jump_lambda20_cash") == model_variants.PRE_DESIGN_DIR / "jump_lambda20" / "tables"
    assert model_variants.results_dir("shu_val3") == model_variants.VARIANTS_ROOT / "shu_val3"

    assert model_variants.results_dir("hmm_returns", "1963-01") == model_variants.sensitivity_dir("1963-01") / "hmm_returns"
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.PRE_DESIGN)
    assert model_variants.design("jump_lambda20") == model_variants.PRE_DESIGN
    assert model_variants.results_dir("shu") == model_variants.PRE_DESIGN_DIR / "shu"


def test_the_carry_hedged_sensitivity_shares_the_regime_fits(monkeypatch):
    monkeypatch.setenv(model_variants.DESIGN_ENV, model_variants.CARRY_DESIGN)
    assert model_variants.design("jump_lambda20") == model_variants.CARRY_DESIGN
    assert model_variants.design("jump_lambda20_cash") == model_variants.PRE_DESIGN
    assert model_variants.results_dir("shu") == model_variants.CARRY_DESIGN_DIR / "shu"
    assert model_variants.subdir("simulation", "scaled_ensemble") == model_variants.CARRY_DESIGN_DIR / "scaled_ensemble" / "simulation"
    for kind in (*model_variants.REGIME_KINDS, "figures"):
        assert model_variants.subdir(kind, "scaled_ensemble") == model_variants.VARIANTS_ROOT / "scaled_ensemble" / kind
    assert model_variants.labels_path("jump_lambda20") == model_variants.VARIANTS_ROOT / "jump_lambda20" / "labels" / "labels_monthly.csv"
    assert model_variants.results_dir("jump_lambda20_cash") == model_variants.VARIANTS_ROOT / "jump_lambda20_cash"
    assert model_variants.results_dir("hmm_returns", "1963-01") == model_variants.sensitivity_dir("1963-01") / "hmm_returns"


@pytest.mark.parametrize("start", ["1963-01", "1970-01"])
@pytest.mark.parametrize("name", model_variants.REGIME_VARIANTS)
def test_every_fit_summary_states_its_variant_lambda_and_persistence(name, start):
    path = model_variants.subdir("model", name, start) / "fit_summary.json"
    if not path.exists():
        pytest.skip(f"{path.parent.parent} has not been run")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["variant"] == name and summary["spec"]["name"] == model_variants.spec(name)
    assert summary["spec"]["training_start"] == start
    assert summary["lambda"] == model_variants.jump_penalty(name)
    assert "lambda_selection" not in summary and "min_spell_months" not in summary
    for period in ("training", "analysis"):
        assert summary["properties"][period]["mean_spell_months"] > 0


@pytest.mark.parametrize("name, start, design", [(n, None, None) for n in model_variants.VARIANTS]
                         + [(n, "1963-01", model_variants.CURRENT_DESIGN) for n in model_variants.TRAINING_START_VARIANTS]


                         + [(n, "1963-01", model_variants.PRE_DESIGN) for n in model_variants.TRAINING_START_VARIANTS
                            if n not in (model_variants.ENSEMBLE, *model_variants.THRESHOLD_ENSEMBLES, "jump_lambda10",
                                         "jump_lambda35", "jump_macro_lambda10", "jump_macro_lambda35",
                                         *model_variants.MACRO_FINAL_MODELS)])
def test_every_stored_table_states_its_variant(name, start, design, monkeypatch):
    if design is not None:
        monkeypatch.setenv(model_variants.SENSITIVITY_DESIGN_ENV, design)
    tables = [path for kind in ("tables", "placebo", "diagnostics")
              for path in sorted(model_variants.subdir(kind, name, start).glob("*.csv"))]
    tables += sorted(model_variants.subdir("simulation", name, start).glob("*.parquet"))
    own = {"replication.csv", "fixed_lambda.csv"}
    tables = [t for t in tables if t.name not in own]
    if not tables:
        pytest.skip(f"results/variants/{name}/ has no tables yet")
    for path in tables:
        if path.suffix == ".parquet":
            table = pd.read_parquet(path, columns=[c for c in ("variant", "lambda", "label_spec")
                                                   if c in pq.read_schema(path).names])
        else:
            table = pd.read_csv(path, comment="#")
        model_variants.check_tagged(table, path.name, name=name)
        np.testing.assert_array_equal(table["lambda"].to_numpy(dtype=float), model_variants.lam(name), err_msg=path.name)
