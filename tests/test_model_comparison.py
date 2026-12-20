import numpy as np
import pytest

from src import results_tables, placebo_reorderings, shu_monthly_lambda, model_variants, model_comparison as vc

COLUMNS = vc.column_names()


@pytest.fixture(scope="module")
def table():
    if not vc.OUT.exists():
        pytest.skip("variant_comparison.csv not produced yet (python -m src.model_comparison)")
    return results_tables.read_table(vc.OUT).fillna({"item": "", "statistic": ""})


def test_the_columns_are_every_variant_then_the_1963_versions():

    assert list(vc.VARIANTS) == [n for n in model_variants.VARIANTS if n not in model_variants.DESIGN_TEST_VARIANTS]
    assert COLUMNS[:len(vc.VARIANTS)] == list(vc.VARIANTS)
    assert COLUMNS[len(vc.VARIANTS):] == [f"{n}_training1963" for n in model_variants.TRAINING_START_VARIANTS]


def test_variants_state_their_labels_model_and_lambda(table, monkeypatch):
    monkeypatch.setenv(model_variants.SENSITIVITY_DESIGN_ENV, model_variants.CURRENT_DESIGN)
    assert list(table.columns[4:]) == COLUMNS
    rows = table[table["section"] == "variant"].set_index("metric")
    for column, name, start in vc.COLUMNS:
        assert rows.loc["label_spec", column] == model_variants.label_spec(name)
        assert rows.loc["destination", column] == model_variants.destination(name)
        assert rows.loc["tilt", column] == ("scaled" if model_variants.scaled(name) else "binary")
        assert rows.loc["reentry", column] == ("none" if model_variants.reentry(name) is None
                                               else f"{model_variants.reentry(name)}-month return")
        assert rows.loc["trend_stress", column] == ("none" if model_variants.trend_stress(name) is None
                                                    else f"{model_variants.trend_stress(name)}-month return")
        expected_start = (start or model_variants.DEFAULT_TRAINING_START if name in model_variants.TRAINING_START_VARIANTS else
                          model_variants.DESIGN_TEST_TRAINING_START if name in model_variants.DESIGN_TEST_VARIANTS else
                          model_variants.PHASE_R_TRAINING_START if name in model_variants.FIXED_VARIANTS else "none (rolling)")
        assert rows.loc["training_start", column] == expected_start
        assert rows.loc["design", column] == model_variants.design(name, start or model_variants.DEFAULT_TRAINING_START)
        if name in model_variants.DESIGN_VARIANTS and start is None:
            assert rows.loc["design", column] == model_variants.CURRENT_DESIGN
        selection = shu_monthly_lambda.VALIDATION_VERSIONS.get(model_variants.base(name))
        expected = "none" if selection is None else f"{selection[0]} years, {selection[1]}"
        assert rows.loc["validation", column] == expected
        if model_variants.standalone(name):
            assert rows.loc["lambda", column] == "chosen monthly"
        elif model_variants.scaled(name):
            lams = ", ".join(f"{model_variants.jump_penalty(m):g}" for m in model_variants.members(name))
            assert rows.loc["lambda", column] == lams and rows.loc["model", column] == "jump (ensemble)"
        elif model_variants.threshold(name) is not None:
            counted = model_variants.counted(name)
            lams = ", ".join(f"{model_variants.jump_penalty(m):g}" for m in counted)
            assert rows.loc["lambda", column] == lams
            assert rows.loc["model", column] == f"jump (ensemble, {model_variants.threshold(name)} of {len(counted)})"
        elif model_variants.jump_penalty(name) is None:
            assert rows.loc["lambda", column] == "none" and rows.loc["model", column] == "hmm"
        else:
            assert float(rows.loc["lambda", column]) == model_variants.jump_penalty(name)
            assert rows.loc["model", column] == "jump"


def test_every_row_is_present_in_every_variant(table):
    numeric = vc.read_numeric(table)
    labels_row = lambda metric: (numeric["section"] == "labels") & (numeric["metric"] == metric)
    changed, from_1963, agree = labels_row("changed_from_price"), labels_row("changed_from_1963"), labels_row("members_agree")
    boot = numeric["section"] == "placebo_bootstrap"
    between = (numeric["section"] == "labels") & numeric["metric"].str.contains("_of_")
    assert not numeric[~changed & ~from_1963 & ~boot & ~agree & ~between].isna().any().any()
    ensembles = [c for c, n, _ in vc.COLUMNS if model_variants.scaled(n)]
    assert not numeric.loc[agree, ensembles].isna().any().any()
    assert numeric.loc[agree, [c for c in COLUMNS if c not in ensembles]].isna().all().all()

    with_price = [c for c, n, s in vc.COLUMNS if not (model_variants.standalone(n) or model_variants.scaled(n)) and s is None]
    assert not numeric.loc[changed, with_price].isna().any().any()
    assert numeric.loc[changed, [c for c in COLUMNS if c not in with_price]].isna().all().all()


    rerun = [c for c, n, s in vc.COLUMNS if n in (*model_variants.TRAINING_START_VARIANTS, model_variants.ALL_THREE) and s is None]
    assert not numeric.loc[from_1963, rerun].isna().any().any()
    assert numeric.loc[from_1963, [c for c in COLUMNS if c not in rerun]].isna().all().all()

    full = list(placebo_reorderings.BOOTSTRAP_VARIANTS_FINAL) + [vc.column_name(n, "1963-01")
                                                     for n in placebo_reorderings.BOOTSTRAP_VARIANTS_1963_FINAL]
    assert not numeric.loc[boot, full].isna().any().any()
    assert numeric.loc[boot, [c for c in COLUMNS if c not in full]].isna().all().all()
    labels = numeric[numeric["section"] == "labels"]

    between = {f"share_at_{k}_of_{n}" for n in {len(model_variants.members(m)) for _, m, _ in vc.COLUMNS if model_variants.scaled(m)}
               for k in range(1, n)}
    assert set(labels["metric"]) == {"mean_spell_months", "switches_per_year", "stressed_share", "changed_from_price",
                                     "changed_from_1963", *vc.SHARE_ROWS, "members_agree", *between}
    by_metric = labels.set_index("metric")[COLUMNS]
    for column, name, _ in vc.COLUMNS:
        n = len(model_variants.members(name)) if model_variants.scaled(name) else 1
        levels = ["share_at_0", *(f"share_at_{k}_of_{n}" for k in range(1, n)), "share_at_1"]
        shares = by_metric.loc[levels, column].astype(float)
        assert shares.sum() == pytest.approx(1, abs=1e-9), column
        assert (shares * np.arange(n + 1) / n).sum() == pytest.approx(by_metric.loc["stressed_share", column], abs=1e-9)
        others = by_metric.loc[sorted(between - set(levels)), column]
        assert others.isna().all(), column
    shares = by_metric.loc[list(vc.SHARE_ROWS)]
    for name in ensembles:
        assert by_metric.loc["members_agree", name] == pytest.approx(shares.loc[["share_at_0", "share_at_1"], name].sum())
    levels = numeric[numeric["section"] == "levels"]
    strategies = (*vc.STRATEGIES, *vc.CONTROL_STRATEGIES)
    assert set(levels["item"]) == set(strategies) and len(levels) == len(strategies) * len(vc.LEVELS)
    paired = numeric[numeric["section"] == "paired"]
    pairs = (*vc.PAIRS, *vc.CONTROL_PAIRS)
    assert set(paired["item"]) == {f"{a} - {b}" for a, b in pairs}
    assert len(paired) == len(pairs) * len(results_tables.PAIRED_METRICS) * len(vc.PAIRED_STATISTICS)
    assert len(numeric[numeric["section"].str.startswith("placebo_")]) == 16


def test_the_share_changed_from_1963_matches_the_diagnostic(table):
    from src.diagnostics import training_start

    if not (training_start.TABLES / "label_changes.csv").exists():
        pytest.skip("label_changes.csv not produced yet (python -m src.diagnostics.training_start labels)")
    import pandas as pd

    diagnostic = pd.read_csv(training_start.TABLES / "label_changes.csv").set_index("variant")["changed_2000_2026"]
    numeric = vc.read_numeric(table)
    row = numeric[(numeric["section"] == "labels") & (numeric["metric"] == "changed_from_1963")].iloc[0]
    for name in model_variants.TRAINING_START_VARIANTS:
        assert row[name] == pytest.approx(diagnostic[name], abs=1e-6)


def test_label_independent_strategies_are_equal_across_variants(table):
    numeric = vc.read_numeric(table)
    design = table[table["section"] == "variant"].set_index("metric").loc["design", COLUMNS]

    assert set(design) == {model_variants.CURRENT_DESIGN}
    for d in set(design):
        columns = list(design.index[design == d])
        levels = numeric[(numeric["section"] == "levels") & numeric["item"].isin(["A", "B", "A2", "B2", "D", "D2"])]
        values = levels[columns].to_numpy(dtype=float)
        assert np.allclose(values, values[:, :1], rtol=0, atol=0), d
    a = numeric[(numeric["section"] == "levels") & (numeric["item"] == "A")][COLUMNS].to_numpy(dtype=float)
    assert np.allclose(a, a[:, :1], rtol=0, atol=0)
