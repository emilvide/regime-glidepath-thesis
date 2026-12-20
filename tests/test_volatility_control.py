import numpy as np
import pandas as pd
import pytest

from src import results_tables, portfolio, simulate_strategies, simulate_two_asset, model_variants
from src import volatility_control as vcd

N_PATHS = 6


def test_the_signal_uses_only_data_up_to_the_month():
    months = pd.date_range("1969-01-01", periods=40, freq="MS")
    rv = pd.Series(np.random.default_rng(0).gamma(4, 3, len(months)), index=months)
    full = vcd.signal_table(rv)
    assert full.index[0] == pd.Timestamp(vcd.SIGNAL_START)
    for cut in (5, 17, 30):
        part = vcd.signal_table(rv.iloc[: 12 + cut])
        pd.testing.assert_frame_equal(part, full.iloc[: len(part)])
    m = full.index[20]
    assert full.loc[m, "expanding_median"] == rv.loc[vcd.SIGNAL_START:m].median()
    assert full.loc[m, "label"] == int(rv.loc[m] > rv.loc[vcd.SIGNAL_START:m].median())
    assert full["label"].iloc[0] == 0


def test_realised_vol_is_the_regime_quality_definition():
    from src.diagnostics import regime_accuracy as rq

    pd.testing.assert_series_equal(vcd.realised_vol(), rq.realised_vol())


def test_d_follows_c_binary_rule_on_its_signal():
    dates = pd.date_range("2000-10-01", periods=6, freq="MS")
    labels = pd.Series([1, 0, 1, 1, 0, 0, 1], index=pd.date_range("2000-09-01", periods=7, freq="MS"), dtype=float)
    states = portfolio.tilt_states(portfolio.strategy_c_deltas(portfolio.signal_labels(labels, dates), 1.0))

    assert states.tolist() == [portfolio.TILT_DOWN, portfolio.TILT_UP, portfolio.TILT_DOWN, portfolio.TILT_DOWN,
                               portfolio.TILT_UP, portfolio.TILT_UP]


@pytest.fixture(scope="module")
def stored_signal():
    if not vcd.labels_path().exists():
        pytest.skip("D's labels not produced yet (python -m src.volatility_control signal)")
    return pd.read_csv(vcd.labels_path(), parse_dates=["Date"], index_col="Date")


def test_the_stored_signal_is_reproduced(stored_signal):
    table = vcd.signal_table()
    np.testing.assert_array_equal(stored_signal["label"].to_numpy(), table["label"].to_numpy())
    np.testing.assert_allclose(stored_signal["rv"], table["rv"], rtol=1e-9)
    assert stored_signal.index[0] == pd.Timestamp("1970-01-01")
    assert stored_signal.loc["2000-09-01":"2026-07-01"].notna().all().all()


def test_runs_with_d_keep_a_and_b(stored_signal):
    vcd.use_reference()
    ctx = vcd.context(N_PATHS)
    plain = simulate_strategies.setup(N_PATHS)
    for s in ("A", "B"):
        np.testing.assert_array_equal(ctx["states"][s], plain["states"][s])
    assert set(np.unique(ctx["states"]["D"])) <= {portfolio.TILT_DOWN, portfolio.TILT_UP}
    runs = simulate_strategies.run_grid(ctx, vcd.TILTED)
    assert set(runs["strategy"].astype(str)) == {"A", "B", "D"}
    private = simulate_two_asset.run_private(ctx, tilted=vcd.PRIVATE_TILTED)
    assert set(private["strategy"].astype(str)) == {"A2", "B2", "D2"}

    assert set(simulate_strategies.run_grid(plain)["strategy"].astype(str)) == {"A", "B", "C"}


def test_control_table_is_paired_per_path():
    index = pd.RangeIndex(4, name="path_id")
    frame = lambda v: pd.DataFrame({m: v for m in results_tables.PAIRED_METRICS}, index=index)
    c = {"C": {tc: frame([3.0, 1.0, 2.0, 5.0]) for tc in results_tables.TC_BP},
         "C2": {tc: frame([1.0, 1.0, 1.0, 1.0]) for tc in results_tables.TC_BP}}
    d = {"D": {tc: frame([1.0, 2.0, 2.0, 1.0]) for tc in results_tables.TC_BP},
         "D2": {tc: frame([0.0, 2.0, 0.0, 2.0]) for tc in results_tables.TC_BP}}
    table = vcd.control_table(c, d).set_index(["comparison", "tc_bp", "metric"])
    row = table.loc[("C - D", 20, "terminal_wealth")]
    assert row["mean"] == pytest.approx(1.25) and row["share_above_zero"] == pytest.approx(0.5)
    assert table.loc[("C2 - D2", 10, "max_drawdown"), "median"] == pytest.approx(0.0)
    assert len(table) == len(vcd.CONTROL_PAIRS) * len(results_tables.TC_BP) * len(results_tables.PAIRED_METRICS)


@pytest.fixture(scope="module")
def stored_control():
    path = model_variants.subdir("tables", model_variants.PART3_BASE, model_variants.DEFAULT_TRAINING_START) / vcd.CONTROL_FILE
    if not path.exists():
        pytest.skip("control_d.csv not produced yet (python -m src.volatility_control compare)")
    return results_tables.read_table(path)


def test_stored_control_matches_the_variant_and_d(stored_control):
    paired = results_tables.read_table(model_variants.subdir("tables", model_variants.PART3_BASE) / "paired.csv")
    d_paired = results_tables.read_table(vcd.subdir("tables") / "paired.csv")
    pick = lambda t, comp: t[(t["comparison"] == comp) & (t["tc_bp"] == 0)].set_index("metric")["mean"]
    expected = pick(paired, "C - A") - pick(d_paired, "D - A")
    np.testing.assert_allclose(pick(stored_control, "C - D").loc[expected.index], expected, rtol=1e-8, atol=1e-6)
    assert set(stored_control["variant"]) == {model_variants.PART3_BASE}


def test_stored_crisis_test():
    path = vcd.subdir("tables") / "crisis_returns.csv"
    if not path.exists():
        pytest.skip("crisis_returns.csv not produced yet (python -m src.volatility_control crisis)")
    table = results_tables.read_table(path)
    controls = table[table["variant"] == "all"]
    assert set(controls["strategy"]) == {"A", "A2", "B", "B2", "D", "D2"}
    assert set(table.loc[table["variant"] != "all", "variant"]) == set(vcd.CRISIS_VARIANTS)
    assert set(table["year"]) == set(vcd.CRISIS_YEARS)
