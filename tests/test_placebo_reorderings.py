import numpy as np
import pandas as pd
import pytest

from src import results_tables, bootstrap, placebo_reorderings, portfolio, simulate_strategies, simulate_two_asset, model_variants

N_PATHS = 6


def _sorted_spells(values):
    kinds, lengths = placebo_reorderings.spells(values)
    return sorted(zip(kinds.tolist(), lengths.tolist()))


@pytest.fixture(scope="module")
def series():
    return bootstrap.calendar_month_series()


def test_spells_of_a_known_series():
    kinds, lengths = placebo_reorderings.spells([0, 0, 1, 0, 0, 0, 1, 1])
    assert kinds.tolist() == [0, 1, 0, 1]
    assert lengths.tolist() == [2, 1, 3, 2]


@pytest.mark.parametrize("values", [[0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1],
                                    [1, 0, 0, 1, 1, 1, 0, 1, 1]])
def test_shuffle_keeps_the_spells_and_alternates(values):
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        out = placebo_reorderings.shuffle_spells(values, rng)
        assert len(out) == len(values)
        assert _sorted_spells(out) == _sorted_spells(values)
        seen.add(tuple(out))
    assert len(seen) > 1


def test_shuffle_is_reproducible_with_a_seed():
    values = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1], dtype=float)
    a = placebo_reorderings.shuffle_spells(values, np.random.default_rng(5))
    b = placebo_reorderings.shuffle_spells(values, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("key", ["signal_b", "signal_c"])
def test_placebos_of_the_real_signals_keep_share_and_spell_lengths(series, key):
    real = series[key]
    placebos = placebo_reorderings.placebo_signals(real, 200, np.random.default_rng(1))
    lead = 3 if key == "signal_b" else 0
    assert np.isnan(real[:lead]).all() and not np.isnan(real[lead:]).any()
    assert np.isnan(placebos[:, :lead]).all() and not np.isnan(placebos[:, lead:]).any()
    for p in placebos:
        assert _sorted_spells(p[lead:]) == _sorted_spells(real[lead:])
    assert len({tuple(p) for p in placebos}) == len(placebos)


def test_percentile_rank_counts_ties_half():
    assert placebo_reorderings.percentile_rank(2.0, [1, 2, 3, 4]) == pytest.approx(37.5)
    assert placebo_reorderings.percentile_rank(5.0, [1, 2, 3, 4]) == 100
    assert placebo_reorderings.percentile_rank(0.0, [1, 2, 3, 4]) == 0


def _real_states(series):
    return {"A": np.full(len(series["signal_c"]), portfolio.NO_TILT),
            **{s: placebo_reorderings.signal_states(s, series[placebo_reorderings.SIGNAL_KEY[s]]) for s in ("B", "C")}}


def _as_placebos(states, n=2):
    return {s: np.tile(states[s], (n, 1)) for s in ("B", "C")}


def test_placebo_equal_to_the_real_signal_reproduces_the_real_strategy(series, monkeypatch):
    monkeypatch.setattr(placebo_reorderings, "N_PLACEBO", 2)
    real = _real_states(series)
    rows, _ = placebo_reorderings.run_version(placebo_reorderings.historical_context(), "historical", real, _as_placebos(real))
    table = pd.DataFrame(rows)
    assert len(table) == 8
    np.testing.assert_allclose(table["placebo_mean"], table["real"], rtol=1e-14)
    assert (table["percentile_rank"] == 50).all()
    if (model_variants.subdir("diagnostics") / "strategy_sanity.csv").exists():
        placebo_reorderings.check_historical(table)


def test_placebos_run_on_bootstrapped_paths_match_the_phase_7_runs(series, monkeypatch):
    monkeypatch.setattr(placebo_reorderings, "N_PLACEBO", 3)
    monkeypatch.setattr(placebo_reorderings, "CHUNK", 2)
    monkeypatch.setattr(placebo_reorderings, "N_PATHS", N_PATHS)
    ctx = simulate_strategies.setup(N_PATHS, seed=3)
    real = _real_states(series)
    for s in ("A", "B", "C"):
        np.testing.assert_array_equal(real[s][ctx["indices"]], ctx["states"][s])

    placebos = _as_placebos(real, 3)
    for s in ("B", "C"):
        placebos[s][1] = 2 * portfolio.NO_TILT - real[s]
    rows, draws = placebo_reorderings.run_version(ctx, "bootstrap", real, placebos)
    table = pd.DataFrame(rows)
    placebo_reorderings.check_bootstrap(table, simulate_strategies.run_grid(ctx), simulate_two_asset.run_private(ctx))
    draws = pd.concat(draws)
    for (strategy, metric), d in draws.groupby(["strategy", "metric"]):
        row = table[(table["strategy"] == strategy) & (table["metric"] == metric)].iloc[0]
        values = d.sort_values("placebo")["value"].to_numpy()
        assert values[0] == pytest.approx(row["real"], rel=1e-14) and values[2] == pytest.approx(row["real"], rel=1e-14)
        assert values[1] != pytest.approx(row["real"], rel=1e-6)


def test_output_file():
    if not placebo_reorderings.out_path().exists():
        pytest.skip("placebo.csv not produced yet (python -m src.placebo_reorderings)")
    table = results_tables.read_table(placebo_reorderings.out_path())
    versions = 2 if model_variants.current() in placebo_reorderings.bootstrap_variants() else 1
    assert len(table) == versions * 4 * 2 and table["version"].nunique() == versions
    assert set(table["strategy"]) == {"B", "C", "B2", "C2"}
    assert (table["n_placebo"] == placebo_reorderings.N_PLACEBO).all()
    assert table["percentile_rank"].between(0, 100).all()
    assert (table["placebo_p5"] <= table["placebo_mean"]).all() and (table["placebo_mean"] <= table["placebo_p95"]).all()
