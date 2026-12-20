import numpy as np
import pandas as pd
import pytest

from src import bootstrap, data, portfolio


@pytest.fixture(scope="module")
def hist_returns():
    return data.load_returns_hedged()


def test_generate_paths_has_expected_shape(hist_returns):
    paths = bootstrap.generate_paths(hist_returns, n_paths=10, seed=0)
    assert paths.shape == (10, bootstrap.HORIZON_MONTHS, len(hist_returns.columns))


def test_generate_paths_is_reproducible_with_seed(hist_returns):
    a = bootstrap.generate_paths(hist_returns, n_paths=5, seed=123)
    b = bootstrap.generate_paths(hist_returns, n_paths=5, seed=123)
    np.testing.assert_array_equal(a, b)


def test_generate_paths_respects_configurable_block_length(hist_returns):
    paths = bootstrap.generate_paths(hist_returns, n_paths=3, block_length=12, seed=0)
    assert paths.shape == (3, bootstrap.HORIZON_MONTHS, len(hist_returns.columns))


def test_block_length_larger_than_history_raises(hist_returns):
    with pytest.raises(ValueError, match="block_length"):
        bootstrap.generate_paths(hist_returns, n_paths=1, block_length=data.N_MONTHS + 1)


def test_same_calendar_block_drawn_across_all_assets(hist_returns):


    values = hist_returns.to_numpy()
    n_obs = len(values)
    block_length = 36
    paths = bootstrap.generate_paths(hist_returns, n_paths=5, block_length=block_length, seed=7)

    for path in paths:
        for start in range(0, path.shape[0], block_length):
            block = path[start : start + block_length]
            length = block.shape[0]
            matches_some_historical_block = any(
                np.allclose(block, values[s : s + length])
                for s in range(0, n_obs - length + 1)
            )
            assert matches_some_historical_block


def test_bootstrapped_correlation_matches_historical(hist_returns):
    hist_corr = hist_returns.corr().to_numpy()
    paths = bootstrap.generate_paths(hist_returns, n_paths=3000, seed=42)
    boot_corr = bootstrap.pooled_correlation(paths)
    max_abs_diff = np.abs(hist_corr - boot_corr).max()
    assert max_abs_diff < 0.1


@pytest.fixture(scope="module")
def hist_labels():
    return portfolio.load_labels()


def test_generate_paths_indexes_history_by_sampled_months(hist_returns):
    indices = bootstrap.sample_month_indices(len(hist_returns), n_paths=4, seed=3)
    paths = bootstrap.generate_paths(hist_returns, n_paths=4, seed=3)
    np.testing.assert_array_equal(paths, hist_returns.to_numpy()[indices])


@pytest.fixture(scope="module")
def hist_rates():
    return data.load_rates()


@pytest.fixture(scope="module")
def month_of_row(hist_returns):


    values = hist_returns.to_numpy()
    lookup = {row.tobytes(): k for k, row in enumerate(values)}
    assert len(lookup) == len(values)
    return lookup


def _same(a, b):
    return (np.isnan(a) and np.isnan(b)) or a == b


def test_signal_paths_have_the_same_returns_as_generate_paths(hist_returns, hist_rates, hist_labels):
    out = bootstrap.generate_signal_paths(hist_returns, hist_rates, hist_labels, n_paths=4, seed=11)
    np.testing.assert_array_equal(out["returns"], bootstrap.generate_paths(hist_returns, n_paths=4, seed=11))
    np.testing.assert_array_equal(out["indices"], bootstrap.sample_month_indices(len(hist_returns), 4, seed=11))
    for name in ("cibor_md", "signal_b", "signal_c", "label"):
        assert out[name].shape == out["returns"].shape[:2]


def test_calendar_month_signals_are_the_historical_signals(hist_returns, hist_rates, hist_labels):

    series = bootstrap.calendar_month_series(hist_returns, hist_rates, hist_labels)
    gdduwi = hist_returns[portfolio.EQUITY_MOMENTUM_TICKER]
    assert np.isnan(series["signal_b"][:3]).all()
    for k in range(3, len(hist_returns)):
        assert series["signal_b"][k] * 0.05 == portfolio.strategy_b_delta(gdduwi, hist_returns.index[k], 0.05)
    previous = hist_returns.index - pd.DateOffset(months=1)
    np.testing.assert_array_equal(series["signal_c"], hist_labels.reindex(previous).to_numpy())
    assert not np.isnan(series["signal_c"]).any()


def test_each_bootstrapped_month_carries_the_signals_of_its_calendar_month(
    hist_returns, hist_rates, hist_labels, month_of_row
):
    series = bootstrap.calendar_month_series(hist_returns, hist_rates, hist_labels)
    out = bootstrap.generate_signal_paths(hist_returns, hist_rates, hist_labels, n_paths=20, seed=5)
    for p in range(20):
        for m in range(bootstrap.HORIZON_MONTHS):
            k = month_of_row[out["returns"][p, m].tobytes()]
            for name in ("signal_b", "signal_c", "label"):
                assert _same(out[name][p, m], series[name][k])


def test_first_path_month_uses_the_signal_that_preceded_it_historically(hist_returns, hist_rates, hist_labels):
    out = bootstrap.generate_signal_paths(hist_returns, hist_rates, hist_labels, n_paths=500, seed=2)
    first = out["indices"][:, 0]


    previous = hist_returns.index[first] - pd.DateOffset(months=1)
    np.testing.assert_array_equal(out["signal_c"][:, 0], hist_labels.reindex(previous).to_numpy())
    assert not np.isnan(out["signal_c"][:, 0]).any()

    np.testing.assert_array_equal(np.isnan(out["signal_b"][:, 0]), first < 3)


def test_bootstrapped_cibor_is_the_rate_of_the_same_calendar_month(
    hist_returns, hist_rates, hist_labels, month_of_row
):
    cibor = hist_rates.loc[hist_returns.index, "cibor_md"].to_numpy()
    out = bootstrap.generate_signal_paths(hist_returns, hist_rates, hist_labels, n_paths=20, seed=9)
    np.testing.assert_array_equal(out["cibor_md"], cibor[out["indices"]])
    for p in range(20):
        months = [month_of_row[row.tobytes()] for row in out["returns"][p]]
        np.testing.assert_array_equal(out["cibor_md"][p], cibor[months])


def test_missing_label_is_nan_on_the_path(hist_returns, hist_rates, hist_labels):
    first_month = hist_returns.index[0]
    labels = hist_labels.drop(first_month)
    out = bootstrap.generate_signal_paths(hist_returns, hist_rates, labels, n_paths=50, block_length=12, seed=0)
    drawn_first = out["indices"] == 0
    drawn_second = out["indices"] == 1
    assert drawn_first.any() and drawn_second.any()
    assert np.isnan(out["label"][drawn_first]).all()
    assert not np.isnan(out["label"][~drawn_first]).any()

    assert np.isnan(out["signal_c"][drawn_second]).all()
    assert not np.isnan(out["signal_c"][~drawn_second]).any()
