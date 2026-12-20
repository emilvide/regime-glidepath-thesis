import pandas as pd
import pytest

from src import data


@pytest.fixture(scope="module")
def loaded():
    return data.load_all()


@pytest.mark.parametrize(
    "key",
    ["returns_hedged", "returns_unhedged"],
)
def test_monthly_series_have_311_rows(loaded, key):
    assert len(loaded[key]) == data.N_MONTHS


@pytest.mark.parametrize(
    "key",
    ["returns_hedged", "returns_unhedged"],
)
def test_monthly_series_have_no_nan(loaded, key):
    assert not loaded[key].isna().any().any()


@pytest.mark.parametrize(
    "filename",
    ["analysis_monthly_returns_hedged.csv", "analysis_monthly_returns_unhedged.csv"],
)
def test_analysis_files_have_311_rows_and_no_nan(filename):
    df = pd.read_csv(data.DATA_DIR / filename, parse_dates=["Date"], index_col="Date")
    assert len(df) == 311
    assert df.index[0] == pd.Timestamp("2000-10-01")
    assert df.index[-1] == pd.Timestamp("2026-08-01")
    assert not df.isna().any().any()


def test_rates_start_a_month_early_with_only_usd_dkk():

    df = pd.read_csv(data.DATA_DIR / "analysis_monthly_rates.csv", parse_dates=["Date"], index_col="Date")
    assert len(df) == data.N_RATE_MONTHS == 312
    assert df.index[0] == pd.Timestamp("2000-09-01")
    assert df.index[-1] == pd.Timestamp("2026-08-01")
    assert df.iloc[0][["carry", "cibor_md"]].isna().all()
    assert df.iloc[0]["usd_dkk"] > 0
    assert not df.iloc[1:].isna().any().any()
    assert df.index[1:].equals(data.load_returns_hedged().index)


def test_analysis_returns_cover_the_asset_universe_including_leattreu(loaded):
    for key in ["returns_hedged", "returns_unhedged"]:
        assert list(loaded[key].columns) == data.RETURN_TICKERS
    assert "LEATTREU" in data.RETURN_TICKERS


def test_hedged_equals_unhedged_plus_carry_for_usd_tickers_only(loaded):
    hedged, unhedged = loaded["returns_hedged"], loaded["returns_unhedged"]
    currency = loaded["asset_mapping"]["Valuta"]
    diff = hedged - unhedged
    for ticker in data.RETURN_TICKERS:
        expected = loaded["rates"].loc[hedged.index, "carry"] if currency[ticker] == "USD" else 0.0
        assert (diff[ticker] - expected).abs().max() < 1e-7, ticker
    assert set(currency[currency != "USD"].index) == {"NYKRINDX", "LPX50TR", "LEATTREU"}


def test_training_features_have_no_nan_except_vix_and_vxo(loaded):
    df = loaded["training_regime_features"]
    assert len(df) == data.N_TRAINING_MONTHS
    assert df.index[0] == pd.Timestamp("1970-01-01")
    assert df.index[-1] == pd.Timestamp("2026-08-01")
    core = [c for c in df.columns if c not in data.TRAINING_FEATURE_NA_COLS]
    assert not df[core].isna().any().any()

    assert df.loc[:"1989-12", ["vix_month_end", "vix_mean", "vix_max"]].isna().all().all()
    assert not df.loc["1990-01":, ["vix_month_end", "vix_mean", "vix_max"]].isna().any().any()
    assert df.loc[:"1985-12", ["vxo_month_end", "vxo_mean"]].isna().all().all()
    assert not df.loc["1986-01":"2021-09", ["vxo_month_end", "vxo_mean"]].isna().any().any()


def test_training_returns_are_gdduwi_from_1970(loaded):
    df = loaded["training_returns_unhedged"]
    assert list(df.columns) == ["GDDUWI"]
    assert len(df) == data.N_TRAINING_MONTHS
    assert not df.isna().any().any()

    overlap = loaded["returns_unhedged"]["GDDUWI"]
    assert (df["GDDUWI"].reindex(overlap.index) - overlap).abs().max() == 0


def test_training_market_series_start_with_dgs10():
    df = data.load_training_daily_market_series()
    assert df.index[0] == pd.Timestamp("1962-01-02") == df["DGS10"].first_valid_index()
    assert df["SPX"].first_valid_index() == pd.Timestamp("1969-01-02")
    assert df.index[-1] == pd.Timestamp("2026-08-31")


def test_training_spx_total_return_from_1928():
    df = data.load_training_spx_total_return()
    assert df.index[0] == pd.Timestamp("1928-01-03")
    assert df["spx_tr_excess_ret"].first_valid_index() == pd.Timestamp(data.TOTAL_RETURN_EXCESS_START)


def test_training_spx_daily_spans_buffer_to_august_2026(loaded):
    df = loaded["training_spx_daily"]
    assert df.index[0] >= pd.Timestamp("1969-12-01")
    assert df.index[0] < pd.Timestamp("1970-01-01")
    assert df.index[-1] == pd.Timestamp("2026-08-31")


def test_training_daily_regime_features_start_1963_and_have_no_gaps(loaded):
    df = loaded["training_daily_regime_features"]
    assert df.index[0] == pd.Timestamp("1963-01-02")
    assert df.index[-1] == pd.Timestamp("2026-08-31")
    late = list(data.TRAINING_DAILY_FEATURE_STARTS)
    assert not df.drop(columns=late).isna().any().any()
    for col, start in data.TRAINING_DAILY_FEATURE_STARTS.items():
        assert df[col].first_valid_index() == pd.Timestamp(start), col


def test_returns_are_datetime_indexed(loaded):
    for key in ["returns_hedged", "returns_unhedged", "rates"]:
        assert isinstance(loaded[key].index, pd.DatetimeIndex)


def test_date_indices_align_across_monthly_series(loaded):
    ref = loaded["returns_hedged"].index
    assert loaded["returns_unhedged"].index.equals(ref)
    assert loaded["rates"].index[1:].equals(ref)


def test_model_glidepath_has_43_ages_and_sums_to_one(loaded):
    df = loaded["model_glidepath"]
    assert len(df) == data.N_AGES
    assert list(df.index) == list(range(25, 68))
    assert (df.sum(axis=1).sub(1.0).abs() < 1e-5).all()


def test_model_glidepath_splits_govt_and_borrows_at_cibor(loaded):
    df = loaded["model_glidepath"]
    assert "SBWGU" not in df.columns
    assert (df["LEATTREU"] == df["NYKRINDX"]).all()
    assert (df[data.LOAN_TICKER] < 0).all()


def test_positive_loan_is_rejected(tmp_path, monkeypatch):
    name = "static_benchmark_glidepath_model_by_age.csv"
    bad = pd.read_csv(data.DATA_DIR / name)
    bad.loc[0, "LOAN_CIBOR"] *= -1
    bad.loc[0, "GDDUWI"] -= 2 * bad.loc[0, "LOAN_CIBOR"]
    bad.to_csv(tmp_path / name, index=False)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="non-positive"):
        data.load_model_glidepath()


def test_pensionsbidrag_has_43_ages_25_to_67(loaded):
    df = loaded["pensionsbidrag"]
    assert len(df) == data.N_AGES
    assert list(df.index) == list(range(25, 68))


def test_asset_mapping_matches_asset_universe(loaded):
    assert sorted(loaded["asset_mapping"].index) == sorted(data.RETURN_TICKERS)


def test_no_lookahead_glidepath_index_is_immutable_ages():

    a = data.load_model_glidepath()
    b = data.load_model_glidepath()
    pd.testing.assert_frame_equal(a, b)


def test_corrupt_glidepath_sum_is_rejected(tmp_path, monkeypatch):
    bad = tmp_path / "static_benchmark_glidepath_model_by_age.csv"
    good = pd.read_csv(data.DATA_DIR / "static_benchmark_glidepath_model_by_age.csv")
    good.loc[0, good.columns[1]] += 0.5
    good.to_csv(bad, index=False)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="sum to 1.0"):
        data.load_model_glidepath()
