"""Loaders for the processed data in data/processed/, with checks on load.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

N_MONTHS = 311


N_RATE_MONTHS = N_MONTHS + 1
N_TRAINING_MONTHS = 680
AGE_MIN, AGE_MAX = 25, 67
N_AGES = AGE_MAX - AGE_MIN + 1

RETURN_TICKERS = [
    "GDDUWI", "GDUEEGF", "NYKRINDX", "LGCPTRUU",
    "LG30TRUU", "JPEIGLBL", "LPX50TR", "NMX30UT", "RUGL", "LEATTREU",
]
LOAN_TICKER = "LOAN_CIBOR"


TRAINING_DAILY_FEATURE_STARTS = {"credit_spread_21_daily": "1986-01-02", "vix_10": "1990-01-02",
                                 **{f: "1969-01-06" for f in ("eq_dd_10", "eq_sortino_20", "eq_sortino_60")}}

TOTAL_RETURN_EXCESS_START = "1954-01-05"


TRAINING_FEATURE_NA_COLS = ("vix_month_end", "vix_mean", "vix_max", "vxo_month_end", "vxo_mean")
TRAINING_FRED_NA_COLS = ("VIXCLS_end", "VIXCLS_mean", "VIXCLS_max", "VXOCLS_end", "VXOCLS_mean")


def _read_dated_csv(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / name, parse_dates=["Date"])
    return df.set_index("Date").sort_index()


def _validate_monthly(
    df: pd.DataFrame, name: str, allow_na_cols: tuple[str, ...] = (), n_rows: int = N_MONTHS
) -> None:
    if len(df) != n_rows:
        raise ValueError(f"{name}: expected {n_rows} rows, got {len(df)}")
    check_cols = [c for c in df.columns if c not in allow_na_cols]
    if df[check_cols].isna().any().any():
        raise ValueError(f"{name}: unexpected NaN values")


def load_returns_hedged() -> pd.DataFrame:
    df = _read_dated_csv("analysis_monthly_returns_hedged.csv")
    _validate_monthly(df, "analysis_monthly_returns_hedged")
    return df


def load_returns_unhedged() -> pd.DataFrame:
    df = _read_dated_csv("analysis_monthly_returns_unhedged.csv")
    _validate_monthly(df, "analysis_monthly_returns_unhedged")
    return df


def load_cpi_dk() -> pd.DataFrame:
    df = _read_dated_csv("analysis_monthly_cpi_dk.csv")
    _validate_monthly(df, "analysis_monthly_cpi_dk")
    return df


SBWGU_COLUMNS = ("SBWGU_unhedged", "SBWGU_hedged", "SBWGU_unhedged_dkk")


def load_sbwgu() -> pd.DataFrame:
    df = _read_dated_csv("analysis_monthly_returns_sbwgu.csv")
    _validate_monthly(df, "analysis_monthly_returns_sbwgu")
    if tuple(df.columns) != SBWGU_COLUMNS:
        raise ValueError(f"analysis_monthly_returns_sbwgu: expected the columns {', '.join(SBWGU_COLUMNS)}")
    return df


def load_rates() -> pd.DataFrame:
    df = _read_dated_csv("analysis_monthly_rates.csv")
    _validate_monthly(df, "analysis_monthly_rates", allow_na_cols=("carry", "cibor_md"), n_rows=N_RATE_MONTHS)
    _validate_monthly(df.iloc[1:], "analysis_monthly_rates")
    return df


def _load_glidepath(filename: str, name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename).set_index("Alder").sort_index()
    if len(df) != N_AGES:
        raise ValueError(f"{name}: expected {N_AGES} ages, got {len(df)}")
    if list(df.index) != list(range(AGE_MIN, AGE_MAX + 1)):
        raise ValueError(f"{name}: ages are not a contiguous 25..67 range")
    if df.isna().any().any():
        raise ValueError(f"{name}: unexpected NaN values")
    row_sums = df.sum(axis=1)
    if not row_sums.sub(1.0).abs().le(1e-5).all():
        raise ValueError(f"{name}: rows do not sum to 1.0")
    return df


def load_benchmark_glidepath() -> pd.DataFrame:
    return _load_glidepath("static_benchmark_glidepath_by_age.csv", "benchmark_glidepath")


def load_model_glidepath() -> pd.DataFrame:
    df = _load_glidepath("static_benchmark_glidepath_model_by_age.csv", "model_glidepath")
    if sorted(c for c in df.columns if c != LOAN_TICKER) != sorted(RETURN_TICKERS):
        raise ValueError("model_glidepath: tickers do not match the asset universe plus LOAN_CIBOR")
    if (df[LOAN_TICKER] > 0).any():
        raise ValueError("model_glidepath: LOAN_CIBOR must be non-positive")
    return df


def load_pensionsbidrag() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "static_pension_contributions_by_age.csv").set_index("Alder").sort_index()
    if len(df) != N_AGES:
        raise ValueError(f"static_pension_contributions_by_age: expected {N_AGES} ages, got {len(df)}")
    if df.isna().any().any():
        raise ValueError("static_pension_contributions_by_age: unexpected NaN values")
    return df


def load_asset_mapping() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "static_asset_mapping.csv").set_index("Ticker")
    if sorted(df.index) != sorted(RETURN_TICKERS):
        raise ValueError("static_asset_mapping: tickers do not match the asset universe")
    return df


def load_training_returns_unhedged() -> pd.DataFrame:
    df = _read_dated_csv("training_monthly_returns_unhedged.csv")
    _validate_monthly(df, "training_monthly_returns_unhedged", n_rows=N_TRAINING_MONTHS)
    return df


def load_training_spx_daily() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_spx_levels.csv")
    if df.index.has_duplicates or df.isna().any().any():
        raise ValueError("training_daily_spx_levels: duplicate dates or NaN values")
    return df


def load_training_spx_total_return() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_spx_total_return.csv")
    if (df.index.has_duplicates or df["SPX_TR"].isna().any() or df["spx_tr_ret"].iloc[1:].isna().any()
            or df.loc[TOTAL_RETURN_EXCESS_START:, "spx_tr_excess_ret"].isna().any()):
        raise ValueError("training_daily_spx_total_return: duplicate dates or NaN values")
    return df


def load_training_spx_excess_return_spliced() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_spx_excess_return_spliced.csv")
    if df.index.has_duplicates or df[["spx_tr_ret", "rf_french", "spx_tr_excess_ret"]].isna().any().any():
        raise ValueError("training_daily_spx_excess_return_spliced: duplicate dates or NaN values")
    return df


def load_training_daily_regime_features_1937() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_regime_features_1937.csv")
    if df.index.has_duplicates or df.isna().any().any():
        raise ValueError("training_daily_regime_features_1937: duplicate dates or NaN values")
    return df


def load_training_fred_series() -> pd.DataFrame:
    df = _read_dated_csv("training_monthly_fred_series.csv")
    _validate_monthly(df, "training_monthly_fred_series", allow_na_cols=TRAINING_FRED_NA_COLS,
                      n_rows=N_TRAINING_MONTHS)
    return df


def load_training_regime_features() -> pd.DataFrame:
    df = _read_dated_csv("training_monthly_regime_features.csv")
    _validate_monthly(df, "training_monthly_regime_features", allow_na_cols=TRAINING_FEATURE_NA_COLS,
                      n_rows=N_TRAINING_MONTHS)
    return df


def load_training_daily_market_series() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_market_series.csv")
    if df.index.has_duplicates:
        raise ValueError("training_daily_market_series: duplicate dates")
    return df


def load_training_daily_regime_features() -> pd.DataFrame:
    df = _read_dated_csv("training_daily_regime_features.csv")
    if df.index.has_duplicates:
        raise ValueError("training_daily_regime_features: duplicate dates")
    for col in df.columns:
        start = TRAINING_DAILY_FEATURE_STARTS.get(col, df.index[0])
        if df.loc[start:, col].isna().any():
            raise ValueError(f"training_daily_regime_features: NaN in {col} from {start}")
    return df


def load_inflation() -> pd.DataFrame:
    df = _read_dated_csv("training_monthly_inflation.csv")
    _validate_monthly(df, "training_monthly_inflation", allow_na_cols=("CPI", "cpi_yoy"), n_rows=N_TRAINING_MONTHS)
    for col in ("high_3pct", "high_rising"):
        if df[col].dtype != bool:
            raise ValueError(f"training_monthly_inflation: {col} is not boolean")
    return df


def load_nber_recessions() -> pd.Series:
    df = _read_dated_csv("training_monthly_nber_recessions.csv")
    _validate_monthly(df, "training_monthly_nber_recessions", n_rows=N_TRAINING_MONTHS)
    if not set(df["USREC"].unique()) <= {0, 1}:
        raise ValueError("training_monthly_nber_recessions: USREC is not 0/1")
    return df["USREC"].astype(int)


def load_private_daily() -> pd.DataFrame:
    df = _read_dated_csv("analysis_daily_returns_private.csv")
    if df.index.has_duplicates or df.iloc[1:].isna().any().any() or not df.index.is_monotonic_increasing:
        raise ValueError("analysis_daily_returns_private: duplicate dates or NaN values")
    return df


def load_sbwgu_daily() -> pd.DataFrame:
    df = _read_dated_csv("analysis_daily_returns_sbwgu.csv")
    if df.index.has_duplicates or df.iloc[1:].isna().any().any() or not df.index.is_monotonic_increasing:
        raise ValueError("analysis_daily_returns_sbwgu: duplicate dates or NaN values")
    return df


def load_all() -> dict[str, pd.DataFrame]:
    data = {
        "returns_hedged": load_returns_hedged(),
        "returns_unhedged": load_returns_unhedged(),
        "rates": load_rates(),
        "model_glidepath": load_model_glidepath(),
        "pensionsbidrag": load_pensionsbidrag(),
        "asset_mapping": load_asset_mapping(),
        "training_returns_unhedged": load_training_returns_unhedged(),
        "training_spx_daily": load_training_spx_daily(),
        "training_fred_series": load_training_fred_series(),
        "training_regime_features": load_training_regime_features(),
        "training_daily_regime_features": load_training_daily_regime_features(),
    }
    for group in (
        ("returns_hedged", "returns_unhedged", "rates"),
        ("training_returns_unhedged", "training_fred_series", "training_regime_features"),
    ):
        dated = [data[k].index[1:] if k == "rates" else data[k].index for k in group]
        for idx in dated[1:]:
            if not idx.equals(dated[0]):
                raise ValueError(f"date indices do not align across {', '.join(group)}")
    return data


if __name__ == "__main__":
    data = load_all()
    dates = data["returns_hedged"].index
    training = data["training_regime_features"].index
    print(
        f"Loaded {len(data)} processed inputs OK: {N_MONTHS} analysis months "
        f"({dates.min().date()} to {dates.max().date()}), {N_TRAINING_MONTHS} training months "
        f"({training.min().date()} to {training.max().date()}), "
        f"{N_AGES} ages ({AGE_MIN}-{AGE_MAX})."
    )
