"""Builds the processed data in data/processed/ from the raw files in data/raw/ (chapter 4).

Monthly index returns in DKK with currency hedging, the benchmark glide path by age, pension contributions,
inflation, and the daily S&P 500 total return and features that the regime models read.

    python -m src.build_data
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.utils import get_column_letter

from src.data_workbook import SheetSpec, pension_contributions_spec, pension_profile, write_workbook

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
FRED_DIR = RAW_DIR / "fred"
PROCESSED_DIR = ROOT / "data" / "processed"

EXTRACT = RAW_DIR / "bloomberg" / "bloomberg_extract_20260929.xlsx"
RATES_EXTRACT = RAW_DIR / "bloomberg" / "bloomberg_extract_20260921.xlsx"
GLIDEPATH_XLSX = RAW_DIR / "sampension" / "sampension_glidepath.xlsx"
DST_PENSION = RAW_DIR / "dst" / "dst_lons50_pension_2024.csv"


DST_CPI = RAW_DIR / "dst" / "dst_pris01_cpi.csv"
DST_CPI_EARLY = RAW_DIR / "dst" / "dst_pris113_cpi_2000.csv"
WORKBOOK = "reference_master_data.xlsx"

ANALYSIS_START, ANALYSIS_END = "2000-10", "2026-08"
ANALYSIS_BUFFER_START = "2000-09"
TRAINING_START, TRAINING_END = "1970-01", "2026-08"
SPX_DAILY_START, DAILY_END = "1969-12-01", "2026-08-31"


MARKET_DAILY_START = "1962-01-01"


DAILY_FEATURES_START = "1963-01-01"

ANALYSIS_TICKERS = [
    "GDDUWI", "GDUEEGF", "NYKRINDX", "LGCPTRUU",
    "LG30TRUU", "JPEIGLBL", "LPX50TR", "NMX30UT", "RUGL", "LEATTREU",
]
TRAINING_TICKERS = ["GDDUWI"]


SBWGU = "SBWGU"

HEADER_ALIASES = {"2GDUEEGF": "GDUEEGF"}
MARKET_FRED_DAILY = ("DGS10", "DTB3", "DBAA", "VIXCLS", "VXOCLS")


FEATURE_BURN_IN_START = "1954-01-01"
TREASURY_MATURITY = 10
TREASURY_COUPONS = 2
DAY_COUNT = 365
DAILY_FEATURES = {
    "eq_dd_10": 10, "eq_sortino_20": 20, "eq_sortino_60": 60, "bond_dd_10": 10, "yield_trend_21": 21,
    "term_spread_21": 21, "credit_spread_21": 21, "credit_spread_21_daily": 21, "vix_10": 10,

    "eq_dd_10_tr": 10, "eq_sortino_20_tr": 20, "eq_sortino_60_tr": 60,
}
LATE_START_FEATURES = {"credit_spread_21_daily": "DBAA", "vix_10": "VIXCLS"}


PRICE_FEATURES = ("eq_dd_10", "eq_sortino_20", "eq_sortino_60")
PRICE_FEATURES_DEFINED = "1969-01-06"


EQUITY_RETURNS = "total_return"
EQUITY_SOURCES = {"price": "", "total_return": "_tr"}
EQUITY_FEATURES = ("eq_dd_10", "eq_sortino_20", "eq_sortino_60")


LIBOR_LAST_MONTH = "2024-09"
SOFR_SPREAD = 0.115
CARRY_CURRENCY = "USD"

MIN_DAILY_OBS = 15
TRADING_DAYS = 252
FLOAT_FORMAT = "%.8f"
RAW_VALUE_CSVS = ("training_daily_spx_levels.csv", "training_daily_market_series.csv")

FULL_PRECISION_CSVS = (*RAW_VALUE_CSVS, "analysis_daily_returns_private.csv", "analysis_daily_returns_sbwgu.csv")


CPI = "CPIAUCSL"
CPI_PUBLICATION_LAG = 1
NBER = "USREC"
INFLATION_HIGH = 0.03


PRIVATE_DAILY_START = "2000-12-29"
PRIVATE_DAILY_TOL = 1e-12


SBWGU_DAILY_START = "1992-12-31"


TR_EXTRACT = RAW_DIR / "bloomberg" / "bloomberg_spx_total_return_20261006.xlsx"
TR_FIELDS = {"SPX_TR": ("TOT_RETURN_INDEX_GROSS_DVDS", "19280101"),
             "SPX_TR_1969": ("TOT_RETURN_INDEX_GROSS_DVDS", "19690101"),
             "SPX_TR_DTD": ("DAY_TO_DAY_TOT_RETURN_GROSS_DVDS", "19690101"), "SPXT": "spxt index"}
TR_START = "1928-01-03"
TR_DTD_TOL = 5e-4
TR_SPXT_MIN_CORR = 0.999


TR_1969_TOL = 2e-6


FRENCH_DIR = RAW_DIR / "french"
FRENCH_DAILY = FRENCH_DIR / "F-F_Research_Data_Factors_daily.csv"
SPLICED_START = "1936-01-01"
EARLY_FEATURES_START = "1937-01-01"
EARLY_FEATURES = ("eq_dd_10_tr", "eq_sortino_20_tr", "eq_sortino_60_tr")


GLIDEPATH_SHEETS = {"strategic": "Strategisk", "actual": "Faktisk"}
GLIDEPATH_WEIGHTS = [
    "Stats- og realkreditobligationer", "Investment grade obligationer", "High-yield obligationer",
    "Emerging markets statsobligationer", "Globale aktier", "Emerging markets aktier",
    "Private equity", "Infrastruktur", "Ejendomme", "Hedgefonde",
]
GLIDEPATH_TOTAL = "I alt"
AGES = range(25, 68)


HEDGE_FUNDS = "Hedgefonde"
HEDGE_FUND_TARGETS = ("Private equity", "Infrastruktur", "Ejendomme")
BENCHMARK_CATEGORIES = [c for c in GLIDEPATH_WEIGHTS if c != HEDGE_FUNDS]
GOVT_CATEGORY = "Stats- og realkreditobligationer"


MODEL_SOURCE = {
    "GDDUWI": "Globale aktier",
    "GDUEEGF": "Emerging markets aktier",
    "LGCPTRUU": "Investment grade obligationer",
    "LG30TRUU": "High-yield obligationer",
    "JPEIGLBL": "Emerging markets statsobligationer",
    "LPX50TR": "Private equity",
    "NMX30UT": "Infrastruktur",
    "RUGL": "Ejendomme",
}
MODEL_GOVT = ("NYKRINDX", "LEATTREU")
MODEL_GOVT_SHARE = 0.5
MODEL_LOAN_BASE = ("GDDUWI", "GDUEEGF", "LG30TRUU", "JPEIGLBL", "LPX50TR")
MODEL_LOAN_BASE_BEFORE = ("GDDUWI", "GDUEEGF", "LPX50TR")
MODEL_LOAN = "LOAN_CIBOR"
MODEL_LOAN_RATIO = 0.10
MODEL_COLUMNS = ["GDDUWI", "GDUEEGF", "NYKRINDX", "LEATTREU", "LGCPTRUU", "LG30TRUU", "JPEIGLBL",
                 "LPX50TR", "NMX30UT", "RUGL", MODEL_LOAN]

PENSION_COLUMNS = {
    "age": "Alder", "per_hour": "pension_pr_standardtime", "per_month": "pension_pr_maaned",
    "per_year": "pension_pr_aar", "index_age25": "indeks_alder25", "cumulative_nominal": "kumuleret_nominelt",
}


def _check_series(name: str, dates: list, values: list) -> pd.Series:
    for d, v in zip(dates, values):
        if not hasattr(d, "year") or not isinstance(v, (int, float)):
            raise ValueError(f"{name}: non-date or non-numeric cell ({d!r}, {v!r})")
    s = pd.Series(values, index=pd.DatetimeIndex(dates), name=name, dtype=float)
    if not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError(f"{name}: dates not strictly increasing")
    return s


def read_extract(path: Path = EXTRACT) -> dict[str, pd.Series]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    wb.close()
    out = {}
    for col, header in enumerate(rows[0]):
        if header is None:
            continue
        ticker = str(header).strip().upper()
        ticker = HEADER_ALIASES.get(ticker, ticker)
        pairs = [(r[col], r[col + 1]) for r in rows[1:] if r[col] is not None or r[col + 1] is not None]
        out[ticker] = _check_series(ticker, [p[0] for p in pairs], [p[1] for p in pairs])
    return out


def read_rates_extract(path: Path = RATES_EXTRACT, tickers=("CIBO01M", "US0001M")) -> dict[str, pd.Series]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    wb.close()
    headers = [str(h).replace(" Index", "").strip() if h is not None else None for h in rows[0]]
    out = {}
    for ticker in tickers:
        col = headers.index(ticker)
        pairs = [(r[col - 1], r[col]) for r in rows[1:] if r[col - 1] is not None or r[col] is not None]
        out[ticker] = _check_series(ticker, [p[0] for p in pairs], [p[1] for p in pairs])
    return out


def read_spx_total_return(path: Path = TR_EXTRACT) -> dict[str, pd.Series]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    wb.close()
    out = {}
    for name, field in TR_FIELDS.items():
        def is_header(v) -> bool:
            if not isinstance(v, str):
                return False
            if name == "SPXT":
                return v.strip().lower() == field
            return f'"{field[0]}"' in v and f'"{field[1]}"' in v
        cells = [(i, j) for i, r in enumerate(rows) for j, v in enumerate(r) if is_header(v)]
        if len(cells) != 1:
            raise ValueError(f"{path.name}: expected one header for {name} ({field}), found {len(cells)}")
        top, col = cells[0]
        date_col, value_col = (col - 1, col) if name == "SPXT" else (col, col + 1)
        pairs = []
        for r in rows[top + 1:]:
            if r[date_col] is None and not pairs:
                continue
            if r[date_col] is None:
                break
            pairs.append((r[date_col], r[value_col]))
        out[name] = _check_series(name, [p[0] for p in pairs], [p[1] for p in pairs])
    return out


def check_spx_total_return(series: dict[str, pd.Series]) -> None:
    full, dtd, old = series["SPX_TR"], series["SPX_TR_DTD"], series["SPX_TR_1969"]
    tr = full.loc[old.index[0]:]
    if not (tr.index.equals(dtd.index) and tr.index.equals(old.index)):
        raise ValueError("SPX total return: the 1928 field, the 1969 field and the day-to-day field have "
                         "different dates from 1969")
    gap = (tr.pct_change() - old.pct_change()).iloc[1:].abs().max()
    if not gap <= TR_1969_TOL:
        raise ValueError(f"SPX total return: daily returns differ from the 1969 field by {gap:.2g}")
    gap = (100 * tr.pct_change() - dtd).iloc[1:].abs().max()
    if not gap <= TR_DTD_TOL:
        raise ValueError(f"SPX total return: index return and day-to-day field differ by {gap:.2g}pp")
    both = pd.concat([tr.pct_change(), series["SPXT"].pct_change()], axis=1, sort=True).dropna()
    corr = both.corr().iloc[0, 1]
    if not corr >= TR_SPXT_MIN_CORR:
        raise ValueError(f"SPX total return: correlation with SPXT {corr:.4f} < {TR_SPXT_MIN_CORR}")


def read_fred(series_id: str) -> pd.Series:
    df = pd.read_csv(FRED_DIR / f"{series_id}.csv", parse_dates=["observation_date"], na_values=["."])
    return df.set_index("observation_date")[series_id].astype(float).dropna()


def read_french_rf(path: Path = FRENCH_DAILY) -> pd.Series:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.replace(" ", "").startswith(",Mkt-RF"))
    rows = []
    for line in lines[header + 1:]:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 5 or not cells[0].isdigit():
            break
        rows.append((pd.Timestamp(cells[0]), float(cells[4]) / 100))
    rf = pd.Series(dict(rows), name="RF").sort_index()
    if rf.index.has_duplicates or rf.isna().any() or len(rf) < 20000:
        raise ValueError("Fama/French daily RF: duplicate dates, NaN or a short table")
    return rf


def french_interval_rates(rf: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    index = (1 + rf).cumprod()
    on = _as_of(index, dates)
    return (on / on.shift(1) - 1).rename("rf_french")


def build_spx_excess_return_spliced(tr: pd.Series, dtb3: pd.Series, rf: pd.Series) -> pd.DataFrame:
    tr = tr.loc[:DAILY_END].dropna()
    dates = tr.index
    dtb3 = dtb3.dropna()
    rf_dtb3 = _as_of(dtb3, dates).shift(1) / 100 * dates.to_series().diff().dt.days / DAY_COUNT
    rf_french = french_interval_rates(rf, dates)
    ret = tr.pct_change()
    out = pd.DataFrame({"spx_tr_ret": ret, "rf_dtb3": rf_dtb3, "rf_french": rf_french,
                        "rf_source": np.where(rf_dtb3.notna(), "DTB3", "FF_RF")}, index=dates)
    out["spx_tr_excess_ret"] = ret - out["rf_dtb3"].fillna(out["rf_french"])
    out = out.loc[SPLICED_START:DAILY_END]
    out.index.name = "Date"
    if out[["spx_tr_ret", "rf_french", "spx_tr_excess_ret"]].isna().any().any():
        raise ValueError("training_daily_spx_excess_return_spliced: NaN values")
    return out


def daily_regime_features_early(tr: pd.Series, excess: pd.Series) -> pd.DataFrame:
    excess = excess.dropna()
    own = {"eq_dd_10_tr": ewm_log_downside_deviation(excess, 10), "eq_sortino_20_tr": ewm_sortino(excess, 20),
           "eq_sortino_60_tr": ewm_sortino(excess, 60)}
    if tuple(own) != EARLY_FEATURES:
        raise ValueError("early regime features: columns differ from EARLY_FEATURES")
    dates = tr.loc[SPLICED_START:DAILY_END].dropna().index
    out = pd.DataFrame({k: _as_of(v.replace([np.inf, -np.inf], np.nan), dates) for k, v in own.items()})
    out.index.name = "Date"
    return out


def build_daily_regime_features_early(tr: pd.Series, spliced: pd.DataFrame) -> pd.DataFrame:
    out = daily_regime_features_early(tr, spliced["spx_tr_excess_ret"]).loc[EARLY_FEATURES_START:DAILY_END]
    if out.isna().any().any() or not np.isfinite(out.to_numpy()).all():
        raise ValueError("training_daily_regime_features_1937: NaN or infinite values")
    return out


def read_glidepath(kind: str, path: Path = GLIDEPATH_XLSX) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path)
    rows = list(wb[GLIDEPATH_SHEETS[kind]].iter_rows(values_only=True))
    top = next(i for i, r in enumerate(rows) if r[0] == "Alder")
    header = list(rows[top])
    df = pd.DataFrame([r for r in rows[top + 1:] if r[0] is not None], columns=header)
    first = top + 2
    sums = [f"=SUM(B{first + i}:K{first + i})" for i in range(len(df))]
    if header[1:11] != GLIDEPATH_WEIGHTS or header[11] != GLIDEPATH_TOTAL or df[GLIDEPATH_TOTAL].tolist() != sums:
        raise ValueError(f"{path.name}/{GLIDEPATH_SHEETS[kind]}: unexpected layout")
    if df["Alder"].tolist() != list(AGES):
        raise ValueError(f"{path.name}/{GLIDEPATH_SHEETS[kind]}: ages are not 25..67")
    df = df.drop(columns=GLIDEPATH_TOTAL)
    numeric = [c for c in df.columns if c not in ("Alder", "Kilde")]
    df[numeric] = df[numeric].astype(float)
    return df


def read_dst_pension(path: Path = DST_PENSION) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def _month_start(s: pd.Series | pd.DataFrame):
    s = s.copy()
    s.index = s.index.to_period("M").to_timestamp()
    s.index.name = "Date"
    return s


def month_end(s: pd.Series) -> pd.Series:
    return _month_start(s.resample("ME").last())


def month_agg(s: pd.Series, how: str) -> pd.Series:
    return _month_start(s.resample("ME").agg(how))


def _window(df, start: str, end: str, name: str, allow_na: tuple[str, ...] = ()):
    out = df.loc[start:end]
    expected = pd.period_range(start, end, freq="M").to_timestamp()
    if not out.index.equals(expected):
        raise ValueError(f"{name}: index is not the complete month range {start} to {end}")
    check = out.drop(columns=[c for c in allow_na if c in getattr(out, "columns", [])])
    if check.isna().any().any():
        raise ValueError(f"{name}: unexpected NaN")
    return out


def monthly_returns(levels: dict[str, pd.Series], tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame({t: month_end(levels[t]).pct_change(fill_method=None) for t in tickers})


def monthly_rate_legs() -> dict[str, pd.Series]:
    legs = read_rates_extract()
    return {"CIBO01M": month_end(legs["CIBO01M"]), "US0001M": month_end(legs["US0001M"]),
            "SOFR30DAYAVG": month_end(read_fred("SOFR30DAYAVG")), "DEXDNUS": month_end(read_fred("DEXDNUS"))}


def build_rates(legs: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    legs = monthly_rate_legs() if legs is None else legs
    cibor, libor, sofr = legs["CIBO01M"], legs["US0001M"], legs["SOFR30DAYAVG"]
    first_sofr = (pd.Period(LIBOR_LAST_MONTH, "M") + 1).to_timestamp()
    usd = libor.loc[:LIBOR_LAST_MONTH].combine_first(sofr.loc[first_sofr:] + SOFR_SPREAD)
    rates = pd.DataFrame({"carry": (cibor - usd) / 1200, "cibor_md": cibor / 1200})
    rates = rates.shift(1, freq=pd.offsets.MonthBegin(1))
    rates["usd_dkk"] = legs["DEXDNUS"]
    rates = _window(rates, ANALYSIS_BUFFER_START, ANALYSIS_END, "analysis_monthly_rates",
                    allow_na=("carry", "cibor_md"))
    rates.loc[ANALYSIS_BUFFER_START, ["carry", "cibor_md"]] = np.nan
    _window(rates.drop(columns="usd_dkk"), ANALYSIS_START, ANALYSIS_END, "analysis_monthly_rates")
    return rates


def carry_tickers(asset_mapping: pd.DataFrame) -> list[str]:
    currency = asset_mapping.loc[ANALYSIS_TICKERS, "Valuta"]
    hedged_flag = asset_mapping.loc[ANALYSIS_TICKERS, "Hedges"].eq("Ja")
    if not hedged_flag.equals(currency.eq(CARRY_CURRENCY)):
        raise ValueError("static_asset_mapping: 'Hedges' is inconsistent with 'Valuta' == USD")
    return list(currency.index[currency.eq(CARRY_CURRENCY)])


def build_analysis_returns(levels, rates, asset_mapping) -> tuple[pd.DataFrame, pd.DataFrame]:
    unhedged = _window(monthly_returns(levels, ANALYSIS_TICKERS), ANALYSIS_START, ANALYSIS_END,
                       "analysis_monthly_returns_unhedged")
    hedged = unhedged.copy()
    usd = carry_tickers(asset_mapping)
    hedged[usd] = unhedged[usd].add(rates.loc[unhedged.index, "carry"], axis=0)
    return unhedged, hedged


def build_sbwgu_returns(levels, rates) -> pd.DataFrame:
    unhedged = _window(monthly_returns(levels, [SBWGU]), ANALYSIS_START, ANALYSIS_END,
                       "analysis_monthly_returns_sbwgu")[SBWGU]
    fx = (rates["usd_dkk"] / rates["usd_dkk"].shift(1)).reindex(unhedged.index)
    if fx.isna().any():
        raise ValueError("analysis_monthly_returns_sbwgu: no previous month-end USD/DKK for every month")
    return pd.DataFrame({f"{SBWGU}_unhedged": unhedged,
                         f"{SBWGU}_hedged": unhedged + rates.loc[unhedged.index, "carry"],
                         f"{SBWGU}_unhedged_dkk": (1 + unhedged) * fx - 1})


def build_training_returns(levels) -> pd.DataFrame:
    return _window(monthly_returns(levels, TRAINING_TICKERS), TRAINING_START, TRAINING_END,
                   "training_monthly_returns_unhedged")


def build_spx_daily(levels) -> pd.DataFrame:
    spx = levels["SPX"].loc[SPX_DAILY_START:DAILY_END]
    df = spx.to_frame("SPX")
    df.index.name = "Date"
    return df


def build_spx_total_return(tr: pd.Series, dtb3: pd.Series) -> pd.DataFrame:
    tr = tr.loc[TR_START:DAILY_END]
    df = pd.DataFrame({"SPX_TR": tr, "spx_tr_ret": tr.pct_change(),
                       "spx_tr_excess_ret": spx_excess_returns(tr, dtb3)})
    df.index.name = "Date"
    return df


def build_daily_market_series(levels) -> pd.DataFrame:
    series = {"SPX": levels["SPX"], **{s: read_fred(s) for s in MARKET_FRED_DAILY}}
    df = pd.concat(series, axis=1, sort=True).loc[MARKET_DAILY_START:DAILY_END]
    df.index.name = "Date"
    baa = _month_start(read_fred("BAA"))
    previous_month = (df.index.to_period("M") - 1).to_timestamp()
    df["baa_monthly_lagged"] = baa.reindex(previous_month).to_numpy()
    if df["baa_monthly_lagged"].isna().any():
        raise ValueError("training_daily_market_series: BAA missing for a previous month")
    return df


def build_fred_series() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    daily = {s: read_fred(s) for s in ("DGS10", "VIXCLS", "VXOCLS")}
    monthly = {s: _month_start(read_fred(s)) for s in ("BAA", "GS10", "TB3MS")}
    cols = {
        "DGS10_end": month_end(daily["DGS10"]),
        "BAA": monthly["BAA"],
        "GS10": monthly["GS10"],
        "TB3MS": monthly["TB3MS"],
        "VIXCLS_end": month_end(daily["VIXCLS"]),
        "VIXCLS_mean": month_agg(daily["VIXCLS"], "mean"),
        "VIXCLS_max": month_agg(daily["VIXCLS"], "max"),
        "VXOCLS_end": month_end(daily["VXOCLS"]),
        "VXOCLS_mean": month_agg(daily["VXOCLS"], "mean"),
    }
    index = pd.period_range(TRAINING_START, TRAINING_END, freq="M").to_timestamp()
    df = pd.DataFrame({k: v.reindex(index) for k, v in cols.items()})
    df.index.name = "Date"
    vol_cols = [c for c in df.columns if c.startswith(("VIXCLS", "VXOCLS"))]
    return _window(df, TRAINING_START, TRAINING_END, "training_monthly_fred_series", allow_na=tuple(vol_cols)), daily


def _realised_vol(changes: pd.Series, scale: float) -> tuple[pd.Series, pd.Series]:
    return month_agg(changes, "std") * np.sqrt(TRADING_DAYS) * scale, month_agg(changes, "count")


def build_regime_features(levels, fred_monthly: pd.DataFrame, fred_daily: dict[str, pd.Series]) -> pd.DataFrame:
    spx_logret = np.log(levels["SPX"]).diff().dropna()
    dgs10_chg = fred_daily["DGS10"].diff().dropna()
    eq_rvol, eq_n = _realised_vol(spx_logret, 100.0)
    bond_rvol, bond_n = _realised_vol(dgs10_chg, 1.0)
    dgs10_end = month_end(fred_daily["DGS10"])

    index = fred_monthly.index
    f = pd.DataFrame(index=index)
    f["eq_rvol_1m"] = eq_rvol.reindex(index)
    f["bond_rvol_1m"] = bond_rvol.reindex(index)
    f["yield_chg_12m"] = dgs10_end.diff(12).reindex(index)
    f["credit_spread"] = fred_monthly["BAA"] - fred_monthly["GS10"]
    f["term_spread"] = fred_monthly["GS10"] - fred_monthly["TB3MS"]
    f["dgs10_level"] = fred_monthly["DGS10_end"]
    f["vix_month_end"] = fred_monthly["VIXCLS_end"]
    f["vix_mean"] = fred_monthly["VIXCLS_mean"]
    f["vix_max"] = fred_monthly["VIXCLS_max"]
    f["vxo_month_end"] = fred_monthly["VXOCLS_end"]
    f["vxo_mean"] = fred_monthly["VXOCLS_mean"]
    f["eq_rvol_nobs"] = eq_n.reindex(index).fillna(0).astype(int)
    f["bond_rvol_nobs"] = bond_n.reindex(index).fillna(0).astype(int)
    f["rvol_low_obs"] = (f["eq_rvol_nobs"] < MIN_DAILY_OBS) | (f["bond_rvol_nobs"] < MIN_DAILY_OBS)
    comparison = ("vix_month_end", "vix_mean", "vix_max", "vxo_month_end", "vxo_mean")
    return _window(f, TRAINING_START, TRAINING_END, "training_monthly_regime_features", allow_na=comparison)


def par_bond_duration_convexity(y, maturity: int = TREASURY_MATURITY, freq: int = TREASURY_COUPONS):
    n = freq * maturity
    v = 1 / (1 + y / freq)
    duration = (1 - v**n) / y
    convexity = 2 / y**2 * (1 - v**n) - 2 * maturity * v ** (n + 1) / y
    return duration, convexity


def treasury_10y_returns(dgs10: pd.Series) -> pd.Series:
    y = dgs10.dropna() / 100
    prev, dy = y.shift(1), y.diff()
    days = y.index.to_series().diff().dt.days
    duration, convexity = par_bond_duration_convexity(prev)
    return (prev * days / DAY_COUNT - duration * dy + 0.5 * convexity * dy**2).rename("ust10_ret")


def _ewm(x: pd.Series, halflife: float) -> pd.Series:
    return x.ewm(halflife=halflife, adjust=True).mean()


def ewm_downside_deviation(returns: pd.Series, halflife: float) -> pd.Series:
    return np.sqrt(_ewm(np.minimum(returns, 0.0) ** 2, halflife))


def ewm_log_downside_deviation(returns: pd.Series, halflife: float) -> pd.Series:
    with np.errstate(divide="ignore"):
        return np.log(ewm_downside_deviation(returns, halflife))


def ewm_sortino(returns: pd.Series, halflife: float) -> pd.Series:
    return _ewm(returns, halflife) / ewm_downside_deviation(returns, halflife)


def equity_source(source: str | None = None) -> str:
    source = EQUITY_RETURNS if source is None else source
    if source not in EQUITY_SOURCES:
        raise ValueError(f"equity return source {source!r}; known: {', '.join(EQUITY_SOURCES)}")
    return source


def regime_feature(name: str, source: str | None = None) -> str:
    return name + EQUITY_SOURCES[equity_source(source)] if name in EQUITY_FEATURES else name


def regime_feature_inputs(levels) -> tuple[pd.Series, dict[str, pd.Series], dict[str, pd.Series]]:
    daily = {s: read_fred(s) for s in ("DGS10", "DTB3", "DBAA", "VIXCLS")}
    daily["SPX_TR"] = read_spx_total_return()["SPX_TR"]
    monthly = {s: _month_start(read_fred(s)) for s in ("BAA", "GS10")}
    return levels["SPX"], daily, monthly


def _as_of(s: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    return s.dropna().reindex(s.index.union(dates)).ffill().reindex(dates)


def spx_excess_returns(spx: pd.Series, dtb3: pd.Series) -> pd.Series:
    spx, dtb3 = spx.dropna(), dtb3.dropna()
    dates = spx.index
    rf = _as_of(dtb3, dates).shift(1) / 100 * dates.to_series().diff().dt.days / DAY_COUNT
    return (spx.pct_change() - rf).iloc[1:]


def daily_regime_features_full(spx: pd.Series, daily: dict[str, pd.Series],
                               monthly: dict[str, pd.Series]) -> pd.DataFrame:
    start = pd.Timestamp(FEATURE_BURN_IN_START)
    spx = spx.loc[start:DAILY_END]
    daily = {k: v.loc[start:DAILY_END].dropna() for k, v in daily.items()}
    dates = daily["SPX_TR"].index

    eq = spx_excess_returns(spx, daily["DTB3"])
    eq_tr = spx_excess_returns(daily["SPX_TR"], daily["DTB3"])
    bond = treasury_10y_returns(daily["DGS10"]).iloc[1:]
    dgs10, dtb3, dbaa = daily["DGS10"], daily["DTB3"], daily["DBAA"]
    term = (dgs10 - dtb3).dropna()
    credit_daily = (dbaa - dgs10).dropna()
    spread_monthly = (monthly["BAA"] - monthly["GS10"]).dropna()
    previous_month = (dates.to_period("M") - 1).to_timestamp()
    credit_lagged = pd.Series(spread_monthly.reindex(previous_month).to_numpy(), index=dates)
    if credit_lagged.isna().any():
        raise ValueError("daily regime features: BAA or GS10 missing for a previous month")

    own_calendar = {
        "eq_dd_10": ewm_log_downside_deviation(eq, 10),
        "eq_sortino_20": ewm_sortino(eq, 20),
        "eq_sortino_60": ewm_sortino(eq, 60),
        "bond_dd_10": ewm_log_downside_deviation(bond, 10),
        "yield_trend_21": _ewm(dgs10.diff().dropna(), 21),
        "term_spread_21": _ewm(term, 21),
        "credit_spread_21": _ewm(credit_lagged, 21),
        "credit_spread_21_daily": _ewm(credit_daily, 21),
        "vix_10": _ewm(np.log(daily["VIXCLS"]), 10),
        "eq_dd_10_tr": ewm_log_downside_deviation(eq_tr, 10),
        "eq_sortino_20_tr": ewm_sortino(eq_tr, 20),
        "eq_sortino_60_tr": ewm_sortino(eq_tr, 60),
    }
    if list(own_calendar) != list(DAILY_FEATURES):
        raise ValueError("daily regime features: columns differ from DAILY_FEATURES")
    out = pd.DataFrame({k: _as_of(v.replace([np.inf, -np.inf], np.nan), dates) for k, v in own_calendar.items()})
    out.index.name = "Date"
    return out


def build_daily_regime_features(spx, daily, monthly) -> pd.DataFrame:
    out = daily_regime_features_full(spx, daily, monthly).loc[DAILY_FEATURES_START:DAILY_END]
    for col in out.columns:
        late = LATE_START_FEATURES.get(col)
        start = (daily[late].index.min() if late is not None else
                 pd.Timestamp(PRICE_FEATURES_DEFINED) if col in PRICE_FEATURES else out.index[0])
        if not out[col].notna().loc[start:].all():
            raise ValueError(f"training_daily_regime_features: NaN in {col} from {start.date()}")
    return out


def first_defined(features: pd.DataFrame) -> pd.Series:
    out = {}
    for c in features.columns:
        missing = features.index[features[c].isna().to_numpy()]
        out[c] = features.index[features.index > missing.max()][0] if len(missing) else features.index[0]
    return pd.Series(out)


def build_inflation() -> pd.DataFrame:
    cpi = _month_start(read_fred(CPI))
    months = pd.period_range(cpi.index[0], cpi.index[-1], freq="M").to_timestamp()
    cpi = cpi.reindex(months).rename_axis("Date")
    if cpi.iloc[:13].isna().any():
        raise ValueError(f"{CPI}: the first year is incomplete")
    yoy = cpi / cpi.shift(12) - 1
    cpi_month = pd.Series(months.strftime("%Y-%m"), index=months).where(yoy.notna()).ffill()
    df = pd.DataFrame({"CPI": cpi, "cpi_yoy": yoy,
                       "cpi_month": cpi_month.shift(CPI_PUBLICATION_LAG),
                       "inflation_yoy": yoy.ffill().shift(CPI_PUBLICATION_LAG)})
    df["inflation_yoy_12m_earlier"] = df["inflation_yoy"].shift(12)
    df["high_3pct"] = df["inflation_yoy"] > INFLATION_HIGH
    df["high_rising"] = df["inflation_yoy"] > df["inflation_yoy_12m_earlier"]
    df.index.name = "Date"
    return _window(df, TRAINING_START, TRAINING_END, "training_monthly_inflation", allow_na=("CPI", "cpi_yoy"))


def _read_dst_index(path: Path) -> pd.Series:
    raw = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    months = pd.PeriodIndex(raw["TID"].str.replace("M", "-"), freq="M").to_timestamp()
    return pd.Series(raw["INDHOLD"].astype(float).to_numpy(), index=months).sort_index()


def build_cpi_dk() -> pd.DataFrame:
    main, early = _read_dst_index(DST_CPI), _read_dst_index(DST_CPI_EARLY)
    link = main.index[0]
    before = early.loc[:link] * main.loc[link] / early.loc[link]
    cpi = pd.concat([before.iloc[:-1], main]).rename_axis("Date")
    df = pd.DataFrame({"cpi_dk": cpi, "inflation_dk": cpi.pct_change()})
    return _window(df, ANALYSIS_START, ANALYSIS_END, "analysis_monthly_cpi_dk")


def build_nber_recessions() -> pd.DataFrame:
    rec = _month_start(read_fred(NBER)).astype(int).rename("USREC").to_frame()
    if not set(rec["USREC"].unique()) <= {0, 1}:
        raise ValueError(f"{NBER}: values other than 0 and 1")
    rec.index.name = "Date"
    return _window(rec, TRAINING_START, TRAINING_END, "training_monthly_nber_recessions")


def build_private_daily(levels, usd_dkk: pd.Series, monthly_unhedged: pd.DataFrame,
                        monthly_rates: pd.DataFrame) -> pd.DataFrame:
    raw = {t: levels[t].loc[PRIVATE_DAILY_START:DAILY_END] for t in ("GDDUWI", "LEATTREU")}
    dates = raw["GDDUWI"].index.union(raw["LEATTREU"].index)
    df = pd.DataFrame({"GDDUWI": _as_of(raw["GDDUWI"], dates), "usd_dkk": _as_of(usd_dkk, dates),
                       "LEATTREU": _as_of(raw["LEATTREU"], dates)}, index=dates)
    if df.isna().any().any() or df.index[0] != pd.Timestamp(PRIVATE_DAILY_START):
        raise ValueError("analysis_daily_returns_private: a level is missing")
    df["GDDUWI_DKK"] = df["GDDUWI"] * df["usd_dkk"]
    df["GDDUWI_DKK_ret"] = df["GDDUWI_DKK"].pct_change()
    df["LEATTREU_ret"] = df["LEATTREU"].pct_change()
    df.index.name = "Date"
    months = df.iloc[1:].groupby(df.index[1:].to_period("M"))
    compounded = months[["GDDUWI_DKK_ret", "LEATTREU_ret"]].apply(lambda g: (1 + g).prod() - 1)
    compounded.index = compounded.index.to_timestamp()
    fx = monthly_rates["usd_dkk"] / monthly_rates["usd_dkk"].shift(1)
    monthly = pd.DataFrame({"GDDUWI_DKK_ret": (1 + monthly_unhedged["GDDUWI"]) * fx.reindex(monthly_unhedged.index) - 1,
                            "LEATTREU_ret": monthly_unhedged["LEATTREU"]}).loc[compounded.index]
    gap = (compounded - monthly).abs().max().max()
    if not gap <= PRIVATE_DAILY_TOL:
        raise ValueError(f"analysis_daily_returns_private: compounded daily returns differ from the monthly "
                         f"returns by {gap:.2g}")
    return df


def build_sbwgu_daily(levels, usd_dkk: pd.Series, monthly_sbwgu: pd.DataFrame) -> pd.DataFrame:
    sbwgu = levels[SBWGU].dropna().loc[SBWGU_DAILY_START:DAILY_END]
    if sbwgu.index[0] != pd.Timestamp(SBWGU_DAILY_START):
        raise ValueError(f"analysis_daily_returns_sbwgu: no SBWGU level on {SBWGU_DAILY_START}")
    gaps = sbwgu.index.to_series().diff().dt.days.iloc[1:]
    if gaps.max() > 7:
        raise ValueError(f"analysis_daily_returns_sbwgu: a gap of {gaps.max()} days in the daily SBWGU")
    dates = sbwgu.index.union(usd_dkk.dropna().loc[SBWGU_DAILY_START:DAILY_END].index)
    df = pd.DataFrame({"SBWGU": _as_of(sbwgu, dates), "usd_dkk": _as_of(usd_dkk, dates)}, index=dates)
    if df.isna().any().any():
        raise ValueError("analysis_daily_returns_sbwgu: a level is missing")
    df["SBWGU_DKK"] = df["SBWGU"] * df["usd_dkk"]
    df["SBWGU_DKK_ret"] = df["SBWGU_DKK"].pct_change()
    df.index.name = "Date"
    months = df.iloc[1:].groupby(df.index[1:].to_period("M"))["SBWGU_DKK_ret"].apply(lambda g: (1 + g).prod() - 1)
    months.index = months.index.to_timestamp()
    monthly = monthly_sbwgu[f"{SBWGU}_unhedged_dkk"]
    gap = (months.loc[monthly.index] - monthly).abs().max()
    if not gap <= PRIVATE_DAILY_TOL:
        raise ValueError(f"analysis_daily_returns_sbwgu: compounded daily returns differ from the monthly by {gap:.2g}")
    return df


def build_pension_contributions() -> pd.DataFrame:
    profile = pension_profile(read_dst_pension(), ages=AGES)
    return profile.rename(columns=PENSION_COLUMNS).set_index("Alder")


def benchmark_glidepath(strategic: pd.DataFrame) -> pd.DataFrame:
    g = strategic.set_index("Alder")
    total = g[GLIDEPATH_WEIGHTS].sum(axis=1)
    uplift = 1 + g[HEDGE_FUNDS] / g[list(HEDGE_FUND_TARGETS)].sum(axis=1)
    return pd.DataFrame({c: (g[c] * uplift if c in HEDGE_FUND_TARGETS else g[c]) / total
                         for c in BENCHMARK_CATEGORIES})


def model_glidepath(benchmark: pd.DataFrame, loan_base=MODEL_LOAN_BASE) -> pd.DataFrame:
    exposure = benchmark[[MODEL_SOURCE[t] for t in loan_base]].sum(axis=1)
    govt = benchmark[GOVT_CATEGORY] + MODEL_LOAN_RATIO * exposure
    out = {}
    for t in MODEL_COLUMNS:
        if t in MODEL_GOVT:
            out[t] = govt * MODEL_GOVT_SHARE
        elif t == MODEL_LOAN:
            out[t] = -MODEL_LOAN_RATIO * exposure
        else:
            out[t] = benchmark[MODEL_SOURCE[t]]
    return pd.DataFrame(out)


SHEETS = {
    "A0": "A0 Levels monthly", "A1": "A1 Returns unhedged", "A2": "A2 Returns hedged", "A3": "A3 Rates",
    "A4": "A4 Glidepath model",
    "T1": "T1 Regime features", "T2": "T2 FRED series", "T3": "T3 Equity returns",
    "T5": "T5 Market series daily", "T6": "T6 Regime features daily", "T7": "T7 SPX total return daily",
    "S1": "S1 Glidepath strategic", "S2": "S2 Glidepath actual", "S3": "S3 Benchmark by age",
    "S4": "S4 Pension contributions", "S5": "S5 Asset mapping",
    "R1": "R1 Metadata", "R2": "R2 Notes",
}

HEADER_ROWS = {"A0": 1, "A1": 1, "A2": 1, "A3": 4, "A4": 4, "T1": 1, "T2": 5, "T3": 5, "T5": 1, "T6": 1, "T7": 1,
               "S1": 4, "S2": 4, "S3": 1, "S4": 5, "S5": 1, "R1": 1, "R2": 1}
RATE_LEGS = ["CIBO01M", "US0001M", "SOFR30DAYAVG"]
FX = "DEXDNUS"
YIELD_BUFFER_START = "1969-01"


def _header_row(spec: SheetSpec) -> int:
    presentation = bool(spec.title or spec.subtitle or spec.table_title or spec.side_df is not None or spec.params)
    if not presentation:
        return 1
    return 5 if (spec.table_title or spec.side_title) else 4


def _first_row(key: str) -> int:
    return HEADER_ROWS[key] + 1


def _ref(key: str) -> str:
    return f"'{SHEETS[key]}'!"


def _letters(columns) -> dict[str, str]:
    return {c: get_column_letter(j + 1) for j, c in enumerate(columns)}


def _analysis_levels(levels, legs) -> pd.DataFrame:
    df = pd.DataFrame({**{t: month_end(levels[t]) for t in ANALYSIS_TICKERS}, **legs})
    return _window(df, ANALYSIS_BUFFER_START, ANALYSIS_END, "A0 levels", allow_na=("US0001M", "SOFR30DAYAVG"))


def _spec_a(levels, legs, unhedged, rates, carry: list[str]) -> list[SheetSpec]:
    a0 = _analysis_levels(levels, legs)
    col = _letters(["Date", *a0.columns])
    months = unhedged.index
    rate_months = rates.index
    a0_row = {m: _first_row("A0") + i for i, m in enumerate(a0.index)}

    a1 = pd.DataFrame({"Date": months})
    for t in ANALYSIS_TICKERS:
        a1[t] = [f"={_ref('A0')}{col[t]}{a0_row[m]}/{_ref('A0')}{col[t]}{a0_row[m] - 1}-1" for m in months]

    a3_first = _first_row("A3")
    prev = {m: a0_row[m] - 1 for m in months}
    libor_months = [m for m in months if m - pd.offsets.MonthBegin(1) <= pd.Timestamp(LIBOR_LAST_MONTH)]
    cib, lib, sofr = (f"{_ref('A0')}{col[c]}" for c in RATE_LEGS)
    a3 = pd.DataFrame({"Date": rate_months})
    a3["carry"] = [None if m not in prev else f"=({cib}{prev[m]}-{lib}{prev[m]})/1200" if m in libor_months
                   else f"=({cib}{prev[m]}-({sofr}{prev[m]}+$B$3))/1200" for m in rate_months]
    a3["cibor_md"] = [f"={cib}{prev[m]}/1200" if m in prev else None for m in rate_months]
    a3["usd_dkk"] = [f"={_ref('A0')}{col[FX]}{a0_row[m]}" for m in rate_months]
    a3_row = {m: a3_first + i for i, m in enumerate(rate_months)}

    a1_first = _first_row("A1")
    a2 = pd.DataFrame({"Date": months})
    for t in ANALYSIS_TICKERS:
        a2[t] = [f"={_ref('A1')}{col[t]}{a1_first + i}" + (f"+{_ref('A3')}B{a3_row[m]}" if t in carry else "")
                 for i, m in enumerate(months)]
    no_carry = [t for t in ANALYSIS_TICKERS if t not in carry]
    period = f"{ANALYSIS_START} to {ANALYSIS_END}"
    pct = {t: "pct" for t in ANALYSIS_TICKERS}
    return [
        SheetSpec(
            name=SHEETS["A0"], df=a0.reset_index(), frequency="monthly", unit="level",
            period=f"{ANALYSIS_BUFFER_START} to {ANALYSIS_END}",
            source=("bloomberg_extract_20260929.xlsx, bloomberg_extract_20260921.xlsx, fred/SOFR30DAYAVG.csv, "
                    "fred/DEXDNUS.csv"),
            description="Raw month-end index levels (native currency), 1M rates (% p.a.) and USD/DKK; values only",
            column_units={**{c: "pp" for c in RATE_LEGS}, FX: "text"},
            notes=["Month-end value = last observation dated within the month. 2000-09 is a buffer for the "
                   "first return. Tickers from bloomberg_extract_20260929.xlsx in native index currency; "
                   "CIBO01M and US0001M from bloomberg_extract_20260921.xlsx; SOFR30DAYAVG and DEXDNUS "
                   "(DKK per USD) from FRED."],
        ),
        SheetSpec(
            name=SHEETS["A1"], df=a1, frequency="monthly", unit="pct", period=period,
            source="analysis_monthly_returns_unhedged.csv",
            description="Monthly returns, unhedged, native currency: level(t)/level(t-1)-1 from A0",
            column_units=pct, notes=["Return(t) = A0 level(t) / A0 level(t-1) - 1."],
        ),
        SheetSpec(
            name=SHEETS["A2"], df=a2, frequency="monthly", unit="pct", period=period,
            source="analysis_monthly_returns_hedged.csv",
            description="Monthly returns, hedged to DKK: A1 + carry (A3) for USD tickers",
            column_units=pct,
            notes=[f"USD tickers: A1 + carry from A3. {', '.join(no_carry)}: A1 unchanged (zero carry)."],
        ),
        SheetSpec(
            name=SHEETS["A3"], df=a3, frequency="monthly", unit="pct",
            period=f"{ANALYSIS_BUFFER_START} to {ANALYSIS_END}",
            source="analysis_monthly_rates.csv",
            description="carry = (CIBOR 1M - USD 1M)/1200, cibor_md = CIBOR 1M/1200 (month-end rates of month t-1); usd_dkk = DKK per USD, end of month t",
            column_units={"carry": "pct", "cibor_md": "pct", "usd_dkk": "text"},
            title="Monthly rates: carry and CIBOR",
            subtitle=(f"From the A0 rates at the end of the previous month (hedge and funding set at the start of "
                      f"the month). USD 1M = US0001M to {LIBOR_LAST_MONTH}, "
                      "then SOFR30DAYAVG + the spread in B3."),
            params=[("SOFR spread (pp)", SOFR_SPREAD, "text")],
            notes=["The spread is the median LIBOR-SOFR spread over 2018-05 to 2024-09 (mean 0.153).",
                   "usd_dkk = A0 DEXDNUS of the same month (FRED, DKK per USD, month-end). 2000-09 holds only "
                   "usd_dkk, the previous month-end rate for 2000-10."],
        ),
    ]


def _daily_rows(daily: pd.DataFrame):
    row = pd.Series(np.arange(len(daily)) + _first_row("T5"), index=daily.index)
    month = daily.index.to_period("M").to_timestamp()
    first, last = row.groupby(month).min(), row.groupby(month).max()
    last_obs = {}
    for c in daily.columns:
        has = daily[c].notna().to_numpy()
        last_obs[c] = row[has].groupby(month[has]).max()
    return row, first, last, last_obs


TREASURY_NOTES = [
    f"ust10_ret: daily total return on a constant-maturity {TREASURY_MATURITY}-year par Treasury (Swinkels, 2019), "
    f"from DGS10 at the previous observation p (y_p = DGS10/100) to this row r: y_p x (Date_r - Date_p)/{DAY_COUNT} "
    "- D x (y_r - y_p) + 0.5 x C x (y_r - y_p)^2, with v = 1/(1 + y_p/2), D = (1 - v^20)/y_p and "
    "C = 2/y_p^2 x (1 - v^20) - 20 x v^21/y_p (semiannual coupons). The same series drives bond_dd_10 in T6.",
]
DAILY_FEATURE_NOTES = [
    "Values, not formulas: the EWMs are recursive over 16,000+ rows. Built by build_data.daily_regime_features_full.",
    f"EWM_h(x)_t = sum_i w^i x_(t-i) / sum_i w^i, w = 0.5^(1/h), over all observations of x from {FEATURE_BURN_IN_START[:7]} "
    "or the start of x if later (DGS10 1962-01, SPX 1969-01) (pandas ewm(halflife=h, adjust=True)), h in observations "
    "of x. DD_h(r) = SQRT(EWM_h(MIN(r, 0)^2)); Sortino_h(r) = EWM_h(r) / DD_h(r), DD in levels (Shu, Yu and Mulvey, "
    "2024). The price-based eq_* are blank before 1969-01-06.",
    "Equity (price): r = SPX(t)/SPX(t-1) - 1 - DTB3(t-1)/100 x days/365 over consecutive SPX trading days (T5). "
    "eq_dd_10 = LN(DD_10(r)), eq_sortino_20 = Sortino_20(r), eq_sortino_60 = Sortino_60(r).",
    "bond_dd_10 = LN(DD_10(ust10_ret)) on DGS10 observation days (T5 ust10_ret). yield_trend_21 = EWM_21(dgs10_chg); "
    "term_spread_21 = EWM_21(DGS10 - DTB3) on days with both.",
    "credit_spread_21 = EWM_21 over SPX days of BAA - GS10 of the previous month (FRED monthly averages). "
    "credit_spread_21_daily = EWM_21(DBAA - DGS10) on days with both, from 1986-01-02. vix_10 = EWM_10(LN(VIXCLS)), "
    "from 1990-01-02.",
    "eq_dd_10_tr, eq_sortino_20_tr, eq_sortino_60_tr: the same three on the total return excess return "
    "r = SPX_TR(t)/SPX_TR(t-1) - 1 - DTB3(t-1)/100 x days/365 (T7 spx_tr_excess_ret, from 1954-01-05).",
    f"The regime specifications use the {'total return (*_tr)' if EQUITY_RETURNS == 'total_return' else 'price'} "
    f"equity features (build_data.EQUITY_RETURNS = '{EQUITY_RETURNS}'); the "
    f"{'price-based' if EQUITY_RETURNS == 'total_return' else 'total return'} ones are kept for comparison.",
    "Each feature is computed on its own series' dates and shown on an S&P 500 trading day (T7) as its last value dated on "
    "or before that day. Units: eq_dd_10, bond_dd_10 log of a daily return; Sortino daily mean / daily DD; yield_trend_21 "
    "pp per day; spreads pp; vix_10 log points.",
]


def _treasury_formulas(daily: pd.DataFrame, row: pd.Series, col5: dict[str, str]) -> np.ndarray:
    c, a, n, f = col5["DGS10"], col5["Date"], TREASURY_COUPONS * TREASURY_MATURITY, 100 * TREASURY_COUPONS
    obs = row[daily["DGS10"].notna()]
    formulas = pd.Series(None, index=daily.index, dtype=object)
    for r_date, r, p in zip(obs.index[1:], obs.iloc[1:], obs.iloc[:-1]):
        y, dy, v = f"({c}{p}/100)", f"(({c}{r}-{c}{p})/100)", f"(1+{c}{p}/{f})"
        duration = f"(1-{v}^(-{n}))/{y}"
        convexity = f"(2/{y}^2*(1-{v}^(-{n}))-{2 * TREASURY_MATURITY}*{v}^(-{n + 1})/{y})"
        formulas[r_date] = f"={y}*({a}{r}-{a}{p})/{DAY_COUNT}-{duration}*{dy}+0.5*{convexity}*{dy}^2"
    return formulas.to_numpy()


def _spec_t(levels, daily, fred_monthly, features, training_returns, daily_features) -> list[SheetSpec]:
    row, first, last, last_obs = _daily_rows(daily)
    t5 = daily.reset_index()
    col5 = _letters([*t5.columns, "spx_logret", "dgs10_chg", "ust10_ret"])
    for name, series, fmt in (("spx_logret", "SPX", "=LN({c}{r})-LN({c}{p})"), ("dgs10_chg", "DGS10", "={c}{r}-{c}{p}")):
        obs = row[daily[series].notna()]
        formulas = pd.Series(None, index=daily.index, dtype=object)
        for r_date, r, p in zip(obs.index[1:], obs.iloc[1:], obs.iloc[:-1]):
            formulas[r_date] = fmt.format(c=col5[series], r=r, p=p)
        t5[name] = formulas.to_numpy()
    t5["ust10_ret"] = _treasury_formulas(daily, row, col5)


    months = fred_monthly.index
    t5r = _ref("T5")
    t2 = pd.DataFrame({"Date": months})
    for out, series in (("DGS10_end", "DGS10"), ("VIXCLS_end", "VIXCLS"), ("VXOCLS_end", "VXOCLS")):
        t2[out] = [f"={t5r}{col5[series]}{last_obs[series][m]}" if m in last_obs[series].index else None
                   for m in months]
    for c in ("BAA", "GS10", "TB3MS"):
        t2[c] = fred_monthly[c].to_numpy()
    for out, series, fn in (("VIXCLS_mean", "VIXCLS", "AVERAGE"), ("VIXCLS_max", "VIXCLS", "MAX"),
                            ("VXOCLS_mean", "VXOCLS", "AVERAGE")):
        t2[out] = [f"={fn}({t5r}{col5[series]}{first[m]}:{col5[series]}{last[m]})"
                   if m in last_obs[series].index else None for m in months]
    t2 = t2[["Date", *fred_monthly.columns]]
    for c in t2.columns[1:]:
        if not t2[c].isna().equals(fred_monthly[c].isna().reset_index(drop=True)):
            raise ValueError(f"T2 {c}: formula coverage differs from training_monthly_fred_series")
    buffer_months = pd.period_range(YIELD_BUFFER_START, months[0] - pd.offsets.MonthBegin(1), freq="M").to_timestamp()
    dgs10_end = month_end(read_fred("DGS10"))
    t2_side = pd.DataFrame({
        "Month": [m.strftime("%Y-%m") for m in buffer_months],
        "DGS10_end": [f"={t5r}{col5['DGS10']}{last_obs['DGS10'][m]}" if m in last_obs["DGS10"].index
                      else float(dgs10_end[m]) for m in buffer_months],
    })


    t1_first, t2_first = _first_row("T1"), _first_row("T2")
    col1, col2 = _letters(["Date", *features.columns]), _letters(t2.columns)
    side_col = get_column_letter(len(t2.columns) + 2 + 1)
    t2r = _ref("T2")
    t1 = pd.DataFrame({"Date": months})
    rng = lambda c, m: f"{t5r}{col5[c]}{first[m]}:{col5[c]}{last[m]}"
    t1["eq_rvol_1m"] = [f"=STDEV({rng('spx_logret', m)})*SQRT({TRADING_DAYS})*100" for m in months]
    t1["bond_rvol_1m"] = [f"=STDEV({rng('dgs10_chg', m)})*SQRT({TRADING_DAYS})" for m in months]
    t1["yield_chg_12m"] = [
        f"={t2r}{col2['DGS10_end']}{t2_first + i}-" + (f"{t2r}{col2['DGS10_end']}{t2_first + i - 12}" if i >= 12
                                                        else f"{t2r}{side_col}{t2_first + i}")
        for i in range(len(months))]
    t1["credit_spread"] = [f"={t2r}{col2['BAA']}{t2_first + i}-{t2r}{col2['GS10']}{t2_first + i}"
                           for i in range(len(months))]
    t1["term_spread"] = [f"={t2r}{col2['GS10']}{t2_first + i}-{t2r}{col2['TB3MS']}{t2_first + i}"
                         for i in range(len(months))]
    for out, src in (("dgs10_level", "DGS10_end"), ("vix_month_end", "VIXCLS_end"), ("vix_mean", "VIXCLS_mean"),
                     ("vix_max", "VIXCLS_max"), ("vxo_month_end", "VXOCLS_end"), ("vxo_mean", "VXOCLS_mean")):
        t1[out] = [f"={t2r}{col2[src]}{t2_first + i}" if defined else None
                   for i, defined in enumerate(fred_monthly[src].notna())]
    t1["eq_rvol_nobs"] = [f"=COUNT({rng('spx_logret', m)})" for m in months]
    t1["bond_rvol_nobs"] = [f"=COUNT({rng('dgs10_chg', m)})" for m in months]
    t1["rvol_low_obs"] = [f"=OR({col1['eq_rvol_nobs']}{t1_first + i}<{MIN_DAILY_OBS},"
                          f"{col1['bond_rvol_nobs']}{t1_first + i}<{MIN_DAILY_OBS})" for i in range(len(months))]


    lv = _window(month_end(levels["GDDUWI"]).to_frame(), "1969-12", TRAINING_END, "T3 levels")["GDDUWI"]
    t3_first = _first_row("T3")
    t3_side = pd.DataFrame({"Month": [m.strftime("%Y-%m") for m in lv.index], "GDDUWI level": lv.to_numpy()})
    lvl = get_column_letter(2 + 2 + 1)
    t3 = pd.DataFrame({"Date": training_returns.index,
                       "GDDUWI": [f"={lvl}{t3_first + i + 1}/{lvl}{t3_first + i}-1"
                                  for i in range(len(training_returns))]})

    period = f"{TRAINING_START} to {TRAINING_END}"
    feature_units = {c: "pp" for c in features.columns}
    feature_units.update(eq_rvol_nobs="int", bond_rvol_nobs="int", rvol_low_obs="int")
    return [
        SheetSpec(
            name=SHEETS["T1"], df=t1, frequency="monthly", unit="pp", period=period,
            source="training_monthly_regime_features.csv",
            description="Regime features: realised vols from T5, spreads and levels from T2",
            column_units=feature_units,
            notes=[
                "eq_rvol_1m = STDEV of the month's T5 spx_logret x SQRT(252) x 100; bond_rvol_1m = STDEV of the "
                "month's T5 dgs10_chg x SQRT(252). Blank daily cells are skipped. _nobs = COUNT of the same rows.",
                "yield_chg_12m = DGS10_end(t) - DGS10_end(t-12) from T2 (1970 uses the 1969 block in T2). "
                "credit_spread = BAA - GS10, term_spread = GS10 - TB3MS.",
                f"rvol_low_obs: fewer than {MIN_DAILY_OBS} daily observations in either vol.",
            ],
        ),
        SheetSpec(
            name=SHEETS["T2"], df=t2, frequency="monthly", unit="pp", period=period,
            source="training_monthly_fred_series.csv",
            description="Monthly FRED series: month-end, mean and max over the T5 rows; BAA, GS10, TB3MS raw",
            column_units={c: "pp" for c in t2.columns[1:]},
            title="Monthly FRED series",
            subtitle=("_end: the month's last observation in T5. _mean, _max: AVERAGE and MAX over the month's "
                      "T5 rows. BAA, GS10, TB3MS: FRED monthly averages as published (raw values)."),
            table_title="Monthly series",
            side_df=t2_side, side_title="DGS10 month-end, 1969 (buffer for yield_chg_12m)",
            side_column_units={"DGS10_end": "pp"},
            notes=["The buffer block refers to the month's last DGS10 row in T5."],
        ),
        SheetSpec(
            name=SHEETS["T3"], df=t3, frequency="monthly", unit="pct", period=period,
            source="training_monthly_returns_unhedged.csv",
            description="GDDUWI monthly returns (USD, unhedged) from the month-end levels block",
            column_units={"GDDUWI": "pct"},
            title="Equity returns, training window",
            subtitle="GDDUWI (USD, unhedged): level(t) / level(t-1) - 1 from the levels block at right.",
            table_title="Monthly returns",
            side_df=t3_side, side_title="GDDUWI month-end level (1969-12 buffer)",
            side_column_units={"GDDUWI level": "level"},
        ),
        SheetSpec(
            name=SHEETS["T5"], df=t5, frequency="daily", unit="pp", period=f"{daily.index[0].date()} to {DAILY_END}",
            source="training_daily_market_series.csv",
            description="SPX and FRED daily series (raw), plus SPX log returns and DGS10 daily changes (formulas)",
            column_units={"SPX": "level", "spx_logret": "pct", "dgs10_chg": "pp", "ust10_ret": "pct"},
            notes=["One row per date with an observation of any series; blank = no observation. spx_logret = "
                   "LN(SPX) - LN(previous SPX), dgs10_chg = DGS10 - previous DGS10, where previous is the last "
                   "row above with an observation of that series. baa_monthly_lagged: FRED BAA of the previous month.",
                   *TREASURY_NOTES],
        ),
        SheetSpec(
            name=SHEETS["T6"], df=daily_features.reset_index(), frequency="daily", unit="dec4",
            period=f"{daily_features.index[0].date()} to {daily_features.index[-1].date()}",
            source="training_daily_regime_features.csv",
            description="Daily regime features (values; recursive EWMs are not written as formulas)",
            column_units={"eq_dd_10": "dec4", "bond_dd_10": "dec4", "term_spread_21": "pp", "credit_spread_21": "pp",
                          "credit_spread_21_daily": "pp", "vix_10": "dec4", "eq_dd_10_tr": "dec4"},
            notes=DAILY_FEATURE_NOTES,
        ),
    ]


def _spec_total_return(total_return: pd.DataFrame, dtb3: pd.Series) -> SheetSpec:
    dates = total_return.index
    columns = ["Date", "SPX_TR", "DTB3_prev", "spx_tr_ret", "spx_tr_excess_ret"]
    col = _letters(columns)
    rows = _first_row("T7") + np.arange(len(dates))
    ret = [None] + [f"={col['SPX_TR']}{r}/{col['SPX_TR']}{r - 1}-1" for r in rows[1:]]
    dtb3_prev = _as_of(dtb3.dropna(), dates).shift(1).to_numpy()
    excess = [None] + [f"={col['spx_tr_ret']}{r}-{col['DTB3_prev']}{r}/100*({col['Date']}{r}-{col['Date']}{r - 1})"
                       f"/{DAY_COUNT}" if not np.isnan(rf) else None for r, rf in zip(rows[1:], dtb3_prev[1:])]
    df = pd.DataFrame({"Date": dates, "SPX_TR": total_return["SPX_TR"].to_numpy(), "DTB3_prev": dtb3_prev,
                       "spx_tr_ret": ret, "spx_tr_excess_ret": excess}, columns=columns)
    return SheetSpec(
        name=SHEETS["T7"], df=df, frequency="daily", unit="pct", period=f"{dates[0].date()} to {dates[-1].date()}",
        source="training_daily_spx_total_return.csv",
        description="SPX total return index (raw), daily return and excess return over DTB3 (formulas)",
        column_units={"SPX_TR": "level", "DTB3_prev": "pp", "spx_tr_ret": "pct", "spx_tr_excess_ret": "pct"},
        notes=["SPX_TR: Bloomberg SPX Index, field TOT_RETURN_INDEX_GROSS_DVDS (gross dividends), daily from "
               f"{TR_START}, from {TR_EXTRACT.name}. DTB3_prev: FRED DTB3, the last observation dated on or "
               "before the previous row's date (raw value; blank before DTB3 starts, 1954-01-04).",
               f"spx_tr_ret = SPX_TR / previous SPX_TR - 1; spx_tr_excess_ret = spx_tr_ret - DTB3_prev/100 x "
               f"(Date - previous Date)/{DAY_COUNT}, blank without DTB3_prev. The T6 eq_*_tr features are built "
               "from spx_tr_excess_ret.",
               "Checks in build_data.py (not in the file), from 1969-01-02: the daily returns equal those of the same "
               f"field from 1969 in the same file (the earlier extract's series, on another base) within {TR_1969_TOL:g}, "
               f"and the field DAY_TO_DAY_TOT_RETURN_GROSS_DVDS within {TR_DTD_TOL:g}pp, on every day, and correlate "
               f"with SPXT Index (from 1989-09-11) by at least {TR_SPXT_MIN_CORR:g}."],
    )


GLIDEPATH_TITLES = {
    "strategic": ("Sampension 3 i 1 Livspension, moderat risiko: STRATEGISK allokering",
                  "Benchmark for Strategi A. Kilde: faktaompension.dk, september 2026."),
    "actual": ("Sampension 3 i 1 Livspension, moderat risiko: FAKTISK allokering",
               "Oejebliksbillede. Afvigelsen er strukturel, ikke taktisk, se R2 Notes."),
}
GLIDEPATH_NOTES = [
    "Kilde: data/raw/sampension/sampension_glidepath.xlsx, ark '{sheet}' (faktaompension.dk, 'Min Pensionsrisiko').",
    "Direkte aflaest for alder 25 og 50 til 66. Alder 26-49 er udfyldt fladt: 18-51 aarige har samme "
    "aktivallokering (Sampensions aarsrapport 2025). Alder 67 = alder 66.",
    "Vaegtene er afrundet til en decimal i kilden, saa 'I alt' ligger mellem 99,7% og 100,1%. S3 normaliserer.",
]
PENSION_NOTES = [
    "BEMAERKNINGER",
    "Tallene er 'sektorer i alt'. Sampensions kundegruppe er overvejende kommunalt og statsligt ansatte, hvor "
    "pensionsbidraget typisk er 15 til 16 procent mod cirka 12 procent i det private. Filtreres LONS50 paa "
    "sektor i stedet, vil indbetalingen ligge hoejere. Overvej at hente 'Stat' og 'Kommuner og regioner' separat.",
    "ATP indgaar i tallet. LONS50 har ingen variant uden ATP. ATP er et fast kronebeloeb, ikke en procentsats, "
    "og udgoer cirka 5 procent af den samlede indbetaling. Det overvurderer indbetalingen tilsvarende, men "
    "paavirker ikke forskellen mellem strategi A, B og C.",
    "Kun ni punkter er faktiske DST-tal. Resten er lineaert interpoleret mellem baandenes midtpunkter.",
    "Over alder 62 er profilen holdt flad, da oeverste baand hedder '60 aar og derover'.",
    "Tallene er i 2024-kroner uden reallonsvaekst. Aldersprofilen fanger karriereforloebet, ikke den generelle "
    "produktivitetsvaekst. Historisk dansk reallonsvaekst er cirka 1 til 1,5 procent aarligt og boer laegges oveni.",
    "Standardtime er valgt frem for praesteret time, da den er renset for overtid og fravaer. "
    "160,21 standardtimer pr. maaned svarer til 37 timer pr. uge (B3).",
]


def _glidepath_spec(kind: str, g: pd.DataFrame) -> SheetSpec:
    key = "S1" if kind == "strategic" else "S2"
    first = _first_row(key)
    df = g.copy()
    lo, hi = (get_column_letter(list(df.columns).index(c) + 1) for c in (GLIDEPATH_WEIGHTS[0], GLIDEPATH_WEIGHTS[-1]))
    df.insert(list(df.columns).index(GLIDEPATH_WEIGHTS[-1]) + 1, GLIDEPATH_TOTAL,
              [f"=SUM({lo}{first + i}:{hi}{first + i})" for i in range(len(df))])
    title, subtitle = GLIDEPATH_TITLES[kind]
    units = {GLIDEPATH_TOTAL: "pct1"}
    if "Risikotal" in df.columns:
        units["Risikotal"] = "pp"
    return SheetSpec(
        name=SHEETS[key], df=df, frequency="static", unit="pct1", period="Alder 25 to 67",
        source=f"sampension_glidepath.xlsx ('{GLIDEPATH_SHEETS[kind]}')",
        description=f"{'Strategic' if kind == 'strategic' else 'Actual'} glidepath, source weights; I alt = SUM",
        column_units=units, title=title, subtitle=subtitle,
        notes=[n.format(sheet=GLIDEPATH_SHEETS[kind]) for n in GLIDEPATH_NOTES],
    )


def _benchmark_spec(strategic: pd.DataFrame) -> SheetSpec:
    s1, first = _ref("S1"), _first_row("S1")
    col = _letters(strategic.columns[:11].tolist() + [GLIDEPATH_TOTAL])
    rows = []
    for i, age in enumerate(strategic["Alder"]):
        r = first + i
        alternatives = "+".join(f"{s1}{col[c]}{r}" for c in HEDGE_FUND_TARGETS)
        row = {"Alder": int(age)}
        for c in BENCHMARK_CATEGORIES:
            uplift = f"*(1+{s1}{col[HEDGE_FUNDS]}{r}/({alternatives}))" if c in HEDGE_FUND_TARGETS else ""
            row[c] = f"={s1}{col[c]}{r}{uplift}/{s1}{col[GLIDEPATH_TOTAL]}{r}"
        rows.append(row)
    return SheetSpec(
        name=SHEETS["S3"], df=pd.DataFrame(rows), frequency="static", unit="pct", period="Alder 25 to 67",
        source="static_benchmark_glidepath_by_age.csv",
        description="Benchmark weights in Sampension's categories from S1: normalised, Hedgefonde redistributed",
        column_units={c: "pct" for c in BENCHMARK_CATEGORIES},
        notes=[
            "Vaegt = S1-vaegt / S1 'I alt'.",
            "Hedgefonde fordeles proportionalt paa Private equity, Infrastruktur og Ejendomme: "
            "vaegt x (1 + Hedgefonde / (Private equity + Infrastruktur + Ejendomme)).",
            "A4 oversaetter kategorierne til tickers.",
        ],
    )


def _model_spec(model: pd.DataFrame) -> SheetSpec:
    s3, s3_first = _ref("S3"), _first_row("S3")
    col = _letters(["Alder", *BENCHMARK_CATEGORIES])
    rows = []
    for i, age in enumerate(model.index):
        w = {c: f"{s3}{col[c]}{s3_first + i}" for c in BENCHMARK_CATEGORIES}
        exposure = "+".join(w[MODEL_SOURCE[t]] for t in MODEL_LOAN_BASE)
        govt = f"=({w[GOVT_CATEGORY]}+$B$3*({exposure}))*{MODEL_GOVT_SHARE}"
        row = {"Alder": int(age)}
        for t in model.columns:
            if t in MODEL_GOVT:
                row[t] = govt
            elif t == MODEL_LOAN:
                row[t] = f"=-$B$3*({exposure})"
            else:
                row[t] = f"={w[MODEL_SOURCE[t]]}"
        rows.append(row)
    return SheetSpec(
        name=SHEETS["A4"], df=pd.DataFrame(rows), frequency="static", unit="pct", period="Alder 25 to 67",
        source="static_benchmark_glidepath_model_by_age.csv",
        description="Model weights in tickers from S3; government/mortgage grossed up by a CIBOR loan",
        column_units={t: "pct" for t in model.columns},
        title="Model glidepath",
        subtitle=("E = Globale aktier + Emerging markets aktier + High-yield obligationer + Emerging markets "
                  "statsobligationer + Private equity (S3). LOAN_CIBOR = -B3 x E; "
                  "G = Stats- og realkreditobligationer (S3) + B3 x E; LEATTREU = NYKRINDX = G / 2. "
                  "Other tickers = their S3 category."),
        params=[("Loan / E", MODEL_LOAN_RATIO, "pct")],
        notes=["The loan is financed at CIBOR 1M (cibor_md in A3). Rows sum to 1: the loan offsets the extra B3 x E in G.",
               "Categories: GDDUWI = Globale aktier, GDUEEGF = Emerging markets aktier, LGCPTRUU = Investment grade, "
               "LG30TRUU = High-yield, JPEIGLBL = EM statsobligationer, LPX50TR = Private equity, "
               "NMX30UT = Infrastruktur, RUGL = Ejendomme."],
    )


def _first_last(s: pd.Series) -> tuple[str, str]:
    return s.index.min().strftime("%Y-%m-%d"), s.index.max().strftime("%Y-%m-%d")


def _metadata_spec(levels, model_columns) -> SheetSpec:
    rates = read_rates_extract()
    a4, a4_first = _ref("A4"), _first_row("A4")
    a4_col = _letters(["Alder", *model_columns])
    bbg, bbg_old = "bloomberg_extract_20260929.xlsx", "bloomberg_extract_20260921.xlsx"
    rows = [

        ("Globale aktier", "GDDUWI", "MSCI Daily TR Gross World", "TR gross", "USD", bbg, "Kerne", "Globale aktier"),
        ("Emerging markets aktier", "GDUEEGF", "MSCI Daily TR Gross EM", "TR gross", "USD", bbg, "Kerne",
         "Emerging markets aktier"),
        ("Danske realkreditobligationer", "NYKRINDX", "Nykredit Realkreditindeks", "TR", "DKK", bbg, "Kerne",
         "in benchmark, 50% of gross Stats- og realkreditobligationer"),
        ("Investment grade", "LGCPTRUU", "Bloomberg Global Agg Corporate TR", "TR", "USD", bbg, "Kerne",
         "Investment grade obligationer"),
        ("High yield", "LG30TRUU", "Bloomberg Global High Yield TR", "TR", "USD", bbg, "Kerne",
         "High-yield obligationer"),
        ("EM statsobligationer", "JPEIGLBL", "JPMorgan EMBI Global", "TR", "USD", bbg, "Kerne",
         "Emerging markets statsobligationer"),
        ("Private equity", "LPX50TR", "LPX50 Total Return", "TR", "EUR", bbg, "Kerne",
         "Private equity + andel af Hedgefonde"),
        ("Infrastruktur", "NMX30UT", "NMX30 Infrastructure Global TR", "TR", "USD", bbg, "Kerne",
         "Infrastruktur + andel af Hedgefonde"),
        ("Ejendomme", "RUGL", "FTSE EPRA Nareit Developed TR", "TR", "USD", bbg, "Kerne",
         "Ejendomme + andel af Hedgefonde"),
        ("Euro statsobligationer", "LEATTREU", "Bloomberg Euro Aggregate Treasury TR", "TR", "EUR", bbg, "Kerne",
         "in benchmark, 50% of gross Stats- og realkreditobligationer"),
        ("Laan", MODEL_LOAN, "Laan finansieret til CIBOR 1M (cibor_md)", "Laan", "DKK", "-", "Kerne",
         f"-{MODEL_LOAN_RATIO:.0%} af E (GDDUWI + GDUEEGF + LG30TRUU + JPEIGLBL + LPX50TR)"),
        ("Hedgefonde", "-", "Ingen kilde fundet", "-", "-", "-", "Mangler",
         "Fordeles proportionalt paa PE, infrastruktur og ejendomme (S3)"),
        ("1M CIBOR", "CIBO01M", "1-maaneds CIBOR, DKK-ben i carry", "Rente", "DKK", bbg_old, "Carry", "-"),
        ("1M USD LIBOR", "US0001M", f"1-maaneds USD LIBOR, USD-ben til {LIBOR_LAST_MONTH}", "Rente", "USD", bbg_old,
         "Carry", "-"),
        ("SOFR 30-dages gns.", "SOFR30DAYAVG", f"30-Day Average SOFR, USD-ben fra 2024-10 (+{SOFR_SPREAD})", "Rente",
         "USD", "fred/SOFR30DAYAVG.csv", "Carry", "-"),
        ("USD/DKK", "DEXDNUS", "Danish Kroner to One U.S. Dollar, daglig", "Valuta", "DKK", "fred/DEXDNUS.csv",
         "usd_dkk i A3 (uhedgede DKK-afkast)", "-"),
        ("S&P 500", "SPX", "S&P 500, prisindeks, daglig", "Pris", "USD", bbg,
         "eq_rvol_1m; T6 eq_*" + (" (sammenligning)" if EQUITY_RETURNS == "total_return" else " (regime)"), "-"),
        ("S&P 500 total return", "SPX_TR", "S&P 500, total return brutto udbytte (SPX Index "
         "TOT_RETURN_INDEX_GROSS_DVDS), daglig", "TR gross", "USD", TR_EXTRACT.name,
         "T6 eq_*_tr" + (" (regime)" if EQUITY_RETURNS == "total_return" else " (sammenligning)") + "; T7", "-"),
        ("10-aarig statsrente", "DGS10", "10-Year Treasury Constant Maturity, daglig", "Rente", "USD",
         "fred/DGS10.csv", "Regime (bond_rvol_1m, yield_chg_12m, dgs10_level; T5 ust10_ret; T6 bond_dd_10, yield_trend_21, "
         "term_spread_21, credit_spread_21_daily)", "-"),
        ("3-maaneders T-bill", "DTB3", "3-Month Treasury Bill, secondary market, daglig", "Rente", "USD",
         "fred/DTB3.csv", "T6 (eq_* excess returns, term_spread_21)", "-"),
        ("Baa-virksomhedsobligationer", "DBAA", "Moody's Seasoned Baa Corporate Bond Yield, daglig", "Rente", "USD",
         "fred/DBAA.csv", "T6 credit_spread_21_daily", "-"),
        ("Baa, maanedlig", "BAA", "Moody's Seasoned Baa Corporate Bond Yield, maanedsgennemsnit", "Rente", "USD",
         "fred/BAA.csv", "Regime (credit_spread); baa_monthly_lagged i T5; T6 credit_spread_21", "-"),
        ("10-aarig statsrente, maanedlig", "GS10", "10-Year Treasury Constant Maturity, maanedsgennemsnit", "Rente",
         "USD", "fred/GS10.csv", "Regime (credit_spread, term_spread); T6 credit_spread_21", "-"),
        ("3-maaneders T-bill, maanedlig", "TB3MS", "3-Month Treasury Bill, maanedsgennemsnit", "Rente", "USD",
         "fred/TB3MS.csv", "Regime (term_spread)", "-"),
        ("VIX", "VIXCLS", "CBOE Volatility Index, daglig", "Indikator", "USD", "fred/VIXCLS.csv",
         "Sammenligning (vix_*); T6 vix_10", "-"),
        ("VXO", "VXOCLS", "CBOE S&P 100 Volatility Index, daglig, ophoert 2021-09", "Indikator", "USD",
         "fred/VXOCLS.csv", "Sammenligning (vxo_*)", "-"),
    ]
    series = {**levels, **rates, "SPX_TR": read_spx_total_return()["SPX_TR"]}
    records = []
    for kategori, ticker, beskrivelse, typ, valuta, kilde, rolle, benchmark in rows:
        if ticker in series:
            start, slut = _first_last(series[ticker])
        elif kilde.startswith("fred/"):
            start, slut = _first_last(read_fred(ticker))
        else:
            start = slut = None
        if ticker in model_columns:
            weight = f"={a4}{a4_col[ticker]}{a4_first}"
        elif ticker == "-":
            weight = f"={_ref('S1')}{get_column_letter(GLIDEPATH_WEIGHTS.index(HEDGE_FUNDS) + 2)}{_first_row('S1')}"
        else:
            weight = None
        records.append({"Kategori": kategori, "Ticker": ticker, "Beskrivelse": beskrivelse, "Type": typ,
                        "Valuta": valuta, "Kilde": kilde, "Start": start, "Slut": slut, "Rolle": rolle,
                        "Benchmark": benchmark, "Vaegt ved alder 25": weight})
    return SheetSpec(
        name=SHEETS["R1"], df=pd.DataFrame(records), frequency="static", unit="text",
        source="data/raw/", description="Series overview: source, first/last raw observation, role, benchmark weight",
        column_units={"Vaegt ved alder 25": "pct"},
        notes=["Start/Slut: foerste og sidste observation i den raa kildefil. Vaegt ved alder 25: A4 (model); "
               "Hedgefonde: S1 (kildevaegt, foer fordeling)."],
    )


NOTES = [
    ("Genopbygning 2026-09-29",
     "Alle byggede CSV-filer i data/processed/ laves af src/build_data.py fra data/raw/. Arbejdsbogen genskaber "
     "dem med formler, der refererer til raa vaerdier i A0, T2, T3, T5, T7, S1 og S4. Formlerne har ingen gemte "
     "vaerdier og beregnes naar filen aabnes i Excel."),
    ("Valutakorrektion",
     "I bloomberg_extract_20260921.xlsx var GDUEEGF og SBWGU DKK-denominerede (USD-indeks x USD/DKK). Siden "
     "genopbygningen 2026-09-29 bruges bloomberg_extract_20260929.xlsx, hvor begge er i USD som i kilden. "
     "analysis_monthly_regime_indicators_legacy.csv (vol_govt_mortgage_*, ret_govt_mortgage_6m) er bygget paa den "
     "DKK-denominerede SBWGU, er ikke genopbygget og er ikke med i arbejdsbogen."),
    ("Datakilder: Bloomberg",
     "bloomberg_extract_20260929.xlsx: de 10 aktivtickers i indeksets egen valuta (USD, undtagen NYKRINDX i DKK og "
     "LPX50TR og LEATTREU i EUR) samt SPX dagligt. bloomberg_extract_20260921.xlsx bruges kun til CIBO01M og US0001M."),
    ("Datakilder: S&P 500 total return",
     "bloomberg_spx_total_return_20261006.xlsx: SPX Index, felt TOT_RETURN_INDEX_GROSS_DVDS (dagligt fra "
     "1928-01-03), giver T7 og de tre aktiefeatures paa total return (eq_*_tr i T6) ved siden af dem paa "
     "prisindekset. Samme felt fra 1969-01-02 (serien fra bloomberg_spx_total_return_20261001.xlsx, paa en anden "
     "basis), feltet DAY_TO_DAY_TOT_RETURN_GROSS_DVDS og SPXT Index (fra 1989-09-11) i samme fil bruges kun "
     "som kontrol i build_data.py."),
    ("SBWGU",
     "SBWGU (FTSE WGBI) was replaced by LEATTREU in the benchmark on 2026-09-29; it remains in the raw extract. "
     "It is the private investor's bond asset, unhedged in DKK (converted with usd_dkk of A3, "
     "as GDDUWI), in analysis_monthly_returns_sbwgu.csv with its USD return and, for the carry-hedged "
     "sensitivity, its return hedged with the carry of A3 (built by build_data.py, not in this workbook)."),
    ("Datakilder: FRED",
     "data/raw/fred/: DGS10, DTB3, DBAA, VIXCLS, VXOCLS, SOFR30DAYAVG og DEXDNUS (daglige); BAA, GS10 og TB3MS "
     "(maanedsgennemsnit som publiceret). DEXDNUS (DKK pr. USD) giver usd_dkk i A3; den afviger hoejst 0,042 DKK "
     "(0,75%) fra kursen implicit i de DKK-denominerede serier i bloomberg_extract_20260921.xlsx."),
    ("Datakilder: glide path",
     "data/raw/sampension/sampension_glidepath.xlsx: faktaompension.dk (Forsikring & Pension), 'Min Pensionsrisiko', "
     "Sampension Livsforsikring A/S, 3 i 1 Livspension, moderat risiko. Hentet september 2026."),
    ("Datakilder: pension",
     "data/raw/dst/dst_lons50_pension_2024.csv: Danmarks Statistik, LONS50, 2024, 'Pension inkl. ATP pr. standard "
     "time', sektorer i alt, fastloennede, loenmodtagergrupper i alt, maend og kvinder."),
    ("Konventioner",
     "En maaneds vaerdi er sidste observation dateret i maaneden, maerket med maanedens foerste dag. Afkast = "
     "niveau(t)/niveau(t-1) - 1. Vaerdier for maaned t bruger kun data dateret i eller foer maaned t."),
    ("Hedging",
     f"carry = (CIBOR 1M - USD 1M)/1200 med renter ultimo forrige maaned (hedge og finansiering fastsaettes ved maanedens start). USD-benet er 1M LIBOR til {LIBOR_LAST_MONTH}, "
     f"derefter SOFR30DAYAVG + {SOFR_SPREAD} procentpoint (mediansspaendet mellem LIBOR og SOFR 2018-05 til "
     "2024-09; gennemsnit 0,153). Uden justeringen ville carry springe ved sammensplejsningen. Kun USD-tickers faar "
     "carry: NYKRINDX er DKK, og LPX50TR og LEATTREU er EUR (DKK/EUR-fastkurs, carry nul). Det er en "
     "enkeltvaluta-hedge mod USD; krydsvalutarisiko i multivalutaindeks som MSCI World (ca. 30% ikke-USD) fjernes ikke."),
    ("Model glide path",
     "S3 (static_benchmark_glidepath_by_age.csv) holder Sampensions kategorier, normaliseret og med Hedgefonde "
     "fordelt. A4 (static_benchmark_glidepath_model_by_age.csv) er modellens glide path i tickers: hver kategori til "
     f"sin ticker, plus et CIBOR-laan paa {MODEL_LOAN_RATIO:.0%} af E = GDDUWI + GDUEEGF + LG30TRUU + JPEIGLBL + "
     "LPX50TR (siden 2026-10-12; foer: GDDUWI + GDUEEGF + LPX50TR), som laegges oven "
     "i stats- og realkreditpositionen G. LEATTREU = NYKRINDX = G/2. Portefoeljekoden (strategi A, B og tilt) bruger A4."),
    ("Validering mod Sampension",
     "results/validation/sampension/phase2_multiyear.csv (src/validation_benchmark.py). Ikke korrigeret for: Sampensions "
     "afkast er efter investeringsomkostninger (ca. 0,4-0,7% om aaret), modellen er brutto; og Sampensions glide path "
     "var anderledes foer 2024 (fladt til alder 42 i 2021-2022, til alder 50 i 2023), saa for de aar er den unge "
     "pulje den reneste sammenligning."),
    ("Hedgefonde mangler",
     "1,4% af portefoeljen ved alder 25, ingen brugbar kilde. Vaegten fordeles proportionalt paa private equity, "
     "infrastruktur og ejendomme (S3). Posten handles alligevel ikke af modellen paa grund af likviditet."),
    ("Glide path",
     "Fladt 18 til 51 aar, nedtrapning 52 til 66, fladt fra 66. Globale aktier falder ca. 2 procentpoint pr. aar, "
     "fra 50% til 19,9%. Raekkesummer 99,7% til 100,1% pga. afrunding i kilden; S3 normaliserer. Samlet eksponering "
     "overstiger 100% (107,8% ved alder 25, 103,1% ved 66): portefoeljen er gearet."),
    ("Afvigelse faktisk mod strategisk",
     "Afvigelsen er strukturel, ikke taktisk. Den relative afvigelse er naesten konstant paa tvaers af alle aldre: "
     "private equity -32%, high yield -22%, globale aktier +4%. Det peger paa underinvestering i private equity "
     "(kapitaltilsagn traekkes ned over tid) med modsvarende overvaegt i stat. Tallene kan derfor IKKE bruges til "
     "at kalibrere det tilladte taktiske interval direkte."),
    ("Aabne punkter",
     "1. Afvigelsesinterval: forslag +/-5 procentpoint paa aktiekurven, alternativer laast, og baandbredden koert som "
     "foelsomhedsdimension (2,5 / 5 / 10 procentpoint). 2. Hedge ratio pr. aktivklasse: mange kasser hedger "
     "obligationer fuldt og aktier kun delvist. 3. Handelsomkostninger: antages, fx 10 til 30 basispunkter "
     "afhaengigt af aktivklasse."),
]


def workbook_specs(levels, legs, built, asset_mapping) -> list[SheetSpec]:
    strategic, actual = read_glidepath("strategic"), read_glidepath("actual")
    fred_monthly = built["training_monthly_fred_series.csv"]
    model = built["static_benchmark_glidepath_model_by_age.csv"]
    specs = [
        *_spec_a(levels, legs, built["analysis_monthly_returns_unhedged.csv"], built["analysis_monthly_rates.csv"],
                 carry_tickers(asset_mapping)),
        _model_spec(model),
        *_spec_t(levels, built["training_daily_market_series.csv"], fred_monthly,
                 built["training_monthly_regime_features.csv"], built["training_monthly_returns_unhedged.csv"],
                 built["training_daily_regime_features.csv"]),
        _spec_total_return(built["training_daily_spx_total_return.csv"], read_fred("DTB3")),
        _glidepath_spec("strategic", strategic),
        _glidepath_spec("actual", actual),
        _benchmark_spec(strategic),
        pension_contributions_spec(read_dst_pension(), name=SHEETS["S4"], notes=PENSION_NOTES),
        SheetSpec(name=SHEETS["S5"], df=asset_mapping.reset_index(), frequency="static", unit="text",
                  source="static_asset_mapping.csv", description="Group, tradability, currency and hedging per ticker"),
        _metadata_spec(levels, model.columns),
        SheetSpec(name=SHEETS["R2"], df=pd.DataFrame(NOTES, columns=["Emne", "Note"]), frequency="static",
                  unit="text", description="Data sources, currency correction and method notes"),
    ]
    order = list(SHEETS.values())
    if [s.name for s in specs] != order:
        raise ValueError("workbook_specs: sheets out of order")
    for key, name in SHEETS.items():
        spec = specs[order.index(name)]
        if _header_row(spec) != HEADER_ROWS[key]:
            raise ValueError(f"{name}: header row {_header_row(spec)}, formulas assume {HEADER_ROWS[key]}")
    return specs


def write_csv(df: pd.DataFrame, path: Path, float_format: str | None = FLOAT_FORMAT) -> None:
    df.to_csv(path, float_format=float_format, date_format="%Y-%m-%d", lineterminator="\n")


def build(out_dir: Path = PROCESSED_DIR, workbook: bool = True) -> dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = read_extract()
    asset_mapping = pd.read_csv(PROCESSED_DIR / "static_asset_mapping.csv").set_index("Ticker")

    legs = monthly_rate_legs()
    rates = build_rates(legs)
    unhedged, hedged = build_analysis_returns(levels, rates, asset_mapping)
    fred_monthly, fred_daily = build_fred_series()
    total_return = read_spx_total_return()
    check_spx_total_return(total_return)
    built = {
        "analysis_monthly_returns_unhedged.csv": unhedged,
        "analysis_monthly_returns_hedged.csv": hedged,
        "analysis_monthly_rates.csv": rates,
        "analysis_monthly_returns_sbwgu.csv": build_sbwgu_returns(levels, rates),
        "training_monthly_returns_unhedged.csv": build_training_returns(levels),
        "training_daily_spx_levels.csv": build_spx_daily(levels),
        "training_daily_spx_total_return.csv": build_spx_total_return(total_return["SPX_TR"], read_fred("DTB3")),
        "training_daily_market_series.csv": build_daily_market_series(levels),
        "training_monthly_fred_series.csv": fred_monthly,
        "training_monthly_regime_features.csv": build_regime_features(levels, fred_monthly, fred_daily),
        "training_daily_regime_features.csv": build_daily_regime_features(*regime_feature_inputs(levels)),
        "training_daily_spx_excess_return_spliced.csv": build_spx_excess_return_spliced(
            total_return["SPX_TR"], read_fred("DTB3"), read_french_rf()),
        "static_pension_contributions_by_age.csv": build_pension_contributions(),
        "training_monthly_inflation.csv": build_inflation(),
        "training_monthly_nber_recessions.csv": build_nber_recessions(),
        "analysis_monthly_cpi_dk.csv": build_cpi_dk(),
        "analysis_daily_returns_private.csv": build_private_daily(levels, read_fred(FX), unhedged, rates),
    }
    built["analysis_daily_returns_sbwgu.csv"] = build_sbwgu_daily(levels, read_fred(FX),
                                                                built["analysis_monthly_returns_sbwgu.csv"])
    built["training_daily_regime_features_1937.csv"] = build_daily_regime_features_early(
        total_return["SPX_TR"], built["training_daily_spx_excess_return_spliced.csv"])
    benchmark = benchmark_glidepath(read_glidepath("strategic"))
    built["static_benchmark_glidepath_by_age.csv"] = benchmark
    built["static_benchmark_glidepath_model_by_age.csv"] = model_glidepath(benchmark)
    for name, df in built.items():
        write_csv(df, out_dir / name, float_format=None if name in FULL_PRECISION_CSVS else FLOAT_FORMAT)

    if workbook:
        write_workbook(out_dir / WORKBOOK, workbook_specs(levels, legs, built, asset_mapping))
    return built


if __name__ == "__main__":
    built = build()
    for name, df in built.items():
        first, last = (d.date() if isinstance(d, pd.Timestamp) else d for d in (df.index.min(), df.index.max()))
        print(f"{name}: {len(df)} rows, {first} to {last}")
    features = built["training_monthly_regime_features.csv"]
    flagged = features.index[features["rvol_low_obs"]]
    print(f"Months with < {MIN_DAILY_OBS} daily obs in a realised vol: "
          f"{', '.join(d.strftime('%Y-%m') for d in flagged) or 'none'}")
    full = daily_regime_features_full(*regime_feature_inputs(read_extract()))
    print(f"Daily regime features, non-NaN from (burn-in from {FEATURE_BURN_IN_START}):")
    for name, date in first_defined(full).items():
        print(f"  {name}: {date.date()}")
    print(f"Wrote {WORKBOOK} with {len(SHEETS) + 1} sheets.")
