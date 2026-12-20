import numpy as np
import openpyxl
import pandas as pd
import pytest
from openpyxl.utils import get_column_letter

from src import build_data, data

BUILT_CSVS = [
    "analysis_monthly_returns_unhedged.csv",
    "analysis_monthly_returns_hedged.csv",
    "analysis_monthly_rates.csv",
    "training_monthly_returns_unhedged.csv",
    "training_daily_spx_levels.csv",
    "training_daily_spx_total_return.csv",
    "training_daily_market_series.csv",
    "training_monthly_fred_series.csv",
    "training_monthly_regime_features.csv",
    "training_daily_regime_features.csv",
    "static_pension_contributions_by_age.csv",
    "static_benchmark_glidepath_by_age.csv",
    "static_benchmark_glidepath_model_by_age.csv",
    "training_monthly_inflation.csv",
    "training_monthly_nber_recessions.csv",
    "analysis_daily_returns_private.csv",
    "analysis_monthly_returns_sbwgu.csv",
    "analysis_daily_returns_sbwgu.csv",
    "training_daily_spx_excess_return_spliced.csv",
    "training_daily_regime_features_1937.csv",
]
WORKBOOK = data.DATA_DIR / build_data.WORKBOOK
SHEETS = build_data.SHEETS

CSV_SHEETS = {
    "A1": "analysis_monthly_returns_unhedged.csv",
    "A2": "analysis_monthly_returns_hedged.csv",
    "A3": "analysis_monthly_rates.csv",
    "T1": "training_monthly_regime_features.csv",
    "T2": "training_monthly_fred_series.csv",
    "T3": "training_monthly_returns_unhedged.csv",
}
RAW_COLUMNS = {"T2": ("BAA", "GS10", "TB3MS")}
SAMPLE_MONTHS = {
    "A": ("2008-10", "2024-09", "2024-10"),
    "T": ("1970-12", "1971-01", "1986-01", "1990-01", "2008-10", "2021-09", "2021-10"),
}
TOL = 1e-9
CSV_TOL = 0.5e-8 + TOL


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    return out, build_data.build(out_dir=out)


def _text(path):

    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("filename", BUILT_CSVS)
def test_build_reproduces_csv_exactly(rebuilt, filename):
    out, _ = rebuilt
    assert _text(out / filename) == _text(data.DATA_DIR / filename)


def _cells(path):
    wb = openpyxl.load_workbook(path, read_only=True)
    values = {ws.title: list(ws.iter_rows(values_only=True)) for ws in wb.worksheets}
    wb.close()
    return values


def test_build_reproduces_workbook_exactly(rebuilt):
    out, _ = rebuilt
    assert _cells(out / build_data.WORKBOOK) == _cells(WORKBOOK)


def test_workbook_sheets_in_order():
    wb = openpyxl.load_workbook(WORKBOOK, read_only=True)
    try:
        assert wb.sheetnames == ["0 Contents", *SHEETS.values()]
    finally:
        wb.close()


def _is_formula(v):
    return isinstance(v, str) and v.startswith("=")


@pytest.fixture(scope="module")
def sheets():
    wb = openpyxl.load_workbook(WORKBOOK, read_only=True)
    out = {}
    for key, name in SHEETS.items():
        rows = list(wb[name].iter_rows(values_only=True))
        top = build_data.HEADER_ROWS[key]
        header = rows[top - 1]
        width = next((j for j, h in enumerate(header) if h is None), len(header))
        body = []
        for r in rows[top:]:
            if r[0] is None:
                break
            body.append(list(r[:width]) + [None] * (width - len(r)))
        out[key] = pd.DataFrame(body, columns=header[:width], index=range(top + 1, top + 1 + len(body)))
    wb.close()
    return out


@pytest.mark.parametrize("key", CSV_SHEETS)
def test_formula_in_every_row_where_the_csv_has_a_value(sheets, key):
    sheet = sheets[key]
    expected = pd.read_csv(data.DATA_DIR / CSV_SHEETS[key], parse_dates=["Date"])
    assert list(sheet.columns) == list(expected.columns)
    assert pd.to_datetime(sheet["Date"]).tolist() == expected["Date"].tolist()
    for col in expected.columns[1:]:
        cells = sheet[col].tolist()
        if col in RAW_COLUMNS.get(key, ()):
            assert not any(_is_formula(v) for v in cells), f"{key} {col}"
            np.testing.assert_array_equal(np.array(cells, dtype=float), expected[col].to_numpy())
            continue
        defined = expected[col].notna().tolist()
        assert [_is_formula(v) for v in cells] == defined, f"{key} {col}"
        assert all(pd.isna(v) for v, d in zip(cells, defined) if not d), f"{key} {col}"


def test_t5_has_a_change_formula_wherever_a_previous_observation_exists(sheets):
    sheet = sheets["T5"]
    daily = pd.read_csv(data.DATA_DIR / "training_daily_market_series.csv")
    assert list(sheet.columns) == [*daily.columns, "spx_logret", "dgs10_chg", "ust10_ret"]
    assert not any(_is_formula(v) for c in daily.columns for v in sheet[c])
    for col, series in (("spx_logret", "SPX"), ("dgs10_chg", "DGS10"), ("ust10_ret", "DGS10")):
        has = daily[series].notna()
        defined = has & (has.cumsum() > 1)
        assert [_is_formula(v) for v in sheet[col]] == defined.tolist(), col


@pytest.mark.parametrize("key, columns", [
    ("A4", None), ("S1", ["I alt"]), ("S2", ["I alt"]), ("S3", None), ("S4", None),
])
def test_static_formula_columns_are_complete(sheets, key, columns):
    sheet = sheets[key]
    assert sheet.iloc[:, 0].tolist() == list(build_data.AGES)
    for col in columns or sheet.columns[1:]:
        assert all(_is_formula(v) for v in sheet[col]), f"{key} {col}"


@pytest.mark.parametrize("key, filename", [
    ("S3", "static_benchmark_glidepath_by_age.csv"), ("A4", "static_benchmark_glidepath_model_by_age.csv"),
])
def test_glidepath_sheets_mirror_their_csv(sheets, key, filename):
    csv = pd.read_csv(data.DATA_DIR / filename)
    assert list(sheets[key].columns) == list(csv.columns)


def test_s3_holds_sampension_categories_and_a4_tickers(sheets):
    assert list(sheets["S3"].columns[1:]) == build_data.BENCHMARK_CATEGORIES
    assert list(sheets["S3"].columns[1:]) == [c for c in sheets["S1"].columns[1:11] if c != "Hedgefonde"]
    assert list(sheets["A4"].columns[1:]) == build_data.MODEL_COLUMNS


def test_sbwgu_is_gone_from_the_institutional_files_and_sheets(sheets):
    for name in ("analysis_monthly_returns_hedged.csv", "analysis_monthly_returns_unhedged.csv",
                 "static_asset_mapping.csv", "static_benchmark_glidepath_model_by_age.csv"):
        text = (data.DATA_DIR / name).read_text(encoding="utf-8")
        assert "SBWGU" not in text, name
    for key in ("A0", "A1", "A2", "A4", "S5"):
        assert "SBWGU" not in sheets[key].columns, key
    assert "SBWGU" not in sheets["S5"]["Ticker"].tolist()
    assert "SBWGU" not in sheets["R1"]["Ticker"].tolist()
    assert "SBWGU" not in data.RETURN_TICKERS
    notes = " ".join(sheets["R2"]["Note"])
    assert ("SBWGU (FTSE WGBI) was replaced by LEATTREU in the benchmark on 2026-09-29; it remains in the raw "
            "extract. Since 2026-10-07 it is the private investor's bond asset") in notes
    assert "SBWGU" in build_data.read_extract()


SBWGU_COMMIT = "c47b193"


def _before_removal(name):
    import io
    import subprocess

    try:
        text = subprocess.run(["git", "show", f"{SBWGU_COMMIT}^:data/processed/{name}"], cwd=data.DATA_DIR,
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the git history is not available")
    return pd.read_csv(io.StringIO(text), index_col="Date", parse_dates=True)["SBWGU"]


def test_rebuilt_sbwgu_equals_its_series_before_removal():
    sbwgu = data.load_sbwgu()
    for column, name in (("SBWGU_hedged", "analysis_monthly_returns_hedged.csv"),
                         ("SBWGU_unhedged", "analysis_monthly_returns_unhedged.csv")):
        before = _before_removal(name)
        assert sbwgu.index.equals(before.index)
        assert (sbwgu[column] - before).abs().max() <= 1e-8, column


def test_sbwgu_hedged_is_its_usd_return_plus_the_carry(rebuilt):
    _, built = rebuilt
    sbwgu, rates = built["analysis_monthly_returns_sbwgu.csv"], built["analysis_monthly_rates.csv"]
    np.testing.assert_allclose(sbwgu["SBWGU_hedged"], sbwgu["SBWGU_unhedged"] + rates.loc[sbwgu.index, "carry"],
                               rtol=0, atol=1e-15)
    assert len(sbwgu) == data.N_MONTHS


def test_sbwgu_unhedged_dkk_is_its_usd_return_converted_as_gdduwi(rebuilt):
    _, built = rebuilt
    sbwgu, rates = built["analysis_monthly_returns_sbwgu.csv"], built["analysis_monthly_rates.csv"]
    fx = (rates["usd_dkk"] / rates["usd_dkk"].shift(1)).reindex(sbwgu.index)
    np.testing.assert_allclose(sbwgu["SBWGU_unhedged_dkk"], (1 + sbwgu["SBWGU_unhedged"]) * fx - 1, rtol=0, atol=1e-15)
    assert list(sbwgu.columns) == list(data.SBWGU_COLUMNS)


def test_a0_and_s1_hold_raw_values_only(sheets):
    for key in ("A0", "S1", "S2", "S5"):
        sheet = sheets[key].drop(columns=["I alt"], errors="ignore")
        assert not sheet.map(_is_formula).any().any(), key


@pytest.fixture(scope="module")
def excel():
    pycel = pytest.importorskip("pycel")
    return pycel.ExcelCompiler(filename=str(WORKBOOK), plugins=["tests.excel2007"])


def _sample(index, extra=()):
    n = len(index)
    picks = {0, 1, 11, 12, n // 3, n // 2, n - 2, n - 1}
    picks |= {index.get_loc(pd.Timestamp(d)) for d in extra}
    return sorted(picks)


def _evaluate(excel, key, sheet, positions, columns):
    letters = {c: get_column_letter(j + 1) for j, c in enumerate(sheet.columns)}
    out = {}
    for i in positions:
        for col in columns:
            if _is_formula(sheet[col].iloc[i]):
                out[i, col] = excel.evaluate(f"'{SHEETS[key]}'!{letters[col]}{sheet.index[i]}")
    return out


def _max_diff(values, want):
    diffs = []
    for (i, col), got in values.items():
        w = want[col].iloc[i]
        if isinstance(w, (bool, np.bool_)):
            assert got is bool(w), (i, col, got, w)
            continue
        assert isinstance(got, float | int) and not isinstance(got, bool), (i, col, got)
        diffs.append(abs(got - float(w)))
    return max(diffs) if diffs else 0.0


@pytest.mark.parametrize("key", CSV_SHEETS)
def test_sampled_formulas_match_the_built_values(rebuilt, sheets, excel, key):
    _, built = rebuilt
    want = built[CSV_SHEETS[key]]
    csv = pd.read_csv(data.DATA_DIR / CSV_SHEETS[key], parse_dates=["Date"]).set_index("Date")
    positions = _sample(want.index, SAMPLE_MONTHS[key[0]])
    if key == "T1":
        positions += [want.index.get_loc(d) for d in want.index[want["rvol_low_obs"]]]
    values = _evaluate(excel, key, sheets[key], positions, want.columns)
    assert values
    vs_python, vs_csv = _max_diff(values, want), _max_diff(values, csv)
    print(f"{SHEETS[key]}: {len(values)} cells, max |diff| vs Python {vs_python:.1e}, vs CSV {vs_csv:.1e}")
    assert vs_python <= TOL and vs_csv <= CSV_TOL


def test_sampled_t5_changes_match_the_python_definition(sheets, excel):
    daily = pd.read_csv(data.DATA_DIR / "training_daily_market_series.csv")
    dgs10 = daily.set_index(pd.to_datetime(daily["Date"]))["DGS10"]
    want = pd.DataFrame({
        "spx_logret": np.log(daily["SPX"].dropna()).diff(),
        "dgs10_chg": daily["DGS10"].dropna().diff(),
        "ust10_ret": pd.Series(build_data.treasury_10y_returns(dgs10).to_numpy(), index=daily.index[dgs10.notna()]),
    }).reindex(daily.index)
    gaps = [daily.index[daily["SPX"].isna()][5] + 1, daily.index[daily["DGS10"].isna()][5] + 1]
    positions = _sample(pd.Index(daily["Date"].map(pd.Timestamp))) + gaps
    values = _evaluate(excel, "T5", sheets["T5"], positions, want.columns)
    print(f"{SHEETS['T5']}: {len(values)} cells, max |diff| vs Python {_max_diff(values, want):.1e}")
    assert _max_diff(values, want) <= TOL


def test_sampled_static_formulas_match(rebuilt, sheets, excel):
    _, built = rebuilt
    ages = list(build_data.AGES)
    positions = [0, 26, 27, 30, 41, 42]
    for kind, key in (("strategic", "S1"), ("actual", "S2")):
        g = build_data.read_glidepath(kind)
        want = pd.DataFrame({"I alt": g[build_data.GLIDEPATH_WEIGHTS].sum(axis=1)})
        values = _evaluate(excel, key, sheets[key], positions, ["I alt"])
        print(f"{SHEETS[key]}: {len(values)} cells, max |diff| vs Python {_max_diff(values, want):.1e}")
        assert _max_diff(values, want) <= TOL

    bench = built["static_benchmark_glidepath_by_age.csv"].reset_index(drop=True)
    csv = pd.read_csv(data.DATA_DIR / "static_benchmark_glidepath_by_age.csv").drop(columns="Alder")
    values = _evaluate(excel, "S3", sheets["S3"], positions, bench.columns)
    vs_python, vs_csv = _max_diff(values, bench), _max_diff(values, csv)
    print(f"{SHEETS['S3']}: {len(values)} cells, max |diff| vs Python {vs_python:.1e}, vs CSV {vs_csv:.1e}")
    assert vs_python <= TOL and vs_csv <= CSV_TOL

    model = built["static_benchmark_glidepath_model_by_age.csv"].reset_index(drop=True)
    csv = pd.read_csv(data.DATA_DIR / "static_benchmark_glidepath_model_by_age.csv").drop(columns="Alder")
    values = _evaluate(excel, "A4", sheets["A4"], positions, model.columns)
    vs_python, vs_csv = _max_diff(values, model), _max_diff(values, csv)
    print(f"{SHEETS['A4']}: {len(values)} cells, max |diff| vs Python {vs_python:.1e}, vs CSV {vs_csv:.1e}")
    assert vs_python <= TOL and vs_csv <= CSV_TOL

    pension = built["static_pension_contributions_by_age.csv"].reset_index()
    sheet = sheets["S4"].copy()
    sheet.columns = pension.columns
    csv = pd.read_csv(data.DATA_DIR / "static_pension_contributions_by_age.csv")
    values = _evaluate(excel, "S4", sheet, positions, pension.columns[1:])
    vs_python, vs_csv = _max_diff(values, pension), _max_diff(values, csv)
    print(f"{SHEETS['S4']}: {len(values)} cells, max |diff| vs Python {vs_python:.1e}, vs CSV {vs_csv:.1e}")
    assert vs_python <= TOL and vs_csv <= CSV_TOL
    assert sheet["Alder"].tolist() == ages


def test_benchmark_glidepath_definition():
    g = build_data.read_glidepath("strategic").set_index("Alder")
    bench = build_data.benchmark_glidepath(build_data.read_glidepath("strategic"))
    total = g[build_data.GLIDEPATH_WEIGHTS].sum(axis=1)
    alternatives = g["Private equity"] + g["Infrastruktur"] + g["Ejendomme"]
    for c in bench.columns:
        uplift = 1 + g["Hedgefonde"] / alternatives if c in build_data.HEDGE_FUND_TARGETS else 1
        np.testing.assert_allclose(bench[c], g[c] * uplift / total, rtol=0, atol=1e-15)
    np.testing.assert_allclose(bench.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_model_glidepath_definition():
    bench = build_data.benchmark_glidepath(build_data.read_glidepath("strategic"))
    model = build_data.model_glidepath(bench)
    exposure = (bench["Globale aktier"] + bench["Emerging markets aktier"] + bench["High-yield obligationer"]
                + bench["Emerging markets statsobligationer"] + bench["Private equity"])
    gross = bench["Stats- og realkreditobligationer"] + 0.10 * exposure
    np.testing.assert_allclose(model["LOAN_CIBOR"], -0.10 * exposure, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model["LEATTREU"], gross / 2, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model["NYKRINDX"], gross / 2, rtol=0, atol=1e-15)
    for ticker, category in build_data.MODEL_SOURCE.items():
        pd.testing.assert_series_equal(model[ticker], bench[category], check_names=False)
    np.testing.assert_allclose(model.sum(axis=1), 1.0, rtol=0, atol=1e-12)

    np.testing.assert_allclose(model["LEATTREU"] + model["NYKRINDX"] + model["LOAN_CIBOR"],
                               bench["Stats- og realkreditobligationer"], rtol=0, atol=1e-15)


def test_model_glidepath_before_2026_10_12():
    bench = build_data.benchmark_glidepath(build_data.read_glidepath("strategic"))
    new = build_data.model_glidepath(bench)
    old = build_data.model_glidepath(bench, build_data.MODEL_LOAN_BASE_BEFORE)
    exposure = bench["Globale aktier"] + bench["Emerging markets aktier"] + bench["Private equity"]
    np.testing.assert_allclose(old["LOAN_CIBOR"], -0.10 * exposure, rtol=0, atol=1e-15)
    moved = ["LEATTREU", "NYKRINDX", "LOAN_CIBOR"]
    pd.testing.assert_frame_equal(old.drop(columns=moved), new.drop(columns=moved))
    np.testing.assert_allclose(old[moved].sum(axis=1), new[moved].sum(axis=1), rtol=0, atol=1e-15)


def test_usd_dkk_is_dexdnus_month_end():
    rates = data.load_rates()
    fred = build_data.month_end(build_data.read_fred("DEXDNUS")).reindex(rates.index)
    np.testing.assert_allclose(rates["usd_dkk"], fred, rtol=0, atol=5e-9)


def test_regime_features_use_no_future_data():


    levels = build_data.read_extract()
    fred_monthly, fred_daily = build_data.build_fred_series()
    full = build_data.build_regime_features(levels, fred_monthly, fred_daily)
    cut = pd.Timestamp("2008-10-31")
    levels_cut = {k: v.loc[:cut] for k, v in levels.items()}
    daily_cut = {k: v.loc[:cut] for k, v in fred_daily.items()}
    monthly_cut = fred_monthly.loc[: "2008-10"]
    index = monthly_cut.index
    truncated = pd.DataFrame(index=index)
    eq, _ = build_data._realised_vol(np.log(levels_cut["SPX"]).diff().dropna(), 100.0)
    bond, _ = build_data._realised_vol(daily_cut["DGS10"].diff().dropna(), 1.0)
    truncated["eq_rvol_1m"] = eq.reindex(index)
    truncated["bond_rvol_1m"] = bond.reindex(index)
    truncated["yield_chg_12m"] = build_data.month_end(daily_cut["DGS10"]).diff(12).reindex(index)
    pd.testing.assert_frame_equal(
        truncated.loc["1970-01":], full.loc[:"2008-10", ["eq_rvol_1m", "bond_rvol_1m", "yield_chg_12m"]]
    )


def test_t6_holds_the_daily_features_as_values(sheets):
    sheet = sheets["T6"]
    csv = pd.read_csv(data.DATA_DIR / "training_daily_regime_features.csv", parse_dates=["Date"])
    assert list(sheet.columns) == list(csv.columns)
    assert pd.to_datetime(sheet["Date"]).tolist() == csv["Date"].tolist()
    assert not sheet.map(_is_formula).any().any()
    got = sheet.drop(columns="Date").astype(float).to_numpy()
    np.testing.assert_allclose(got, csv.drop(columns="Date").to_numpy(), rtol=0, atol=CSV_TOL)


def test_par_bond_duration_and_convexity_match_swinkels():

    duration, convexity = build_data.par_bond_duration_convexity(0.0406)
    assert duration == pytest.approx(8.152096622129779, abs=1e-9)
    assert convexity == pytest.approx(78.569348247506696, abs=1e-7)


@pytest.mark.parametrize("year, low, high", [(1994, -10, -5), (2008, 15, 25), (2022, -20, -13)])
def test_treasury_calendar_year_returns_are_plausible(year, low, high):
    r = build_data.treasury_10y_returns(build_data.read_fred("DGS10"))
    annual = ((1 + r.loc[str(year)]).prod() - 1) * 100
    assert low < annual < high


def test_daily_features_are_defined_from_training_start():

    features = pd.read_csv(data.DATA_DIR / "training_daily_regime_features.csv", parse_dates=["Date"],
                           index_col="Date")
    assert features.index[0] == pd.Timestamp("1963-01-02")
    assert list(features.columns) == list(build_data.DAILY_FEATURES)
    for col in features.columns:
        start = data.TRAINING_DAILY_FEATURE_STARTS.get(col, "1963-01-02")
        assert features.loc[start:, col].notna().all(), col
        assert np.isfinite(features.loc[start:, col]).all(), col
        assert features.loc[:start, col].iloc[:-1].isna().all() or start == "1963-01-02", col


def test_daily_features_are_warmed_up_by_1963():


    full = build_data.daily_regime_features_full(*build_data.regime_feature_inputs(build_data.read_extract()))
    first = build_data.first_defined(full)
    for col in ("eq_dd_10_tr", "eq_sortino_20_tr", "eq_sortino_60_tr", "credit_spread_21"):
        assert first[col] < pd.Timestamp("1954-02-01"), col
    for col in ("bond_dd_10", "yield_trend_21", "term_spread_21"):
        assert first[col] < pd.Timestamp("1962-01-10"), col


@pytest.fixture(scope="module")
def feature_inputs():
    return build_data.regime_feature_inputs(build_data.read_extract())


def _corrupt_after(s: pd.Series, t: pd.Timestamp, rng, monthly: bool = False) -> pd.Series:

    end = s.index + pd.offsets.MonthEnd(0) if monthly else s.index
    out = s.copy()
    after = end > t
    out[after] = s[after].to_numpy() * rng.uniform(0.5, 1.5, after.sum())
    return out


@pytest.mark.parametrize("cut", ["1963-01-02", "1966-08-29", "1970-01-02", "1974-10-03", "1979-10-08", "1986-01-15",
                                 "1987-10-19", "1994-02-04", "2008-09-15", "2022-06-15"])
def test_daily_features_use_no_future_data(feature_inputs, cut):
    t = pd.Timestamp(cut)
    spx, daily, monthly = feature_inputs
    rng = np.random.default_rng(0)
    full = build_data.daily_regime_features_full(spx, daily, monthly)
    corrupted = build_data.daily_regime_features_full(
        _corrupt_after(spx, t, rng),
        {k: _corrupt_after(v, t, rng) for k, v in daily.items()},
        {k: _corrupt_after(v, t, rng, monthly=True) for k, v in monthly.items()},
    )
    assert not corrupted.loc[t:].iloc[1:].equals(full.loc[t:].iloc[1:])
    pd.testing.assert_frame_equal(corrupted.loc[:t], full.loc[:t], check_exact=True)


@pytest.fixture(scope="module")
def total_return():
    return build_data.read_spx_total_return()


def test_total_return_extract_reads_all_four_series(total_return):
    assert set(total_return) == set(build_data.TR_FIELDS)
    assert total_return["SPX_TR"].index[0] == pd.Timestamp("1928-01-03")
    assert total_return["SPX_TR_1969"].index[0] == pd.Timestamp("1969-01-02")
    assert total_return["SPX_TR_DTD"].index.equals(total_return["SPX_TR_1969"].index)
    assert total_return["SPX_TR"].loc["1969-01-02":].index.equals(total_return["SPX_TR_1969"].index)
    assert total_return["SPXT"].index[0] == pd.Timestamp("1989-09-11")
    build_data.check_spx_total_return(total_return)


def test_total_return_from_1928_has_the_returns_of_the_1969_series(total_return):

    old = total_return["SPX_TR_1969"]
    new = total_return["SPX_TR"].loc[old.index[0]:]
    gap = (new.pct_change() - old.pct_change()).iloc[1:].abs()
    assert 0 < gap.max() <= build_data.TR_1969_TOL
    assert (new / old).std() / (new / old).mean() < 1e-6


def test_total_return_csv_from_1928_with_the_excess_return_from_dtb3(rebuilt):
    _, built = rebuilt
    tr = built["training_daily_spx_total_return.csv"]
    assert tr.index[0] == pd.Timestamp("1928-01-03")
    assert tr["spx_tr_ret"].iloc[1:].notna().all()
    first = tr["spx_tr_excess_ret"].first_valid_index()
    assert first == pd.Timestamp(data.TOTAL_RETURN_EXCESS_START)
    assert tr.loc[first:, "spx_tr_excess_ret"].notna().all()


def test_total_return_checks_reject_a_corrupted_series(total_return):
    for name, factor in (("SPX_TR_DTD", 1.01), ("SPX_TR_1969", 1.0001), ("SPXT", None)):
        bad = dict(total_return)
        s = total_return[name].copy()
        if factor is None:
            s[:] = np.random.default_rng(0).lognormal(size=len(s)).cumprod()
        else:
            s.iloc[5000] *= factor
        bad[name] = s
        with pytest.raises(ValueError):
            build_data.check_spx_total_return(bad)


def test_total_return_shares_the_spx_price_calendar(total_return):
    spx = build_data.read_extract()["SPX"].loc[:build_data.DAILY_END]
    tr = total_return["SPX_TR"].loc[spx.index[0]:build_data.DAILY_END]
    assert tr.index.equals(spx.index)


def test_total_return_features_apply_the_price_definitions(feature_inputs):
    spx, daily, monthly = feature_inputs
    full = build_data.daily_regime_features_full(spx, daily, monthly)
    tr_as_price = build_data.daily_regime_features_full(daily["SPX_TR"], daily, monthly)
    for name in ("eq_dd_10", "eq_sortino_20", "eq_sortino_60"):
        pd.testing.assert_series_equal(full[f"{name}_tr"], tr_as_price[name], check_names=False)


def test_t7_holds_the_index_and_return_formulas(sheets):
    sheet = sheets["T7"]
    csv = pd.read_csv(data.DATA_DIR / "training_daily_spx_total_return.csv", parse_dates=["Date"])
    assert list(sheet.columns) == ["Date", "SPX_TR", "DTB3_prev", "spx_tr_ret", "spx_tr_excess_ret"]
    assert pd.to_datetime(sheet["Date"]).tolist() == csv["Date"].tolist()
    assert not any(_is_formula(v) for c in ("SPX_TR", "DTB3_prev") for v in sheet[c])
    np.testing.assert_array_equal(sheet["SPX_TR"].astype(float), csv["SPX_TR"])
    assert [_is_formula(v) for v in sheet["spx_tr_ret"]] == [False] + [True] * (len(sheet) - 1)

    has_rf = pd.Series(sheet["DTB3_prev"]).notna().to_numpy()
    assert [_is_formula(v) for v in sheet["spx_tr_excess_ret"]] == [False] + list(has_rf[1:])
    assert pd.to_datetime(sheet["Date"])[has_rf].iloc[0] == pd.Timestamp(data.TOTAL_RETURN_EXCESS_START)


def test_sampled_t7_formulas_match_the_built_values(rebuilt, sheets, excel):
    _, built = rebuilt
    want = built["training_daily_spx_total_return.csv"].reset_index(drop=True)
    positions = _sample(built["training_daily_spx_total_return.csv"].index)
    values = _evaluate(excel, "T7", sheets["T7"], positions, ["spx_tr_ret", "spx_tr_excess_ret"])
    assert values
    print(f"{SHEETS['T7']}: {len(values)} cells, max |diff| vs Python {_max_diff(values, want):.1e}")
    assert _max_diff(values, want) <= TOL
