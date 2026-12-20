import numpy as np
import pandas as pd
import pytest

from src import model_variants
from src import volatility_control as vcd
from src.diagnostics import regime_accuracy as rq


def _level(moves: list[tuple[int, float]]) -> pd.Series:
    steps = np.concatenate([np.full(n, change / n) for n, change in moves])
    index = pd.date_range("1950-01-01", periods=len(steps) + 1, freq="MS")
    return pd.Series(np.exp(np.concatenate(([0.0], np.cumsum(steps)))), index=index)


def test_pagan_sossounov_dates_a_clean_cycle():
    level = _level([(30, 0.6), (12, -0.4), (30, 0.6)])
    points = rq.turning_points(level)
    assert list(points["kind"]) == ["P", "T"]
    assert list(points["date"]) == [level.index[30], level.index[42]]
    assert rq.bear_phases(points)[0][1:] == (level.index[31], level.index[42])


def test_a_short_shallow_phase_is_removed_but_a_big_fall_is_kept():

    shallow = rq.turning_points(_level([(30, 0.5), (2, np.log(0.9)), (30, 0.5)]))
    assert shallow.empty
    big = rq.turning_points(_level([(30, 0.5), (2, np.log(0.7)), (30, 0.5)]))
    assert list(big["kind"]) == ["P", "T"]


def test_a_cycle_shorter_than_the_minimum_is_merged():

    level = _level([(30, 0.6), (5, -0.3), (5, 0.25), (5, -0.4), (30, 0.8)])
    points = rq.turning_points(level)
    assert list(points["kind"]) == ["P", "T"]
    assert points["date"].iloc[0] == level.index[30] and points["date"].iloc[1] == level.index[45]


def _daily(path: list[float]) -> pd.Series:
    values = np.concatenate([np.linspace(a, b, 10, endpoint=False) for a, b in zip(path[:-1], path[1:])] + [[path[-1]]])
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)))


def test_lunde_timmermann_dates_peaks_and_troughs_by_the_thresholds():


    level = _daily([100, 130, 109.2, 140])
    points = rq.lt_turning_points(level)
    assert list(points["kind"]) == ["T", "P", "T"]
    assert [level.loc[d] for d in points["date"]] == pytest.approx([100, 130, 109.2])

    assert list(rq.lt_turning_points(_daily([100, 130, 112, 150]))["kind"]) == ["T"]
    path = _daily([100, 130, 115, 135, 110, 150])
    later = rq.lt_turning_points(path)
    assert list(later["kind"]) == ["T", "P", "T"] and path.loc[later["date"].iloc[1]] == 135


def test_lunde_timmermann_thresholds_are_strict():

    assert list(rq.lt_turning_points(_daily([100, 125, 125 * 0.85, 126]))["kind"]) == ["T"]
    assert list(rq.lt_turning_points(_daily([100, 125, 125 * 0.85 - 0.01, 126]))["kind"]) == ["T", "P"]


def test_monthly_points_remove_a_phase_of_no_months():
    points = pd.DataFrame({"date": pd.to_datetime(["2000-01-10", "2000-05-03", "2000-05-25", "2000-09-01"]),
                           "kind": ["P", "T", "P", "T"]})
    monthly, removed = rq.monthly_points(points)
    assert removed == 1 and list(monthly["kind"]) == ["P", "T"]
    assert list(monthly["date"]) == [pd.Timestamp("2000-01-01"), pd.Timestamp("2000-09-01")]


def test_month_states_and_phase_list():
    points = pd.DataFrame({"date": pd.to_datetime(["2000-03-01", "2000-06-01"]), "kind": ["P", "T"]})
    months = pd.date_range("2000-01-01", "2000-09-01", freq="MS")
    states = rq.month_states(points, months)
    assert states.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert rq.phase_list(points) == [{"kind": "bear", "first_month": pd.Timestamp("2000-04-01"),
                                      "last_month": pd.Timestamp("2000-06-01"), "months": 3}]


def test_phase_scores_recall_precision_and_lags():
    months = pd.date_range("2000-01-01", periods=12, freq="MS")
    stressed = pd.Series([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0], index=months)
    phases = [("bear", months[2], months[5])]
    scores = rq.phase_scores(stressed, phases, months)
    assert scores["recall"] == pytest.approx(3 / 4)
    assert scores["precision"] == pytest.approx(3 / 6)
    assert scores["f1"] == pytest.approx(2 * 0.75 * 0.5 / 1.25)
    assert scores["lag_start"] == 1
    assert scores["lag_end"] == 2
    assert rq.phase_scores(pd.Series(0, index=months), phases, months)["f1"] == 0


def test_vol_forecast_with_an_informative_signal_beats_the_mean():
    months = pd.date_range("1970-01-01", "2026-08-01", freq="MS")
    rng = np.random.default_rng(1)
    signal = pd.Series((rng.random(len(months)) < 0.3).astype(int), index=months)
    rv = pd.Series(10 + 15 * signal.shift(1).fillna(0) + rng.normal(0, 1, len(months)), index=months)
    scores = rq.vol_scores(signal, rv, "1970-01")
    assert scores["vol_r2_oos"] > 0.8
    assert scores["vol_qlike"] < scores["vol_qlike_benchmark"]


@pytest.fixture(scope="module")
def stored():
    if not rq.OUT.exists():
        pytest.skip("scores.csv not produced yet (python -m src.diagnostics.regime_accuracy)")
    return pd.read_csv(rq.OUT, keep_default_na=False, na_values=[""])


def test_the_stored_scores_cover_every_version(stored):
    expected = {(n, s) for n in model_variants.TRAINING_START_VARIANTS for s in rq.STARTS}
    expected |= {(n, "none (rolling)") for n in rq.SHU_VARIANTS}
    expected |= {(vcd.NAME, "none (expanding)")}
    assert set(zip(stored["variant"], stored["training_start"])) == expected
    for name in model_variants.ENSEMBLES:
        ensemble = stored[stored["variant"] == name]
        n = rq.members_count(name)
        assert sorted(ensemble["threshold"]) == sorted([f"{k} of {n}" for k in rq.thresholds_of(name)] * len(rq.STARTS))

        for _, rows in ensemble.groupby("training_start"):
            rows = rows.sort_values("threshold")
            for prefix in rq.REFERENCES:
                assert rows[f"{prefix}_recall_analysis"].is_monotonic_decreasing
            if name == model_variants.ENSEMBLE:
                assert rows["bear_precision_analysis"].is_monotonic_increasing
    shu_rows = stored[stored["variant"].isin(rq.SHU_VARIANTS)]
    assert (shu_rows["training_period"].str[:4] >= "1990").all()
    early = stored["training_start"] == model_variants.SENSITIVITY_TRAINING_START
    assert stored.loc[early, "flags_1966"].isin(["yes", "no"]).all()
    assert stored.loc[~early, "flags_1966"].isna().all()


def test_both_chronologies_are_scored_for_every_row(stored):
    for period in ("training", "analysis"):
        for prefix in rq.REFERENCES:
            assert stored[f"{prefix}_f1_{period}"].notna().all()
    comparison = pd.read_csv(rq.CHRONOLOGY_COMPARISON)
    assert set(comparison["period"]) == set(rq.COMPARISON_PERIODS)
    ps = comparison[comparison["chronology"] == "pagan_sossounov"]
    assert (ps["agree_with_pagan_sossounov"] == 1).all()
    assert comparison["agree_with_pagan_sossounov"].between(0, 1).all()
