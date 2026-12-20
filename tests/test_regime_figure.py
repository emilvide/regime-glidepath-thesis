import pandas as pd

from src import regime_figure


def test_daily_spans_run_from_the_previous_observation_to_the_last_stressed_one():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"])
    labels = pd.Series([1, 0, 1, 1, 0, 1], index=dates)
    assert regime_figure.stressed_spans(labels, "daily") == [
        (dates[0], dates[0]), (dates[1], dates[3]), (dates[4], dates[5])]


def test_monthly_spans_cover_whole_calendar_months():
    months = pd.date_range("2020-01-01", periods=4, freq="MS")
    labels = pd.Series([0, 1, 1, 0], index=months)
    assert regime_figure.stressed_spans(labels, "monthly") == [(months[1], pd.Timestamp("2020-03-31"))]


def test_no_stressed_labels_give_no_spans():
    assert regime_figure.stressed_spans(pd.Series([0, 0], index=pd.date_range("2020-01-01", periods=2)), "daily") == []
