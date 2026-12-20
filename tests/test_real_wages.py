import numpy as np
import pandas as pd
import pytest

from src.diagnostics import real_wages as rw


def test_average_growth_is_geometric():
    level = pd.Series([100.0, 110.0, 121.0], index=[2000, 2001, 2002])
    assert rw.average_growth(level, 2000, 2002) == pytest.approx(0.10)


def test_the_chained_index_follows_each_source_in_its_years():
    index, sources = rw.earnings_index()
    assert index.index[0] == 1974 and index.index[-1] == rw.LAST and index.loc[1974] == 100
    for name, first, last in rw.CHAIN:
        mine = index.loc[first - 1:last].pct_change().dropna()
        theirs = sources[name].loc[first - 1:last].pct_change().dropna()
        np.testing.assert_allclose(mine.to_numpy(), theirs.to_numpy(), rtol=1e-12)


def test_the_annual_cpi_agrees_with_the_stored_monthly_cpi():
    assert rw.gate_cpi(rw.cpi()) <= rw.CPI_TOLERANCE


def test_real_growth_is_nominal_over_cpi():
    summary, years, _, _ = rw.build()
    assert set(summary["period"].str[:9]) >= {"1990-2025", "2000-2025"}
    for _, r in summary.iterrows():
        assert (1 + r["real_growth"]) == pytest.approx((1 + r["nominal_growth"]) / (1 + r["cpi_growth"]), rel=1e-9)
        assert r["real_growth_minus_assumption"] == pytest.approx(r["real_growth"] - 0.01)
