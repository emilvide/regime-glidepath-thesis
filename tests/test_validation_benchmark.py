import pandas as pd
import pytest

from src import data, validation_benchmark as vm


def test_reproduces_the_2025_step_table_at_full_hedge():


    cases = pd.DataFrame({"year": [2025, 2025], "period": ["calendar"] * 2, "age": [51, 66],
                          "return_pct": [11.03, 6.56]})
    results = vm.run(cases, ratios=(1.0,)).set_index("age")["model_return_pct"]
    assert round(results[51], 2) == 13.39
    assert round(results[66], 2) == 8.23


def test_cases_cover_every_year_and_limit_2025_2026_ages():
    cases = vm.reported_cases()
    assert sorted(cases["year"].unique()) == [2021, 2022, 2023, 2024, 2025, 2026]
    recent = cases[cases["year"].isin(vm.RECENT_YEARS)]
    for year in vm.RECENT_YEARS:
        assert sorted(recent.loc[recent["year"] == year, "age"]) == list(vm.VALIDATION_AGES_RECENT)
    older = cases[~cases["year"].isin(vm.RECENT_YEARS)]
    assert len(older) == 12


def test_partly_hedged_assets_are_world_em_and_high_yield():


    assert vm.PARTLY_HEDGED == ("GDDUWI", "GDUEEGF", "LG30TRUU")
    mapping = data.load_asset_mapping()
    assert mapping.loc["LPX50TR", "Valuta"] == "EUR"
    assert (mapping.loc[list(vm.PARTLY_HEDGED), "Valuta"] == "USD").all()


def test_hedge_ratio_blends_hedged_and_unhedged_dkk_partly_hedged_only():
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    full = vm.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], 1.0)
    pd.testing.assert_frame_equal(full, hedged)
    half = vm.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], 0.5)
    zero = vm.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], 0.0)
    others = [c for c in hedged.columns if c not in vm.PARTLY_HEDGED]
    pd.testing.assert_frame_equal(half[others], hedged[others])
    date = hedged.index[-1]
    fx = rates["usd_dkk"].iloc[-1] / rates["usd_dkk"].iloc[-2] - 1
    for t in vm.PARTLY_HEDGED:
        assert zero.loc[date, t] == pytest.approx((1 + unhedged.loc[date, t]) * (1 + fx) - 1, abs=1e-15)
        assert half.loc[date, t] == pytest.approx(0.5 * hedged.loc[date, t] + 0.5 * zero.loc[date, t], abs=1e-15)


def test_hedge_ratio_with_the_alternatives_changes_only_infrastructure_and_real_estate():
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    equity = vm.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], 0.75)
    both = vm.hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], 0.75, (*vm.PARTLY_HEDGED, *vm.HEDGED_ALTERNATIVES))
    others = [c for c in hedged.columns if c not in vm.HEDGED_ALTERNATIVES]
    pd.testing.assert_frame_equal(both[others], equity[others])
    for t in vm.HEDGED_ALTERNATIVES:
        assert not both[t].equals(hedged[t])
