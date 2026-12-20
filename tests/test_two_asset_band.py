import numpy as np
import pandas as pd
import pytest

from src import portfolio, two_asset_band as pb
from src import regime_wealth_strategies as rs

FRACTIONS = np.array([-1.0, -0.3, -1 / 3, 0.0, 1 / 3, 0.7, 1.0])


@pytest.fixture(scope="module")
def e2():
    return portfolio.private_equity_weight()


def test_proportional_band_spans_zero_to_twice_the_glide_path(e2):
    ages = np.array([25, 45, 55, 58, 59, 63, 66])
    out = pb.proportional_fraction_weights(e2, ages, FRACTIONS)
    base = e2.loc[ages].to_numpy()
    equity = out["weights"][..., 0]
    assert np.array_equal(equity[:, 0], np.zeros(len(ages)))
    assert np.allclose(equity[:, -1], np.minimum(2 * base, 1.0))
    assert np.array_equal(equity[:, 3], base)
    assert np.allclose(out["weights"].sum(axis=2), 1.0)
    assert np.allclose(equity, np.clip(base[:, None] * (1 + FRACTIONS[None, :]), 0, 1))
    assert np.array_equal(out["capped"][:, -1], 2 * base > 1)


def test_zero_band_holds_the_glide_path(e2):
    ages = np.repeat([25, 52, 61, 66], 3)
    for band in pb.BANDS:
        out = pb.band_weights(e2, ages, FRACTIONS, band, 0.0)
        assert np.array_equal(out["weights"][..., 0], np.repeat(e2.loc[ages].to_numpy()[:, None], len(FRACTIONS), axis=1))
        assert not out["capped"].any() and not out["achieved"].any()


def test_free_band_is_regime_strategies(e2):
    ages = np.repeat([25, 50, 66], 12)
    mine = pb.band_weights(e2, ages, FRACTIONS, "free")
    theirs = rs.private_fraction_weights(e2, ages, FRACTIONS)
    for key in ("weights", "achieved", "capped"):
        assert np.array_equal(mine[key], theirs[key])


def test_full_tilts_agree_while_the_glide_path_is_at_least_half(e2):
    ages = e2.index.to_numpy()
    full = np.array([-1.0, 1.0])
    free = pb.band_weights(e2, ages, full, "free")["weights"][..., 0]
    prop = pb.band_weights(e2, ages, full, "proportional")["weights"][..., 0]
    same = np.isclose(free, prop).all(axis=1)
    assert same[ages <= 58].all() and not same[ages >= 59].any()


def test_unknown_band_is_refused(e2):
    with pytest.raises(ValueError):
        pb.band_weights(e2, [25], FRACTIONS, "wide")


def test_model_key_names_shu_versions_by_refit_and_lambda():
    labels = pd.DataFrame({"model_version": ["2000-06-30", "2000-12-29"], "lambda": [150.0, 2.0], "label": [0, 1]})
    assert pb.model_key(labels, True).tolist() == ["2000-06-30@150", "2000-12-29@2"]
    assert pb.model_key(labels, False).tolist() == ["2000-06-30", "2000-12-29"]


def test_stored_precision_is_ten_significant_digits():
    table = pd.DataFrame({"version": ["2000-09", "2001-09"], "state": [0, 1], "ratio": [1 / 3, -2.123456789123]})
    out = pb.stored_precision(table)
    assert out["ratio"].tolist() == [0.3333333333, -2.123456789]
    assert out["version"].tolist() == ["2000-09", "2001-09"]


def test_cases_cover_the_requested_robustness_checks():
    assert set(pb.CASES) == {"scaled_ensemble", "jump_lambda20", "jump_lambda5", "jump_macro_lambda20", "macro_scaled_ensemble_3",
                             "shu", "scaled_ensemble_1963", "jump_lambda20_1963"}
    assert pb.CASES["jump_lambda20_1963"] == ("jump_lambda20", "1963-01")
    assert pb.members("macro_scaled_ensemble_3") == ("jump_macro_lambda5", "jump_macro_lambda20", "jump_macro_lambda50")
    assert pb.members("shu") == ("shu",)
