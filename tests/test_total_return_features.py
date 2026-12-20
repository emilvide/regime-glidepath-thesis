from src import data, regime
from src.diagnostics import total_return_features as trf


def test_only_the_equity_features_are_swapped():
    for name in trf.SPECS:
        spec = regime.load_spec(regime.SPECS_DIR / f"{name}.yaml")
        tr = trf.total_return_spec(name)
        assert tr.name == f"{name}_tr"
        assert [f.removesuffix("_tr") for f in tr.features] == list(spec.features)
        assert {f for f in tr.features if f.endswith("_tr")} == {f"{f}_tr" for f in trf.EQUITY_FEATURES
                                                                 if f in spec.features}
        assert (tr.model, tr.frequency, tr.window, tr.k) == (spec.model, spec.frequency, spec.window, spec.k)


def test_total_return_features_exist_and_track_the_price_ones():
    features = data.load_training_daily_regime_features()
    for f in trf.EQUITY_FEATURES:
        assert features[f"{f}_tr"].notna().all()

        assert features.loc["1970":, f].corr(features.loc["1970":, f"{f}_tr"]) > 0.99
