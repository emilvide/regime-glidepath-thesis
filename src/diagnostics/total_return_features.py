"""Compares regime features built from the S&P 500 price index with features from the total return index.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from src import data, regime, model_variants
from src.diagnostics import label_criteria as fc

SPECS = ("jump_returns_only_d", "jump_long_macro_d")
EQUITY_FEATURES = ("eq_dd_10", "eq_sortino_20", "eq_sortino_60")
LAMBDA = 5.0
SOURCE = "price"
OUT_DIR = model_variants.DIAGNOSTICS_ROOT / "total_return"
PERIODS = {"training": fc.TRAINING, "analysis": fc.ANALYSIS}

PRICE_VARIANTS = {v: (model_variants.spec(v), model_variants.jump_penalty(v)) for v in model_variants.REGIME_VARIANTS}
PRICE_LABELS = OUT_DIR / "price_labels_monthly.csv"


TRAINING_START = "1970-01"


def total_return_spec(name: str) -> regime.Spec:
    spec = regime.load_spec(regime.SPECS_DIR / f"{name}.yaml", TRAINING_START)
    return replace(spec, name=f"{name}_tr",
                   features=tuple(f"{f}_tr" if f in EQUITY_FEATURES else f for f in spec.features))


def refit(name: str, total_return: bool = True, lam: float | None = LAMBDA) -> pd.Series:
    spec = total_return_spec(name) if total_return else regime.load_spec(regime.SPECS_DIR / f"{name}.yaml",
                                                                         TRAINING_START)
    features, equity = regime.load_inputs(spec, source=SOURCE)
    return regime.run_spec(spec, features, equity, jump_penalty=lam).labels_monthly["label"].astype(int)


def correlations() -> pd.DataFrame:
    features = data.load_training_daily_regime_features()
    end = pd.Period(fc.TRAINING[1], "M").end_time
    windows = {"training": features.loc[:end], "analysis": features.loc[end:], "full": features}
    return pd.DataFrame([{"feature": f, "period": period, "n_days": len(df),
                          "correlation": df[f].corr(df[f"{f}_tr"])}
                         for f in EQUITY_FEATURES for period, df in windows.items()])


def monthly_tr_excess() -> pd.Series:
    daily = data.load_training_spx_total_return()["spx_tr_excess_ret"].dropna()
    out = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
    out.index = out.index.to_timestamp()
    return out


def comparison(price: dict[str, pd.Series], tr: dict[str, pd.Series]) -> pd.DataFrame:
    excess, _ = fc.monthly_spx(SOURCE)
    excess_tr = monthly_tr_excess()
    rows = []
    for name in SPECS:
        row = {"spec": name, "lambda": LAMBDA}
        for period, (start, end) in PERIODS.items():
            months = fc._months(start, end)
            a, b = price[name].reindex(months), tr[name].reindex(months)
            if a.isna().any() or b.isna().any():
                raise ValueError(f"{name}: missing labels in the {period} period")
            row[f"agreement_{period}"] = float((a == b).mean())
            row[f"stressed_share_price_{period}"] = float((a == 1).mean())
            row[f"stressed_share_tr_{period}"] = float((b == 1).mean())
        months = fc._months(*fc.TRAINING)
        for basis, labels in (("price", price[name]), ("tr", tr[name])):
            lab = labels.reindex(months)
            row[f"t_training_{basis}_features"] = fc.state_moments(lab, excess)["separation_t"]
            row[f"t_training_{basis}_features_tr_returns"] = fc.state_moments(lab, excess_tr)["separation_t"]
            row[f"n_switches_training_{basis}_features"] = regime.switches_and_duration(lab)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def report(corr: pd.DataFrame, table: pd.DataFrame) -> None:
    print("Correlation, price-based against total-return-based feature (daily)")
    print(corr.pivot(index="feature", columns="period", values="correlation")
          .loc[list(EQUITY_FEATURES), ["training", "analysis", "full"]].to_string(float_format="{:.4f}".format))
    print(f"\nRefit at lambda {LAMBDA:g} on the total-return equity features, against the price-based labels")
    t = table.set_index("spec")
    show = pd.DataFrame({
        "agree training": t["agreement_training"].map("{:.1%}".format),
        "agree analysis": t["agreement_analysis"].map("{:.1%}".format),
        "t training, price features": t["t_training_price_features"].map("{:.2f}".format),
        "t training, TR features": t["t_training_tr_features"].map("{:.2f}".format),
    })
    print(show.to_string())


def main() -> None:
    runs = [(name, total_return, LAMBDA) for total_return in (False, True) for name in SPECS]
    runs += [(name, False, lam) for name, lam in PRICE_VARIANTS.values() if (name, False, lam) not in runs]
    with ProcessPoolExecutor(model_variants.workers()) as pool:
        labels = dict(zip(runs, pool.map(refit, *zip(*runs))))
    price = {name: labels[(name, False, LAMBDA)] for name in SPECS}
    tr = {name: labels[(name, True, LAMBDA)] for name in SPECS}
    corr = correlations()
    table = comparison(price, tr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corr.to_csv(OUT_DIR / "total_return_feature_correlation.csv", index=False, float_format="%.6f")
    table.to_csv(OUT_DIR / "total_return_comparison.csv", index=False, float_format="%.6f")
    pd.DataFrame({f"{n}_tr": tr[n] for n in SPECS}).rename_axis("Date").to_csv(
        OUT_DIR / "total_return_labels_monthly.csv")
    pd.DataFrame({v: labels[(name, False, lam)] for v, (name, lam) in PRICE_VARIANTS.items()}).rename_axis(
        "Date").to_csv(PRICE_LABELS)

    report(corr, table)


MEMBER_GATE = "jump_lambda20"


def members() -> pd.DataFrame:
    stored = pd.read_csv(PRICE_LABELS, index_col="Date", parse_dates=True)
    missing = [v for v in PRICE_VARIANTS if v not in stored.columns]
    names = [*missing, MEMBER_GATE]
    with ProcessPoolExecutor(model_variants.workers(len(names))) as pool:
        found = dict(zip(names, pool.map(refit, *zip(*[(PRICE_VARIANTS[v][0], False, PRICE_VARIANTS[v][1]) for v in names]))))
    if not found[MEMBER_GATE].reindex(stored.index).astype(int).equals(stored[MEMBER_GATE].astype(int)):
        raise AssertionError(f"gate: the refit of {MEMBER_GATE} differs from its stored price labels")
    out = stored.copy()
    for v in missing:
        out[v] = found[v].reindex(out.index).astype(int)
    out = out[[v for v in PRICE_VARIANTS if v in out.columns]]
    out.rename_axis("Date").to_csv(PRICE_LABELS)
    print(f"{PRICE_LABELS.relative_to(model_variants.ROOT)}: added {', '.join(missing) or 'nothing'}; gate: {MEMBER_GATE} "
          "reproduced")
    return out


if __name__ == "__main__":
    import sys

    members() if sys.argv[1:] == ["members"] else main()
