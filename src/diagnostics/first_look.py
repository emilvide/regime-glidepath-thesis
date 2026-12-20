"""First summary of the simulated strategies at the base parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import portfolio, simulate_strategies, model_variants

BASE = simulate_strategies.BASE


def out_path():
    return model_variants.subdir("diagnostics") / "phase7_first_look.csv"

SECTIONS = ("levels", "paired", "tilt", "matched")


def base_runs(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    keep = ((runs["rebal_freq"] == BASE["rebal_freq"]) & (runs["split"] == BASE["split"])
            & (runs["hedge"] == BASE["hedge"]) & (runs["alternatives"] == BASE["alternatives"]))
    out = {}
    for strategy in ("A", "B", "C"):
        delta_max = 0.0 if strategy == "A" else BASE["delta_max"]
        rows = runs[keep & (runs["strategy"] == strategy) & (runs["delta_max"] == delta_max)]
        out[strategy] = rows.set_index("path_id").sort_index()
    return out


def paired(diff: np.ndarray) -> dict[str, float]:
    return {
        "mean": diff.mean(),
        "median": np.median(diff),
        "share_above_zero": (diff > 0).mean(),
        "t_stat": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))),
    }


def simulate(ctx: dict, hist: np.ndarray, glidepath: pd.DataFrame, delta_max: float, states: np.ndarray) -> dict:
    table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)
    if table["capped"].any():
        raise AssertionError(f"tilt of {delta_max} is capped")
    return portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states, ctx["contributions"],
                                    rebalance_every=simulate_strategies.REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))


def run(runs: pd.DataFrame | None = None, n_paths: int = simulate_strategies.N_PATHS) -> pd.DataFrame:
    if runs is None:
        runs = pd.read_parquet(simulate_strategies.output_paths()[0])
        model_variants.check_tagged(runs, "runs.parquet")
    ctx = simulate_strategies.setup(n_paths)
    base = base_runs(runs)
    if any(len(b) != n_paths for b in base.values()):
        raise ValueError(f"runs.parquet does not hold {n_paths} paths at the base parameters")
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)

    rows = []
    for strategy, b in base.items():
        rows += [
            ("levels", strategy, "median_terminal_wealth", b["terminal_wealth"].median()),
            ("levels", strategy, "mean_sharpe_gross", b["sharpe_gross"].mean()),
            ("levels", strategy, "mean_max_drawdown", b["max_drawdown"].mean()),
            ("levels", strategy, "mean_worst_12m_drawdown_final20y", b["worst_12m_drawdown_final20y"].mean()),
        ]
    wealth = {s: b["terminal_wealth"].to_numpy() for s, b in base.items()}
    for a, b in (("C", "A"), ("B", "A"), ("C", "B")):
        rows += [("paired", f"{a} - {b}", k, v) for k, v in paired(wealth[a] - wealth[b]).items()]

    for strategy in ("B", "C"):
        states = ctx["states"][strategy]

        check = simulate(ctx, hist, glidepath, BASE["delta_max"], states)["end_value"]
        np.testing.assert_allclose(check, wealth[strategy], rtol=1e-12)

        tilt = (states - portfolio.NO_TILT) * BASE["delta_max"]
        mean_tilt = tilt.mean()
        rows += [("tilt", strategy, "share_positive_tilt", (tilt > 0).mean()),
                 ("tilt", strategy, "mean_tilt", mean_tilt)]

        constant = np.full_like(states, portfolio.TILT_UP if mean_tilt > 0 else portfolio.TILT_DOWN)
        matched = simulate(ctx, hist, glidepath, abs(mean_tilt), constant)["end_value"]
        stats = paired(wealth[strategy] - matched)
        rows += [("matched", f"{strategy} - {strategy}_matched", k, stats[k])
                 for k in ("mean", "share_above_zero", "t_stat")]
    table = pd.DataFrame(rows, columns=["section", "item", "statistic", "value"])
    order = table["section"].map({s: i for i, s in enumerate(SECTIONS)})
    return table.iloc[order.argsort(kind="stable")].reset_index(drop=True)


def formatted(table: pd.DataFrame) -> pd.DataFrame:
    def fmt(row):
        s, v = row["statistic"], row["value"]
        if "wealth" in s or (row["section"] in ("paired", "matched") and s in ("mean", "median")):
            return f"{v / 1e6:,.3f}m DKK"
        if s.startswith("share") or "drawdown" in s:
            return f"{v:.2%}"
        if s == "mean_tilt":
            return f"{v * 100:+.3f}pp"
        return f"{v:.3f}"
    out = table.copy()
    out["value"] = out.apply(fmt, axis=1)
    return out


if __name__ == "__main__":
    model_variants.parse_cli()
    table = run()
    out = out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    model_variants.tag(table).to_csv(out, index=False, float_format="%.6f")
    print(formatted(table).to_string(index=False))
