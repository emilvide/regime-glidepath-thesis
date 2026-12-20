"""Placebo signals: random reorderings of a signal's calm and stressed spells, which keep the share of stressed
months and the spell lengths but place them at random times.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import results_tables, bootstrap, data, portfolio, simulate_strategies, simulate_two_asset, model_variants
from src.simulate_strategies import BASE, REBALANCING

N_PLACEBO = 1000
N_PATHS = 1000
SEED = 8020261
ENSEMBLE_SEED = 8020262
CHUNK = 10
HIST_START_AGE = 50
HIST_INITIAL_VALUE = 1.0


BOOTSTRAP_VARIANTS = ("scaled_ensemble", "jump_lambda20", "hmm_returns")
BOOTSTRAP_VARIANTS_ADDED = ("jump_lambda50",)
BOOTSTRAP_VARIANTS_PRE = ("jump_lambda5", "jump_macro_lambda20", "hmm_returns", "shu", "scaled_ensemble",
                          "macro_scaled_ensemble_3")
BOOTSTRAP_VARIANTS_1963 = ("scaled_ensemble", "jump_lambda20", "hmm_returns", "shu", "macro_scaled_ensemble_3")


BOOTSTRAP_VARIANTS_FINAL = (*model_variants.FINAL_MODELS, "jump_lambda50", "hmm_returns", *model_variants.MACRO_FINAL_MODELS)


BOOTSTRAP_VARIANTS_1963_FINAL = (*model_variants.FINAL_MODELS, *model_variants.MACRO_FINAL_MODELS)


def bootstrap_variants() -> tuple[str, ...]:
    case = model_variants.active_case()
    if case is not None:
        return case.variants if case.bootstrap_placebo else ()
    if model_variants.training_start_setting() == model_variants.DEFAULT_TRAINING_START:
        if model_variants.design_setting() == model_variants.PRE_DESIGN:
            return BOOTSTRAP_VARIANTS_PRE
        if model_variants.design_setting() == model_variants.CURRENT_DESIGN:
            return BOOTSTRAP_VARIANTS_FINAL
        return BOOTSTRAP_VARIANTS
    if model_variants.training_start_setting() == model_variants.SENSITIVITY_TRAINING_START:
        if model_variants.sensitivity_design_setting() == model_variants.CURRENT_DESIGN:
            return BOOTSTRAP_VARIANTS_1963_FINAL
        return BOOTSTRAP_VARIANTS_1963
    return model_variants.FINAL_MODELS


def out_path():
    return model_variants.subdir("placebo") / "placebo.csv"


def draws_path():
    return model_variants.subdir("placebo") / "placebo_draws.csv"


STRATEGIES = {"C": ("C", "A", "institutional"), "B": ("B", "A", "institutional"),
              "C2": ("C", "A2", "private"), "B2": ("B", "A2", "private")}
METRICS = {"historical": ("ann_return", "max_drawdown"),
           "bootstrap": ("terminal_wealth", "worst_12m_drawdown_final20y")}
SIGNAL_KEY = {"B": "signal_b", "C": "signal_c"}


def spells(values) -> tuple[np.ndarray, np.ndarray]:
    """The spells of a series: the value and length of every run of equal consecutive values."""
    values = np.asarray(values)
    starts = np.concatenate(([0], np.flatnonzero(values[1:] != values[:-1]) + 1))
    return values[starts], np.diff(np.concatenate((starts, [len(values)])))


def shuffle_spells(values, rng: np.random.Generator) -> np.ndarray:
    """A placebo signal: the calm and stressed spells of a signal put back in random order, so the number and lengths
    of the spells are unchanged but they fall at random times (section 6.5.1)."""
    values = np.asarray(values, dtype=float)
    kinds, lengths = spells(values)
    levels = np.unique(kinds)
    if len(levels) == 1:
        return values.copy()
    if len(levels) > 2:
        return _arrange_spells(kinds, lengths, rng)
    groups = {v: rng.permutation(lengths[kinds == v]) for v in levels}
    counts = {v: len(groups[v]) for v in levels}
    if counts[levels[0]] == counts[levels[1]]:
        first = levels[rng.integers(2)]
    else:
        first = max(levels, key=counts.get)
    second = levels[1] if first == levels[0] else levels[0]
    order = [(first, groups[first]), (second, groups[second])]
    out = []
    for i in range(len(kinds)):
        value, group = order[i % 2]
        out.append(np.full(group[i // 2], value))
    return np.concatenate(out)


def _arrange_spells(kinds: np.ndarray, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    levels = [float(v) for v in np.unique(kinds)]
    pools = {v: list(rng.permutation(lengths[kinds == v])) for v in levels}
    out, last = [], None
    for _ in range(len(kinds)):
        counts = {v: len(pools[v]) for v in levels}
        rest = sum(counts.values()) - 1
        feasible = []
        for v in levels:
            if v == last or counts[v] == 0:
                continue
            after = {**counts, v: counts[v] - 1}
            if after[v] <= rest // 2 and all(c <= (rest + 1) // 2 for c in after.values()):
                feasible.append(v)
        weights = np.array([counts[v] for v in feasible], dtype=float)
        last = feasible[rng.choice(len(feasible), p=weights / weights.sum())]
        out.append(np.full(pools[last].pop(), last))
    return np.concatenate(out)


def placebo_signals(signal, n: int, rng: np.random.Generator) -> np.ndarray:
    """Many placebo reorderings of a signal."""
    signal = np.asarray(signal, dtype=float)
    lead = int(np.argmax(~np.isnan(signal))) if not np.isnan(signal).all() else len(signal)
    if np.isnan(signal[lead:]).any():
        raise ValueError("placebo_signals: missing values after the start of the signal")
    out = np.full((n, len(signal)), np.nan)
    for i in range(n):
        out[i, lead:] = shuffle_spells(signal[lead:], rng)
    return out


def signal_states(source: str, signals: np.ndarray, destination: str = "bonds", bond_signals=None,
                  series: dict | None = None) -> np.ndarray:
    if source == "B":
        return portfolio.tilt_states(portfolio.strategy_b_deltas(signals, 1.0))
    if series is not None:
        return portfolio.c_states(signals, series)
    return portfolio.strategy_c_states(signals, destination, bond_signals)


def strategy_inputs(ctx: dict, kind: str, ages) -> tuple[np.ndarray, np.ndarray]:
    if kind == "institutional":
        glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
        hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                            ctx["rates"], glidepath.columns)
        return hist, portfolio.tilt_state_weights(glidepath, ages, BASE["delta_max"])["weights"]
    hist, e2 = simulate_two_asset.private_inputs(ctx, simulate_two_asset.uses_cash())
    return hist, simulate_two_asset.state_weights(e2, ages, portfolio.PRIVATE_BAND)["weights"]


def metrics_of(sim: dict, cibor: np.ndarray) -> dict[str, np.ndarray]:
    zeros = np.zeros_like(sim["monthly_returns"])
    return simulate_strategies.path_metrics(sim["monthly_returns"], cibor, sim["turnover"], sim["end_value"],
                                       zeros, zeros.astype(bool))


def historical_context() -> dict:
    ctx = {"hedged": data.load_returns_hedged(), "unhedged": data.load_returns_unhedged(),
           "rates": data.load_rates(), "glidepath": data.load_model_glidepath()}
    n = len(ctx["hedged"])
    ctx["ages"] = np.minimum(HIST_START_AGE + np.arange(n) // 12, ctx["glidepath"].index.max())
    ctx["indices"] = np.arange(n)[None, :]
    ctx["contributions"] = np.zeros(n)
    ctx["initial_value"] = HIST_INITIAL_VALUE
    ctx["tax_year_end"] = portfolio.calendar_year_ends(ctx["hedged"].index)
    ctx["cibor_paths"] = ctx["rates"].loc[ctx["hedged"].index, "cibor_md"].to_numpy(dtype=float)[None, :]
    return ctx


def run_version(ctx: dict, version: str, real_states: dict, placebo_states: dict,
                strategies=tuple(STRATEGIES), definitions: dict | None = None) -> tuple[list, list]:
    definitions = STRATEGIES if definitions is None else definitions
    indices, ages = ctx["indices"], ctx["ages"]
    n_paths = len(indices)
    metrics = METRICS[version]
    every = REBALANCING[BASE["rebal_freq"]]

    def summary(m: dict) -> dict[str, float]:
        return {k: m[k].mean() for k in metrics}

    rows, draws = [], []
    inputs = {kind: strategy_inputs(ctx, kind, ages) for kind in ("institutional", "private")}
    reference = {}
    for name, kind in (("A", "institutional"), ("A2", "private")):
        hist, weights = inputs[kind]
        sim = portfolio.simulate_paths(hist, indices, weights, real_states["A"][indices], ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        reference[name] = summary(metrics_of(sim, ctx["cibor_paths"]))
    for strategy in strategies:
        source, ref, kind = definitions[strategy]
        hist, weights = inputs[kind]
        sim = portfolio.simulate_paths(hist, indices, weights, real_states[source][indices], ctx["contributions"],
                                       rebalance_every=every, **portfolio.tax_inputs(ctx))
        real = summary(metrics_of(sim, ctx["cibor_paths"]))
        values = {k: np.empty(N_PLACEBO) for k in metrics}
        for lo in range(0, N_PLACEBO, CHUNK):
            chunk = placebo_states[source][lo:lo + CHUNK]
            states = chunk[:, indices].reshape(-1, indices.shape[1])
            sim = portfolio.simulate_paths(hist, np.tile(indices, (len(chunk), 1)), weights, states,
                                           ctx["contributions"], rebalance_every=every, **portfolio.tax_inputs(ctx))
            m = metrics_of(sim, np.tile(ctx["cibor_paths"], (len(chunk), 1)))
            for k in metrics:
                values[k][lo:lo + len(chunk)] = m[k].reshape(len(chunk), n_paths).mean(axis=1)
        for k in metrics:
            v = values[k]
            rows.append({
                "version": version, "strategy": strategy, "reference": ref, "metric": k,
                "statistic": "mean over paths" if version == "bootstrap" else "value",
                "real": real[k], "reference_value": reference[ref][k],
                "placebo_mean": v.mean(), "placebo_p5": np.percentile(v, 5), "placebo_p95": np.percentile(v, 95),
                "percentile_rank": percentile_rank(real[k], v), "n_placebo": len(v),
            })
            draws.append(pd.DataFrame({"version": version, "strategy": strategy, "metric": k,
                                       "placebo": np.arange(len(v)), "value": v}))
    return rows, draws


def percentile_rank(value: float, distribution) -> float:
    """The share of a distribution below a value, ties counted half."""
    d = np.asarray(distribution)
    return 100 * ((d < value).sum() + 0.5 * (d == value).sum()) / len(d)


def check_historical(table: pd.DataFrame) -> None:
    sanity = pd.read_csv(model_variants.subdir("diagnostics") / "strategy_sanity.csv", index_col="strategy")
    model_variants.check_tagged(sanity, "strategy_sanity.csv")
    hist = table[table["version"] == "historical"]
    for _, row in hist[hist["strategy"].isin(["B", "C"])].iterrows():
        for strategy, value in ((row["strategy"], row["real"]), (row["reference"], row["reference_value"])):
            expected = sanity.loc[strategy, row["metric"]]
            if abs(value - expected) > 1e-6:
                raise AssertionError(f"gate: historical {strategy} {row['metric']} {value:.6f} vs "
                                     f"strategy_sanity {expected:.6f}")


def check_bootstrap(table: pd.DataFrame, runs: pd.DataFrame, runs_private: pd.DataFrame) -> None:
    boot = table[table["version"] == "bootstrap"]
    for _, row in boot.iterrows():
        for strategy, value in ((row["strategy"], row["real"]), (row["reference"], row["reference_value"])):
            private = strategy.endswith("2")
            stored = runs_private if private else runs
            grid = simulate_two_asset.PRIVATE_GRID if private else {k: BASE[k] for k in ("split", "hedge", "alternatives")}
            keep = ((stored["strategy"] == strategy) & (stored["rebal_freq"] == BASE["rebal_freq"])
                    & (stored["delta_max"] == results_tables.DELTA_OF[strategy]) & (stored["path_id"] < N_PATHS))
            for col, v in grid.items():
                keep &= stored[col] == v
            expected = stored.loc[keep, row["metric"]]
            if len(expected) != N_PATHS or not np.isclose(value, expected.mean(), rtol=1e-12, atol=0):
                raise AssertionError(f"gate: bootstrap {strategy} {row['metric']} differs from the simulation runs")


NOTES = [
    "Placebo test (src/placebo_reorderings.py). Placebo signals: random reorderings of the real "
    "signal series of the 311 analysis months, calm and stressed spells (B: positive and negative spells) "
    "permuted separately and interleaved, so each placebo has the real share of stressed months and the real "
    "spell-length distribution. C and C2 use the C placebos (LABEL_SPEC monthly labels, lagged one "
    "month), B and B2 the B placebos (sign of the trailing 3-month GDDUWI return; first three months missing, "
    "as in the real signal).",
    "Destination of C's stressed tilt and C2's stressed weight: DESTINATION ("
    "with bond_signal, each placebo keeps the real bond signal of every calendar month, so only the equity "
    "signal is reordered).",
    "Base parameters: B and C at delta_max 5pp, B2 and C2 at the 100pp band (full switching); monthly "
    "rebalancing, 50/50 split, 75% hedge of equities and high yield, listed alternatives; after the PAL tax, gross of costs.",
    "historical: 2000-10 to 2026-08, saver aged 50 in 2000-10 (age-67 allocation from 2017-10), time-weighted "
    "annualised return and maximum drawdown. bootstrap (only for BOOTSTRAP_LIST): the "
    "first 1,000 simulated paths; metric = mean over paths "
    "of terminal wealth (2024 DKK, 1% real wage growth) or of the worst 12-month drawdown in the final 20 years.",
    "real: the strategy with its real signal; reference_value: A (B, C) or A2 (B2, C2) on the same paths. "
    "percentile_rank: percent of the placebos with a lower value than real, ties counted half; since every "
    "placebo is compared with the same reference, it is also the rank of real - reference. All metrics are "
    "higher-is-better (drawdowns are negative returns).",
]


PART3_NOTE = ("Part 3: each placebo reorders the equity "
              "signal only. Re-entry rule: the rule is applied to each placebo with the real trailing GDDUWI return "
              "of every calendar month. Inflation destination: the real inflation flag of every calendar month is "
              "kept. Ensemble: the spells of the stressed share are reordered, adjacent spells differing, with their own "
              "seed (ENSEMBLE_SEED), so that B's and B2's placebos are the base's.")
FOLLOWUP_NOTE = ("Part 3 follow-ups: the corrected "
                 "re-entry rule is applied to each placebo with the real trailing GDDUWI return of every calendar "
                 "month, so each placebo reorders the equity signal only.")


def draw_placebos(hist_ctx: dict, series: dict) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    if model_variants.scaled():


        base_c = portfolio.signal_labels(portfolio.load_labels(model_variants.labels_path(model_variants.base())),
                                         hist_ctx["hedged"].index)
        placebo_signals(base_c, N_PLACEBO, rng)
        placebos = {"C": placebo_signals(series["signal_c"], N_PLACEBO, np.random.default_rng(ENSEMBLE_SEED)),
                    "B": placebo_signals(series["signal_b"], N_PLACEBO, rng)}
    else:
        placebos = {source: placebo_signals(series[SIGNAL_KEY[source]], N_PLACEBO, rng) for source in ("C", "B")}
    return placebos


def main() -> None:
    start = time.perf_counter()
    hist_ctx = historical_context()
    labels = portfolio.load_labels()
    series = bootstrap.calendar_month_series(hist_ctx["hedged"], hist_ctx["rates"], labels,
                                             **portfolio.rule_inputs())
    placebos = draw_placebos(hist_ctx, series)
    rule = {"destination": model_variants.destination(), "bond_signals": series.get("signal_bond"), "series": series}
    placebo_states = {source: signal_states(source, p, **rule) for source, p in placebos.items()}
    real_states = {"A": np.full(len(hist_ctx["hedged"]), portfolio.NO_TILT),
                   **{s: signal_states(s, series[SIGNAL_KEY[s]], **rule) for s in ("B", "C")}}

    rows, draws = run_version(hist_ctx, "historical", real_states, placebo_states)
    boot_rows, boot_draws = [], []
    if model_variants.current() in bootstrap_variants():
        boot_ctx = simulate_strategies.setup(N_PATHS)
        boot_rows, boot_draws = run_version(boot_ctx, "bootstrap", real_states, placebo_states)
    table = pd.DataFrame(rows + boot_rows)
    check_historical(table)
    if boot_rows:
        runs = pd.read_parquet(simulate_strategies.output_paths()[0])
        runs_private = pd.read_parquet(simulate_two_asset.output_path())
        model_variants.check_tagged(runs, "runs.parquet")
        model_variants.check_tagged(runs_private, "runs_private.parquet")
        check_bootstrap(table, runs, runs_private)
    out_path().parent.mkdir(parents=True, exist_ok=True)
    notes = [n.replace("LABEL_SPEC", model_variants.label_spec()).replace("DESTINATION", model_variants.destination())
             .replace("BOOTSTRAP_LIST", ", ".join(bootstrap_variants())) for n in NOTES]
    if model_variants.destination() == "bonds":
        notes = [n for n in notes if not n.startswith("Destination of C")]
    if model_variants.current() in model_variants.PART3_VARIANTS:
        notes.append(PART3_NOTE)
    if model_variants.current() in model_variants.PART3_FOLLOWUP_VARIANTS:
        notes.append(FOLLOWUP_NOTE)
    results_tables.write_table(model_variants.tag(table), out_path(), notes)
    model_variants.tag(pd.concat(draws + boot_draws, ignore_index=True)).to_csv(draws_path(), index=False,
                                                                         float_format="%.10g")
    print(f"placebo.csv in {time.perf_counter() - start:.1f} s")
    shown = table.pivot_table(index="strategy", columns=["version", "metric"], values="percentile_rank",
                              sort=False)
    print(shown.round(1).to_string())


if __name__ == "__main__":
    model_variants.parse_cli()
    main()
