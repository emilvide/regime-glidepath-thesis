"""Standard figures for each regime model's results.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src import results_tables, data, portfolio, simulate_strategies, style, model_variants
from src.diagnostics import band_by_age
from src.simulate_strategies import BASE, DELTA_MAX, INSTITUTIONAL_MAX

ROOT = Path(__file__).resolve().parent.parent
NET_BP = results_tables.NET_BP
MAIN = model_variants.DEFAULT
COMPARISON = model_variants.FINAL_MODELS
COMPARISON_DIR = model_variants.COMPARISON_ROOT / "figures"
FIG2_AGES = (45, 67)


PHASE_R_TABLES = model_variants.PHASE_R_ROOT / "tables"
BAND_TABLES: dict = {}
TIMING_TABLES: dict = {}


CM = 1 / 2.54
WIDTH = 16 * CM
PNG_DPI = 300
COLOUR = dict(style.LINE)
FILL = dict(style.FILL)
STRESS_SHADE = {"color": style.STRESS_SHADE, "alpha": 1.0, "lw": 0}
INSTITUTIONAL_SHADE = {"color": style.NEUTRAL_SHADE, "alpha": 1.0, "lw": 0}
HIST_RANGE = (0.5, 99.5)


def apply_style() -> None:
    plt.rcdefaults()
    style.apply()
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "axes.titlesize": 9,
        "figure.dpi": 100,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def figure_dir(name: str | None = None) -> Path:
    return model_variants.subdir("figures", name)


def describe(name: str) -> str:
    v = model_variants.VARIANTS[model_variants.resolve(name)]
    if v.spec is None:
        return "the rolling lambda selection of Shu, Yu and Mulvey (2024), lambda chosen monthly"
    if model_variants.resolve(name) in model_variants.DISPLAY_NAMES and v.spec is not None and (v.threshold or v.members):
        prefix = f"{model_variants.display_name(model_variants.resolve(name))}, "
    else:
        prefix = ""
    if v.threshold is not None:
        counted = model_variants.counted(name)
        return (prefix + f"the ensemble of the {'returns-only' if 'returns' in v.spec else 'macro'} jump models at lambda "
                + ", ".join(f"{model_variants.jump_penalty(m):g}" for m in counted)
                + f", stressed when {'all' if v.threshold == len(counted) else v.threshold} of the "
                  f"{len(counted)} are (binary tilt)")
    if v.members is not None:
        return (prefix + f"the ensemble of the {'returns-only' if 'returns' in v.spec else 'macro'} jump models at lambda "
                + ", ".join(f"{model_variants.jump_penalty(m):g}" for m in v.members)
                + ", with the tilt scaled by their stressed share")
    features = "returns-only" if "returns" in v.spec else "macro"
    if v.jump_penalty is None:
        return f"the HMM with {features} features, stressed when the filtered P(stressed) is above 0.5"
    return f"the jump model with {features} features at lambda {v.jump_penalty:g}"


def legend_name(name: str) -> str:
    if model_variants.resolve(name) in model_variants.DISPLAY_NAMES:

        return f"C, {model_variants.display_name(model_variants.resolve(name), full=True)}".replace("λ", r"$\lambda$")
    v = model_variants.VARIANTS[model_variants.resolve(name)]
    if v.spec is None:
        return "C, Shu, Yu and Mulvey"
    if v.threshold is not None:
        return f"C, ensemble {v.threshold} of {len(model_variants.counted(name))}"
    if v.members is not None:
        kind = "ensemble" if "returns" in v.spec else "macro ensemble"
        return rf"C, {kind}, $\lambda$ " + ", ".join(f"{model_variants.jump_penalty(m):g}" for m in v.members)
    features = "returns-only" if "returns" in v.spec else "macro"
    return f"C, HMM {features}" if v.jump_penalty is None else rf"C, {features}, $\lambda$ {v.jump_penalty:g}"


def save(fig, name: str, out: Path | None = None) -> list[Path]:
    out = figure_dir() if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=PNG_DPI)
    plt.close(fig)
    return paths


def millions(ax_axis) -> None:
    ax_axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}"))


def minus(text: str) -> str:
    return text.replace(" - ", r" $-$ ")


def millions_text(value: float) -> str:
    text = f"{value / 1e6:.1f}m"
    return "$-$" + text[1:] if text.startswith("-") else text


@contextmanager
def label_set(name: str):
    saved = os.environ.get(model_variants.VARIANT_ENV)
    model_variants.use(name)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(model_variants.VARIANT_ENV, None)
        else:
            os.environ[model_variants.VARIANT_ENV] = saved


def institutional_paths(tc_bp: float = NET_BP) -> dict[tuple[str, float], pd.DataFrame]:
    runs = pd.read_parquet(simulate_strategies.output_paths()[0])
    model_variants.check_tagged(runs, "runs.parquet")
    keep = np.ones(len(runs), dtype=bool)
    for col in ("rebal_freq", "split", "hedge", "alternatives"):
        keep &= (runs[col] == BASE[col]).to_numpy()
    stored = runs[keep].rename(columns={"sharpe_gross": "sharpe"})
    ctx = simulate_strategies.setup(runs["path_id"].nunique())
    glidepath = simulate_strategies.split_glidepath(ctx["glidepath"], simulate_strategies.SPLITS[BASE["split"]])
    hist = simulate_strategies.asset_returns(BASE["hedge"], BASE["alternatives"], ctx["hedged"], ctx["unhedged"],
                                        ctx["rates"], glidepath.columns)
    out = {}
    for strategy, delta_max, states in simulate_strategies.strategy_runs(ctx["states"]):
        table = portfolio.tilt_state_weights(glidepath, ctx["ages"], delta_max)
        sim = portfolio.simulate_paths(hist, ctx["indices"], table["weights"], states, ctx["contributions"],
                                       rebalance_every=simulate_strategies.REBALANCING[BASE["rebal_freq"]], **portfolio.tax_inputs(ctx))
        achieved, capped = results_tables.held(table, sim, "achieved"), results_tables.held(table, sim, "capped")
        gross = results_tables.path_table(sim, achieved, capped, ctx, 0)
        rows = stored[(stored["strategy"] == strategy) & (stored["delta_max"] == delta_max)]
        rows = rows.set_index("path_id").sort_index()
        for metric in ("terminal_wealth", "worst_12m_drawdown_final20y"):
            np.testing.assert_allclose(gross[metric], rows[metric], rtol=1e-12, atol=1e-15,
                                       err_msg=f"gate: {metric} for {strategy} {delta_max}")
        out[(strategy, delta_max)] = results_tables.path_table(sim, achieved, capped, ctx, tc_bp)
    return out


def cap_threshold() -> float:
    glidepath = simulate_strategies.split_glidepath(data.load_model_glidepath(),
                                               simulate_strategies.SPLITS[BASE["split"]])
    ages = np.unique(simulate_strategies.START_AGE + np.arange(504) // 12)
    return min(min(portfolio.tilt_limits(glidepath.loc[a])) for a in ages)


def paired_differences(paths: dict) -> dict[str, np.ndarray]:
    a = paths[("A", 0.0)]["terminal_wealth"].to_numpy()
    return {f"{s} - A": paths[(s, BASE["delta_max"])]["terminal_wealth"].to_numpy() - a for s in ("C", "B")}


def figure_paired(paths: dict) -> tuple[list[Path], str]:
    diffs = paired_differences(paths)
    pooled = np.concatenate(list(diffs.values()))
    lo, hi = np.percentile(pooled, HIST_RANGE)
    edges = np.linspace(lo, hi, 61)
    outside = {name: int(((diff < lo) | (diff > hi)).sum()) for name, diff in diffs.items()}
    fig, ax = plt.subplots(figsize=(WIDTH, 7 * CM))
    for name, diff in diffs.items():
        colour = COLOUR[name[0]]
        share = (diff > 0).mean()
        ax.hist(diff, bins=edges, histtype="stepfilled", color=FILL[name[0]], alpha=0.55, lw=0)
        ax.hist(diff, bins=edges, histtype="step", color=colour, lw=1.0,
                label=f"{minus(name)}: mean {millions_text(diff.mean())}, {share:.0%} of paths above zero")
        ax.axvline(diff.mean(), ymin=0, ymax=0.08, color=colour, lw=1.6, solid_capstyle="butt")
    ax.axvline(0, color=style.RULE, lw=0.8)
    ax.set_xlim(lo, hi)
    millions(ax.xaxis)
    ax.set_xlabel("Difference in terminal wealth at 67, DKK million")
    ax.set_ylabel("Number of paths")
    ax.legend(loc="upper right")
    stats = {name: (diff.mean(), np.median(diff), (diff > 0).mean()) for name, diff in diffs.items()}
    (c_mean, c_median, c_share), (b_mean, b_median, b_share) = stats["C - A"], stats["B - A"]
    caption = (
        f"Paired difference in terminal wealth at 67 against the benchmark glidepath (Strategy A), per "
        f"bootstrapped path, net of {NET_BP}bp transaction costs, at a band of "
        f"{BASE['delta_max'] * 100:g}pp. {len(diffs['C - A']):,} paths of 42 years; the same paths for all "
        f"strategies. The regime strategy C beats A on {c_share:.0%} of paths (mean "
        f"{c_mean / 1e6:+.2f}m, median {c_median / 1e6:+.2f}m DKK), the momentum strategy B on {b_share:.0%} "
        f"(mean {b_mean / 1e6:+.2f}m, median {b_median / 1e6:+.2f}m); the short vertical lines mark the means. "
        f"Contributions are in 2024 prices and returns are nominal. The axis is trimmed to the "
        f"{HIST_RANGE[0]:g}th to {HIST_RANGE[1]:g}th percentiles of the pooled differences (60 bins); "
        f"{outside['C - A']} C and {outside['B - A']} B paths lie outside it but are counted in the shares and "
        f"means. Differences are shown rather than the wealth distributions because variation across paths "
        f"swamps variation across strategies."
    )
    return save(fig, "fig1_paired_difference"), caption


def stressed_episodes(signal, min_months: int = 2) -> list[tuple[int, int]]:
    stressed = (np.asarray(signal, dtype=float) == portfolio.STRESSED).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], stressed, [0]))))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_months]


def illustrative_path(samples: pd.DataFrame, runs: pd.DataFrame, from_month: int = 0) -> int:
    a = runs[(runs["strategy"] == "A") & (runs["rebal_freq"] == BASE["rebal_freq"])
             & (runs["split"] == BASE["split"]) & (runs["hedge"] == BASE["hedge"])
             & (runs["alternatives"] == BASE["alternatives"])].set_index("path_id")["terminal_wealth"]
    candidates = samples["path_id"].unique()
    distance = (a.loc[candidates] - a.median()).abs().sort_values(kind="stable")
    c = samples[(samples["strategy"] == "C") & (samples["delta_max"] == BASE["delta_max"])
                & (samples["rebal_freq"] == BASE["rebal_freq"]) & (samples["month"] >= from_month)]
    for path_id in distance.index:
        if len(stressed_episodes(c.loc[c["path_id"] == path_id].sort_values("month")["signal_label"])) >= 2:
            return int(path_id)
    raise ValueError("no sample path has two stressed episodes")


def figure_mechanism() -> tuple[list[Path], str]:
    out = simulate_strategies.out_dir()
    samples = pd.read_parquet(out / f"{simulate_strategies.SAMPLE}.parquet")
    runs = pd.read_parquet(simulate_strategies.output_paths()[0])
    for table, what in ((samples, "sample_paths.parquet"), (runs, "runs.parquet")):
        model_variants.check_tagged(table, what)
    first = (FIG2_AGES[0] - simulate_strategies.START_AGE) * 12
    path_id = illustrative_path(samples, runs, first)
    c = samples[(samples["path_id"] == path_id) & (samples["strategy"] == "C")
                & (samples["delta_max"] == BASE["delta_max"])
                & (samples["rebal_freq"] == BASE["rebal_freq"]) & (samples["month"] >= first)].sort_values("month")
    delta = BASE["delta_max"]
    months = c["month"].to_numpy()
    edges = simulate_strategies.START_AGE + np.append(months, months[-1] + 1) / 12
    bench, equity = c["benchmark_equity_weight"].to_numpy(), c["equity_weight"].to_numpy()
    signal = c["signal_label"].to_numpy()

    fig, ax = plt.subplots(figsize=(WIDTH, 7.5 * CM))
    stressed = (signal == portfolio.STRESSED).astype(int)
    if model_variants.scaled():
        change = np.flatnonzero(np.diff(np.concatenate(([-1.0], signal, [-1.0]))))
        labelled = False
        for a, b in zip(change[:-1], change[1:]):
            if signal[a] > 0:
                ax.axvspan(edges[a], edges[b], **{**STRESS_SHADE, "alpha": STRESS_SHADE["alpha"] * signal[a]},
                           label=None if labelled else "Stressed share (shading)")
                labelled = True
    else:
        runs_ = np.flatnonzero(np.diff(np.concatenate(([0], stressed, [0]))))
        for k, (a, b) in enumerate(zip(runs_[::2], runs_[1::2])):
            ax.axvspan(edges[a], edges[b], **STRESS_SHADE, label="Stressed signal" if k == 0 else None)
    step = lambda y: np.append(y, y[-1])
    ax.fill_between(edges, step(bench - delta), step(bench + delta), step="post", color=FILL["A"], alpha=0.5,
                    lw=0, label=rf"Band, benchmark $\pm$ {delta * 100:g}pp")
    ax.step(edges, step(bench), where="post", color=COLOUR["A"], lw=1.0, label="Benchmark (Strategy A)")
    ax.step(edges, step(equity), where="post", color=COLOUR["C"], lw=0.9, label="Strategy C")
    ax.set_xlim(*FIG2_AGES)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Age")
    ax.set_ylabel("Tradable equity weight")
    ax.text(0.99, 0.97, "Illustrative path", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, style="italic")
    ax.legend(loc="lower left", ncols=2)

    episodes = stressed_episodes(signal)
    share = stressed.mean()
    ages = c["age"].to_numpy()
    at = lambda age: bench[ages == age][0]
    scaled_note = (
        f" For the ensemble the tilt is scaled by the stressed share s of its three members, delta_max x (1 - 2s): "
        f"the top of the band at s = 0, a third of the band above or below the benchmark at s = 1/3 or 2/3, and the "
        f"bottom at s = 1; the shading is proportional to s (mean {np.mean(signal):.2f} over the months shown), and the "
        f"episodes are those with s = 1." if model_variants.scaled() else "")
    caption = (
        f"Illustrative bootstrapped path, ages {FIG2_AGES[0]} to {FIG2_AGES[1]}. The path is chosen near the "
        f"median terminal wealth of the benchmark, among the sample paths with at least two stressed episodes "
        f"from {FIG2_AGES[0]}; it is not a typical or average path. Tradable equity weight of the benchmark "
        f"glidepath by age, the $\\pm${delta * 100:g}pp band and the weight of the regime strategy C, which is at "
        f"the top of the band when the signal is calm and at the bottom when it is stressed. Shading marks the "
        f"months whose signal (the regime label at the end of the previous month) is stressed: {share:.0%} of "
        f"the months shown, in {len(episodes)} episodes of two months or more. Before {FIG2_AGES[0]} the pattern "
        f"is the same: the same tilt around a flat equity weight of {at(FIG2_AGES[0]):.0%}. The band is fixed in "
        f"percentage points, so its relative size grows as the glidepath derisks: {delta * 100:g}pp is "
        f"{delta / at(FIG2_AGES[0]):.0%} of the equity weight at {FIG2_AGES[0]} but {delta / at(66):.0%} of the "
        f"{at(66):.1%} weight at 66." + scaled_note
    )
    return save(fig, "fig2_mechanism"), caption


BAND_METRICS = (
    ("sharpe", "mean", "Sharpe ratio\nimprovement"),
    ("terminal_wealth", "paired", "Terminal wealth\ndifference, DKK m"),
    ("max_drawdown", "paired", "Reduction in max\ndrawdown, pp"),
    ("worst_12m_drawdown_final20y", "paired", "Reduction in worst\n12-month drawdown, pp"),
)
DRAWDOWNS = ("max_drawdown", "worst_12m_drawdown_final20y")
C_STYLES = (("-", "o"), ("--", "^"), (":", "v"), ("-.", "D"), ((0, (5, 1.5, 1, 1.5, 1, 1.5)), "P"))


def band_series(names: tuple[str, ...], with_d: bool = False) -> list[tuple[str, str, str, object, str]]:
    out = [("B (momentum)", "B", names[0], "-", "s")]
    if with_d:
        out.append(("D (volatility control)", "D", names[0], "-", "x"))
    if len(names) == 1:
        return out + [("C (regime)", "C", names[0], "-", "o")]
    return out + [(legend_name(n), "C", n, ls, m) for n, (ls, m) in zip(names, C_STYLES[:len(names)], strict=True)]


def series_colours(series) -> dict[str, str]:
    out = {label: COLOUR[strategy] for label, strategy, *_ in series}
    for k, label in enumerate([label for label, strategy, *_ in series if strategy == "C"][1:]):
        out[label] = style.sensitivity(k)[0]
    return out


def band_curves(paths: dict, strategy: str) -> pd.DataFrame:
    a = paths[("A", 0.0)]
    rows = []
    for delta_max in (0.0, *DELTA_MAX):
        s = a if delta_max == 0 else paths[(strategy, delta_max)]
        row = {"delta_max": delta_max}
        for metric, kind, _ in BAND_METRICS:
            row[metric] = (s[metric].mean() - a[metric].mean() if kind == "mean"
                           else (s[metric] - a[metric]).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("delta_max")


def check_band_sensitivity(curves: pd.DataFrame, strategy: str, tc_bp: float = NET_BP) -> None:
    table = results_tables.read_table(model_variants.subdir("tables") / "band_sensitivity.csv")
    table = table[(table["strategy"] == strategy) & (table["tc_bp"] == tc_bp)].set_index("delta_max")
    np.testing.assert_allclose(curves["sharpe"], table.loc[curves.index, "sharpe_improvement"], rtol=1e-8,
                               atol=1e-12, err_msg=f"gate: Sharpe improvement for {strategy}")
    np.testing.assert_allclose(curves["terminal_wealth"], table.loc[curves.index, "wealth_diff_mean"], rtol=1e-8,
                               atol=1e-6, err_msg=f"gate: wealth difference for {strategy}")


def table_curves(name: str, tc_bp: float = NET_BP) -> dict[str, pd.DataFrame] | None:
    path = BAND_TABLES.get(name, band_by_age.OUT / "band_widths.csv")
    if (name not in band_by_age.VARIANTS and name not in BAND_TABLES) or not path.exists():
        return None
    table = results_tables.read_table(path)
    table = table[table["tc_bp"] == tc_bp]
    out = {}
    for strategy in ("B", "C", "D"):
        names = model_variants.tagged_names(name) if strategy == "C" else ("all",)
        rows = table[(table["strategy"] == strategy) & table["variant"].isin(names)]
        wide = rows.pivot(index="delta_max", columns="metric", values="mean")
        wide["sharpe"] = rows.groupby("delta_max")["sharpe_improvement"].first()
        wide.loc[0.0] = 0.0
        out[strategy] = wide.sort_index()[[m for m, _, _ in BAND_METRICS]]
    return out


def variant_curves(name: str, paths: dict | None) -> dict[str, pd.DataFrame]:
    table = table_curves(name)
    curves = None if paths is None else {s: band_curves(paths, s) for s in ("B", "C")}
    if table is not None:
        if curves is not None:
            for s in ("B", "C"):
                np.testing.assert_allclose(table[s].to_numpy(), curves[s].to_numpy(), rtol=1e-8, atol=1e-6,
                                           err_msg=f"gate: band_widths.csv {s} differs from the simulated {s}")
        curves = table
    with label_set(name):
        for s in ("B", "C"):
            check_band_sensitivity(curves[s], s)
    return curves


def figure_band(curves_by_set: dict[str, dict[str, pd.DataFrame]], names: tuple[str, ...]) -> tuple[list[Path], str]:
    with_d = all("D" in curves_by_set[n] for n in names)
    series = band_series(names, with_d)
    curves = {label: curves_by_set[v][strategy] for label, strategy, v, _, _ in series}
    colour_of = series_colours(series)
    cap = cap_threshold()

    fig, axes = plt.subplots(len(BAND_METRICS), 1, figsize=(WIDTH, (3 + 4.5 * len(BAND_METRICS)) * CM),
                             sharex=True)
    x = np.array((0.0, *DELTA_MAX)) * 100
    for ax, (metric, _, ylabel) in zip(axes, BAND_METRICS):
        ax.axvspan(0, INSTITUTIONAL_MAX * 100, **INSTITUTIONAL_SHADE)
        ax.axvline(cap * 100, color=style.RULE, lw=0.7, ls=(0, (4, 2)))
        ax.axhline(0, color=style.RULE, lw=0.6)
        for name, strategy, _, ls, marker in series:
            y = curves[name][metric].to_numpy()
            if metric in DRAWDOWNS:
                y = y * 100
            ax.plot(x, y, color=colour_of[name], ls=ls, marker=marker, ms=3.5, lw=1.1, label=name)
        ax.set_ylabel(ylabel)
        if metric == "terminal_wealth":
            millions(ax.yaxis)
    axes[0].text(INSTITUTIONAL_MAX * 100 / 2, 1.0, "Institutional range", transform=axes[0].get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=7.5)
    axes[0].text(cap * 100 + 0.4, 1.0, f"Cap binds from {cap * 100:.1f}pp (young savers)",
                 transform=axes[0].get_xaxis_transform(), ha="left", va="bottom", fontsize=7.5)
    axes[-1].set_xlim(0, x[-1] + 0.5)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{v:g}" for v in x])
    axes[-1].set_xlabel(r"Band width $\delta_{\max}$, pp")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04 + 0.025 * (len(series) > 3), 1, 1))

    base = BASE["delta_max"]
    grid = [f"{d * 100:g}" for d in (0.0, *DELTA_MAX)]
    simulated = f"{', '.join(grid[:-1])} and {grid[-1]}"
    at = lambda curve, d: (f"{curve.loc[d, 'terminal_wealth'] / 1e6:+.2f}m DKK, "
                           f"{curve.loc[d, 'max_drawdown'] * 100:+.2f}pp and "
                           f"{curve.loc[d, 'worst_12m_drawdown_final20y'] * 100:+.2f}pp")
    if len(names) == 1:
        shown = f"The regime strategy C uses the labels of {describe(names[0])}."
        numbers = (f"At {base * 100:g}pp C adds {at(curves[series[-1][0]], base)} (mean wealth difference and "
                   f"reductions in the maximum and the worst 12-month drawdown); at 30pp, "
                   f"{at(curves[series[-1][0]], 0.30)}.")
    else:
        shown = ("The regime strategy C is shown with the labels of " + ", ".join(describe(n) for n in names[:-1])
                 + f", and {describe(names[-1])}; all on the S&P 500 total return series.")
        short = lambda n: legend_name(n).removeprefix("C, ").replace(r"$\lambda$", "lambda")
        numbers = (f"Mean wealth difference and reductions in the maximum and the worst 12-month drawdown at "
                   f"{base * 100:g}pp: "
                   + "; ".join(f"{short(n)}: {at(curves[legend_name(n)], base)}" for n in names) + ".")
    control = (f" The volatility control D (out of equities after a month whose realised volatility is above its "
               f"expanding median) is the same in every variant: {at(curves[series[1][0]], base)} at {base * 100:g}pp."
               if with_d else "")
    caption = (
        f"Band width sensitivity, against the benchmark glidepath (Strategy A), net of {NET_BP}bp transaction "
        f"costs: improvement in the mean Sharpe ratio across paths (top), mean paired difference in terminal "
        f"wealth at 67, and mean reduction in the maximum drawdown and in the worst 12-month drawdown in the final "
        f"20 years before retirement (bottom; positive values mean a smaller drawdown than A). Only {simulated}pp "
        f"were simulated, so the lines between them are interpolated. At 0pp all strategies equal A. The shaded "
        f"area is the institutional range up to {INSTITUTIONAL_MAX * 100:g}pp; beyond it the bands are an "
        f"extension, and from {cap * 100:.1f}pp (the dashed line) the tilt is capped at some ages, at first the "
        f"room to raise equities for young savers, at 25. {shown} {numbers} The "
        f"momentum strategy B is the same in every variant: {at(curves[series[0][0]], base)} at {base * 100:g}pp."
        + control
    )
    if len(names) == 1:
        return save(fig, "fig3_band_sensitivity"), caption
    return save(fig, "fig3_band_sensitivity_comparison", COMPARISON_DIR), caption


TIMING_PANELS = (("worst_12m_drawdown_final20y", "Reduction in worst\n12-month drawdown, pp"),
                 ("terminal_wealth", "Terminal wealth\ndifference, DKK m"))
TIMING_GROUPS = (("Institutional, against A (5pp)", ("C", "B", "D"), "A"),
                 ("Private investor, against A2 (100pp band)", ("C2", "B2", "D2"), "A2"))
TIMING_LABEL = {"C": "C (regime)", "B": "B (momentum)", "D": "D (volatility control)"}


def timing_table(name: str, tc_bp: float = NET_BP) -> pd.DataFrame:
    table = results_tables.read_table(band_by_age.OUT / "retirement_timing.csv")
    table = table[table["tc_bp"] == tc_bp]
    if name in TIMING_TABLES:
        own = results_tables.read_table(TIMING_TABLES[name])
        own = own[(own["tc_bp"] == tc_bp) & own["variant"].isin(model_variants.tagged_names(name))]
        keys = ["comparison", "years_to_retirement", "metric"]
        for comparison in ("B - A", "B2 - A2"):
            mine = own[own["comparison"] == comparison].set_index(keys).sort_index()
            theirs = table[(table["variant"] == "all") & (table["comparison"] == comparison)].set_index(keys).sort_index()
            if mine.empty or not (mine.index.equals(theirs.index) and np.allclose(
                    mine[["mean", "ci95_low", "ci95_high", "n_paths"]].to_numpy(float),
                    theirs[["mean", "ci95_low", "ci95_high", "n_paths"]].to_numpy(float), rtol=1e-9, atol=1e-6)):
                raise AssertionError(f"gate: {name}'s {comparison} rows differ from band_and_age's retirement_timing.csv")
        own = own[own["comparison"].isin(["C - A", "C2 - A2"])].assign(variant=name)
        table = pd.concat([table[table["variant"] == "all"], own], ignore_index=True)
    table = table[table["variant"].isin([name, "all"])]
    if not (table["variant"] == name).any():
        raise ValueError(f"retirement_timing.csv has no rows for {name}")
    return table


def figure_timing(name: str) -> tuple[list[Path], str]:
    table = timing_table(name)
    bins = list(dict.fromkeys(table["years_to_retirement"]))
    x = np.arange(len(bins))
    fig, axes = plt.subplots(len(TIMING_PANELS), len(TIMING_GROUPS), figsize=(WIDTH, 11.5 * CM), sharex="col")
    for col, (title, strategies, ref) in enumerate(TIMING_GROUPS):
        for row, (metric, ylabel) in enumerate(TIMING_PANELS):
            ax = axes[row, col]
            ax.axhline(0, color=style.RULE, lw=0.6)
            for k, strategy in enumerate(strategies):
                rows = table[(table["comparison"] == f"{strategy} - {ref}") & (table["metric"] == metric)]
                rows = rows.set_index("years_to_retirement").loc[bins]
                scale = 100 if metric != "terminal_wealth" else 1
                mean = rows["mean"].to_numpy() * scale
                err = np.vstack([mean - rows["ci95_low"].to_numpy() * scale, rows["ci95_high"].to_numpy() * scale - mean])
                ax.errorbar(x + (k - 1) * 0.22, mean, yerr=err, fmt="os^"[k], ms=3.5, lw=1.0, capsize=2,
                            color=COLOUR[strategy[0]], label=TIMING_LABEL[strategy[0]])
            if metric == "terminal_wealth":
                millions(ax.yaxis)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title)
            if row == len(TIMING_PANELS) - 1:
                counts = rows["n_paths"].astype(int).to_numpy()
                ax.set_xticks(x)
                ax.set_xticklabels([f"{b}\n(n = {n:,})" for b, n in zip(bins, counts)])
                ax.set_xlabel("Years to retirement at the worst\n12-month drawdown (reference)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def value(strategy, ref, metric, label):
        r = table[(table["comparison"] == f"{strategy} - {ref}") & (table["metric"] == metric)
                  & (table["years_to_retirement"] == label)].iloc[0]
        return r["mean"]

    first, last = bins[0], bins[-1]
    dd = lambda s, ref, b: f"{value(s, ref, 'worst_12m_drawdown_final20y', b) * 100:+.2f}pp"
    tw = lambda s, ref, b: f"{value(s, ref, 'terminal_wealth', b) / 1e6:+.2f}m"
    caption = (
        f"Timing around retirement: the mean paired difference against the benchmark, by the number of years to "
        f"retirement at the end of the benchmark's worst 12-month window in the final 20 years (A's for C, B and D "
        f"at {BASE['delta_max'] * 100:g}pp, left; A2's for the private investor's C2, B2 and D2 at the 100pp band, "
        f"right), net of {NET_BP}bp transaction costs. Top: reduction in the worst 12-month drawdown of the final 20 "
        f"years (positive: shallower than the benchmark's); bottom: terminal wealth at 67. Five-year bins, "
        f"{first} years the latest; n is the number of paths in each bin, the same for the three strategies. The "
        f"bars are a normal 95% interval of the mean (mean $\\pm$ 1.96 sd$/\\sqrt{{n}}$); they describe the spread "
        f"across paths, not a significance test, since the paths are drawn from the same 311 historical months "
        f"The regime strategy C uses the labels of {describe(name)}. For a decline "
        f"{first} years before retirement C reduces the worst 12 months by {dd('C', 'A', first)} (B {dd('B', 'A', first)}, "
        f"D {dd('D', 'A', first)}), {last} years before by {dd('C', 'A', last)}; C2 by {dd('C2', 'A2', first)} and "
        f"{dd('C2', 'A2', last)}. Wealth: C {tw('C', 'A', first)} and {tw('C', 'A', last)}, C2 {tw('C2', 'A2', first)} "
        f"and {tw('C2', 'A2', last)} DKK."
    )
    return save(fig, "fig4_retirement_timing"), caption


def write_captions(captions: list[tuple[str, list[Path], str]], out: Path, subject: str) -> Path:
    path = out / "captions.md"
    lines = ["# Figure captions (suggestions)", "",
             f"Written by `python -m src.variant_figures`; numbers are filled in from the results. {subject}, at the base "
             f"parameters, net of {NET_BP}bp unless stated otherwise.", ""]
    for title, files, caption in captions:
        lines += [f"## {title} (`{files[0].name}`)", "", caption, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def update_captions(captions: list[tuple[str, list[Path], str]], out: Path, subject: str) -> Path:
    path = out / "captions.md"
    if not path.exists():
        return write_captions(captions, out, subject)
    text = path.read_text(encoding="utf-8")
    head, *parts = text.split("\n## ")
    sections = {}
    for part in parts:
        title = part.split(" (`", 1)[0]
        sections[title] = "## " + part.rstrip("\n") + "\n"
    for title, files, caption in captions:
        sections[title] = f"## {title} (`{files[0].name}`)\n\n{caption}\n"
    order = sorted(sections, key=lambda t: t.split(":")[0])
    path.write_text(head.rstrip("\n") + "\n\n" + "\n".join(sections[t] for t in order), encoding="utf-8")
    return path


def main(names: list[str] | None = None) -> list[Path]:
    names = list(model_variants.VARIANTS) if not names else [model_variants.resolve(n) for n in names]
    apply_style()
    paths_by_set, curves = {}, {}
    for name in dict.fromkeys([MAIN, *names]):
        with label_set(name):
            paths_by_set[name] = institutional_paths()
        curves[name] = variant_curves(name, paths_by_set[name])
        np.testing.assert_allclose(band_curves(paths_by_set[name], "B").to_numpy(),
                                   band_curves(paths_by_set[MAIN], "B").to_numpy(), rtol=1e-12,
                                   err_msg=f"gate: Strategy B differs between {name} and {MAIN}")
    files = []
    for name in names:
        with label_set(name):
            captions = [("Figure 1: paired difference", *figure_paired(paths_by_set[name])),
                        ("Figure 2: mechanism", *figure_mechanism()),
                        ("Figure 3: band sensitivity", *figure_band(curves, (name,)))]
            if table_curves(name) is not None:
                captions.append(("Figure 4: timing around retirement", *figure_timing(name)))
            files += [f for _, fs, _ in captions for f in fs]
            files.append(write_captions(captions, figure_dir(), f"The variant {name} ({describe(name)})"))
    if set(COMPARISON) <= set(names):
        files += comparison_figure(curves)
    return files


def comparison_figure(curves: dict) -> list[Path]:
    title = "Figure 3, comparison across variants: band sensitivity"
    captions = [(title, *figure_band(curves, COMPARISON))]
    return [*captions[0][1], write_captions(captions, COMPARISON_DIR, "The variants " + ", ".join(COMPARISON))]


def main_band_age() -> list[Path]:
    apply_style()
    curves = {name: variant_curves(name, None) for name in band_by_age.VARIANTS}
    for name in band_by_age.VARIANTS[1:]:
        for s in ("B", "D"):
            np.testing.assert_allclose(curves[name][s].to_numpy(), curves[band_by_age.VARIANTS[0]][s].to_numpy(),
                                       rtol=1e-12, err_msg=f"gate: {s} differs between variants")
    files = []
    for name in band_by_age.VARIANTS:
        with label_set(name):
            captions = [("Figure 3: band sensitivity", *figure_band(curves, (name,))),
                        ("Figure 4: timing around retirement", *figure_timing(name))]
            files += [f for _, fs, _ in captions for f in fs]
            files.append(update_captions(captions, figure_dir(), f"The variant {name} ({describe(name)})"))
    if set(COMPARISON) <= set(curves):
        files += comparison_figure(curves)
    return files


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    for file in (main_band_age() if args == ["band_age"] else main(args or None)):
        print(file.relative_to(ROOT).as_posix())
