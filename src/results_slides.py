"""Figures and tables for an earlier presentation of the results. Some of its helpers are used by thesis_exhibits.
"""

from __future__ import annotations

import contextlib
import functools
import re
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src import results_tables, regime, regime_figure, shu_monthly_lambda, style, model_variants

ROOT = model_variants.ROOT
OUT = ROOT / "presentation" / "2026-10-15"
FIG_DIR, TAB_DIR, DATA_DIR = OUT / "figures", OUT / "tables", OUT / "figure_data"
RECORD = ROOT / "presentation" / "2026-10-12"
R = model_variants.RESULTS_ROOT
BATTERY = model_variants.ROBUSTNESS_ROOT / "battery" / "tables"
NET_BP = results_tables.NET_BP

MAIN, C3, C2M, ENS, L20 = model_variants.MAIN_MODEL, model_variants.ALL_THREE, model_variants.BOTH_5_50, model_variants.ENSEMBLE, "jump_lambda20"
MCONS, MSC = model_variants.MACRO_ALL_FIVE, model_variants.MACRO_SCALED
CANDIDATES = (MAIN, C3, ENS, L20)


NAME = {c: model_variants.display_name(c) for c in CANDIDATES}
MID = {MAIN: "Consensus", C3: "Consensus\n(λ 5, 20, 50)", ENS: "Scaled\nensemble", L20: "λ20"}
TAGS = {c: model_variants.tagged_names(c) for c in CANDIDATES}
LAMBDAS = (5, 10, 20, 35, 50)
COLOUR = dict(style.LINE)
CAND_COLOUR = {MAIN: style.LINE["C"], **{c: style.sensitivity(k)[0] for k, c in enumerate(CANDIDATES[1:])}}
CAND_STYLE = {MAIN: style.LINES["C"], **{c: style.sensitivity(k)[1:] for k, c in enumerate(CANDIDATES[1:])}}
GREY = style.MUTED
EXPOSURE_COLOUR, TIMING_COLOUR = style.EXPOSURE, style.TIMING

FIGSIZE = (12, 5.5)
DPI = 300
PATHS = "5,000 bootstrap paths (36-month blocks)"
COSTS = f"net of {NET_BP}bp"
WEALTH = "terminal wealth at 67 in 2024 DKK"
TRAIN = "trained 1970-01 to 2000-09, refitted annually"
TRAIN_S = "Trained 1970-01 to 2000-09, refitted annually"
INST = "Sampension portfolio, ±5pp band"
PRIV = "private investor, ±100pp band (free switching)"
SHARE_NOTE = "share of paths above zero in brackets"
SAME_LABELS = ("Consensus (λ 5, 50) has the same month-end labels as Consensus (λ 5, 20, 50) in 2000–2026, so the same "
               "portfolio results.")


def style_figures() -> None:
    plt.rcdefaults()
    style.apply()
    style.use_font()
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "lines.linewidth": 1.6, "axes.unicode_minus": True, "savefig.dpi": DPI,
    })


CAPTIONS: dict[str, tuple[str, str]] = {}
_PENDING: dict[str, tuple[str, str]] = {}


def header(fig, title: str, subtitle: str) -> None:
    _PENDING[id(fig)] = (title, subtitle)


def _checked(path: Path) -> Path:
    if RECORD in path.parents:
        raise ValueError(f"{path}: the 12 October deck is a record and is not written")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def figure_data(path: Path, data: pd.DataFrame) -> Path:
    out = _checked(DATA_DIR / f"{path.stem}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        title, subtitle = CAPTIONS.get(f"figures/{path.name}", ("", ""))
        f.write(f"# The data of figures/{path.name}: {title}\n")
        data.to_csv(f, index=False, float_format="%.6g")
    print(out.relative_to(ROOT).as_posix())
    return out


def save(fig, path: Path, data: pd.DataFrame, bottom: float | None = None, tight: bool = True, **kw) -> Path:
    _checked(path)
    if id(fig) in _PENDING:
        CAPTIONS[f"figures/{path.name}"] = _PENDING.pop(id(fig))
    if tight:
        fig.tight_layout()
    if bottom or kw:
        fig.subplots_adjust(**({"bottom": bottom} if bottom else {}), **kw)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path.relative_to(ROOT).as_posix())
    figure_data(path, data)
    return path


def zero_line(ax, label: str, x: float = 0.995, ha: str = "right", va: str = "bottom") -> None:
    ax.axhline(0, color=style.RULE, lw=0.9, zorder=1)
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(x, 0, label, transform=trans, ha=ha, va=va, fontsize=9, color=style.RULE)


def note_handle(label: str) -> Line2D:
    return Line2D([], [], ls="none", marker="none", label=label)


def bottom_legend(fig, handles: list, ncols: int, y: float = 0.0, **kw) -> None:
    fig.legend(handles=handles, loc="lower center", ncols=ncols, bbox_to_anchor=(0.5, y), **kw)


def _tick(v: float) -> str:
    if abs(v) < 1e-12:
        return "0"
    return f"{v:+.2f}".rstrip("0").rstrip(".").replace("-", "−")


def millions(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _tick(v / 1e6)))


def millions_level(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e6:g}"))


def points(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _tick(v * 100)))


def cand_legend(extra: list | None = None, line: bool = True) -> list:
    handles = [Line2D([], [], color=CAND_COLOUR[c], ls=CAND_STYLE[c][0] if line else "none", marker=CAND_STYLE[c][1],
                      label=NAME[c]) for c in CANDIDATES]
    return handles + (extra or [])


def offsets(n: int, width: float = 0.18) -> list[float]:
    return [(k - (n - 1) / 2) * width for k in range(n)]


def money(mean: float, share: float | None = None, digits: int = 2) -> str:
    if mean is None or pd.isna(mean):
        return "–"
    text = f"{mean / 1e6:+.{digits}f}m".replace("-", "−")
    return text if share is None or pd.isna(share) else f"{text} ({share:.0%})"


def pp(mean: float, share: float | None = None, digits: int = 1) -> str:
    if mean is None or pd.isna(mean):
        return "–"
    text = f"{mean * 100:+.{digits}f}pp".replace("-", "−")
    if float(f"{mean * 100:.{digits}f}") == 0:
        text = f"{0:.{digits}f}pp"
    return text if share is None or pd.isna(share) else f"{text} ({share:.0%})"


def level_money(v: float) -> str:
    return "–" if pd.isna(v) else f"{v / 1e6:.1f}m"


def pct(v: float, digits: int = 1) -> str:
    return "–" if pd.isna(v) else f"{v * 100:.{digits}f}%".replace("-", "−")


def signed(v: float, digits: int = 1, unit: str = "") -> str:
    return "–" if pd.isna(v) else f"{v:+.{digits}f}{unit}".replace("-", "−")


def read(path: Path) -> pd.DataFrame:
    return results_tables.read_table(path)


def own(kind: str, name: str) -> Path:
    return model_variants.subdir(kind, name)


def paired(path: Path | pd.DataFrame, comparison: str, metric: str, tc: int = NET_BP, **match) -> tuple[float, float]:
    t = path if isinstance(path, pd.DataFrame) else read(path)
    keep = (t["comparison"] == comparison) & (t["metric"] == metric)
    if "tc_bp" in t.columns:
        keep &= t["tc_bp"] == tc
    for k, v in match.items():
        keep &= t[k].isin(v) if isinstance(v, (tuple, list)) else t[k] == v
    found = t[keep]
    if len(found) != 1:
        raise ValueError(f"{getattr(path, 'name', 'table')}: {len(found)} rows for {comparison} {metric} {match}")
    return float(found["mean"].iloc[0]), float(found["share_above_zero"].iloc[0])


def pairs_all(name: str) -> Path:
    return own("tables", name) / "paired_all.csv"


def levels_all(name: str) -> Path:
    return own("tables", name) / "levels_all.csv"


def stability(name: str, setting: str, comparison: str, metric: str) -> tuple[float, float]:
    return paired(BATTERY / "stability.csv", comparison, metric, setting=setting, model=name)


def labels_of(name: str, start: str | None = None) -> pd.Series:
    path = model_variants.subdir("labels", name, start) / "labels_monthly.csv"
    return pd.read_csv(path, index_col="Date", parse_dates=True)["label"].astype(int)


def scores() -> pd.DataFrame:
    t = read(R / "diagnostics" / "regime_quality" / "scores.csv")
    return t[t["training_start"] == model_variants.DEFAULT_TRAINING_START]


def members_n(name: str) -> int:
    return len(model_variants.members(name)) if model_variants.members(name) else len(model_variants.counted(name))


def score_row(name: str, threshold: int | None = None) -> pd.Series:
    t = scores()
    t = t[t["variant"] == name]
    t = t[t["threshold"] == f"{threshold} of {members_n(name)}"] if threshold else t[t["threshold"].isna()]
    if len(t) != 1:
        raise ValueError(f"scores.csv: {len(t)} rows for {name} {threshold}")
    return t.iloc[0]


def analysis_split() -> pd.Timestamp:
    spec = regime.load_spec(regime.SPECS_DIR / "jump_returns_only_d.yaml")
    return pd.Period(spec.training_end, "M").end_time


def spx() -> pd.Series:
    return regime_figure.spx_index()


def daily_count(name: str = MAIN) -> pd.Series:
    path = own("labels", name) / "labels_daily.csv"
    return pd.read_csv(path, index_col="Date", parse_dates=True)["members_stressed"].astype(int)


def variant_labels() -> pd.DataFrame:
    t = read(R / "comparison" / "tables" / "variant_comparison.csv")
    return t[t["section"] == "labels"].set_index("metric")


def persistence(name: str) -> dict[str, float]:
    props = json.loads((own("model", name) / "fit_summary.json").read_text())["properties"]["analysis"]
    return props


def _persistence_text(name: str) -> str:
    props = persistence(name)
    return (f"stressed {props['stressed_share']:.0%} of months, mean spell {props['mean_spell_months']:.1f} months, "
            f"{props['switches_per_year']:.1f} switches a year")


def _shade(ax, labels: pd.Series, frequency: str, colour=None, alpha=1.0) -> None:
    for start, end in regime_figure.stressed_spans(labels, frequency):
        ax.axvspan(start, end, color=colour or style.STRESS_SHADE, alpha=alpha, lw=0)


VALIDATION = R / "validation" / "sampension"
VALIDATION_NOTE = ("Sampension's reported returns are net of investment costs (about 0.4–0.7% a year), the model gross; "
                   "Sampension's glide path was flat to age 42 in 2021–2022 and to 50 in 2023, so the young pool is the "
                   "cleanest comparison before 2024; 2026 is January to August.")


def validation_cases() -> pd.DataFrame:
    multi = read(VALIDATION / "phase2_multiyear.csv")
    smooth = read(VALIDATION / "phase2_multiyear_smoothed.csv")
    keys = ["year", "period", "age"]
    full = multi[np.isclose(multi["hedge_ratio"], 1.0)].set_index(keys)
    part = multi[np.isclose(multi["hedge_ratio"], 0.75)].set_index(keys)
    smooth = smooth.set_index(keys).loc[full.index]
    if not np.allclose(smooth["model_unsmoothed_pct"], full["model_return_pct"], rtol=0, atol=1e-9):
        raise AssertionError("gate: the smoothing table's unsmoothed returns differ from phase2_multiyear.csv")
    return pd.DataFrame({"reported": full["reported_return_pct"], "a_100": full["model_return_pct"],
                         "a_75": part.loc[full.index, "model_return_pct"], "a_smoothed": smooth["model_smoothed_pct"],
                         "diff_100": full["difference_pp"], "diff_75": part.loc[full.index, "difference_pp"],
                         "diff_smoothed": smooth["diff_smoothed_pp"]}).reset_index()


def fig_validation() -> Path:
    cases = validation_cases()
    years = list(dict.fromkeys(cases["year"]))
    x, ticks, gaps, pos = [], [], [], 0.0
    for year in years:
        n = (cases["year"] == year).sum()
        x += [pos + k for k in range(n)]
        ticks.append((pos + (n - 1) / 2, f"{year}" + (" (Jan–Aug)" if year == 2026 else "")))
        pos += n + 1
        gaps.append(pos - 1)
    x = np.array(x)
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    ax = axes[0]
    ax.plot(x, cases["reported"], ls="none", marker="o", ms=7, color=style.RULE,
            label="Sampension reported (3 i 1 Livspension)")
    ax.plot(x, cases["a_100"], ls="none", marker="s", ms=6, color=COLOUR["A"], label="Strategy A, 100% hedge")
    for xi, a, b in zip(x, cases["reported"], cases["a_100"]):
        ax.plot([xi, xi], [a, b], color=style.COLOURS["light_grey"], lw=1, zorder=0)
    ax.axhline(0, color=style.RULE, lw=0.6)
    ax.set_ylabel("Annual return, %")
    handles = ax.get_legend_handles_labels()[0] + [Line2D([], [], color=style.COLOURS["light_grey"], lw=1,
                                                          label="Gap between the two")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=3, fontsize=9)
    ax = axes[1]
    for k, (col, label, colour, marker) in enumerate((("diff_100", "A, 100% hedge", COLOUR["A"], "s"),
                                                       ("diff_75", "A, 75% hedge (the model)", COLOUR["C"], "o"),
                                                       ("diff_smoothed", "A, 100% hedge, alternatives smoothed",
                                                        COLOUR["D"], "D"))):
        ax.plot(x + (k - 1) * 0.22, cases[col], ls="none", marker=marker, ms=6, color=colour,
                label=f"{label} (mean |diff.| {cases[col].abs().mean():.1f}pp)")
    zero_line(ax, "Sampension reported")
    ax.set_ylabel("Strategy A − reported, pp")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=8.5, ncols=3, handletextpad=0.2, columnspacing=0.8)
    for g in gaps[:-1]:
        for a in axes:
            a.axvline(g, color=style.GRID, lw=0.8, zorder=0)
    ax.set_xlim(x.min() - 1, x.max() + 4.2)
    ax.set_xticks(x, [str(a) for a in cases["age"]], fontsize=8.5)
    for centre, label in ticks:
        ax.text(centre, -0.2, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10,
                fontweight="bold")
    ax.set_xlabel("Age (top row) and year (light vertical lines separate the years)", labelpad=27)
    header(fig, "Benchmark validation: Strategy A against Sampension's reported returns, 2021–2026",
           "Annual return of Strategy A (the model glide path, base allocation, monthly rebalancing) over each reported "
           "period against Sampension's reported generation-pool return, by year and age; differences at 100% and 75% "
           "hedging of global and emerging-market equity, and at 100% with the listed alternatives smoothed (trailing "
           f"12-month average, mimicking appraisal lag). {VALIDATION_NOTE}")
    return save(fig, FIG_DIR / "03_validation.png", cases, bottom=0.16)


def fig_hmm_vs_jump() -> Path:
    split = analysis_split()
    index = spx().loc[split:]
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    data = []
    for col, (name, title, column) in enumerate((("hmm_returns", "Hidden Markov model (HMM)", "p_stressed"),
                                                 (L20, "Jump model, λ = 20", "distance_score"))):
        daily = pd.read_csv(own("labels", name) / "labels_daily.csv", index_col="Date", parse_dates=True)
        daily = daily.loc[index.index[0]:index.index[-1] + pd.offsets.MonthEnd(0)]
        data.append(daily[["label", column]].assign(model=name).rename(columns={column: "score"}).reset_index())
        ax = axes[0, col]
        _shade(ax, daily["label"], "daily")
        ax.semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=1)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("S&P 500 total return (log)")
        ax = axes[1, col]
        x = daily[column]
        if column == "p_stressed":
            ax.fill_between(x.index, 0, x.to_numpy(), color=style.STRESS_LAYER, lw=0)
            ax.axhline(0.5, color=style.RULE, lw=0.8, ls="--")
            ax.set_ylim(0, 1)
            ax.set_ylabel("P(stressed)")
        else:
            y = x.to_numpy()
            ax.fill_between(x.index, 0, y, where=y > 0, interpolate=True, color=style.STRESS_LAYER, lw=0)
            ax.fill_between(x.index, 0, y, where=y < 0, interpolate=True, color=regime_figure.CALM_COLOUR, lw=0)
            ax.axhline(0, color=style.RULE, lw=0.8, ls="--")
            ax.set_ylim(-1, 1)
            ax.set_ylabel("Distance score")
        ax.set_xlim(index.index[0], index.index[-1])
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=1, label="S&P 500 total return index"),
               Patch(color=style.STRESS_SHADE, lw=0, label="Upper panels: day labelled stressed"),
               Patch(color=style.STRESS_LAYER, lw=0, label="Lower panels: P(stressed); distance score above 0 (nearer stressed)"),
               Patch(color=regime_figure.CALM_COLOUR, lw=0, label="Distance score below 0 (nearer calm)"),
               Line2D([], [], color=style.RULE, lw=0.8, ls="--", label="Threshold: 0.5 (HMM), 0 (jump model)")]
    bottom_legend(fig, handles, ncols=3, fontsize=9)
    header(fig, "HMM and jump model: days labelled stressed, 2000–2026",
           "S&P 500 total return (log scale), daily, 2000-10 to 2026-08. Shaded: days labelled stressed (the portfolio "
           "uses the label on the last trading day of each month). Returns-only features (drawdown, Sortino ratios), "
           f"{TRAIN}. Persistence over the label months 2000-09 to 2026-07: HMM {_persistence_text('hmm_returns')}; "
           f"jump model λ20 {_persistence_text(L20)}.")
    return save(fig, FIG_DIR / "04_hmm_vs_jump.png", pd.concat(data, ignore_index=True), bottom=0.15)


def lambda_pairs(investor: str) -> pd.DataFrame:
    s, ref = ("C", "A") if investor == "institutional" else ("C2", "A2")
    rows = []
    for lam in LAMBDAS:
        name = f"jump_lambda{lam}"
        w, ws = paired(pairs_all(name), f"{s} - {ref}", "terminal_wealth")
        d, ds = paired(pairs_all(name), f"{s} - {ref}", "max_drawdown")
        rows.append({"investor": investor, "lambda": lam, "variant": name, "wealth_mean": w, "wealth_share": ws,
                     "max_drawdown_mean": d, "max_drawdown_share": ds})
    return pd.DataFrame(rows)


def reference_pairs(investor: str, names=(MAIN, C3, ENS)) -> pd.DataFrame:
    s, ref = ("C", "A") if investor == "institutional" else ("C2", "A2")
    return pd.DataFrame([{"investor": investor, "variant": n, "model": NAME[n],
                          "wealth_mean": paired(pairs_all(n), f"{s} - {ref}", "terminal_wealth")[0],
                          "max_drawdown_mean": paired(pairs_all(n), f"{s} - {ref}", "max_drawdown")[0]} for n in names])


def fig_lambda_grid() -> Path:
    rows, refs = lambda_pairs("institutional"), reference_pairs("institutional").set_index("variant")
    x = np.arange(len(LAMBDAS))
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, (col, ylabel, fmt, scale) in zip(axes, (("wealth", "C − A terminal wealth, DKK m", money, millions),
                                                    ("max_drawdown", "C − A max drawdown, pp (positive: shallower)", pp,
                                                     points))):
        y, share = rows[f"{col}_mean"].to_numpy(), rows[f"{col}_share"].to_numpy()
        ax.plot(x, y, color=style.INDEX_LINE, marker="o", ms=7, lw=1.6, zorder=3)
        for xi, yi, s in zip(x, y, share):
            ax.annotate(f"{fmt(yi)}\n({s:.0%})", (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=8.5)
        for name in (MAIN, C3, ENS):
            ax.axhline(refs.loc[name, f"{col}_mean"], color=CAND_COLOUR[name], ls=CAND_STYLE[name][0], lw=1.3)
        zero_line(ax, "A (benchmark)")
        ax.set_xticks(x, [f"λ = {lam}" for lam in LAMBDAS])
        ax.set_xlabel("Jump penalty λ of the returns-only jump model")
        ax.set_ylabel(ylabel)
        scale(ax)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0), hi + 0.15 * (hi - lo))
    handles = [Line2D([], [], color=style.INDEX_LINE, marker="o", ms=7, lw=1.6, label="C at fixed λ (binary tilt)"),
               *(Line2D([], [], color=CAND_COLOUR[n], ls=CAND_STYLE[n][0], lw=1.3, label=NAME[n]) for n in (MAIN, C3, ENS)),
               note_handle("Numbers: mean (share of paths above zero)")]
    bottom_legend(fig, handles, ncols=5, fontsize=9)
    header(fig, "Jump model across λ: wealth and max drawdown against A",
           f"Returns-only jump model at fixed λ (C, binary tilt) against A: mean paired difference, {SHARE_NOTE}. "
           f"{INST}, {PATHS}, {WEALTH}, {COSTS}; {TRAIN}. Lines: Consensus (all five stressed), "
           "Consensus (λ 5, 20, 50) and the Scaled ensemble of the five.")
    return save(fig, FIG_DIR / "05_lambda_grid.png", pd.concat([rows, refs.reset_index()], ignore_index=True),
                bottom=0.17)


FRAGILITY = (("Base\n(total return, 1970,\nexpanding)", "base"), ("Price index\nlabels", "price"),
             ("Training from\n1937", "training_1937"), ("Training from\n1963", "training_1963"),
             ("Rolling 30-year\nwindow", "rolling30y"), ("Frozen model\n(no refits)", "frozen"))


def fig_wealth_fragility() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    x = np.arange(len(FRAGILITY))
    data = []
    for ax, (metric, ylabel) in zip(axes, (("terminal_wealth", "C − A terminal wealth, DKK m"),
                                           ("max_drawdown", "C − A max drawdown, pp (positive: shallower)"))):
        for dx, name in zip(offsets(len(CANDIDATES)), CANDIDATES):
            values = [stability(name, s, "C - A", metric) for _, s in FRAGILITY]
            data += [{"model": name, "setting": s, "metric": metric, "mean": v[0], "share_above_zero": v[1]}
                     for (_, s), v in zip(FRAGILITY, values)]
            ax.plot(x + dx, [v[0] for v in values], ls="none", marker=CAND_STYLE[name][1], ms=8,
                    color=CAND_COLOUR[name], label=NAME[name], zorder=3)
        zero_line(ax, "A (benchmark)")
        ax.set_xticks(x, [label for label, _ in FRAGILITY], fontsize=8.5)
        ax.set_ylabel(ylabel)
        (millions if metric == "terminal_wealth" else points)(ax)
        for xi in x[1:]:
            ax.axvline(xi - 0.5, color=style.GRID, lw=0.6, zorder=0)
        ax.set_xlabel("Setting (one change from the base)")
    bottom_legend(fig, cand_legend(line=False), ncols=4)
    header(fig, "Wealth and max drawdown against A under other data, training starts and windows",
           "C against A, mean paired difference. Each setting changes one choice from the base: labels refitted on the "
           "S&P 500 price index; member models trained from 1937 or 1963; a rolling 30-year or frozen training window. "
           f"{INST}, {PATHS}, {WEALTH}, {COSTS} (results/robustness/battery/tables/stability.csv).")
    return save(fig, FIG_DIR / "07_wealth_fragility.png", pd.DataFrame(data), bottom=0.2)


def fig_regime_scores() -> Path:
    groups = (("Pagan–Sossounov\nbear phases", "bear_f1_analysis"), ("Lunde–Timmermann\nbear phases", "lt_bear_f1_analysis"),
              ("Our stress\nepisodes", "episodes_f1_analysis"))
    main = score_row(MAIN)
    if not np.allclose([main[c] for _, c in groups], [score_row(ENS, 5)[c] for _, c in groups]):
        raise AssertionError("gate: Consensus's F1 differs from the ensemble's at 5 of 5")
    series = [(f"Ensemble, {k} of 5", score_row(ENS, k), style.BLUES[k - 1]) for k in (1, 2, 3, 4)]
    series += [(f"{NAME[MAIN]}, 5 of 5", main, CAND_COLOUR[MAIN]), (NAME[C3], score_row(C3), CAND_COLOUR[C3]),
               (NAME[L20], score_row(L20), CAND_COLOUR[L20])]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(len(groups))
    width = 0.12
    data = []
    for dx, (label, row, colour) in zip(offsets(len(series), width), series):
        y = [float(row[col]) for _, col in groups]
        data += [{"series": label, "reference": g.replace("\n", " "), "f1": v} for (g, _), v in zip(groups, y)]
        bars = ax.bar(x + dx, y, width * 0.92, color=colour, label=label, edgecolor=style.RULE, lw=0.3)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in y], padding=2, fontsize=8)
    ax.set_xticks(x, [g for g, _ in groups])
    ax.set_ylabel("F1 score (1 = labels match the chronology exactly)")
    ax.set_ylim(0, 0.92)
    ax.set_xlabel("Reference chronology, 2000-10 to 2026-08")
    ax.legend(loc="upper left", ncols=4, fontsize=9)
    header(fig, "Regime accuracy by ensemble threshold, 2000–2026",
           "F1 of the monthly stressed label against two bear-market chronologies and our list of stress episodes, "
           "2000-10 to 2026-08 (out of sample). Ensemble of the returns-only jump models at λ 5, 10, 20, 35 and 50, "
           "stressed when at least 1 to 5 members are (5 of 5: Consensus); Consensus (λ 5, 20, 50) and λ20 alone for "
           f"comparison. {TRAIN_S}.")
    return save(fig, FIG_DIR / "08_regime_scores.png", pd.DataFrame(data))


LAYER_ALPHA = 0.25


def fig_consensus_regime(period: str) -> Path:
    split = analysis_split()
    spec = regime.load_spec(regime.SPECS_DIR / "jump_returns_only_d.yaml")
    start = pd.Period(spec.training_start, "M").start_time
    index = spx().loc[start:split] if period == "training" else spx().loc[split:]
    window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
    count = daily_count().loc[window]
    monthly = labels_of(MAIN).loc[window]
    n = len(model_variants.counted(MAIN))
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    for k in range(1, n + 1):
        _shade(axes[0], (count >= k).astype(int), "daily", colour=style.STRESS_LAYER, alpha=LAYER_ALPHA)
    axes[0].semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=1)
    axes[0].set_ylabel("S&P 500 total return (log)")
    regime_figure._mark_episodes(axes[0], regime.TRAINING_EPISODES if period == "training" else regime.ANALYSIS_EPISODES,
                                 index.index[0])
    for s, e in regime_figure.stressed_spans(monthly, "monthly"):
        axes[1].axvspan(s, e, color=style.STRESS_SHADE, lw=0, zorder=0)
    axes[1].fill_between(count.index, 0, count.to_numpy(), step="post", color=style.STRESS_LAYER, alpha=0.6, lw=0)
    axes[1].step(count.index, count.to_numpy(), where="post", color=style.STRESS_LINE, lw=0.5)
    axes[1].axhline(n - 0.5, color=style.RULE, lw=0.8, ls="--")
    axes[1].set_ylim(0, n + 0.3)
    axes[1].set_yticks(range(n + 1))
    axes[1].set_ylabel("Members stressed")
    axes[1].set_xlim(index.index[0], index.index[-1])
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=1, label="S&P 500 total return index"),
               *(Patch(color=style.STRESS_LAYER, alpha=1 - (1 - LAYER_ALPHA) ** k, lw=0,
                       label=f"{k} of {n} members stressed that day") for k in range(1, n + 1)),
               Line2D([], [], color=regime_figure.EPISODE_COLOUR, lw=3, label="Stress episode (our list)"),
               Patch(color=style.STRESS_SHADE, lw=0, label=f"Month de-risked: all {n} stressed at month end"),
               Line2D([], [], color=style.RULE, lw=0.8, ls="--", label=f"Threshold: all {n} stressed")]
    bottom_legend(fig, handles, ncols=4, fontsize=9)
    share = monthly.mean()
    label = "1970-01 to 2000-09 (training period, in sample)" if period == "training" else "2000-10 to 2026-08 (out of sample)"
    title = ("Consensus: members stressed, training period 1970–2000" if period == "training" else
             "Consensus: members stressed, out of sample 2000–2026")
    header(fig, title,
           f"S&P 500 total return (log scale), daily, {label}. Shading in proportion to the number of the five "
           f"returns-only jump models (λ 5, 10, 20, 35, 50) stressed each day; lower panel: that number, with the months "
           f"de-risked (all five stressed on the last trading day) shaded light blue: {share:.0%} of months. {TRAIN_S}.")
    data = pd.DataFrame({"members_stressed": count}).join(monthly.rename("month_label").resample("D").ffill(), how="left")
    stem = "09a_consensus_training.png" if period == "training" else "09b_consensus_analysis.png"
    return save(fig, FIG_DIR / stem, data.reset_index(), bottom=0.2)


def fig_candidates_side_by_side() -> Path:
    split = analysis_split()
    index = spx().loc[split:]
    first = pd.Timestamp("2000-10-01")
    last = index.index[-1].to_period("M").start_time
    labels = {c: labels_of(c).loc[first:last] for c in CANDIDATES if c != ENS}
    share = pd.read_csv(model_variants.labels_path(ENS), index_col="Date", parse_dates=True)["stressed_share"].loc[first:last]
    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(1 + len(CANDIDATES), 1, height_ratios=[3.2] + [0.42] * len(CANDIDATES), hspace=0.12)
    ax = fig.add_subplot(grid[0])
    ax.semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=1.1)
    ax.set_ylabel("S&P 500 total return (log)")
    ax.set_xlim(index.index[0], index.index[-1])
    ax.tick_params(labelbottom=False)
    regime_figure._mark_episodes(ax, regime.ANALYSIS_EPISODES, index.index[0])
    for row, name in enumerate(CANDIDATES):
        band = fig.add_subplot(grid[row + 1], sharex=ax)
        if name == ENS:
            for _, run in share.groupby((share != share.shift()).cumsum()):
                if run.iloc[0] > 0:
                    band.axvspan(run.index[0], run.index[-1] + pd.offsets.MonthEnd(0), color=CAND_COLOUR[name],
                                 alpha=0.9 * run.iloc[0], lw=0)
            note = f"mean stressed share {share.mean():.0%}"
        else:
            for s, e in regime_figure.stressed_spans(labels[name], "monthly"):
                band.axvspan(s, e, color=CAND_COLOUR[name], alpha=0.9, lw=0)
            note = f"stressed {labels[name].mean():.0%} of months"
        band.set_yticks([])
        band.set_ylabel(NAME[name], rotation=0, ha="right", va="center", fontsize=9.5)
        band.text(1.005, 0.5, note, transform=band.transAxes, fontsize=8.5, va="center", ha="left")
        for side in ("left", "right", "top"):
            band.spines[side].set_visible(False)
        if row < len(CANDIDATES) - 1:
            band.tick_params(labelbottom=False)
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=1.1, label="S&P 500 total return index"),
               Line2D([], [], color=regime_figure.EPISODE_COLOUR, lw=3, label="Stress episode (our list)"),
               *(Patch(color=CAND_COLOUR[c], alpha=0.9, lw=0, label=f"{NAME[c]}: month stressed") for c in (MAIN, C3, L20)),
               Patch(color=CAND_COLOUR[ENS], alpha=0.5, lw=0, label=f"{NAME[ENS]}: shading in proportion to its stressed share")]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.49, 0.0), fontsize=9)
    header(fig, "When each model de-risks, 2000–2026",
           "S&P 500 total return (log scale), daily, 2000-10 to 2026-08; below it, the months each model's signal is "
           "stressed (the label of the month's last trading day sets the next month's allocation). Scaled ensemble: "
           f"shading in proportion to its stressed share (in fifths). Returns-only jump models, {TRAIN}. {SAME_LABELS}")
    fig.subplots_adjust(top=0.94, left=0.16, right=0.86, bottom=0.17)
    data = pd.DataFrame({**{c: labels[c] for c in labels}, ENS: share}).rename_axis("Date").reset_index()
    return save(fig, FIG_DIR / "10_candidates_side_by_side.png", data, tight=False)


def timing_parts(name: str | None, private: bool) -> dict[str, float]:
    s = ("B2" if private else "B") if name is None else ("D2" if private else "D") if name == "D" else ("C2" if private else "C")
    if name == "D":
        t = read(R / "control" / "strategy_d" / "tables" / "timing_decomposition.csv")
        t = t[(t["strategy"] == s) & (t["tc_bp"] == NET_BP) & (t["metric"] == "terminal_wealth")]
    else:
        t = read(BATTERY / "timing.csv")
        t = t[(t["strategy"] == s) & (t["tc_bp"] == NET_BP) & (t["metric"] == "terminal_wealth")
              & (t["model"] == (MAIN if name is None else name))]
    out = t.set_index("component")["mean"]
    if not np.isclose(out["total"], out["exposure"] + out["timing"], rtol=1e-6):
        raise AssertionError(f"timing decomposition of {s} does not add up")
    return out.to_dict()


def fig_timing() -> Path:
    items = (("B\n(momentum)", None), *((MID[c], c) for c in CANDIDATES), ("D\n(volatility control)", "D"))
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    x = np.arange(len(items))
    data = []
    for ax, private in zip(axes, (False, True)):
        for i, (label, name) in enumerate(items):
            parts = timing_parts(name, private)
            data.append({"investor": "private" if private else "institutional", "strategy": label.replace("\n", " "),
                         **parts})
            for k, (part, colour) in enumerate((("exposure", EXPOSURE_COLOUR), ("timing", TIMING_COLOUR))):
                bar = ax.bar(i + (k - 0.5) * 0.36, parts[part], 0.34, color=colour, lw=0)
                ax.bar_label(bar, labels=[money(parts[part], digits=1)], fontsize=7.5, padding=2)
            ax.plot(i, parts["total"], marker="D", color=style.RULE, ls="none", ms=6, zorder=4)
        zero_line(ax, "A2 (benchmark)" if private else "A (benchmark)")
        ax.set_xticks(x, [label for label, _ in items], fontsize=8.5)
        ax.set_ylabel(("Strategy − A2" if private else "Strategy − A") + " terminal wealth, DKK m")
        millions(ax)
        ax.set_title("Private investor (±100pp band, free switching)" if private else "Sampension portfolio (±5pp band)",
                     loc="left")
    handles = [Patch(color=EXPOSURE_COLOUR, lw=0, label="Exposure: the same average tilt, held evenly (matched − benchmark)"),
               Patch(color=TIMING_COLOUR, lw=0, label="Timing: when the tilt is taken (strategy − matched)"),
               Line2D([], [], color=style.RULE, marker="D", ls="none", label="Total: strategy − benchmark")]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.5, 0.0))
    header(fig, "Wealth against A split into exposure and timing",
           "Mean paired difference in terminal wealth against A (A2), split into exposure (a constant tilt with the same "
           "average by age, C_matched − A) and timing (C − C_matched). "
           f"{PATHS}, {WEALTH}, {COSTS}.")
    return save(fig, FIG_DIR / "12_timing_decomposition.png", pd.DataFrame(data), bottom=0.17)


def band_curves() -> pd.DataFrame:
    widths = read(BATTERY / "band_widths.csv")
    widths = widths[widths["tc_bp"] == NET_BP]
    rows = []
    for series, strategy, name in (("B", "B", "all"), ("D", "D", "all"), *((c, "C", c) for c in CANDIDATES)):
        for metric in ("terminal_wealth", "max_drawdown"):
            t = widths[(widths["strategy"] == strategy) & (widths["variant"] == name) & (widths["metric"] == metric)]
            rows.append({"series": series, "metric": metric, "delta_max": 0.0, "mean": 0.0})
            rows += [{"series": series, "metric": metric, "delta_max": d, "mean": m}
                     for d, m in zip(t["delta_max"], t["mean"])]
    return pd.DataFrame(rows).sort_values(["series", "metric", "delta_max"])


def fig_band() -> Path:
    curves = band_curves()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for ax, (metric, ylabel) in zip(axes, (("terminal_wealth", "Difference against A in terminal wealth, DKK m"),
                                           ("max_drawdown", "Difference against A in max drawdown, pp\n(positive: shallower)"))):
        for series, colour, ls, marker, label in (("B", COLOUR["B"], *style.LINES["B"], "B (momentum)"),
                                                  ("D", COLOUR["D"], *style.LINES["D"], "D (volatility control)"),
                                                  *((c, CAND_COLOUR[c], *CAND_STYLE[c], NAME[c]) for c in CANDIDATES)):
            c = curves[(curves["series"] == series) & (curves["metric"] == metric)]
            ax.plot(c["delta_max"] * 100, c["mean"], color=colour, ls=ls, marker=marker, ms=5, label=label)
        ax.axvline(5, color=style.MUTED, lw=0.8, ls=":")
        zero_line(ax, "A (benchmark)", x=0.6, ha="center", va="top") if metric == "terminal_wealth" else \
            zero_line(ax, "A (benchmark)")
        ax.set_xlabel("Band width ±delta_max, pp")
        ax.set_ylabel(ylabel)
        (millions if metric == "terminal_wealth" else points)(ax)
    handles = axes[0].get_legend_handles_labels()[0] + [Line2D([], [], color=style.MUTED, lw=0.8, ls=":",
                                                               label="5pp band (the base)")]
    axes[0].legend(handles=handles, loc="upper left", fontsize=9)
    header(fig, "Band sensitivity: wealth and max drawdown against A by band width",
           f"Mean paired difference against A by band width (0 to 30pp; at 0 every strategy is A). Sampension portfolio, "
           f"{PATHS}, {WEALTH}, {COSTS}; the tilt capped where the band leaves the allowed weights.")
    return save(fig, FIG_DIR / "13_band_sensitivity.png", curves)


def retirement_rows() -> pd.DataFrame:
    t = read(R / "diagnostics" / "band_and_age" / "tables" / "retirement_timing.csv")
    return t[(t["tc_bp"] == NET_BP) & (t["metric"] == "worst_12m_drawdown_final20y")]


def fig_retirement() -> Path:
    t = retirement_rows()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    data = []
    for ax, private in zip(axes, (False, True)):
        ref = "A2" if private else "A"
        two = "2" if private else ""
        series = ((f"B{two} - {ref}", "all", COLOUR["B"], style.LINES["B"][1], "B (momentum)"),
                  (f"D{two} - {ref}", "all", COLOUR["D"], style.LINES["D"][1], "D (volatility control)"),
                  *((f"C{two} - {ref}", c, CAND_COLOUR[c], CAND_STYLE[c][1], NAME[c]) for c in CANDIDATES))
        bins = list(dict.fromkeys(t[t["comparison"] == series[0][0]]["years_to_retirement"]))
        x = np.arange(len(bins))
        for dx, (comparison, name, colour, marker, label) in zip(offsets(len(series), 0.12), series):
            rows = t[(t["comparison"] == comparison) & (t["variant"] == name)].drop_duplicates(
                ["years_to_retirement"]).set_index("years_to_retirement").loc[bins]
            data += [{"investor": "private" if private else "institutional", "series": label, "years": b,
                      "mean": m, "ci95_low": lo, "ci95_high": hi, "n_paths": n}
                     for b, m, lo, hi, n in zip(bins, rows["mean"], rows["ci95_low"], rows["ci95_high"], rows["n_paths"])]
            mean = rows["mean"].to_numpy()
            err = np.vstack([mean - rows["ci95_low"].to_numpy(), rows["ci95_high"].to_numpy() - mean])
            ax.errorbar(x + dx, mean, yerr=err, fmt=marker, ms=5.5, color=colour, capsize=2, lw=1, label=label)
        counts = rows["n_paths"].astype(int).to_numpy()
        ax.set_xticks(x, [f"{b} years\n(n = {n:,})" for b, n in zip(bins, counts)])
        ax.set_xlabel(f"Years to retirement at {ref}'s worst 12 months")
        ax.set_ylabel(f"Worst 12-month drawdown against {ref}, pp")
        points(ax)
        zero_line(ax, f"{ref} (benchmark)", va="top" if private else "bottom")
        ax.set_title("Sampension portfolio (±5pp band)" if not private else "Private investor (±100pp band, free switching)",
                     loc="left")
    handles = axes[0].get_legend_handles_labels()[0] + [
        Line2D([], [], color=style.RULE, lw=1, marker="|", ms=8, label="Bar: 95% interval of the mean")]
    bottom_legend(fig, handles, ncols=4, fontsize=9)
    header(fig, "Worst 12-month drawdown against the benchmark, by years to retirement",
           "Mean paired difference in the worst 12-month drawdown of the final 20 years (positive: shallower than the "
           "benchmark's), by years to retirement when the benchmark's worst 12 months end; bars: normal 95% interval of "
           f"the mean. {PATHS}, {COSTS}.")
    return save(fig, FIG_DIR / "14_retirement_timing.png", pd.DataFrame(data), bottom=0.25)


def fig_certainty_equivalent() -> Path:
    t = read(R / "diagnostics" / "utility" / "tables" / "differences.csv")
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    data = []
    for ax, (portfolio, title, ref) in zip(axes, (("institutional", "Sampension portfolio (±5pp band)", "B (momentum)"),
                                                  ("free", "Private investor (±100pp band, free switching)", "B2 (momentum)"))):
        for c in CANDIDATES:
            rows = t[(t["portfolio"] == portfolio) & t["variant"].isin(TAGS[c])].sort_values("gamma")
            data += [{"investor": portfolio, "model": c, "gamma": g, "ce_minus_b": v}
                     for g, v in zip(rows["gamma"], rows["ce_minus_b"])]
            ax.plot(rows["gamma"], rows["ce_minus_b"], color=CAND_COLOUR[c], ls=CAND_STYLE[c][0],
                    marker=CAND_STYLE[c][1], markevery=4, ms=6, label=NAME[c])
        zero_line(ax, ref)
        ax.set_xlabel("Relative risk aversion γ (CRRA)")
        ax.set_ylabel(f"Certainty equivalent minus {ref.split(' ')[0]}'s, DKK m")
        ax.set_xlim(1, 15)
        millions(ax)
        ax.set_title(title, loc="left")
    axes[0].legend(loc="lower right")
    header(fig, "Certainty equivalent against B, by risk aversion",
           "Certainty-equivalent terminal wealth under CRRA utility, minus B's (B2's), for γ from 1 to 15 in steps of 0.5. "
           f"{PATHS}, {WEALTH}, {COSTS}.")
    return save(fig, FIG_DIR / "16_certainty_equivalent.png", pd.DataFrame(data))


RISK_JOBS = (*((f"jump_lambda{lam}", None) for lam in LAMBDAS), (ENS, None), (C3, None), (MAIN, None), (L20, "p80"))
RISK_DATA = DATA_DIR / "wealth_risk_points.csv"


def _risk_job(job: tuple[str, str | None]) -> list[dict]:
    import contextlib

    from src import simulate_strategies, volatility_control
    from src.diagnostics import robustness_runs
    name, version = job
    with (volatility_control.threshold(version) if version else contextlib.nullcontext()), robustness_runs.setting(name):
        n = pd.read_parquet(simulate_strategies.output_paths()[0], columns=["path_id"])["path_id"].nunique()
        out = robustness_runs.all_pairs_tables(simulate_strategies.setup(n))
    keep = ("D", "D2") if version else ("A", "B", "C", "D", "A2", "B2", "C2", "D2") if name == L20 else ("C", "C2")
    rows = []
    for s in keep:
        t = out[(s, NET_BP)]
        w = np.sort(t["terminal_wealth"].to_numpy())
        tail = w[: int(round(0.05 * len(w)))]
        rows.append({"source": name, "version": version or "", "strategy": s, "n_paths": len(w),
                     "median_terminal_wealth": float(np.median(w)), "mean_max_drawdown": float(t["max_drawdown"].mean()),
                     "cvar5_terminal_wealth": float(tail.mean())})
    return rows


def risk_points(refresh: bool = False) -> pd.DataFrame:
    if RISK_DATA.exists() and not refresh:
        return pd.read_csv(RISK_DATA, comment="#", dtype={"version": str}).fillna({"version": ""})
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(model_variants.workers(3)) as pool:
        rows = [r for rs in pool.map(_risk_job, RISK_JOBS) for r in rs]
    table = pd.DataFrame(rows)
    for _, r in table.iterrows():
        if r["version"]:
            stored = read(model_variants.ROBUSTNESS_ROOT / "strategy_d_thresholds" / f"strategy_d_{r['version']}" / "tables" /
                          "costs.csv")
            stored = stored[(stored["strategy"] == r["strategy"]) & (stored["tc_bp"] == NET_BP)
                            & (stored["rebal_freq"] == "monthly")]
        else:
            stored = read(levels_all(r["source"]))
            stored = stored[(stored["strategy"] == r["strategy"]) & (stored["tc_bp"] == NET_BP)]
        if len(stored) != 1 or not np.isclose(stored["median_terminal_wealth"].iloc[0], r["median_terminal_wealth"], rtol=1e-9):
            raise AssertionError(f"gate: the replayed median of {r['source']} {r['version']} {r['strategy']} differs")
    utility = read(R / "diagnostics" / "utility" / "tables" / "utility.csv")
    for _, r in table[table["version"] == ""].iterrows():
        portfolio = "free" if r["strategy"].endswith("2") else "institutional"
        scope = r["source"] if r["strategy"].startswith("C") else "all"
        u = utility[(utility["portfolio"] == portfolio) & (utility["strategy"] == r["strategy"]) & (utility["variant"] == scope)]
        if len(u) == 1 and not np.isclose(u["cvar5"].iloc[0], r["cvar5_terminal_wealth"], rtol=1e-6):
            raise AssertionError(f"gate: CVaR 5% of {r['source']} {r['strategy']} differs from utility.csv")
    _checked(RISK_DATA)
    with open(RISK_DATA, "w", newline="", encoding="utf-8-sig") as f:
        f.write(f"# Per-path net terminal wealth and max drawdown replayed from the stored runs (phase_r.all_pairs_tables, "
                f"gates: the gross metrics reproduce the stored runs; medians equal levels_all.csv; CVaR equals "
                f"utility.csv), net of {NET_BP}bp; CVaR 5%: mean terminal wealth of the worst 5% of paths\n")
        table.to_csv(f, index=False, float_format="%.10g")
    print(RISK_DATA.relative_to(ROOT).as_posix())
    return table


def risk_series(points: pd.DataFrame, private: bool) -> list[dict]:
    two = "2" if private else ""

    def get(source, strategy, version=""):
        r = points[(points["source"] == source) & (points["strategy"] == strategy) & (points["version"] == version)]
        return r.iloc[0]
    out = [{"label": f"A{two} (benchmark)", "row": get(L20, f"A{two}"), "colour": COLOUR["A"], "marker": "s", "size": 70},
           {"label": f"B{two} (momentum)", "row": get(L20, f"B{two}"), "colour": COLOUR["B"], "marker": "^", "size": 70},
           {"label": f"D{two} (volatility, median)", "row": get(L20, f"D{two}"), "colour": COLOUR["D"], "marker": "D", "size": 60},
           {"label": f"D{two} (volatility, 80th percentile)", "row": get(L20, f"D{two}", "p80"), "colour": COLOUR["D"],
            "marker": "d", "size": 70}]
    out += [{"label": f"λ{lam}", "row": get(f"jump_lambda{lam}", f"C{two}"), "colour": style.INDEX_LINE, "marker": "o",
             "size": 30, "lambda": lam} for lam in LAMBDAS]
    out += [{"label": NAME[c], "row": get(c, f"C{two}"), "colour": CAND_COLOUR[c], "marker": CAND_STYLE[c][1],
             "size": 90} for c in (ENS, C3)]
    out.append({"label": NAME[MAIN], "row": get(MAIN, f"C{two}"), "colour": CAND_COLOUR[MAIN], "marker": "*",
                "size": 300, "main": True})
    return out


def fig_wealth_risk(private: bool) -> Path:
    points = risk_points()
    series = risk_series(points, private)
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, (col, xlabel) in zip(axes, (("mean_max_drawdown", "Mean max drawdown, % (deeper to the right)"),
                                        ("cvar5_terminal_wealth", "CVaR 5% of terminal wealth, DKK m (more to the right)"))):
        xs = lambda r: -r[col] * 100 if col == "mean_max_drawdown" else r[col] / 1e6
        lams = [s for s in series if "lambda" in s]
        ax.plot([xs(s["row"]) for s in lams], [s["row"]["median_terminal_wealth"] for s in lams], color=style.INDEX_LINE,
                lw=1.0, zorder=2)
        for s in series:
            ax.scatter(xs(s["row"]), s["row"]["median_terminal_wealth"], s=s["size"], marker=s["marker"],
                       color=s["colour"], edgecolor=style.RULE if s.get("main") else "none", lw=0.8, zorder=4,
                       label=None if "lambda" in s else s["label"])
            if "lambda" in s:
                ax.annotate(s["label"], (xs(s["row"]), s["row"]["median_terminal_wealth"]), textcoords="offset points",
                            xytext=(4, 4), fontsize=8)
        ax.set_xlabel(xlabel)
        millions_level(ax)
        ax.grid(True, lw=0.5)
    axes[0].set_ylabel("Median terminal wealth, DKK m (2024 DKK)")
    handles = [Line2D([], [], color=style.INDEX_LINE, marker="o", ms=5, lw=1.0, label="Jump model, λ 5 to 50 (in λ order)")]
    handles += [Line2D([], [], ls="none", marker=s["marker"], color=s["colour"], ms=8 if not s.get("main") else 13,
                       mec=style.RULE if s.get("main") else s["colour"], label=s["label"])
                for s in series if "lambda" not in s]
    bottom_legend(fig, handles, ncols=5, fontsize=9)
    who = PRIV if private else INST
    header(fig, f"Wealth against risk: {'the private investor' if private else 'the Sampension portfolio'}",
           f"Median terminal wealth against the mean max drawdown (left) and the CVaR 5% of terminal wealth (right, the "
           f"mean of the worst 5% of paths), one point per strategy: {'A2, B2, D2 at the median and at the 80th percentile, C2' if private else 'A, B, D at the median and at the 80th percentile, C'} "
           f"of the returns-only jump model at λ 5, 10, 20, 35, 50 (joined in λ order), the Scaled ensemble, Consensus "
           f"(λ 5, 20, 50) and Consensus (star). {who[0].upper() + who[1:]}, {PATHS}, {WEALTH}, {COSTS}. Per-path net "
           "wealth replayed from the stored runs (the gross metrics reproduce them).")
    data = pd.DataFrame([{"label": s["label"], **{k: s["row"][k] for k in ("source", "version", "strategy",
                                                                            "median_terminal_wealth", "mean_max_drawdown",
                                                                            "cvar5_terminal_wealth")}} for s in series])
    stem = "20b_wealth_risk_private.png" if private else "20a_wealth_risk_sampension.png"
    return save(fig, FIG_DIR / stem, data, bottom=0.25)


def fig_lambda_tradeoff() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True)
    data = []
    short = {MAIN: NAME[MAIN], C3: NAME[C3], ENS: NAME[ENS]}
    for col, investor in enumerate(("institutional", "private")):
        rows, refs = lambda_pairs(investor), reference_pairs(investor)
        data += [rows.assign(kind="lambda"), refs.assign(kind="reference")]
        s, ref = ("C2", "A2") if investor == "private" else ("C", "A")
        for row, (metric, unit) in enumerate((("wealth_mean", "m"), ("max_drawdown_mean", "pp"))):
            ax = axes[row, col]
            fmt = (lambda v: f"{v / 1e6:+.2f}m".replace("-", "−")) if unit == "m" else (
                lambda v: f"{v * 100:+.2f}pp".replace("-", "−"))
            values = list(rows[metric]) + list(refs[metric])
            lo, hi = min(values), max(values)
            pad = (hi - lo) * 0.25 or abs(hi) * 0.05
            ax.set_ylim(lo - pad, hi + pad * 1.6)
            for _, r in refs.iterrows():
                ax.axhline(r[metric], color=CAND_COLOUR[r["variant"]], ls=":" if unit == "pp" else "-", lw=1.2,
                           zorder=2)

            span = np.diff(ax.get_ylim())[0]
            placed = []
            for _, r in refs.sort_values(metric).iterrows():
                y = r[metric]
                while any(abs(y - q) < 0.06 * span for q in placed):
                    y += 0.06 * span
                placed.append(y)
                ax.text(1.005, y, f"{short[r['variant']]} {fmt(r[metric])}", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=8, color=CAND_COLOUR[r["variant"]])
            colour, marker, ls = ((style.INDEX_LINE, "o", "-") if unit == "m" else
                                  (style.COLOURS["dark_sand"], "s", "--"))
            ax.plot(rows["lambda"], rows[metric], color=colour, marker=marker, ms=6, lw=1.6, ls=ls, zorder=4)
            for _, r in rows.iterrows():
                ax.annotate(fmt(r[metric]), (r["lambda"], r[metric]), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8, color=colour, zorder=5)
            if unit == "m":
                millions(ax)
            else:
                points(ax)
            ax.set_ylabel(f"{s} − {ref} terminal wealth, DKK m" if unit == "m" else
                          f"{s} − {ref} max drawdown, pp\n(positive: shallower)")
            if row == 0:
                ax.set_title("Sampension portfolio (±5pp band)" if investor == "institutional" else
                             "Private investor (±100pp band, free switching)", loc="left")
            if row == 1:
                ax.set_xticks(list(LAMBDAS), [str(lam) for lam in LAMBDAS])
                ax.set_xlabel("Jump penalty λ (returns-only jump model)")
    handles = [Line2D([], [], color=style.INDEX_LINE, marker="o", lw=1.6, label="λ model: wealth against A (A2)"),
               Line2D([], [], color=style.COLOURS["dark_sand"], marker="s", ls="--", lw=1.6,
                      label="λ model: max drawdown protection")]
    handles += [Line2D([], [], color=CAND_COLOUR[c], lw=1.2, label=f"{NAME[c]}: wealth (solid), drawdown (dotted)")
                for c in (MAIN, C3, ENS)]
    bottom_legend(fig, handles, ncols=3, fontsize=9)
    header(fig, "The λ trade-off: wealth and drawdown protection against A by jump penalty",
           "Mean paired difference against A (A2) of the returns-only jump model at fixed λ (C, C2; binary tilt): terminal "
           "wealth (top) and max drawdown protection (bottom; positive: shallower than A's), each panel on its own scale, "
           "every value labelled. Horizontal lines: Consensus, Consensus (λ 5, 20, 50) and the Scaled "
           "ensemble. In the "
           "Sampension portfolio every model gives about +1.8pp of drawdown protection (the ±5pp band limits it), so "
           f"the models differ in wealth; for the private investor in both. {INST} and {PRIV}, {PATHS}, {WEALTH}, "
           f"{COSTS}; {TRAIN}.")
    return save(fig, FIG_DIR / "21_lambda_tradeoff.png", pd.concat(data, ignore_index=True), bottom=0.14, right=0.83)


FIGURES = {"03": fig_validation, "04": fig_hmm_vs_jump, "05": fig_lambda_grid, "07": fig_wealth_fragility,
           "08": fig_regime_scores, "09a": lambda: fig_consensus_regime("training"),
           "09b": lambda: fig_consensus_regime("analysis"), "10": fig_candidates_side_by_side, "12": fig_timing,
           "13": fig_band, "14": fig_retirement, "16": fig_certainty_equivalent,
           "20a": lambda: fig_wealth_risk(False), "20b": lambda: fig_wealth_risk(True), "21": fig_lambda_tradeoff}


def table_png(parts: list[tuple[str | None, pd.DataFrame]], title: str, subtitle: str, path: Path,
              first_width: float = 2.6, groups: list[tuple[str, int]] | None = None, widths: list[float] | None = None,
              row_h: float = 0.33, left: tuple[int, ...] = (), bold: pd.DataFrame | None = None,
              headers: tuple[int, ...] = (), highlight: tuple[int, ...] = (), footnote: str | None = None, **_) -> Path:
    CAPTIONS[f"tables/{path.name}"] = (title, subtitle)
    W, margin = 12.0, 0.15
    title_h = 0.12
    parts, row_hs = _wrapped(parts, W - 2 * margin, first_width, widths, row_h)
    heights = []
    for i, (part_title, df) in enumerate(parts):
        lines = max(str(c).count("\n") + 1 for c in df.columns)
        h_h = row_h * (0.6 + 0.45 * lines) + (row_h if groups and i == 0 else 0)
        heights.append((0.38 if part_title else 0) + h_h + row_hs[i] * len(df) + 0.25)
    H = title_h + sum(heights) + 0.1 + (0.12 + 0.17 * (footnote.count("\n") + 1) if footnote else 0)
    fig = plt.figure(figsize=(W, H))
    fy = lambda y: 1 - y / H
    fx = lambda x: x / W
    y = title_h
    width = W - 2 * margin
    header_h = row_h
    for i, (part_title, df) in enumerate(parts):
        row_h = row_hs[i]
        if part_title:
            fig.text(fx(margin), fy(y + 0.05), part_title, fontsize=10.5, fontweight="bold", va="top")
            y += 0.38
        n_cols = len(df.columns)
        if widths and i == 0:
            ws = list(widths)
            xs = [margin + width - sum(widths) + sum(ws[:k]) for k in range(n_cols)]
        else:
            col_w = (width - first_width) / max(n_cols, 1)
            ws, xs = [col_w] * n_cols, [margin + first_width + k * col_w for k in range(n_cols)]
        if groups and i == 0:
            k = 0
            for label, n in groups:
                x0, x1 = xs[k], xs[k] + (sum(ws[k:k + n]) if widths else n * ws[k])
                if label:
                    fig.text(fx((x0 + x1) / 2), fy(y + header_h / 2), label, fontsize=10, fontweight="bold",
                             ha="center", va="center")
                    fig.add_artist(Line2D([fx(x0 + 0.08), fx(x1 - 0.08)], [fy(y + header_h * 0.95)] * 2,
                                          color=style.RULE, lw=0.6))
                k += n
            y += header_h
        lines = max(str(c).count("\n") + 1 for c in df.columns)
        h_h = header_h * (0.6 + 0.45 * lines)
        for k, c in enumerate(df.columns):
            at_left = i == 0 and k in left
            fig.text(fx(xs[k] + (0.06 if at_left else ws[k] / 2)), fy(y + h_h / 2), str(c), fontsize=9.2,
                     fontweight="bold", ha="left" if at_left else "center", va="center", linespacing=1.15)
        fig.text(fx(margin), fy(y + h_h / 2), df.index.name or "", fontsize=9.2, fontweight="bold", va="center")
        y += h_h
        fig.add_artist(Line2D([fx(margin), fx(margin + width)], [fy(y)] * 2, color=style.RULE, lw=0.9))
        styled = i == 0 and bool(headers or highlight)
        for r, (label, row) in enumerate(df.iterrows()):
            if styled:
                band = style.TABLE_GROUP if r in headers else style.TABLE_HIGHLIGHT if r in highlight else None
            else:
                band = style.TABLE_STRIPE if r % 2 == 1 else None
            if band:
                fig.add_artist(plt.Rectangle((fx(margin), fy(y + row_h)), width / W, row_h / H, color=band, lw=0,
                                             zorder=0))
            if styled and r in headers:
                fig.text(fx(margin + 0.02), fy(y + row_h / 2), str(label), fontsize=9.2, fontweight="bold",
                         color=style.TEXT, va="center")
                y += row_h
                continue
            two = lambda s: {"linespacing": 1.15} if "\n" in s else {}
            strong = {"fontweight": "bold"} if styled and r in highlight else {}
            fig.text(fx(margin + (0.17 if styled else 0.02)), fy(y + row_h / 2), str(label), fontsize=9.5, va="center",
                     **two(str(label)), **strong)
            for k, v in enumerate(row):
                at_left = i == 0 and k in left
                heavy = strong or ({"fontweight": "bold"} if bold is not None and i == 0 and bool(bold.iloc[r, k]) else {})
                fig.text(fx(xs[k] + (0.06 if at_left else ws[k] / 2)), fy(y + row_h / 2), str(v), fontsize=9.5,
                         ha="left" if at_left else "center", va="center", **two(str(v)), **heavy)
            y += row_h
        fig.add_artist(Line2D([fx(margin), fx(margin + width)], [fy(y)] * 2, color=style.RULE, lw=0.6))
        y += 0.25
    if footnote:
        fig.text(fx(margin), fy(y - 0.05), footnote, fontsize=8.5, va="top")
    fig.savefig(_checked(path), dpi=DPI)
    plt.close(fig)
    print(path.relative_to(ROOT).as_posix())
    return path


CHAR_W = 0.083
SHARE = re.compile(r" \(\d+%\)$")


def _wrapped(parts, width: float, first_width: float, widths, row_h: float):
    out, heights = [], []
    for i, (part_title, df) in enumerate(parts):
        n = len(df.columns)
        ws = list(widths) if widths and i == 0 else [(width - first_width) / max(n, 1)] * n
        d = df.copy()
        split = False
        for k, c in enumerate(d.columns):
            def fit(v, w=ws[k]):
                nonlocal split
                if isinstance(v, str) and "\n" not in v and SHARE.search(v) and len(v) * CHAR_W > w * 0.96:
                    split = True
                    return v.replace(" (", "\n(", 1)
                return v
            d[c] = d[c].map(fit)
        out.append((part_title, d))
        heights.append(max(row_h, 0.52) if split else row_h)
    return out, heights


def write_csv(frames: list[tuple[str | None, pd.DataFrame]], title: str, subtitle: str, path: Path) -> Path:
    out = []
    for part, df in frames:
        d = df.reset_index()
        if len(frames) > 1:
            d.insert(0, "part", part)
        out.append(d)
    table = pd.concat(out, ignore_index=True)
    table.columns = [str(c).replace("\n", " ") for c in table.columns]
    table = table.map(lambda v: v.replace("\n", " ") if isinstance(v, str) else v)
    with open(_checked(path), "w", newline="", encoding="utf-8-sig") as f:
        f.write(f"# {title}\n# {subtitle}\n")
        table.to_csv(f, index=False)
    print(path.relative_to(ROOT).as_posix())
    return path


def emit(stem: str, parts: list[tuple[str | None, pd.DataFrame]], title: str, subtitle: str, **kw) -> list[Path]:
    csv_parts = parts
    if kw.get("groups"):
        labels = [g for g, n in kw["groups"] for _ in range(n)]
        first = parts[0][1].copy()
        first.columns = [f"{g}: {c}" if g else c for g, c in zip(labels, first.columns)]
        csv_parts = [(parts[0][0], first), *parts[1:]]
    return [table_png(parts, title, subtitle, TAB_DIR / f"{stem}.png", **kw),
            write_csv(csv_parts, title, subtitle, TAB_DIR / f"{stem}.csv")]


def tab_validation() -> list[Path]:
    cases = validation_cases()
    num = lambda v: f"{v:.1f}%".replace("-", "−")
    diff = lambda v: f"{v:+.1f}pp".replace("-", "−")
    rows = {f"{y}{' Jan–Aug' if p == 'ytd_jan_aug' else ''}, age {a}": [num(r), num(m), diff(d1), diff(d2), num(ms), diff(d3)]
            for y, p, a, r, m, d1, d2, ms, d3 in cases[["year", "period", "age", "reported", "a_100", "diff_100",
                                                        "diff_75", "a_smoothed", "diff_smoothed"]].itertuples(index=False)}
    rows["Mean absolute difference"] = ["", "", *(f"{cases[c].abs().mean():.1f}pp" for c in ("diff_100", "diff_75")), "",
                                        f"{cases['diff_smoothed'].abs().mean():.1f}pp"]
    df = pd.DataFrame(rows).T
    df.columns = ["Sampension\nreported", "A, 100%\nhedge", "A − reported,\n100% hedge", "A − reported,\n75% hedge",
                  "A, 100% hedge,\nalts smoothed", "A − reported,\nalts smoothed"]
    return emit("03_validation", [(None, df.rename_axis("Year, age"))],
                "Benchmark validation: Strategy A against Sampension's reported returns, 2021–2026",
                "Annual return of Strategy A (model glide path, monthly rebalancing) over each reported period and "
                "Sampension's reported generation-pool return (3 i 1 Livspension), by year and age; A − reported at 100% "
                "and 75% (the model) hedging of global and emerging-market equity, and at 100% with the listed "
                f"alternatives smoothed (trailing 12-month average). {VALIDATION_NOTE}", first_width=2.6)


def label_change(name: str) -> float:
    if name == model_variants.MACRO_CONSENSUS:
        window = slice(pd.Timestamp("2000-09-01"), pd.Timestamp("2026-07-01"))
        a = labels_of(model_variants.MACRO_CONSENSUS).loc[window]
        b = labels_of(f"{model_variants.MACRO_CONSENSUS}_training1963").loc[window]
        if len(a) != 311 or not a.index.equals(b.index):
            raise ValueError("macro Consensus labels do not cover 2000-09 to 2026-07")
        return float((a != b).mean())
    t = read(R / "diagnostics" / "training_start" / "tables" / "label_changes.csv").set_index("variant")
    return float(t.loc[name, "changed_2000_2026"])


def tab_regime_grid() -> list[Path]:
    rows = [("HMM, returns", score_row("hmm_returns"), label_change("hmm_returns")),
            ("HMM, macro", score_row("hmm_macro"), label_change("hmm_macro")),
            ("Jump λ20, returns", score_row(L20), label_change(L20)),
            ("Jump λ20, macro", score_row("jump_macro_lambda20"), label_change("jump_macro_lambda20")),
            ("Consensus (returns)", score_row(MAIN), label_change(MAIN)),
            ("Consensus (returns, λ 5, 20, 50 all stressed)", score_row(C3), label_change(C3)),
            ("Macro Consensus (macro)", score_row(MCONS), label_change(MCONS)),
            ("Macro Consensus (macro, λ 5, 20, 50 all stressed)", score_row(model_variants.MACRO_ENSEMBLE, 3),
             label_change(model_variants.MACRO_CONSENSUS))]
    df = pd.DataFrame({"F1, Pagan–\nSossounov": [f"{r['bear_f1_analysis']:.2f}" for _, r, _ in rows],
                       "F1, Lunde–\nTimmermann": [f"{r['lt_bear_f1_analysis']:.2f}" for _, r, _ in rows],
                       "F1, stress\nepisodes": [f"{r['episodes_f1_analysis']:.2f}" for _, r, _ in rows],
                       "Labels changed,\n1963 vs 1970 start": [pct(c) for _, _, c in rows]},
                      index=pd.Index([n for n, _, _ in rows], name="Model (features)"))
    return emit("04_regime_grid", [(None, df)], "Regime accuracy and stability by model and features",
                "F1 of the monthly stressed label against two bear-market chronologies and our stress episodes, "
                "2000-10 to 2026-08 (higher is better). Stability: share of the monthly labels 2000-09 to 2026-07 that "
                "change when the models are trained from 1963 instead of 1970 (lower is better). Jump models at λ 20; "
                "the Consensus labels stressed when all their members are. Trained to 2000-09, refitted annually.",
                first_width=4.4)


def tab_shu() -> list[Path]:
    rep = read(R / "variants" / "shu" / "diagnostics" / "replication.csv").set_index("metric")
    label = {"ann_return": ("Annual return (geometric)", "pct"), "ann_vol": ("Annual volatility", "pct"),
             "sharpe": ("Sharpe ratio", "{:.2f}"), "max_drawdown": ("Max drawdown", "pct"),
             "regime_shifts": ("Regime shifts", "{:.0f}"), "bear_share": ("Share of time bearish", "pct")}
    fmt = lambda v, f: "" if pd.isna(v) else (pct(v) if f == "pct" else f.format(v))
    published_bh = pd.Series(shu_monthly_lambda.PUBLISHED_BUY_AND_HOLD, dtype=float)
    a = pd.DataFrame({"Buy and hold,\nours": [fmt(rep.loc[m, "buy_and_hold"], f) for m, (_, f) in label.items()],
                      "Buy and hold,\npublished": [fmt(published_bh.get(m, np.nan), f) for m, (_, f) in label.items()],
                      "Strategy,\nours": [fmt(rep.loc[m, "ours"], f) for m, (_, f) in label.items()],
                      "Strategy,\npublished": [fmt(rep.loc[m, "published"], f) for m, (_, f) in label.items()]},
                     index=pd.Index([n for n, _ in label.values()], name="1990–2023, S&P 500"))
    windows = read(R / "robustness" / "shu_validation_window" / "tables" / "validation_window.csv").set_index("variant")
    rows = []
    for name, label_ in (("shu_val3", "3 years"), ("shu_val5", "5 years"), ("shu", "8 years (Shu et al.)"),
                         ("shu_val12", "12 years"), ("shu_1se", "8 years, one-SE rule")):
        rows.append((label_, f"{windows.loc[name, 'mean_spell_months']:.1f}",
                     money(*paired(pairs_all(name), "C - A", "terminal_wealth")),
                     money(*paired(pairs_all(name), "C2 - A2", "terminal_wealth"))))
    b = pd.DataFrame([r[1:] for r in rows], columns=["Mean spell,\nmonths", "C − A wealth", "C2 − A2 wealth"],
                     index=pd.Index([r[0] for r in rows], name="Validation window"))
    return emit("06_shu", [("Replication of Shu, Yu and Mulvey (2024): buy and hold and the jump-model strategy, "
                            "ours against published", a),
                           ("Validation window: λ chosen on 3 to 12 years of validation Sharpe ratios", b)],
                "Shu, Yu and Mulvey (2024): replication and validation-window sensitivity",
                "Top: S&P 500, 1990–2023, buy and hold and the daily 0/1 jump-model strategy (λ chosen monthly, one "
                "trading day of delay, 10bp per one-way trade), ours against the published figures (Shu, Yu and Mulvey "
                "2024, Table 4). Buy and hold matches the published figures, so the data and the backtest are the "
                "same; the strategy differs because our features produce more regime shifts. "
                f"Bottom: mean paired difference against A (A2), {SHARE_NOTE}; {INST} ({PRIV} for C2 − A2), {PATHS}, "
                f"{WEALTH}, {COSTS}, on the final base (current design); the one-SE rule takes the largest λ within one "
                "standard error of the best.")


def _pair_cells(path_or_frame, comparisons, metrics=("terminal_wealth", "max_drawdown", "worst_12m_drawdown_final20y"),
                **match) -> list[str]:
    cells = []
    for comparison in comparisons:
        for metric in metrics:
            mean, share = paired(path_or_frame, comparison, metric, **match)
            cells.append(money(mean, share) if metric == "terminal_wealth" else pp(mean, share))
    return cells


def tab_institutional() -> list[Path]:
    cols = [m for _ in range(3) for m in ("Wealth", "Max DD", "Worst 12m")]
    rows = {NAME[c]: _pair_cells(pairs_all(c), ("C - A", "C - B", "C - D")) for c in CANDIDATES}
    rows["Consensus, annual rebalancing (all)"] = _pair_cells(BATTERY / "annual.csv", ("C - A", "C - B", "C - D"),
                                                              model=MAIN, rebal_freq="annual")
    a = pd.DataFrame(rows).T
    a.columns = cols
    a = a.rename_axis("Model")
    levels = {}
    for label, name, strategy in (("A (benchmark)", MAIN, "A"), ("B (momentum)", MAIN, "B"),
                                  *((f"C, {NAME[c]}", c, "C") for c in CANDIDATES), ("D (volatility control)", MAIN, "D")):
        t = read(levels_all(name))
        r = t[(t["strategy"] == strategy) & (t["tc_bp"] == NET_BP)].iloc[0]
        levels[label] = [level_money(r["median_terminal_wealth"]), level_money(r["p5_terminal_wealth"]),
                         pct(r["mean_max_drawdown"]), pct(r["mean_worst_12m_drawdown_final20y"]), f"{r['mean_sharpe']:.3f}"]
    b = pd.DataFrame(levels, index=["Median\nwealth", "5th percentile\nwealth", "Mean max\ndrawdown",
                                    "Mean worst 12m\n(final 20 years)", "Mean\nSharpe"]).T.rename_axis("Strategy")
    return emit("11_institutional", [("Paired differences (positive drawdown difference: shallower)", a),
                                     ("Absolute levels", b)],
                "Sampension portfolio: the models against A, B and D, and absolute levels",
                f"Mean paired difference, {SHARE_NOTE}; drawdowns in percentage points. {INST}, monthly rebalancing unless "
                f"stated (annual: A, B, C, D all rebalanced every 12 months), {PATHS}, {WEALTH}, {COSTS}. Worst 12m: the "
                f"worst 12-month drawdown of the final 20 years. {SAME_LABELS}",
                groups=[("C − A", 3), ("C − B", 3), ("C − D", 3)])


def private_late(name: str, band: str) -> tuple[float, float]:
    if band == "free":
        return paired(R / "diagnostics" / "band_and_age" / "tables" / "retirement_timing.csv", "C2 - A2",
                      "worst_12m_drawdown_final20y", variant=name, years_to_retirement="0-5")
    t = R / "sensitivity" / "private_investor_proportional_band" / "tables" / "retirement_timing.csv"
    return paired(t, "C2 - A2", "worst_12m_drawdown_final20y", variant=name, years_to_retirement="0-5", band="proportional")


def tab_private() -> list[Path]:
    utility = read(R / "diagnostics" / "utility" / "tables" / "utility.csv")
    prop = read(BATTERY / "proportional_band.csv")
    prop = prop[prop["band"] == "proportional"]
    cols = ["Wealth", "Max DD", "Worst 12m", "Worst 12m,\nfinal 5 years", "C2 − B2\nwealth", "C2 − D2\nwealth"]
    rows = {}
    for band, label in (("free", "free switching"), ("proportional", "proportional band")):
        for c in CANDIDATES:
            source, match = (pairs_all(c), {}) if band == "free" else (prop, {"variant": c})
            cells = _pair_cells(source, ("C2 - A2",), **match)
            cells += [money(*paired(source, "C2 - B2", "terminal_wealth", **match)),
                      money(*paired(source, "C2 - D2", "terminal_wealth", **match))]
            rows[f"{NAME[c]}, {label}"] = cells[:3] + [pp(*private_late(c, band))] + cells[3:]
    a = pd.DataFrame(rows).T
    a.columns = cols
    a = a.rename_axis("Model, band")
    levels = {}
    for label, strategy, names in (("A2 (benchmark)", "A2", ("all",)), ("B2 (momentum)", "B2", ("all",)),
                                   *((f"C2, {NAME[c]}", "C2", TAGS[c]) for c in CANDIDATES),
                                   ("D2 (volatility control)", "D2", ("all",))):
        cells = []
        for band in ("free", "proportional"):
            r = utility[(utility["portfolio"] == band) & (utility["strategy"] == strategy) & utility["variant"].isin(names)].iloc[0]
            cells += [level_money(r["median_wealth"]), pct(r["p_shortfall"], 0)]
        levels[label] = cells
    b = pd.DataFrame(levels, index=["Median wealth,\nfree", "P(shortfall),\nfree", "Median wealth,\nproportional",
                                    "P(shortfall),\nproportional"]).T.rename_axis("Strategy")
    return emit("15_private", [("Paired differences (positive drawdown difference: shallower)", a), ("Absolute levels", b)],
                "Private investor: the models against A2, B2 and D2, and absolute levels",
                f"Mean paired difference, {SHARE_NOTE}. Private investor in MSCI World and world government bonds, both "
                "unhedged in DKK: equity E2(a) + f × 100pp (free switching) or E2(a) + f × E2(a) (proportional band), "
                f"capped to [0, 1]. Final 5 years: paths whose A2 worst 12 months end 0–5 years before 67. P(shortfall): "
                f"wealth below A2's median. {PATHS}, {WEALTH}, {COSTS}.", groups=[("C2 − A2", 4), ("Against B2 and D2", 2)],
                first_width=3.4)


def tab_utility() -> list[Path]:
    utility = read(R / "diagnostics" / "utility" / "tables" / "utility.csv")
    parts = []
    for portfolio, title, refs in (("institutional", f"{INST[0].upper()}{INST[1:]}", ("A", "B", "D")),
                                   ("free", f"{PRIV[0].upper()}{PRIV[1:]}", ("A2", "B2", "D2"))):
        t = utility[utility["portfolio"] == portfolio]
        rows = {}
        names = {"A": "A (benchmark)", "B": "B (momentum)", "D": "D (volatility control)"}
        for s in refs:
            rows[names[s[0]].replace(s[0], s, 1)] = t[t["strategy"] == s].iloc[0]
        for c in CANDIDATES:
            rows[f"{'C2' if portfolio == 'free' else 'C'}, {NAME[c]}"] = t[t["variant"].isin(TAGS[c])].iloc[0]
        df = pd.DataFrame({k: [level_money(r["ce_gamma2"]), level_money(r["ce_gamma5"]), level_money(r["ce_gamma10"]),
                               level_money(r["cvar5"]), pct(r["p_shortfall"], 1)] for k, r in rows.items()},
                          index=["CE, γ = 2", "CE, γ = 5", "CE, γ = 10", "CVaR 5%",
                                 f"P(below {refs[0]}'s\nmedian)"]).T
        parts.append((title, df.rename_axis("Strategy")))
    return emit("16_utility", parts, "Utility: certainty equivalents, tail wealth and shortfall",
                "CRRA certainty-equivalent terminal wealth (CE) at relative risk aversion γ = 2, 5 and 10; CVaR 5%: mean "
                "terminal wealth of the worst 5% of paths; P(below A's median): share of paths whose terminal wealth is "
                f"below A's (A2's) median. {PATHS}, {WEALTH}, {COSTS}.", first_width=3.4)


ROBUSTNESS = (("Base (1970, total return, expanding, 36m blocks)", "stability", "base"),
              ("Labels on the S&P 500 price index", "stability", "price"),
              ("Training from 1937", "stability", "training_1937"), ("Training from 1963", "stability", "training_1963"),
              ("Rolling 30-year window", "stability", "rolling30y"), ("Frozen model (no refits)", "stability", "frozen"),
              ("Bootstrap blocks of 12 months", "stability", "block12"), ("Bootstrap blocks of 24 months", "stability", "block24"),
              ("Bootstrap blocks of 60 months", "stability", "block60"), ("Second bootstrap seed", "stability", "seed2"),
              ("Risk-bucket tilt (a)", "risk", "risk_a"), ("Risk-bucket tilt (b)", "risk", "risk_b"),
              ("Split 30/70", "settings", "split 30/70"), ("Split 70/30", "settings", "split 70/30"),
              ("Currency hedge 100%", "settings", "hedge 100%"), ("Alternatives smoothed", "settings", "alternatives smoothed"),
              ("Annual rebalancing", "annual", None), ("Costs 20bp", "costs", results_tables.SENSITIVITY_BP))


def robustness_value(name: str, kind: str, key, comparison: str, metric: str) -> tuple[float, float] | None:
    if kind == "stability":
        return stability(name, key, comparison, metric)
    if kind == "risk":
        return None if comparison.startswith("C2") else stability(name, key, comparison, metric)
    if kind == "settings":
        return None if comparison.startswith("C2") else paired(BATTERY / "settings.csv", comparison, metric,
                                                               variant=name, setting=key)
    if kind == "annual":
        return paired(BATTERY / "annual.csv", comparison, metric, model=name, rebal_freq="annual")
    if kind == "costs":
        return paired(pairs_all(name), comparison, metric, tc=key)
    raise ValueError(kind)


def tab_robustness() -> list[Path]:
    cols = [h for _ in CANDIDATES for h in ("C − A\nwealth", "C − A\nmax DD", "C2 − A2\nwealth")]
    rows = {}
    for label, kind, key in ROBUSTNESS:
        cells = []
        for c in CANDIDATES:
            for comparison, metric in (("C - A", "terminal_wealth"), ("C - A", "max_drawdown"), ("C2 - A2", "terminal_wealth")):
                v = robustness_value(c, kind, key, comparison, metric)
                cells.append("n/a" if v is None else (money(*v) if metric == "terminal_wealth" else pp(*v)))
        rows[label] = cells
    df = pd.DataFrame(rows).T
    df.columns = cols
    df = df.rename_axis("Test (one change from the base)")
    return emit("17_robustness", [(None, df)],
                "Robustness: wealth and max drawdown against A, by test",
                f"Mean paired difference against A (A2), {SHARE_NOTE}; max DD in percentage points (positive: shallower). "
                f"{INST} and {PRIV}, {PATHS}, {WEALTH}, {COSTS} unless the row changes it (the battery of the final base, "
                "results/robustness/battery/tables/). n/a: the setting does not apply to the private investor (an "
                "institutional setting).", first_width=3.1, row_h=0.36,
                groups=[(MID[c].replace("\n", " "), 3) for c in CANDIDATES])


DESIGN_LABEL = {"cash": "Stressed tilt to cash", "bondsignal": "Bond regime signal", "inflation3pct": "Cash if inflation > 3%",
                "inflationrising": "Cash if inflation rising", "reentry1m": "Re-entry rule, 1 month",
                "reentry3m": "Re-entry rule, 3 months", "trendstress1m": "Trend-stress rule, 1 month",
                "trendstress3m": "Trend-stress rule, 3 months"}


DECISION = {"cash": "fails", "bondsignal": "fails", "inflation3pct": "fails", "inflationrising": "fails",
            "reentry1m": "proposed", "reentry3m": "passes", "trendstress1m": "fails", "trendstress3m": "fails"}
DESIGN_REASON = {
    "current": "Reference: this row is against A (A2)",
    "cash": "Lower Sharpe than base, 1980–2000; not better\nin 1994; > 1 point worse in 1990 and 1998",
    "bondsignal": "Lower Sharpe than base, 1980–2000; not better\nin 1994; > 1 point worse in 1990",
    "inflation3pct": "Lower Sharpe than base, 1980–2000;\nwrong destination in rule 4's windows",
    "inflationrising": "Lower Sharpe than base, 1980–2000;\nwrong destination in rule 4's windows",
    "reentry1m": "Faster re-entry after 1987 and 1998;\nhigher Sharpe than the 3-month rule",
    "reentry3m": "Faster re-entry after 1987, no later after 1998;\nlower Sharpe than the 1-month rule",
    "trendstress1m": "More months in equities in 1973–74\n(8–9 against the base's 3–4)",
    "trendstress3m": "More months in equities in 1973–74\n(7–8 against 3–4)",
}


def design_decisions() -> pd.DataFrame:
    t = read(BATTERY / "design_checks_decision.csv")
    for _, r in t.iterrows():
        expected = DECISION[r["version"]]
        found = "proposed" if r["proposed"] else "passes" if r["passes"] else "fails"
        if found != expected:
            raise AssertionError(f"gate: {r['model']} {r['version']} is {found}, not {expected}")
    return t


def tab_design_tests() -> list[Path]:
    design_decisions()
    t = read(BATTERY / "design_tests.csv")
    per_path = read(BATTERY / "design_against_base.csv")

    def mean(model, version, comparison):
        r = t[(t["model"] == model) & (t["version"] == version) & (t["comparison"] == comparison)
              & (t["metric"] == "terminal_wealth")]
        return float(r["mean"].iloc[0]), float(r["share_above_zero"].iloc[0])

    def path_cell(version, s, metric):
        r = per_path[(per_path["version"] == version) & (per_path["strategy"] == s) & (per_path["metric"] == metric)
                     & (per_path["tc_bp"] == NET_BP)].iloc[0]
        if metric == "terminal_wealth":
            ref = "A" if s == "C" else "A2"
            diff = mean(MAIN, version, f"{s} - {ref}")[0] - mean(MAIN, "current", f"{s} - {ref}")[0]
            if not np.isclose(float(r["mean"]), diff, rtol=1e-6, atol=1):
                raise AssertionError(f"gate: {version} {s}: design_against_base differs from design_tests")
        return (money if metric == "terminal_wealth" else pp)(float(r["mean"]), float(r["share_above_zero"]))
    metrics = ("terminal_wealth", "max_drawdown", "worst_12m_drawdown_final20y")
    rows, others = {}, {}
    for version, label in (("current", "Base rule (bonds, monthly),\nagainst A (A2)"), *DESIGN_LABEL.items()):
        cells = ["base" if version == "current" else DECISION[version], DESIGN_REASON[version]]
        if version == "current":
            cells += _pair_cells(pairs_all(MAIN), ("C - A",)) + _pair_cells(pairs_all(MAIN), ("C2 - A2",))
        else:
            cells += [path_cell(version, s, m) for s in ("C", "C2") for m in metrics]
        rows[label] = cells
        other = []
        for c in CANDIDATES[1:]:
            for s, ref in (("C", "A"), ("C2", "A2")):
                if version == "current":
                    other.append(money(*mean(c, "current", f"{s} - {ref}")))
                else:
                    other.append(money(mean(c, version, f"{s} - {ref}")[0] - mean(c, "current", f"{s} - {ref}")[0]))
        others[label.replace("\n", " ")] = other
    df = pd.DataFrame(rows).T
    df.columns = ["Decision", "Training-period reason", "C wealth", "C max DD", "C worst 12m", "C2 wealth", "C2 max DD",
                  "C2 worst 12m"]
    df = df.rename_axis("Design test")
    b = pd.DataFrame(others).T
    b.columns = [f"{MID[c]}:\n{h}" for c in CANDIDATES[1:] for h in ("C wealth", "C2 wealth")]
    b = b.rename_axis("Design test")
    return emit("18_design_tests", [(None, df), (f"Sensitivities: C and C2 wealth against their own base rule (version − "
                                                 "base: the difference of the stored means; base row against A, A2)", b)],
                "Design tests: decision under the protocol, its reason, and results against the base rule",
                "The 2022 fixes and the fast-crash ideas, decided by the protocol on the training period before any "
                "2000–2026 result (proposed, passes or fails; the same decision for every model). The reason gives the "
                "protocol's checks: the walk-forward, 1980-11 to 2000-09 (Sharpe ratio and maximum drawdown against the "
                "base rule; returns in 1994, the Volcker years and the 1987, 1990 and 1998 crashes; re-entry after the "
                "1987 and 1998 crashes), and the in-sample 1973–74 bear market (months in equities). Then 2000–2026, "
                "top: each version of Consensus against its base rule per path on the same paths (version − "
                f"base, {SHARE_NOTE}; drawdowns in percentage points, positive: shallower; worst 12m: the worst 12-month "
                "drawdown of the final 20 years; a share is of paths strictly above zero, so a 0.0pp mean with a low share means most paths' drawdown is unchanged); the base row against A (A2). Bottom: the sensitivities' C and C2 "
                f"wealth against their own base rule. {INST} and {PRIV}, {PATHS}, {WEALTH}, {COSTS}. The base rule is kept, since the proposed rule fails in 2000–2026.",
                widths=[0.72, 3.0] + [0.92] * 6, row_h=0.5, left=(1,),
                groups=[("", 2), (f"{NAME[MAIN]}: C − base", 3), (f"{NAME[MAIN]}: C2 − base", 3)])


def tab_reentry() -> list[Path]:
    t = read(BATTERY / "reentry_against_base.csv")
    p = t[t["section"] == "paired"]

    def cell(rule, s, metric, tc=NET_BP):
        r = p[(p["rule"] == rule) & (p["strategy"] == s) & (p["metric"] == metric) & (p["tc_bp"] == tc)].iloc[0]
        return (money if metric == "terminal_wealth" else pp)(r["value"], r["share_above_zero"])
    rows = {}
    for rule, label in (("reentry1m", "Re-entry rule, 1 month (proposed)"), ("reentry3m", "Re-entry rule, 3 months (passes)")):
        rows[label] = [cell(rule, s, m) for s in ("C", "C2") for m in results_tables.PAIRED_METRICS] + \
                      [cell(rule, s, "terminal_wealth", results_tables.SENSITIVITY_BP) for s in ("C", "C2")]
    a = pd.DataFrame(rows).T
    a.columns = ["C wealth", "C max DD", "C worst 12m", "C2 wealth", "C2 max DD", "C2 worst 12m",
                 f"C wealth,\n{results_tables.SENSITIVITY_BP}bp", f"C2 wealth,\n{results_tables.SENSITIVITY_BP}bp"]
    a = a.rename_axis("Version − base, per path")
    lv, hist = t[t["section"] == "levels"], t[t["section"] == "historical"]
    val = lambda f, rule, s, m: float(f[(f["rule"] == rule) & (f["strategy"] == s) & (f["metric"] == m)]["value"].iloc[0])
    levels = {}
    for rule, label in (("base", "Base rule (bonds, monthly)"), ("reentry1m", "Re-entry rule, 1 month"),
                        ("reentry3m", "Re-entry rule, 3 months")):
        levels[label] = [level_money(val(lv, rule, "C", "median_terminal_wealth")), pct(val(lv, rule, "C", "mean_max_drawdown")),
                         level_money(val(lv, rule, "C2", "median_terminal_wealth")), pct(val(lv, rule, "C2", "mean_max_drawdown")),
                         pct(val(hist, rule, "C", "ann_return"), 2), pct(val(hist, rule, "C", "max_drawdown")),
                         pct(val(hist, rule, "C", "return_2008")), f"{val(hist, rule, 'C', 'months_tilted_down'):.0f}"]
    b = pd.DataFrame(levels, index=["C median\nwealth", "C mean\nmax DD", "C2 median\nwealth", "C2 mean\nmax DD",
                                    "C annual\nreturn", "C max\ndrawdown", "C return\n2008", "Months\ntilted down"]).T
    b = b.rename_axis("Rule")
    return emit("25_reentry", [("Paired differences against the base rule (positive drawdown difference: shallower)", a),
                               ("Levels on the bootstrap paths, and the historical path 2000-10 to 2026-08", b)],
                "Consensus: the re-entry rules against its own base rule",
                "The 1- and 3-month re-entry rules of Consensus against its base rule on the same 5,000 paths, version − "
                f"base per path, {SHARE_NOTE}; {INST} for C, {PRIV} for C2, {WEALTH}, {COSTS} unless stated. Historical "
                "path: a saver aged 50 in 2000-10 (after PAL, before costs), annual return, max drawdown, the "
                "2008 return and the allocation months C is tilted down. The base rule is kept under the protocol: the "
                "1-month rule passed the checks written before any 2000–2026 result and was proposed, but it fails in "
                "2000–2026 (results/robustness/battery/tables/reentry_against_base.csv).", first_width=2.7)


def tab_band_check() -> list[Path]:
    T = R / "diagnostics" / "actual_vs_strategic" / "tables"
    p = read(T / "presentation.csv").set_index("ages")
    sig = lambda v: signed(v, 1)
    a = pd.DataFrame({"Equities": p["sampension_equities"].map(sig), "Govt and\nmortgage": p["sampension_govt_mortgage"].map(sig),
                      "Everything\nelse": p["sampension_everything_else"].map(sig),
                      "Sum of\n|deviations|": p["sampension_sum_abs"].map(lambda v: f"{v:.1f}"),
                      "Largest single\nasset": p["sampension_largest"].str.replace("-", "−")})
    a["Our rule,\nequities"] = p["rule_equities"]
    a["Our rule, govt\n(credit)"] = [f"{g} ({c})" for g, c in zip(p["rule_govt_mortgage"], p["rule_credit"])]
    a["Our rule,\nsum |dev.|"] = p["rule_sum_abs"].map(lambda v: f"{v:.0f}")
    a["12 months of\ndrift, equities"] = p["drift_12m_equities"].map(sig)
    a["Consensus,\nmean equities"] = p["consensus_equities_mean"].map(sig)
    a = a.rename_axis("Ages")
    assets = read(T / "by_age_assets.csv").set_index("age")
    show = [25, *range(52, 67)]
    cols = ["MSCI World", "MSCI EM", "Investment grade", "High yield", "EM debt", "Government bonds", "Mortgage bonds",
            "Private equity", "Infrastructure", "Real estate", "Loan (CIBOR)"]
    b = assets.loc[show, cols].map(lambda v: signed(v, 1))
    b.index = ["25–51" if i == 25 else str(i) for i in show]
    b.columns = ["MSCI\nWorld", "MSCI\nEM", "Inv.\ngrade", "High\nyield", "EM\ndebt", "Govt\nbonds", "Mortgage\nbonds",
                 "Private\nequity", "Infra-\nstructure", "Real\nestate", "Loan"]
    b = b.rename_axis("Age")
    note = ("Source: data/raw/sampension/sampension_glidepath.xlsx (faktaompension.dk, 3 i 1 Livspension, Moderat risiko), "
            "the strategic and the actual allocation on one date (retrieved September 2026); ages 25 and 50–66 observed, "
            "26–49 filled flat, 67 from 66. Deviations actual − strategic in percentage points after the benchmark's "
            "construction (hedge funds spread over the alternatives; the net government and mortgage position split into "
            "LEATTREU and NYKRINDX and the CIBOR loan at −10% of the loan base). No file gives rebalancing dates or "
            "ranges, so drift and decision cannot be separated: the deviations are an upper bound on the tactical room "
            "used on that date. Our rule: a full tilt (± in equities, −/+ in government and mortgage bonds, credit the "
            "rest for young savers). 12 months of drift: the strategic weights held without rebalancing to 2026-08. "
            "Consensus: its mean equity deviation on the historical path 2000–2026 (always at a full tilt, 31% of the "
            "months down).")
    out = emit("26a_band_check", [(None, a)], "Is the ±5pp band realistic? Sampension's actual against strategic allocation",
               note, first_width=0.9, row_h=0.42)
    out += emit("26b_actual_vs_strategic_by_age", [(None, b)],
                "Sampension's actual minus strategic allocation, by age and asset", note, first_width=1.0)
    return out


def lambda_rows() -> dict[str, list[str]]:
    labels = variant_labels()

    def f1(name: str, threshold: int | None = None) -> list[str]:
        r = score_row(name, threshold)
        return [f"{r[c]:.2f}" for c in ("bear_f1_analysis", "lt_bear_f1_analysis", "episodes_f1_analysis")]

    def persistence_cells(name: str) -> list[str]:
        return [f"{float(labels.loc['mean_spell_months', name]):.1f}", f"{float(labels.loc['switches_per_year', name]):.2f}",
                pct(float(labels.loc["stressed_share", name]), 0)]

    def results(name: str) -> list[str]:
        return (_pair_cells(pairs_all(name), ("C - A",), metrics=("terminal_wealth", "max_drawdown"))
                + _pair_cells(pairs_all(name), ("C2 - A2",), metrics=("terminal_wealth", "max_drawdown")))
    rows = {f"Jump model, λ = {lam}" + (" (λ20)" if lam == 20 else ""): f1(f"jump_lambda{lam}")
            + persistence_cells(f"jump_lambda{lam}") + results(f"jump_lambda{lam}") for lam in LAMBDAS}
    rows["Scaled ensemble"] = f1(ENS, 3) + persistence_cells(ENS) + results(ENS)
    rows["Consensus (λ 5, 20, 50 all stressed)"] = f1(C3) + persistence_cells(C3) + results(C3)
    rows["Consensus"] = f1(MAIN) + persistence_cells(MAIN) + results(MAIN)
    return rows


def tab_lambda_table() -> list[Path]:
    df = pd.DataFrame(lambda_rows()).T
    df.columns = ["Pagan–\nSossounov", "Lunde–\nTimmermann", "Stress\nepisodes", "Mean spell,\nmonths",
                  "Switches\na year", "Months\nstressed", "Wealth", "Max DD", "Wealth", "Max DD"]
    return emit("08b_lambda_table", [(None, df.rename_axis("Model"))],
                "Jump model across λ and the ensembles: accuracy, persistence and results",
                "F1 of the monthly stressed label (1 = labels match exactly) against the Pagan–Sossounov and "
                "Lunde–Timmermann bear-market chronologies and our stress episodes, 2000-10 to 2026-08 (out of sample); "
                "the scaled ensemble's F1 is that of its majority label (3 of 5 members stressed, the months its net "
                "tilt is out of equities). Persistence over the label months 2000-09 to 2026-07 that set the 311 "
                "analysis months' allocations; for the scaled ensemble a spell is a run of equal stressed share and "
                "months stressed its mean share. Then the mean paired difference against A (A2), "
                f"{SHARE_NOTE}; max DD in percentage points (positive: shallower). Returns-only jump models (C, binary "
                f"tilt; the scaled ensemble's tilt in fifths), {TRAIN}. {INST} and {PRIV}, {PATHS}, {WEALTH}, {COSTS}.",
                first_width=3.3, groups=[("F1, 2000–2026", 3), ("Persistence", 3), ("C − A", 2), ("C2 − A2", 2)])


MODEL_GROUPS = (
    ("Hidden Markov model", [("Returns-only", "hmm_returns", None, ""), ("Macro", "hmm_macro", None, "")]),
    ("Jump model, returns-only", [(f"λ = {lam}", f"jump_lambda{lam}", None, "sensitivity" if lam == 20 else "")
                                  for lam in LAMBDAS]),
    ("Jump model, macro", [(f"λ = {lam}", f"jump_macro_lambda{lam}", None, "") for lam in LAMBDAS]),
    ("Ensembles of the returns-only jump models at λ 5, 10, 20, 35, 50", [
        ("At least 1 of 5 stressed", ENS, 1, ""), ("At least 2 of 5", ENS, 2, ""),
        ("At least 3 of 5 (majority: Scaled ensemble)", ENS, 3, "sensitivity"),
        ("At least 4 of 5", ENS, 4, ""), ("Consensus: all 5 stressed", MAIN, None, "main model"),
        ("Consensus (λ 5, 20, 50): all 3 stressed²", C3, None, "sensitivity")]),
    ("Ensembles of the macro jump models at λ 5, 10, 20, 35, 50", [
        ("At least 1 of 5 stressed", MSC, 1, ""), ("At least 2 of 5", MSC, 2, ""),
        ("At least 3 of 5 (majority: Macro scaled ensemble)", MSC, 3, ""), ("At least 4 of 5", MSC, 4, ""),
        ("Macro Consensus: all 5 stressed", MCONS, None, ""),
        ("Macro Consensus (λ 5, 20, 50): all 3 stressed", model_variants.MACRO_ENSEMBLE, 3, "")]),
    ("Shu, Yu and Mulvey (2024)", [("8-year validation window¹", "shu", None, "")]),
)
OVERVIEW_WINDOWS = {"training": ("1970-01", "2000-08"), "analysis": (shu_monthly_lambda.MONTHLY_START, shu_monthly_lambda.MONTHLY_END)}
MODEL_FOOTNOTES = ("¹ Its labels start in 1990-01 (out of sample throughout), so its training columns cover 1990–2000 "
                   "only.\n² Consensus (λ 5, 50) has the same month-end labels in 2000–2026 (and differs in 5 months of "
                   "1970–2000).")


def model_labels(name: str, threshold: int | None) -> pd.Series:
    from src.diagnostics import regime_accuracy
    labels, _ = regime_accuracy.load_signal(name, None if name == "shu" else model_variants.DEFAULT_TRAINING_START)
    return (labels >= threshold).astype(int) if threshold else labels.astype(int)


def spell_row(states: pd.Series, first: str, last: str) -> dict[str, float]:
    months = pd.date_range(pd.Period(first, "M").start_time, pd.Period(last, "M").start_time, freq="MS")
    s = states.reindex(months)
    if s.isna().any():
        return dict.fromkeys(("stressed", "calm", "all", "share", "switches"), np.nan)
    a = s.to_numpy(dtype=int)
    spells = regime.spell_durations(a)
    first_state = np.concatenate(([a[0]], a[np.flatnonzero(np.diff(a)) + 1]))
    mean = lambda x: float(x.mean()) if len(x) else np.nan
    return {"stressed": mean(spells[first_state == 1]), "calm": mean(spells[first_state == 0]), "all": mean(spells),
            "share": float(a.mean()), "switches": float(np.sum(np.diff(a) != 0) / (len(a) / 12))}


def stored_scores() -> pd.DataFrame:
    from src.diagnostics import regime_accuracy
    t = pd.read_csv(regime_accuracy.OUT, comment="#")
    return t.assign(threshold=t["threshold"].fillna(""))


def score_of(table: pd.DataFrame, name: str, threshold: int | None) -> pd.Series:
    start = "none (rolling)" if name == "shu" else model_variants.DEFAULT_TRAINING_START
    found = table[(table["variant"] == name) & (table["training_start"] == start)
                  & (table["threshold"] == ("" if threshold is None else f"{threshold} of {members_n(name)}"))]
    if len(found) != 1:
        raise ValueError(f"{len(found)} score rows for {name} {threshold}")
    return found.iloc[0]


@functools.cache
def overview_rows() -> tuple[dict, ...]:
    from src.diagnostics import regime_accuracy as rq

    months = pd.date_range(pd.Period("1970-01", "M").start_time, pd.Period(shu_monthly_lambda.MONTHLY_END, "M").start_time, freq="MS")

    def phase_series(phases) -> pd.Series:
        s = pd.Series(0, index=months)
        for _, a, b in phases:
            s[(s.index >= a) & (s.index <= b)] = 1
        return s

    ps, _ = rq.chronology()
    references = [("Pagan–Sossounov bear phases", phase_series(ps)),
                  ("Lunde–Timmermann bear phases (20/15)", phase_series(rq.lt_phases(rq.lt_chronology(rq.LT_UP, rq.LT_DOWN)[1]))),
                  ("Our stress episodes", phase_series(rq._as_months(regime.TRAINING_EPISODES + regime.ANALYSIS_EPISODES)))]
    labels_vc = variant_labels()
    for name in (*(f"jump_lambda{lam}" for lam in LAMBDAS), MAIN, C3):
        mine = spell_row(model_labels(name, None), *OVERVIEW_WINDOWS["analysis"])
        theirs = [float(labels_vc.loc[m, name]) for m in ("mean_spell_months", "switches_per_year", "stressed_share")]
        if not np.allclose([mine["all"], mine["switches"], mine["share"]], theirs, rtol=1e-9):
            raise AssertionError(f"gate: persistence of {name} differs from variant_comparison.csv")
    majority = pd.read_csv(own("labels", ENS) / "labels_monthly.csv", index_col="Date", parse_dates=True)["label"]
    if not model_labels(ENS, 3).equals(majority.astype(int)):
        raise AssertionError("gate: the 3 of 5 label differs from the scaled ensemble's stored majority label")
    if not model_labels(ENS, 5).equals(model_labels(MAIN, None).loc[model_labels(ENS, 5).index]):
        raise AssertionError("gate: the 5 of 5 label differs from Consensus's")
    out = [{"kind": "header", "label": "Reference: the market's phases (S&P 500 total return)"}]
    for label, series in references:
        out.append({"kind": "row", "label": label, "group": "Reference", "name": None, "threshold": None, "note": "",
                    "stats": {k: spell_row(series, *w) for k, w in OVERVIEW_WINDOWS.items()}})
    for group, models in MODEL_GROUPS:
        out.append({"kind": "header", "label": group})
        for label, name, threshold, note in models:
            windows = dict(OVERVIEW_WINDOWS)
            if name == "shu":
                windows["training"] = (rq.SHU_TRAINING_START, OVERVIEW_WINDOWS["training"][1])
            states = model_labels(name, threshold)
            out.append({"kind": "row", "label": label, "group": group, "name": name, "threshold": threshold,
                        "note": note, "stats": {k: spell_row(states, *w) for k, w in windows.items()}})
    return tuple(out)


MODELS_NOTE = ("Ensembles stressed when at least 1 to 5 of the returns-only jump models at λ 5, 10, 20, 35 and 50 are "
               "(all 5: Consensus, the main model), Consensus (λ 5, 20, 50) when its three are; the "
               "macro ensembles built the same way on the macro jump models (all 5: Macro Consensus; "
               "Macro Consensus (λ 5, 20, 50) when λ 5, 20 and 50 all are). The main model and its sensitivities in "
               "bold on a shaded band.")


def tab_model_overview() -> list[Path]:
    scores_ = stored_scores()

    def cells(stats: dict, f1: list[str], note: str) -> list[str]:
        num = lambda v, f: "" if pd.isna(v) else f.format(v)
        t, a = stats["training"], stats["analysis"]
        return [num(t["stressed"], "{:.1f}"), num(a["stressed"], "{:.1f}"), num(t["calm"], "{:.1f}"),
                num(a["calm"], "{:.1f}"), num(a["all"], "{:.1f}"), "" if pd.isna(t["share"]) else pct(t["share"], 0),
                "" if pd.isna(a["share"]) else pct(a["share"], 0), num(a["switches"], "{:.2f}"), *f1, note]

    labels, rows, groups, headers, highlight = [], [], [], [], []
    for entry in overview_rows():
        if entry["kind"] == "header":
            headers.append(len(rows))
            labels.append(entry["label"])
            rows.append([""] * 12)
            groups.append(None)
            continue
        f1 = ["", "", ""]
        if entry["name"] is not None:
            r = score_of(scores_, entry["name"], entry["threshold"])
            f1 = [f"{r[f'{p}_f1_analysis']:.2f}" for p in ("bear", "lt_bear", "episodes")]
        if entry["note"]:
            highlight.append(len(rows))
        labels.append(entry["label"])
        rows.append(cells(entry["stats"], f1, entry["note"]))
        groups.append(entry["group"])
    cols = ["1970–\n2000", "2000–\n2026", "1970–\n2000", "2000–\n2026", "Mean spell,\nall states,\n2000–2026",
            "1970–\n2000", "2000–\n2026", "Switches\na year,\n2000–2026", "Pagan–\nSossounov", "Lunde–\nTimmermann",
            "Stress\nepisodes", "Note"]
    df = pd.DataFrame(rows, index=pd.Index(labels, name="Model"), columns=cols)
    title = "Every regime model tried: persistence and accuracy, with the market's own phases"
    subtitle = ("Mean length in months of the stressed and the calm spells, the mean length of all spells, the share of "
                "months stressed and the switches a year, on the label months that set the allocations of 1970–2000 "
                "(1970-01 to 2000-08) and 2000–2026 (2000-09 to 2026-07); spells cut by the window's ends count as they "
                "are. Reference rows: the Pagan–Sossounov and Lunde–Timmermann (20/15) bear phases of the S&P 500 total "
                "return and our stress episodes on the same months. F1 of the monthly stressed label against each, "
                f"2000-10 to 2026-08 (out of sample). Monthly labels behind Strategy C; {TRAIN}, except Shu, Yu and "
                f"Mulvey's method (λ chosen monthly on an 8-year validation window, labels from 1990-01). {MODELS_NOTE} "
                f"{MODEL_FOOTNOTES.replace(chr(10), ' ')}")
    widths = [0.6] * 4 + [0.84, 0.6, 0.6, 0.82] + [0.82] * 3 + [0.9]
    png = table_png([(None, df)], title, subtitle, TAB_DIR / "08c_model_overview.png", widths=widths, headers=tuple(headers),
                    highlight=tuple(highlight), footnote=MODEL_FOOTNOTES,
                    groups=[("Stressed spell", 2), ("Calm spell", 2), ("", 1), ("Share stressed", 2), ("", 1),
                            ("F1, 2000–2026", 3), ("", 1)])
    csv = df.iloc[[i for i in range(len(df)) if i not in headers]].copy()
    csv.insert(0, "Group", [g for g in groups if g is not None])
    csv.columns = ["Group", "Stressed spell, months, 1970–2000", "Stressed spell, months, 2000–2026",
                   "Calm spell, months, 1970–2000", "Calm spell, months, 2000–2026", "Mean spell, all states, 2000–2026",
                   "Share stressed, 1970–2000", "Share stressed, 2000–2026", "Switches a year, 2000–2026",
                   "F1 2000–2026, Pagan–Sossounov", "F1 2000–2026, Lunde–Timmermann", "F1 2000–2026, stress episodes",
                   "Note"]
    return [png, write_csv([(None, csv)], title, subtitle, TAB_DIR / "08c_model_overview.csv")]


def _model_rows(with_references: bool):
    for entry in overview_rows():
        if entry["kind"] == "row" and entry["name"] is None and not with_references:
            continue
        if entry["kind"] == "header" and entry["label"].startswith("Reference") and not with_references:
            continue
        yield entry


def tab_model_accuracy() -> list[Path]:
    from src.diagnostics import regime_accuracy as rq
    scores_ = stored_scores()
    agree = pd.read_csv(rq.CONCORDANCE_OUT, comment="#")
    agree = agree.assign(threshold=agree["threshold"].fillna(""))
    refs = (("bear", "Pagan–Sossounov"), ("lt_bear", "Lunde–Timmermann"), ("episodes", "Our stress episodes"))
    labels, rows, groups, headers, highlight = [], [], [], [], []
    for entry in _model_rows(False):
        if entry["kind"] == "header":
            headers.append(len(rows))
            labels.append(entry["label"])
            rows.append([""] * (3 * len(refs) + 1))
            groups.append(None)
            continue
        f, a = score_of(scores_, entry["name"], entry["threshold"]), score_of(agree, entry["name"], entry["threshold"])
        cells = []
        for p, _ in refs:
            if pd.isna(f[f"{p}_f1_analysis"]):
                cells += ["", "", ""]
                continue
            excess = a[f"{p}_concordance_analysis"] - a[f"{p}_concordance_independent_analysis"]
            cells += [f"{f[f'{p}_f1_analysis']:.2f}", f"{a[f'{p}_balanced_accuracy_analysis']:.2f}",
                      f"{excess:+.2f} ({a[f'{p}_concordance_t_analysis']:.1f})".replace("-", "−")]
        if entry["note"]:
            highlight.append(len(rows))
        labels.append(entry["label"].replace("¹", "").replace("²", "¹"))
        rows.append(cells + [entry["note"]])
        groups.append(entry["group"])
    cols = [c for _ in refs for c in ("F1", "Balanced\naccuracy", "Concordance\n− independence\n(t)")] + ["Note"]
    df = pd.DataFrame(rows, index=pd.Index(labels, name="Model"), columns=cols)
    footnote = MODEL_FOOTNOTES.split("\n")[1].replace("²", "¹")
    title = "Every regime model tried: regime accuracy, 2000–2026"
    subtitle = ("The monthly stressed label against the Pagan–Sossounov and Lunde–Timmermann (20/15) bear phases of the "
                "S&P 500 total return and our stress episodes, 2000-10 to 2026-08 (out of sample). F1: harmonic mean of "
                "recall and precision of the stressed state. Balanced accuracy: the mean of the recall of the stressed "
                "and of the calm state (0.5 for an unrelated label). Concordance (Harding and Pagan 2002): the share of "
                "months label and phase agree, as its excess over the value expected under independence, with the "
                "Newey–West t-statistic (5 lags) in brackets. Labels behind Strategy C; "
                f"{TRAIN}, except Shu, Yu and Mulvey's method. {MODELS_NOTE} {footnote}")
    png = table_png([(None, df)], title, subtitle, TAB_DIR / "08d_model_accuracy.png",
                    widths=[0.58, 0.76, 1.1] * 3 + [0.9], headers=tuple(headers), highlight=tuple(highlight),
                    footnote=footnote, groups=[(n, 3) for _, n in refs] + [("", 1)])
    csv = df.iloc[[i for i in range(len(df)) if i not in headers]].copy()
    csv.columns = [f"{n}: {c}".replace("\n", " ") for _, n in refs for c in ("F1", "Balanced accuracy",
                                                                           "Concordance − independence (t)")] + ["Note"]
    csv.insert(0, "Group", [g for g in groups if g is not None])
    return [png, write_csv([(None, csv)], title, subtitle, TAB_DIR / "08d_model_accuracy.csv")]


def tab_model_summary() -> list[Path]:
    from src.diagnostics import regime_accuracy as rq
    scores_ = stored_scores()
    agree = pd.read_csv(rq.CONCORDANCE_OUT, comment="#")
    agree = agree.assign(threshold=agree["threshold"].fillna(""))
    num = lambda v, f: "" if pd.isna(v) else f.format(v)
    labels, rows, groups, headers, highlight = [], [], [], [], []
    for entry in overview_rows():
        if entry["kind"] == "header":
            headers.append(len(rows))
            labels.append(entry["label"])
            rows.append([""] * 8)
            groups.append(None)
            continue
        accuracy = ["", "", ""]
        if entry["name"] is not None:
            f = score_of(scores_, entry["name"], entry["threshold"])
            a = score_of(agree, entry["name"], entry["threshold"])
            excess = a["episodes_concordance_analysis"] - a["episodes_concordance_independent_analysis"]
            accuracy = [num(f["episodes_f1_analysis"], "{:.2f}"), num(a["episodes_balanced_accuracy_analysis"], "{:.2f}"),
                        f"{excess:+.2f} ({a['episodes_concordance_t_analysis']:.1f})".replace("-", "−")]
        p = entry["stats"]["analysis"]
        if entry["note"]:
            highlight.append(len(rows))
        labels.append(entry["label"].replace("¹", "").replace("²", "¹"))
        rows.append(accuracy + [num(p["stressed"], "{:.1f}"), num(p["calm"], "{:.1f}"),
                                "" if pd.isna(p["share"]) else pct(p["share"], 0), num(p["switches"], "{:.2f}"),
                                entry["note"]])
        groups.append(entry["group"])
    cols = ["F1", "Balanced\naccuracy", "Concordance\n− independence\n(t)", "Mean\nstressed spell,\nmonths",
            "Mean\ncalm spell,\nmonths", "Share of\nmonths\nstressed", "Switches\na year", "Note"]
    df = pd.DataFrame(rows, index=pd.Index(labels, name="Model, 2000–2026"), columns=cols)
    footnote = MODEL_FOOTNOTES.split("\n")[1].replace("²", "¹")
    title = "Every regime model tried, 2000–2026: accuracy against our stress episodes and persistence"
    subtitle = ("Accuracy of the monthly stressed label against our stress episodes, 2000-10 to 2026-08 (out of sample): "
                "F1, balanced accuracy and the concordance index as its excess over independence with the Newey–West "
                "t-statistic in brackets (as 08d). Persistence on the label months that set the allocations of "
                "2000–2026 (2000-09 to 2026-07; as 08c): mean length of the stressed and calm spells, share of months "
                "stressed, switches a year. Reference rows: the bear phases and our episodes on the same months; no "
                f"accuracy. Labels behind Strategy C; {TRAIN}, except Shu, Yu and Mulvey's method. {MODELS_NOTE} "
                f"{footnote}")
    png = table_png([(None, df)], title, subtitle, TAB_DIR / "08e_model_summary.png",
                    widths=[0.72, 0.92, 1.22, 1.05, 0.95, 0.85, 0.8, 0.9], headers=tuple(headers),
                    highlight=tuple(highlight), footnote=footnote,
                    groups=[("Accuracy against our stress episodes", 3), ("Persistence", 4), ("", 1)])
    csv = df.iloc[[i for i in range(len(df)) if i not in headers]].copy()
    csv.columns = ["Episodes: F1", "Episodes: balanced accuracy", "Episodes: concordance − independence (t)",
                   "Mean stressed spell, months", "Mean calm spell, months", "Share of months stressed",
                   "Switches a year", "Note"]
    csv.insert(0, "Group", [g for g in groups if g is not None])
    return [png, write_csv([(None, csv)], title, subtitle, TAB_DIR / "08e_model_summary.csv")]


BREL = R / "control" / "strategy_b_rel"


def tab_relative_momentum() -> list[Path]:
    paired_brel = read(BREL / "tables" / "paired.csv")
    candidates = read(BREL / "tables" / "candidates.csv")
    rows = {"B (absolute momentum), Sampension portfolio": _pair_cells(pairs_all(MAIN), ("B - A",)) + ["–"] * 3,
            "B_rel (relative momentum), Sampension portfolio": _pair_cells(paired_brel, ("B_rel - A", "B_rel - B")),
            "B2 (absolute momentum), private investor": _pair_cells(pairs_all(MAIN), ("B2 - A2",)) + ["–"] * 3,
            "B2_rel (relative momentum), private investor": _pair_cells(paired_brel, ("B2_rel - A2", "B2_rel - B2"))}
    a = pd.DataFrame(rows).T
    a.columns = [m for _ in range(2) for m in ("Wealth", "Max DD", "Worst 12m")]
    a = a.rename_axis("Strategy")
    rows = {}
    for c in CANDIDATES:
        for private, label in ((False, "Sampension portfolio"), (True, "private investor")):
            s, ref = ("C2", "2") if private else ("C", "")
            rows[f"{NAME[c]}, {label}"] = (_pair_cells(candidates, (f"{s} - B{ref}_rel",), candidate=c)
                                           + _pair_cells(pairs_all(c), (f"{s} - B{ref}",)))
    b = pd.DataFrame(rows).T
    b.columns = [f"{h}\n{m}" for h in ("C − B_rel", "C − B") for m in ("wealth", "max DD", "worst 12m")]
    b = b.rename_axis("Model, investor")
    ranks = read(BREL / "placebo" / "placebo.csv").set_index(["strategy", "metric"])["percentile_rank"]
    return emit("19_relative_momentum",
                [("B_rel against A and against B (B2_rel against A2 and B2; B and B2 for comparison)", a),
                 ("The models against B_rel (C2 against B2_rel), with C − B (C2 − B2) for comparison", b)],
                "Relative momentum (B_rel): a sensitivity of Strategy B",
                "B_rel: +delta_max in equities when MSCI World's trailing 3-month return exceeds that of the tilt's safe "
                "side (government and mortgage bonds; for the private investor, world government bonds, both unhedged in "
                "DKK), −delta_max otherwise; same timing, mechanics and costs as B. Mean paired difference, "
                f"{SHARE_NOTE}; drawdowns in percentage points (positive: shallower). {INST} and {PRIV}, {PATHS}, "
                f"{WEALTH}, {COSTS}. Worst 12m: the worst 12-month drawdown of the final 20 years. Historical placebo "
                f"(saver aged 50 in 2000-10, 1,000 reorderings of the signal's spells): B_rel ranks "
                f"{ranks[('B_rel', 'ann_return')]:.0f} (return) and {ranks[('B_rel', 'max_drawdown')]:.0f} (max drawdown), "
                f"B2_rel {ranks[('B2_rel', 'ann_return')]:.0f} and {ranks[('B2_rel', 'max_drawdown')]:.0f}.",
                first_width=3.6, groups=[("Against A (A2)", 3), ("Against B (B2)", 3)])


def tab_scorecard() -> list[Path]:
    labels = variant_labels()
    utility = read(R / "diagnostics" / "utility" / "tables" / "differences.csv")
    f1_row = {MAIN: score_row(MAIN), C3: score_row(C3), ENS: score_row(ENS, 3), L20: score_row(L20)}

    def ce_minus_b(name: str, portfolio: str) -> float:
        t = utility[(utility["portfolio"] == portfolio) & utility["variant"].isin(TAGS[name]) & (utility["gamma"] == 5.0)]
        if len(t) != 1:
            raise ValueError(f"differences.csv: {len(t)} rows for {name} {portfolio}")
        return float(t["ce_minus_b"].iloc[0])

    spec = [
        ("F1, Pagan–Sossounov", 1, "f1", lambda c: (f1_row[c]["bear_f1_analysis"], None)),
        ("F1, Lunde–Timmermann", 1, "f1", lambda c: (f1_row[c]["lt_bear_f1_analysis"], None)),
        ("F1, stress episodes", 1, "f1", lambda c: (f1_row[c]["episodes_f1_analysis"], None)),
        ("Labels changed, 1963 vs 1970 start", -1, "pct", lambda c: (label_change(c), None)),
        ("Months stressed (share)", 0, "pct", lambda c: (float(labels.loc["stressed_share", c]), None)),
        ("C − A wealth", 1, "money", lambda c: paired(pairs_all(c), "C - A", "terminal_wealth")),
        ("C − A max DD", 1, "pp", lambda c: paired(pairs_all(c), "C - A", "max_drawdown")),
        ("C − B wealth", 1, "money", lambda c: paired(pairs_all(c), "C - B", "terminal_wealth")),
        ("C2 − A2 wealth", 1, "money", lambda c: paired(pairs_all(c), "C2 - A2", "terminal_wealth")),
        ("C2 − A2 max DD", 1, "pp", lambda c: paired(pairs_all(c), "C2 - A2", "max_drawdown")),
        ("C2 − A2 worst 12m, final 5 years", 1, "pp", lambda c: private_late(c, "free")),
        ("CE − B's CE, γ = 5, Sampension", 1, "money", lambda c: (ce_minus_b(c, "institutional"), None)),
        ("CE − B2's CE, γ = 5, private investor", 1, "money", lambda c: (ce_minus_b(c, "free"), None)),
        ("C − A wealth, training from 1937", 1, "money", lambda c: stability(c, "training_1937", "C - A", "terminal_wealth")),
        ("C − A wealth, training from 1963", 1, "money", lambda c: stability(c, "training_1963", "C - A", "terminal_wealth")),
    ]
    show = {"f1": lambda m, s: f"{m:.2f}", "pct": lambda m, s: pct(m), "money": money, "pp": pp}
    rows, best, winners = {}, {}, {}
    for label, direction, kind, value in spec:
        values = {c: value(c) for c in CANDIDATES}
        rows[label] = [show[kind](*values[c]) for c in CANDIDATES]
        flags = [False] * len(CANDIDATES)
        if direction:
            shown = [float(show[kind](values[c][0], None).replace("−", "-").rstrip("m%p")) for c in CANDIDATES]
            top = max(direction * v for v in shown)
            flags = [direction * v == top for v in shown]
        best[label] = flags
        winners[label] = ", ".join(NAME[c] for c, f in zip(CANDIDATES, flags) if f) or "–"
    df = pd.DataFrame(rows, index=[MID[c] for c in CANDIDATES]).T.rename_axis(f"Net of {NET_BP}bp, 2000–2026")
    bold = pd.DataFrame(best, index=df.columns).T
    title = "Scorecard: the main model and its sensitivities side by side"
    subtitle = ("F1 of the monthly stressed label against the Pagan–Sossounov and Lunde–Timmermann bear-market "
                "chronologies and our stress episodes, 2000-10 to 2026-08 (out of sample; 1 = labels match exactly); "
                "for the scaled ensemble that of its majority label (3 of 5 members stressed). Labels changed: share of "
                "the monthly labels 2000-09 to 2026-07 that change when the models are trained from 1963 instead of 1970. "
                "Months stressed: share of the label months 2000-09 to 2026-07 stressed (the scaled ensemble: its mean "
                f"stressed share). Then the mean paired difference, {SHARE_NOTE}; drawdowns in percentage points "
                f"(positive: shallower); {INST} for C, {PRIV} for C2. Worst 12m, final 5 years: the worst 12-month "
                "drawdown of the final 20 years, on the paths whose A2 worst 12 months end 0–5 years before 67. CE: CRRA "
                "certainty-equivalent terminal wealth at γ = 5 minus B's (B2's). Training from 1937 or 1963: the member "
                f"models trained from that year instead of 1970. {TRAIN_S}. {PATHS}, {WEALTH}, {COSTS}. Bold: the best "
                "value in each row (for labels changed the lowest; months stressed is not marked).")
    csv = df.copy()
    csv.columns = [c.replace("\n", " ") for c in csv.columns]
    csv["Best (bold in the PNG)"] = [winners[label] for label in df.index]
    return [table_png([(None, df)], title, subtitle, TAB_DIR / "24_scorecard.png", first_width=3.6, bold=bold,
                      row_h=0.36),
            write_csv([(None, csv)], title, subtitle, TAB_DIR / "24_scorecard.csv")]


MACRO_DIR = R / "diagnostics" / "macro_ensembles" / "tables"
MACRO_MODELS = (("consensus_5", "Consensus"), ("macro_consensus_5", "Macro\nConsensus"),
                ("scaled_ensemble", "Scaled\nensemble"), ("macro_scaled_ensemble", "Macro scaled\nensemble"),
                ("macro_consensus_3", "Macro\nConsensus\n(λ 5, 20, 50)"), ("macro_scaled_ensemble_3", "Macro scaled\nensemble\n(λ 5, 20, 50)"))


def tab_macro() -> list[Path]:
    sc = read(MACRO_DIR / "scores.csv")
    sc = sc[sc["period"] == "2000-2026"].set_index("model")
    pf = read(MACRO_DIR / "portfolio.csv").set_index(["model", "training_start", "comparison", "metric"])
    four = [k for k, _ in MACRO_MODELS[:4]]
    refs = (("bear", "Pagan–Sossounov bear phases"), ("lt_bear", "Lunde–Timmermann bear phases (20/15)"),
            ("episodes", "Our stress episodes"), ("nber", "NBER recessions"))
    a = pd.DataFrame({label: [x for k in four for x in (
        f"{sc.loc[k, f'{ref}_f1']:.2f}", f"{sc.loc[k, f'{ref}_balanced_accuracy']:.2f}",
        f"{sc.loc[k, f'{ref}_concordance_excess']:+.2f} ({sc.loc[k, f'{ref}_concordance_t']:.1f})".replace("-", "−"))]
        for ref, label in refs}).T
    a.columns = [c for _ in four for c in ("F1", "Bal.\nacc.", "Conc. −\nindep. (t)")]
    a = a.rename_axis("Accuracy, 2000–2026")
    cell = lambda k, start, comp, metric: (money if metric == "terminal_wealth" else pp)(
        float(pf.loc[(k, start, comp, metric), "mean"]), float(pf.loc[(k, start, comp, metric), "share_above_zero"]))
    num = lambda v, f: "–" if pd.isna(v) else f.format(v)
    rows = {"Mean stressed spell, months": [num(sc.loc[k, "mean_stressed_spell"], "{:.1f}") for k, _ in MACRO_MODELS],
            "Mean calm spell, months": [num(sc.loc[k, "mean_calm_spell"], "{:.1f}") for k, _ in MACRO_MODELS],
            "Share of months stressed": [pct(sc.loc[k, "share_stressed"], 0) for k, _ in MACRO_MODELS],
            "Tilt changes a year": [num(sc.loc[k, "tilt_changes_per_year"], "{:.2f}") for k, _ in MACRO_MODELS],
            "Labels changed, 1963 vs 1970 start": [pct(sc.loc[k, "changed_1963_2000_2026"]) for k, _ in MACRO_MODELS],
            "Labels changed, 1937 vs 1970 start": ["–" if pd.isna(sc.loc[k, "changed_1937_2000_2026"])
                                                   else pct(sc.loc[k, "changed_1937_2000_2026"]) for k, _ in MACRO_MODELS]}
    for start, tag in (("1970-01", "1970"), ("1963-01", "1963")):
        for comp, metric, label in (("C - A", "terminal_wealth", "C − A wealth"), ("C - A", "max_drawdown", "C − A max DD"),
                                    ("C2 - A2", "terminal_wealth", "C2 − A2 wealth"),
                                    ("C2 - A2", "max_drawdown", "C2 − A2 max DD")):
            rows[f"{label}, training from {tag}"] = [cell(k, start, comp, metric) for k, _ in MACRO_MODELS]
    b = pd.DataFrame(rows).T
    b.columns = [m for _, m in MACRO_MODELS]
    b = b.rename_axis("2000–2026")
    return emit("27_macro_ensembles", [(None, a), ("Persistence, stability across training starts and results against "
                                                   "A (A2)", b)],
                "Returns-only against macro features, on the same five-member construction",
                "Consensus and the Scaled ensemble (the returns-only jump models at λ 5, 10, 20, 35, 50) against Macro "
                "Consensus and the Macro scaled ensemble (the macro jump models at the same five λ, built the same way), "
                "with the three-member macro versions (λ 5, 20, 50) as sensitivities. Top (the four five-member models): the monthly stressed label "
                "(a scaled ensemble: its majority label, 3 of 5) against four references, 2000-10 to 2026-08: F1, balanced "
                "accuracy and the concordance index as its excess over independence with the Newey–West t. Bottom: "
                "persistence on 2000-10 to 2026-08 (a scaled ensemble's tilt changes with its stressed share); the share of "
                "the monthly labels 2000-09 to 2026-07 that change with the training start (the macro features start in "
                f"1962: no 1937 version); mean paired difference against A (A2), {SHARE_NOTE}, max DD in percentage points "
                f"(positive: shallower). {INST} and {PRIV}, {PATHS}, {WEALTH}, {COSTS}; trained to 2000-09, refitted "
                "annually.", first_width=2.9, row_h=0.36,
                groups=[(model_variants.display_name(k), 3) for k, _ in MACRO_MODELS[:4]])


TABLES = {"03": tab_validation, "04": tab_regime_grid, "06": tab_shu, "08b": tab_lambda_table, "08c": tab_model_overview,
          "08d": tab_model_accuracy, "08e": tab_model_summary, "11": tab_institutional, "15": tab_private,
          "16": tab_utility, "17": tab_robustness, "18": tab_design_tests, "19": tab_relative_momentum,
          "24": tab_scorecard, "25": tab_reentry, "26": tab_band_check, "27": tab_macro}


def write_captions() -> Path:
    lines = ["# Captions", "", "The title and subtitle of every figure and table in this folder. The images carry "
             "neither, so the slides (and the thesis) can set them; the tables' CSV files carry them as `#` lines, and "
             "`figure_data/` holds the numbers behind each figure.", ""]
    for kind in ("figures", "tables"):
        lines += [f"## {kind.capitalize()}", ""]
        for name, (title, subtitle) in sorted((k, v) for k, v in CAPTIONS.items() if k.startswith(kind)):
            lines += [f"**`{name}`. {title}.** {subtitle}", ""]
    path = _checked(OUT / "captions.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path.relative_to(ROOT).as_posix())
    return path


WORKBOOK = OUT / "backup_tables.xlsx"


@contextlib.contextmanager
def _sources():
    found: list[str] = []
    originals = {k: getattr(pd, k) for k in ("read_csv", "read_parquet", "read_excel")}

    def wrap(fn):
        def inner(path, *a, **kw):
            try:
                rel = Path(path).resolve().relative_to(ROOT).as_posix()
                if rel.startswith(("results/", "data/")) and rel not in found:
                    found.append(rel)
            except (TypeError, ValueError):
                pass
            return fn(path, *a, **kw)
        return inner
    for k, fn in originals.items():
        setattr(pd, k, wrap(fn))
    try:
        yield found
    finally:
        for k, fn in originals.items():
            setattr(pd, k, fn)


def workbook() -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.hyperlink import Hyperlink

    arial = lambda **kw: Font(name="Arial", **kw)
    head = PatternFill("solid", fgColor=style.excel(style.TABLE_GROUP))
    wb = Workbook()
    contents = wb.active
    contents.title = "Contents"
    contents["A1"] = "Backup tables, presentation 2026-10-15 (final base)"
    contents["A1"].font = arial(bold=True, size=14)
    contents["A2"] = ("One sheet per table of presentation/2026-10-15/tables/: its title, source note, the CSV it comes "
                      f"from and the stored results behind it. Wealth in 2024 DKK, net of {NET_BP}bp, 5,000 bootstrap paths "
                      "unless a table says otherwise; built by src/results_slides.py (workbook).")
    contents["A2"].font = arial(italic=True, size=9, color=style.excel(style.MUTED))
    contents.append([])
    contents.append(["Sheet", "Table", "CSV"])
    for cell in contents[4]:
        cell.font = arial(bold=True)
    for key, make in TABLES.items():
        with _sources() as found:
            paths = make()
        for csv in (p_ for p_ in paths if p_.suffix == ".csv"):
            title, subtitle = CAPTIONS[f"tables/{csv.with_suffix('.png').name}"]
            table = pd.read_csv(csv, comment="#", encoding="utf-8-sig", dtype=str, keep_default_na=False)
            ws = wb.create_sheet(csv.stem[:31])
            rows = [(f"{csv.stem}: {title}", arial(bold=True, size=11)),
                    (f"Source note: {subtitle}", arial(size=9)),
                    (f"CSV: {csv.relative_to(ROOT).as_posix()}", arial(size=9)),
                    ("Built from: " + "; ".join(f for f in found if not f.startswith("presentation/")), arial(size=9))]
            for r, (text, font) in enumerate(rows, start=1):
                ws.cell(row=r, column=1, value=text).font = font
                ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True, vertical="top")
                ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=max(len(table.columns), 6))
                ws.row_dimensions[r].height = 15 if r in (1, 3) else min(15 * (1 + len(text) // 160), 150)
            top = len(rows) + 2
            for k, col in enumerate(table.columns, start=1):
                cell = ws.cell(row=top, column=k, value=str(col))
                cell.font, cell.fill = arial(bold=True, size=9), head
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for i, values in enumerate(table.itertuples(index=False), start=top + 1):
                for k, v in enumerate(values, start=1):
                    ws.cell(row=i, column=k, value=v).font = arial(size=9)
            ws.freeze_panes = ws.cell(row=top + 1, column=2)
            for k, col in enumerate(table.columns, start=1):
                width = max([len(str(col)) // 2, *(len(str(v)) for v in table[col].head(300))], default=8)
                ws.column_dimensions[get_column_letter(k)].width = min(max(width + 2, 8), 60)
            contents.append([ws.title, title, csv.relative_to(ROOT).as_posix()])
            link = contents.cell(row=contents.max_row, column=1)
            link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{ws.title}'!A1")
            link.font = arial(color=style.excel(style.LINE["C"]), underline="single")
            for c in (2, 3):
                contents.cell(row=contents.max_row, column=c).font = arial(size=9)
    contents.column_dimensions["A"].width = 30
    contents.column_dimensions["B"].width = 110
    contents.column_dimensions["C"].width = 60
    contents.freeze_panes = "A5"
    wb.save(_checked(WORKBOOK))
    print(WORKBOOK.relative_to(ROOT).as_posix())
    return WORKBOOK


def update(keys: list[str]) -> None:
    import re as _re
    for key in keys:
        kind, _, k = key.partition(":")
        {"figure": FIGURES, "table": TABLES}[kind][k]()
    path = _checked(OUT / "captions.md")
    text = path.read_text(encoding="utf-8")
    for name, (title, subtitle) in CAPTIONS.items():
        line = f"**`{name}`. {title}.** {subtitle}"
        found = _re.compile(r"^\*\*`" + _re.escape(name) + r"`\..*$", _re.M)
        if not found.search(text):
            raise ValueError(f"{name}: no caption in captions.md to replace (run all)")
        text = found.sub(lambda _m: line, text)
    path.write_text(text, encoding="utf-8")
    print(path.relative_to(ROOT).as_posix())


STEPS = ("figures", "tables")


def main(argv: list[str]) -> None:
    if argv and argv[0] == "workbook":
        style_figures()
        workbook()
        return update([])
    if argv and argv[0] == "update":
        style_figures()
        return update(argv[1:])
    steps = STEPS if not argv or argv == ["all"] else tuple(argv)
    if not set(steps) <= set(STEPS):
        raise SystemExit(f"usage: python -m src.results_slides [all | {' '.join(STEPS)} (one or more)]")
    style_figures()
    if "figures" in steps:
        for make in FIGURES.values():
            make()
    if "tables" in steps:
        for make in TABLES.values():
            make()
    if "figures" in steps and "tables" in steps:
        write_captions()


if __name__ == "__main__":
    main(sys.argv[1:])
