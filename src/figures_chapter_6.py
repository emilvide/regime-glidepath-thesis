"""Draws Figs 6.2, 6.4 and 6.5 of the thesis from the stored results, in the style of src/thesis_exhibits.py:

- fig_6_2_wealth_difference: wealth at retirement per path, Consensus minus the benchmark, with the mean and the share
  of paths on which Consensus ends with more;
- fig_6_4_timing: the gain in wealth at retirement over the benchmark, split into exposure and timing;
- fig_6_5_band: wealth at retirement and the reduction in maximum drawdown against the benchmark by band width.

Run: python -m src.figures_chapter_6 (or python -m src.thesis_exhibits thesis for all the figures of the thesis).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src import style
from src import thesis_exhibits as te

NAMES = (("Consensus", "Consensus"), ("B (momentum)", "Momentum"), ("D (volatility control)", "Volatility control"))


def fig_6_2_wealth_difference(trial: str | None = None) -> Path:
    table = te.wealth_difference_table()
    d = table["wealth_c_minus_a_m"]
    fig, ax = plt.subplots(figsize=(te.WIDTH, te.ONE_PANEL))
    ax.hist(d, bins=np.arange(-2.0, 6.0001, 0.125), color=style.FILL["C"], edgecolor=style.BACKGROUND, lw=0.6)
    ax.axvline(0, color=style.TEXT, lw=0.9)
    ax.axvline(d.mean(), color=style.LINE["C"], lw=1.4, ls="--")
    ax.annotate(f"Mean: {d.mean():.2f}", (d.mean(), 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                textcoords="offset points", ha="left", va="baseline", fontsize=te.SMALL, color=style.LINE["C"])
    ax.text(0.98, 0.93, f"Consensus better on {100 * (d > 0).mean():.0f}% of paths", transform=ax.transAxes,
            ha="right", va="top", fontsize=te.SMALL, color=style.MUTED)
    ax.set_xlim(-1, 4)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Wealth at retirement, Consensus minus the benchmark, DKKm")
    ax.set_ylabel("Number of paths")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}".replace("-", "−"))
    return te.save(fig, "fig_6_2_wealth_difference", table, trial)


def fig_6_4_timing(trial: str | None = None) -> Path:
    table = te.deck("12_timing_decomposition")
    table = table[table["strategy"].isin([k for k, _ in NAMES]) & (table["investor"] == "institutional")]
    t = table.set_index("strategy")
    parts = t.loc[[k for k, _ in NAMES], ["exposure", "timing"]].astype(float) / 1e3
    lo, hi = parts.clip(upper=0).sum(axis=1).min(), parts.clip(lower=0).sum(axis=1).max()
    span = hi - lo
    fig, ax = plt.subplots(figsize=(te.WIDTH, te.ONE_PANEL))
    for y, (key, _) in enumerate(NAMES):
        r = t.loc[key, ["total", "exposure", "timing"]].astype(float) / 1e3
        pos = neg = 0.0
        for part, colour, text in (("exposure", style.EXPOSURE, style.TEXT), ("timing", style.TIMING, style.BACKGROUND)):
            v = r[part]
            left = pos if v >= 0 else neg
            ax.barh(y, v, left=left, height=0.55, color=colour, zorder=2, label=part.capitalize() if y == 0 else None)
            value = f"{v:,.0f}".replace("-", "−")
            if abs(v) >= 0.02 * len(value) * span:
                ax.text(left + v / 2, y, value, ha="center", va="center", color=text, fontsize=te.SMALL, zorder=4)
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        ax.plot(r["total"], y, "o", ms=5, color=style.TEXT, mec=style.BACKGROUND, mew=0.8, zorder=5,
                label="Total" if y == 0 else None)
        right = r["total"] >= 0
        ax.annotate(f"{r['total']:,.0f}".replace("-", "−"), (pos if right else neg, y),
                    xytext=(6 if right else -6, 0), textcoords="offset points", ha="left" if right else "right",
                    va="center", zorder=5)
    ax.axvline(0, color=style.TEXT, lw=0.8, zorder=3)
    ax.set_xlim(lo - 0.15 * span, hi + 0.1 * span)
    ax.set_ylim(len(NAMES) - 0.4, -0.6)
    ax.set_yticks(range(len(NAMES)), [name for _, name in NAMES])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Wealth at retirement against the benchmark, thousand DKK")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}".replace("-", "−"))
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("Exposure", "Timing", "Total")]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="outside lower center", ncols=3,
               frameon=False)
    return te.save(fig, "fig_6_4_timing", table, trial)


def fig_6_5_band(trial: str | None = None) -> Path:
    table = te.band_curves()
    series = (("consensus_5", "Consensus", "C"), ("B", "Momentum", "B"), ("D", "Volatility control", "D"))
    widest = table["delta_max"].max()
    fig, axes = plt.subplots(1, 2, figsize=(te.WIDTH, te.ONE_PANEL))
    panels = (("terminal_wealth", 1e-6, "Wealth at retirement against\nthe benchmark, DKKm", 1),
              ("max_drawdown", 100, "Reduction in maximum drawdown\nagainst the benchmark, pp", 1))
    for ax, (metric, scale, label, sign) in zip(axes, panels):
        for key, name, s in series:
            t = table[(table["series"] == key) & (table["metric"] == metric)].sort_values("delta_max")
            ls, marker = style.LINES[s]
            ax.plot(100 * t["delta_max"], sign * scale * t["mean"], ls=ls, marker=marker, ms=4, color=style.LINE[s],
                    label=name)
        for x, y, dy, text in ((5, 1, -10, "±5pp band"), (100 * widest, 0.6, 0, "widest band")):
            ax.axvline(x, color=style.MUTED, lw=0.8, ls=":")
            ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(3 if x < 30 else -3, dy),
                        textcoords="offset points", ha="left" if x < 30 else "right", va="baseline",
                        fontsize=te.SMALL, color=style.MUTED)
        ax.axhline(0, color=style.TEXT, lw=0.8)
        ticks = [0, 5, 10, 20, 30, 40, 50, 60]
        ax.set_xticks(ticks, [f"{v:.0f}" for v in ticks])
        ax.set_xlabel("Band, ±pp")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return te.save(fig, "fig_6_5_band", table, trial)


if __name__ == "__main__":
    te.style_thesis()
    fig_6_2_wealth_difference()
    fig_6_4_timing()
    fig_6_5_band()
