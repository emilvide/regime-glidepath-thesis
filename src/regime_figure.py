"""Figures of the S&P 500 with the stressed periods of a regime model shaded.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import build_data, regime, style, model_variants


STRESS_COLOUR, EPISODE_COLOUR, INDEX_COLOUR, CALM_COLOUR = style.STRESS_SHADE, style.EPISODE, style.INDEX_LINE, style.CALM_SHADE
STRESS_LINE, STRESS_LAYER = style.STRESS_LINE, style.STRESS_LAYER
STRESS_ALPHA = 1.0
UNIT = {"daily": "days", "weekly": "weeks", "monthly": "months"}


def spx_index() -> pd.Series:
    name = "S&P 500 total return" if build_data.equity_source() == "total_return" else "S&P 500"
    return regime.equity_series()[1].rename(name)


def _read_labels(name: str, kind: str) -> pd.DataFrame | None:
    path = model_variants.subdir("labels", name) / f"labels_{kind}.csv"
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date") if path.exists() else None


def stressed_spans(labels: pd.Series, frequency: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if frequency == "monthly":
        starts, ends = labels.index, labels.index + pd.offsets.MonthEnd(0)
    else:
        ends = labels.index
        starts = ends.insert(0, ends[0])[:-1]
    stressed = (labels == 1).to_numpy()
    edges = np.flatnonzero(np.diff(np.concatenate(([False], stressed, [False])).astype(int)))
    return [(starts[a], ends[b - 1]) for a, b in zip(edges[::2], edges[1::2])]


def _shade_stressed(ax, labels: pd.Series, frequency: str) -> None:
    for start, end in stressed_spans(labels, frequency):
        ax.axvspan(start, end, color=STRESS_COLOUR, alpha=STRESS_ALPHA, lw=0)


def _index_panel(ax, index: pd.Series, labels: pd.Series, frequency: str, title: str, pad: float = 6) -> None:
    _shade_stressed(ax, labels, frequency)
    ax.semilogy(index.index, index.to_numpy(), color=INDEX_COLOUR, lw=1)
    ax.set_title(title, fontsize=9, loc="left", pad=pad)
    ax.set_xlim(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))


def _mark_episodes(ax, episodes, first: pd.Timestamp | None = None, fontsize: float = 6.5) -> None:
    for name, start, end in episodes:
        if first is not None and pd.Period(end, "M").end_time < first:
            continue
        s, e = pd.Timestamp(start), pd.Period(end, "M").end_time
        ax.annotate("", xy=(s, 1.02), xytext=(e, 1.02), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=EPISODE_COLOUR, lw=3))
        ax.text(s + (e - s) / 2, 1.05, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=fontsize, color=EPISODE_COLOUR, rotation=0)


LABEL_CAPTION = {
    "daily": "Shading shows the daily labels; the portfolio uses the label on the last trading day of each month.",
    "weekly": ("Shading shows the weekly labels (last trading day of each week); the portfolio uses the label on "
               "the last trading day of each month."),
    "monthly": "Shading shows the monthly labels: the label on the last trading day of each month, which the portfolio uses.",
}
JUMP_CAPTION = ("Distance score s = (d_calm - d_stressed) / (d_calm + d_stressed), d the squared distance of the "
                "standardised features to each state's centroid. The shading can differ from the sign of the score "
                "because of the jump penalty.")


SHU_TRAINING_END = "2000-09"
SHU_CAPTION = ("Shu, Yu and Mulvey's rolling method produces out-of-sample labels from 1990 (the first month whose "
               "8-year validation window is covered by online labels), so the training figure starts there. "
               "Distance score of the jump model in force on each day: the latest half-yearly refit, with the "
               "lambda chosen for that month.")


def _shu_inputs() -> tuple[pd.DataFrame, str]:
    from src import shu_monthly_lambda

    obs = _read_labels("shu", "daily")
    refits = pd.read_csv(model_variants.subdir("model", "shu") / "refits.csv")
    online = pd.read_csv(model_variants.subdir("labels", "shu") / "online_labels.csv", parse_dates=["Date"], index_col="Date")
    obs["distance_score"] = shu_monthly_lambda.distance_scores(obs, refits, online)
    return obs, "shu (Shu, Yu and Mulvey (2024), lambda chosen monthly)"


ENSEMBLE_LAYER_ALPHA = 0.36
ENSEMBLE_CAPTION = ("Shading in proportion to the daily stressed share s of the {n} members (one layer per stressed "
                    "member); the portfolio uses s on the last trading day of each month, with the tilt delta_max x "
                    "(1 - 2s).")
THRESHOLD_CAPTION = ("Shading: the days whose label is stressed, at least {k} of the {n} members stressed (the "
                     "portfolio uses the label on the last trading day of each month, with the binary tilt); lower "
                     "panel: the number of members stressed each day.")


def _ensemble_inputs(name: str) -> pd.DataFrame:
    frames = {m: _read_labels(m, "daily")["label"] for m in model_variants.members(name)}
    index = next(iter(frames.values())).index
    if any(not f.index.equals(index) for f in frames.values()):
        raise ValueError(f"{name}: the members' daily labels have different days")
    return pd.DataFrame({"stressed_share": pd.concat(frames, axis=1).mean(axis=1)})


def plot_ensemble(name: str) -> list:
    style.apply()
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml")
    obs = _ensemble_inputs(name)
    lams = ", ".join(f"{model_variants.jump_penalty(m):g}" for m in model_variants.members(name))
    title = f"{name} ({spec.name}, lambda {lams})"
    training_start = pd.Period(spec.training_start, "M").start_time
    split = pd.Period(spec.training_end, "M").end_time
    spx = spx_index()
    paths = []
    for period, index, episodes in (
        ("training", spx.loc[training_start:split], regime.TRAINING_EPISODES),
        ("analysis", spx.loc[split:], regime.ANALYSIS_EPISODES),
    ):
        window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        share = obs["stressed_share"].loc[window]
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
        n = len(model_variants.members(name))
        for k in range(1, n + 1):
            for start, end in stressed_spans((share >= k / n - 1e-9).astype(int), "daily"):
                axes[0].axvspan(start, end, color=STRESS_LAYER, alpha=ENSEMBLE_LAYER_ALPHA / n, lw=0)
        axes[0].semilogy(index.index, index.to_numpy(), color=INDEX_COLOUR, lw=1)
        axes[0].set_title(f"{title}: {index.name} (daily, log scale), shaded by the members' stressed share",
                          fontsize=9, loc="left", pad=24)
        axes[0].set_xlim(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        _mark_episodes(axes[0], episodes, index.index[0])
        axes[1].fill_between(share.index, 0, share.to_numpy(), step="post", color=STRESS_COLOUR,
                             alpha=STRESS_ALPHA, lw=0)
        axes[1].step(share.index, share.to_numpy(), where="post", color=STRESS_LINE, lw=0.5)
        for k in range(1, n):
            axes[1].axhline(k / n, color=style.RULE, lw=0.5, ls=":")
        axes[1].axhline(0.5, color=style.RULE, lw=0.7, ls="--")
        axes[1].set_ylim(0, 1.02)
        axes[1].set_yticks([k / n for k in range(n + 1)], ["0", *(f"{k}/{n}" for k in range(1, n)), "1"])
        axes[1].set_ylabel("stressed share s", fontsize=8)
        right = axes[1].twinx()
        right.set_ylim(0, 1.02 * n)
        right.set_yticks(range(n + 1))
        right.set_ylabel("members stressed", fontsize=8)
        axes[1].set_title(f"{title}: daily stressed share of the members", fontsize=9, loc="left")
        fig.text(0.01, 0.01, ENSEMBLE_CAPTION.format(n=n), fontsize=7, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        path = model_variants.subdir("figures", name) / f"regime_{period}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_threshold(name: str) -> list:
    style.apply()
    spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml")
    daily = pd.read_csv(model_variants.subdir("labels", name) / "labels_daily.csv", index_col="Date", parse_dates=True)
    counted, k = model_variants.counted(name), model_variants.threshold(name)
    n = len(counted)
    lams = ", ".join(f"{model_variants.jump_penalty(m):g}" for m in counted)
    title = f"{model_variants.display_name(name)} ({name}; lambda {lams}, {k} of {n} stressed)"
    training_start = pd.Period(model_variants.training_start(name) or spec.training_start, "M").start_time
    split = pd.Period(spec.training_end, "M").end_time
    spx = spx_index()
    paths = []
    for period, index, episodes in (
        ("training", spx.loc[training_start:split], regime.TRAINING_EPISODES),
        ("analysis", spx.loc[split:], regime.ANALYSIS_EPISODES),
    ):
        window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        label, count = daily["label"].loc[window], daily["members_stressed"].loc[window]
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
        for start, end in stressed_spans(label.astype(int), "daily"):
            axes[0].axvspan(start, end, color=STRESS_COLOUR, alpha=STRESS_ALPHA, lw=0)
        axes[0].semilogy(index.index, index.to_numpy(), color=INDEX_COLOUR, lw=1)
        axes[0].set_title(f"{title}: {index.name} (daily, log scale), stressed days shaded", fontsize=9, loc="left",
                          pad=24)
        axes[0].set_xlim(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        _mark_episodes(axes[0], episodes, index.index[0])
        axes[1].fill_between(count.index, 0, count.to_numpy(), step="post", color=STRESS_COLOUR, alpha=STRESS_ALPHA, lw=0)
        axes[1].step(count.index, count.to_numpy(), where="post", color=STRESS_LINE, lw=0.5)
        axes[1].axhline(k - 0.5, color=style.RULE, lw=0.7, ls="--")
        axes[1].set_ylim(0, n + 0.1)
        axes[1].set_yticks(range(n + 1))
        axes[1].set_ylabel("members stressed", fontsize=8)
        axes[1].set_title(f"{title}: members stressed each day", fontsize=9, loc="left")
        fig.text(0.01, 0.01, THRESHOLD_CAPTION.format(k=k, n=n), fontsize=7, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        path = model_variants.subdir("figures", name) / f"regime_{period}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_variant(name: str) -> list:
    style.apply()
    if model_variants.scaled(name):
        return plot_ensemble(name)
    if model_variants.threshold(name) is not None:
        return plot_threshold(name)
    if model_variants.standalone(name):
        obs, title = _shu_inputs()
        model, frequency = "jump", "daily"
        training_start, split = obs.index[0], pd.Period(SHU_TRAINING_END, "M").end_time
        caption = f"{LABEL_CAPTION[frequency]} {JUMP_CAPTION} {SHU_CAPTION}"
    else:
        spec = regime.load_spec(regime.SPECS_DIR / f"{model_variants.spec(name)}.yaml")
        model, frequency = spec.model, spec.frequency
        obs = _read_labels(name, frequency)
        lam = model_variants.jump_penalty(name)
        title = f"{name} ({spec.name}" + ("" if lam is None else f", lambda {lam:g}") + ")"
        training_start = pd.Period(spec.training_start, "M").start_time
        split = pd.Period(spec.training_end, "M").end_time
        caption = LABEL_CAPTION[frequency] + (" " + JUMP_CAPTION if model == "jump" else "")
    column, ylabel, line, ylim = (("p_stressed", "filtered P(stressed)", 0.5, (0, 1)) if model == "hmm" else
                                  ("distance_score", "distance score (not a probability)", 0.0, (-1, 1)))
    spx = spx_index()
    paths = []
    for period, index, episodes in (
        ("training", spx.loc[training_start:split], regime.TRAINING_EPISODES),
        ("analysis", spx.loc[split:], regime.ANALYSIS_EPISODES),
    ):
        window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
        extra = 0.2 * (model == "jump") + 0.2 * model_variants.standalone(name)
        fig, axes = plt.subplots(2, 1, figsize=(12, 6.0 + extra), sharex=True)
        _index_panel(axes[0], index, obs["label"].loc[window], frequency,
                     f"{title}: {index.name} (daily, log scale), stressed {UNIT[frequency]} shaded", pad=24)
        _mark_episodes(axes[0], episodes, index.index[0])
        x = obs[column].loc[window]
        if model == "hmm":
            axes[1].fill_between(x.index, 0, x.to_numpy(), color=STRESS_COLOUR, alpha=STRESS_ALPHA, lw=0)
        else:
            y = x.to_numpy()
            axes[1].fill_between(x.index, 0, y, where=y > 0, interpolate=True, color=STRESS_COLOUR,
                                 alpha=STRESS_ALPHA, lw=0)
            axes[1].fill_between(x.index, 0, y, where=y < 0, interpolate=True, color=CALM_COLOUR, lw=0)
        axes[1].plot(x.index, x.to_numpy(), color=STRESS_LINE, lw=0.5)
        axes[1].axhline(line, color=style.RULE, lw=0.7, ls="--")
        axes[1].set_ylim(*ylim)
        axes[1].set_ylabel(ylabel, fontsize=8)
        axes[1].set_title(f"{title}: {ylabel}", fontsize=9, loc="left")
        fig.text(0.01, 0.01, caption, fontsize=7, ha="left", va="bottom", wrap=True)
        fig.tight_layout(rect=(0, 0.04 + 0.02 * (model == "jump") + 0.03 * model_variants.standalone(name), 1, 1))
        path = model_variants.subdir("figures", name) / f"regime_{period}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def main(names: list[str] | None = None) -> None:
    for name in names or (*model_variants.REGIME_VARIANTS, "shu"):
        plot_variant(name)


if __name__ == "__main__":
    main(model_variants.parse_cli() or None)
