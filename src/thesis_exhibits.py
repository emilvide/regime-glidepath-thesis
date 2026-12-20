"""Draws the figures of the thesis from the stored data and results, and writes the numbers behind each figure.

    python -m src.thesis_exhibits        # all figures
    python -m src.thesis_exhibits 5      # one chapter
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypdf
from matplotlib.legend_handler import HandlerErrorbar
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

from src import build_data, data, portfolio, results_slides, regime, regime_figure, simulate_strategies, style, model_variants
from src.validation_benchmark import hedge_ratio_returns

ROOT = model_variants.ROOT
FIG_DIR = ROOT / "thesis" / "figures"
DATA_DIR = ROOT / "thesis" / "exhibit_data"
TEST_DIR = ROOT / "thesis" / "figures_test"
WIDTH = style.THESIS_WIDTH
FONT, SMALL = style.THESIS_FONT_SIZE, style.THESIS_SMALL_FONT_SIZE
SHORT, ONE_PANEL, TWO_PANEL = style.THESIS_HEIGHT_SHORT, style.THESIS_HEIGHT_ONE_PANEL, style.THESIS_HEIGHT_TWO_PANEL
PROCESSED = ROOT / "data" / "processed"
HOURS_PER_MONTH = 160.21
C = style.COLOURS


ASSET_GROUPS = (
    ("Equities", ("GDDUWI", "GDUEEGF")),
    ("Government and mortgage bonds", ("NYKRINDX", "LEATTREU")),
    ("Credit", ("LGCPTRUU", "LG30TRUU", "JPEIGLBL")),
    ("Alternatives", ("LPX50TR", "NMX30UT", "RUGL")),
    ("Loan", ("LOAN_CIBOR",)),
)
LOAN = "LOAN_CIBOR"


FIG_4_1_AGES = tuple(range(25, 71))


QUARTER_TICKS = (0, 25, 50, 75, 100)


GLIDE_TABLE_AGES = (("25–51", 25), ("60", 60), ("66", 66))
PUBLISHED_ROWS = (
    ("Globale aktier", "Global equities"), ("Emerging markets aktier", "Emerging-market equities"),
    ("Stats- og realkreditobligationer", "Government and mortgage bonds"),
    ("Investment grade obligationer", "Investment grade"), ("High-yield obligationer", "High yield"),
    ("Emerging markets statsobligationer", "Emerging-market debt"),
    ("Private equity", "Private equity"), ("Infrastruktur", "Infrastructure"), ("Ejendomme", "Real estate"),
    ("Hedgefonde", "Hedge funds"), ("I alt", "Total"), ("Samlet eksponering", "Gross exposure"),
)


GLIDE_TABLE_GROUPS = {"Emerging-market equities": (2, "Equities"), "Emerging-market debt": (3, "Credit"),
                      "Hedge funds": (4, "Alternatives")}


TABLE_ROWS = (
    ("GDDUWI", "Global equities", "MSCI World", "USD", "75%", "Sampension portfolio"),
    ("GDUEEGF", "Emerging-market equities", "MSCI Emerging Markets", "USD", "75%", "Sampension portfolio"),
    ("LEATTREU", "Government and mortgage bonds", "Bloomberg Euro Aggregate Treasury", "EUR", "none",
     "Sampension portfolio"),
    ("NYKRINDX", "Government and mortgage bonds", "Nykredit mortgage index", "DKK", "none", "Sampension portfolio"),
    ("LGCPTRUU", "Investment grade", "Bloomberg Global Aggregate Corporate", "USD", "100%", "Sampension portfolio"),
    ("LG30TRUU", "High yield", "Bloomberg Global High Yield", "USD", "75%", "Sampension portfolio"),
    ("JPEIGLBL", "Emerging-market debt", "J.P. Morgan EMBI Global", "USD", "100%", "Sampension portfolio"),
    ("LPX50TR", "Private equity", "LPX50", "EUR", "none", "Sampension portfolio"),
    ("NMX30UT", "Infrastructure", "NMX30 Infrastructure Global", "USD", "100%", "Sampension portfolio"),
    ("RUGL", "Real estate", "FTSE EPRA Nareit Developed", "USD", "100%", "Sampension portfolio"),
    (None, "Hedge funds", "None", "", "", "Sampension portfolio"),
    ("CIBOR", "Loan", "1-month CIBOR", "DKK", "none", "Sampension portfolio"),
    ("P_EQ", "", "MSCI World, unhedged in DKK", "USD", "none", "Private investor"),
    ("P_BOND", "", "FTSE World Government Bond Index, unhedged in DKK", "USD", "none", "Private investor"),
)


def style_thesis() -> None:
    results_slides.style_figures()
    plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "legend.fontsize": FONT, "axes.titlesize": FONT, "figure.titlesize": FONT,
                         "lines.linewidth": 1.4, "figure.constrained_layout.use": True})


CROP_PAD = 0.0


def crop_page(fig, pdf: Path, png: Path | None) -> None:
    dpi, height = fig.dpi, fig.get_figheight()
    fig.set_dpi(600)
    fig.canvas.draw()
    rows = np.flatnonzero((np.asarray(fig.canvas.buffer_rgba())[..., :3] < 250).any(axis=2).any(axis=1))
    fig.set_dpi(dpi)
    top = max(rows[0] / 600 - CROP_PAD, 0)
    bottom = min((rows[-1] + 1) / 600 + CROP_PAD, height)
    reader = pypdf.PdfReader(pdf)
    page = reader.pages[0]
    box = pypdf.generic.RectangleObject([0, 72 * (height - bottom), float(page.mediabox.width), 72 * (height - top)])
    page.mediabox = page.cropbox = box
    writer = pypdf.PdfWriter()
    writer.add_page(page)
    with open(pdf, "wb") as f:
        writer.write(f)
    if png is not None:
        image = plt.imread(png)
        scale = image.shape[0] / height
        plt.imsave(png, image[int(round(top * scale)):int(round(bottom * scale))])


def save(fig, name: str, table: pd.DataFrame, trial: str | None = None, crop: bool = True) -> Path:
    if trial:
        name = f"{name}_{trial}"
    fig_dir, data_dir = (TEST_DIR, TEST_DIR) if trial is not None else (FIG_DIR, DATA_DIR)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})
    png = fig_dir / f"{name}.png"
    if trial is not None:
        fig.savefig(png, dpi=200, metadata={"Software": None})
    if crop:
        crop_page(fig, path, png if trial is not None else None)
    plt.close(fig)
    table.to_csv(data_dir / f"{name}.csv", index=False, float_format="%.8g")
    print(path.relative_to(ROOT).as_posix())
    return path


def fig_4_1_glide_path(ages=FIG_4_1_AGES, trial: str | None = None, yticks=QUARTER_TICKS) -> Path:
    ages = list(ages)
    dense = len(ages) > 12
    gp = pd.read_csv(PROCESSED / "static_benchmark_glidepath_model_by_age.csv", index_col="Alder")
    weights = 100 * pd.DataFrame({label: gp[list(tickers)].sum(axis=1) for label, tickers in ASSET_GROUPS})
    if not np.allclose(weights.sum(axis=1), 100, atol=1e-6):
        raise AssertionError("glide path: the groups do not sum to 100%")
    if not np.allclose(weights.loc[66], weights.loc[weights.index.max()]):
        raise AssertionError("glide path: the last age does not hold the allocation at 66")
    if min(ages) < weights.index.min() and not np.allclose(weights.loc[weights.index.min()], weights.loc[51]):
        raise AssertionError("glide path: the first age does not hold the allocation at 51")

    weights = weights.reindex(range(min(min(ages), weights.index.min()), max(ages) + 1)).ffill().bfill()
    weights.index.name = "Alder"
    bars = weights.loc[ages]
    x = np.arange(len(bars))
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    up, down = np.zeros(len(bars)), np.zeros(len(bars))
    for label, _ in ASSET_GROUPS:
        v = bars[label].to_numpy()
        base = np.where(v >= 0, up, down)
        ax.bar(x, v, 0.8 if dense else 0.7, bottom=base, color=style.ASSET_GROUP[label], lw=0, label=label, zorder=2)
        up, down = up + np.clip(v, 0, None), down + np.clip(v, None, 0)
    ax.axhline(0, color=style.RULE, lw=0.7, zorder=3)
    shown = [k for k, a in enumerate(ages) if not dense or a % 5 == 0]
    ax.set_xticks(x[shown], [str(ages[k]) for k in shown])
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(-12, 112)
    ax.set_yticks(yticks)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("Age")
    ax.set_ylabel("Share of the portfolio, %")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=len(ASSET_GROUPS), fontsize=SMALL)
    table = weights.reset_index().rename(columns={"Alder": "age"})
    return save(fig, "fig_4_1_glide_path", table, trial)


def fig_4_3_contributions() -> Path:
    contrib = pd.read_csv(PROCESSED / "static_pension_contributions_by_age.csv", index_col="Alder")
    ages = contrib.index.to_numpy()
    flat = contrib["pension_pr_aar"] / 1000
    growth = flat * (1 + simulate_strategies.WAGE_GROWTH) ** (ages - ages[0])
    bands = pd.read_csv(ROOT / "data" / "raw" / "dst" / "dst_lons50_pension_2024.csv")
    observed = bands[bands["Midtpunkt"].between(ages.min(), ages.max())]
    observed_year = observed["Pension inkl. ATP pr. standard time"] * HOURS_PER_MONTH * 12 / 1000
    if not np.allclose(flat.loc[observed["Midtpunkt"]].to_numpy(), observed_year.to_numpy(), rtol=1e-9):
        raise AssertionError("contributions: the band midpoints do not reproduce the stored profile")
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    ax.plot(ages, growth, color=style.LINE["A"], ls="-", label="With 1% real growth a year (the base case)")
    ax.plot(ages, flat, color=style.MUTED, ls="--", label="Danmarks Statistik profile, no growth")
    ax.plot(observed["Midtpunkt"], observed_year, ls="none", marker="o", ms=4.5, color=style.RULE,
            label="Observed band midpoints (LONS50, 2024)")
    ax.set_xlim(ages.min() - 0.5, ages.max() + 0.5)
    ax.set_ylim(0, None)
    ax.set_xticks([25, 30, 35, 40, 45, 50, 55, 60, 67])
    ax.set_xlabel("Age")
    ax.set_ylabel("Contribution a year, thousand DKK (2024 prices)")
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=False)
    table = pd.DataFrame({"age": ages, "contribution_no_growth_tdkk": flat.to_numpy(),
                          "contribution_1pct_growth_tdkk": growth.to_numpy()})
    return save(fig, "fig_4_3_contributions", table)


def validation_axis(cases: pd.DataFrame) -> tuple[np.ndarray, list, list]:
    x, ticks, gaps, pos = [], [], [], 0.0
    for year in dict.fromkeys(cases["year"]):
        n = int((cases["year"] == year).sum())
        x += [pos + k for k in range(n)]
        ticks.append((pos + (n - 1) / 2, f"{year}" + ("\n(Jan–Aug)" if year == 2026 else "")))
        pos += n + 1
        gaps.append(pos - 1)
    return np.array(x), ticks, gaps


def finish_validation_axis(ax, x: np.ndarray, ticks: list, gaps: list, ages: pd.Series) -> None:
    for g in gaps[:-1]:
        ax.axvline(g, color=style.GRID, lw=0.8, zorder=0)
    ax.axhline(0, color=style.RULE, lw=0.6)
    ax.set_xlim(x.min() - 0.8, x.max() + 0.8)
    ax.set_xticks(x, [str(a) for a in ages], fontsize=SMALL)
    for centre, label in ticks:
        ax.text(centre, -0.10, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontweight="bold")
    ax.set_xlabel("Age (upper row) and year", labelpad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=2)


VALIDATION_AGES = (55, 65)


def validation_cases() -> pd.DataFrame:
    cases = results_slides.validation_cases()
    return cases[cases["age"].isin(VALIDATION_AGES)].reset_index(drop=True)


def fig_4_2_validation() -> Path:
    cases = validation_cases()
    x, ticks, gaps = validation_axis(cases)
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    ax.plot(x, cases["reported"], ls="none", marker="o", ms=4.5, color=style.RULE, label="Sampension, reported")
    ax.plot(x, cases["a_75"], ls="none", marker="s", ms=4, color=style.LINE["A"], label="Our benchmark")
    for xi, a, b in zip(x, cases["reported"], cases["a_75"]):
        ax.plot([xi, xi], [a, b], color=C["light_grey"], lw=0.9, zorder=0)
    ax.set_ylabel("Return, %")
    finish_validation_axis(ax, x, ticks, gaps, cases["age"])
    return save(fig, "fig_4_2_validation", cases)


def fig_a_1_validation_gaps() -> Path:
    cases = validation_cases()
    x, ticks, gaps = validation_axis(cases)
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    series = (("diff_75", "75% hedge (the base case)", "s", style.LINE["A"], "full"),
              ("diff_100", "100% hedge", "s", style.LINE["A"], "none"),
              ("diff_smoothed", "100% hedge, alternatives smoothed", "D", style.MUTED, "full"))
    for k, (col, label, marker, colour, fill) in enumerate(series):
        ax.plot(x + (k - 1) * 0.24, cases[col], ls="none", marker=marker, ms=4, color=colour, fillstyle=fill,
                label=f"{label}: mean |gap| {cases[col].abs().mean():.1f}pp")
    ax.set_ylabel("Strategy A − reported, pp")
    finish_validation_axis(ax, x, ticks, gaps, cases["age"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=1)
    return save(fig, "fig_a_1_validation_gaps", cases)


def descriptive() -> pd.DataFrame:
    hedged, unhedged, rates = data.load_returns_hedged(), data.load_returns_unhedged(), data.load_rates()
    inst = hedge_ratio_returns(hedged, unhedged, rates["usd_dkk"], simulate_strategies.BASE["hedge"])
    private = portfolio.private_asset_returns(unhedged, rates["usd_dkk"])
    frame = inst.assign(CIBOR=rates.loc[inst.index, "cibor_md"], P_EQ=private.iloc[:, 0], P_BOND=private.iloc[:, 1])
    if len(frame) != 311 or frame.isna().any().any():
        raise AssertionError("descriptive: expected 311 complete months")
    rows = []
    for column, asset_class, name, currency, hedge, panel in TABLE_ROWS:
        row = {"panel": panel, "asset_class": asset_class, "series": name, "currency": currency, "hedged": hedge}
        if column is not None:
            r = frame[column]
            row.update({"column": column, "annual_return_pct": 100 * ((1 + r).prod() ** (12 / len(r)) - 1),
                        "volatility_pct": 100 * r.std(ddof=1) * np.sqrt(12), "worst_month_pct": 100 * r.min(),
                        "worst_month": f"{r.idxmin():%Y-%m}", "correlation_with_msci_world": r.corr(frame["GDDUWI"])})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.loc[out["column"] == "GDDUWI", "correlation_with_msci_world"] = np.nan
    out.loc[out["column"] == "CIBOR", ["worst_month_pct", "worst_month"]] = [np.nan, ""]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_DIR / "tab_4_4_indices.csv", index=False, float_format="%.6f")
    print((DATA_DIR / "tab_4_4_indices.csv").relative_to(ROOT).as_posix())
    return out


def published_glide_path() -> pd.DataFrame:
    path = ROOT / "data" / "raw" / "sampension" / "sampension_glidepath.xlsx"
    table = pd.DataFrame(index=[english for _, english in PUBLISHED_ROWS])
    for sheet, name in (("Strategisk", "strategic"), ("Faktisk", "actual")):
        raw = pd.read_excel(path, sheet_name=sheet, header=3).set_index("Alder").reindex(
            columns=[danish for danish, _ in PUBLISHED_ROWS])
        weights = raw.columns[raw.notna().all()]
        if not raw.loc[[25, 50, 51], weights].eq(raw.loc[25, weights]).all().all():
            raise AssertionError(f"published glide path ({sheet}): ages 25, 50 and 51 differ")
        for label, age in GLIDE_TABLE_AGES:
            table[f"{name} {label}"] = 100 * raw.loc[age].to_numpy(dtype=float)
    assets = [english for _, english in PUBLISHED_ROWS if english not in ("Total", "Gross exposure")]
    for label, _ in GLIDE_TABLE_AGES:

        table.loc[assets, f"deviation {label}"] = (table.loc[assets, f"actual {label}"]
                                                   - table.loc[assets, f"strategic {label}"]).round(1)
    table.index.name = "asset_class"
    table.to_csv(DATA_DIR / "tab_4_1_glide_path_published.csv", float_format="%.1f")
    print((DATA_DIR / "tab_4_1_glide_path_published.csv").relative_to(ROOT).as_posix())
    return table


def glide_table_latex(published: pd.DataFrame) -> str:
    def num(v):
        return "" if pd.isna(v) else f"\\num{{{v:.1f}}}"
    lines = ["% Tab 4.1"]
    for asset, row in published.iterrows():
        if asset == "Total":
            lines.append(r"\midrule")
        brace = "\\groupbrace{{{}}}{{{}}} ".format(*GLIDE_TABLE_GROUPS[asset]) if asset in GLIDE_TABLE_GROUPS else ""
        lines.append(f"{brace}& {asset} & " + " & ".join(num(v) for v in row) + r" \\")
    return "\n".join(lines)


def latex_rows(table: pd.DataFrame) -> str:
    def num(v, digits=1):
        return "" if pd.isna(v) else f"\\num{{{v:.{digits}f}}}"
    def tex(s):
        return "" if pd.isna(s) else str(s).replace("%", r"\%")
    rows = table[table["panel"] == "Sampension portfolio"]
    lines = ["% Tab 4.3"]
    for row in rows.itertuples(index=False):
        lines.append(f"{tex(row.asset_class)} & {tex(row.series)} & {tex(row.currency)} & {tex(row.hedged)} \\\\")
    lines.append("% Tab 4.4")
    for row in rows[rows["column"].notna()].itertuples(index=False):
        lines.append(f"{tex(row.series)} & {num(row.annual_return_pct)} & {num(row.volatility_pct)} & "
                     f"{num(row.worst_month_pct)} & {num(row.correlation_with_msci_world, 2)} \\\\")
    return "\n".join(lines)


PIPELINE = (
    (0, 1, "S&P 500 total return,\ndaily from 1970", "4.4"),
    (1, 1, "Three features,\nstandardised, clipped", "5.1.1"),
    (2, 1, "18 candidate\nregime models", "5.1.2–5.1.5"),
    (3, 1, "Consensus, chosen\non 1985–2000", "5.3"),
    (3, 0, "Tilt: label of month m\nsets month m + 1", "6.1"),
    (2, 0, "5,000 bootstrap paths\nof 504 months", "6.2"),
    (1, 0, "Saver: contributions,\ncosts, PAL, CPI", "4.3, 6.2"),
    (0, 0, "Terminal wealth\nand drawdowns", "6.3"),
)

PIPELINE_PERIODS = (
    ("Estimation 1970–1985", "1970-01", "1985-09"),
    ("Validation 1985–2000", "1985-10", "2000-09"),
    ("Test 2000–2026: labels out of sample", "2000-10", "2026-08"),
)

TILT_GROUPS = (
    ("Tradable\nequities", portfolio.EQUITY_TICKERS),
    ("Government and\nmortgage bonds", ("NYKRINDX", "LEATTREU")),
    ("Credit", portfolio.CREDIT_TICKERS),
    ("Alternatives\n(not traded)", ("LPX50TR", "NMX30UT", "RUGL")),
    ("CIBOR loan", (LOAN,)),
)
TILT_AGES = range(25, 52)
BAND = 0.05


def fig_5_1_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(WIDTH, SHORT))
    ax.set_xlim(-0.05, 4.1)
    ax.set_ylim(-0.32, 2.3)
    ax.axis("off")
    w, h = 0.82, 0.62
    centre = {}
    for col, row, text, section in PIPELINE:
        x, y = col * 1.0, row * 1.25
        regime_side = row == 1
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor=C["light_blue"] if regime_side else C["light_sand"],
                                    edgecolor=style.STRESS_LINE if regime_side else C["dark_sand"], lw=0.8))
        ax.text(x + w / 2, y + h / 2 + 0.06, text, ha="center", va="center")
        ax.text(x + w / 2, y + 0.07, f"Section {section}", ha="center", va="bottom", fontsize=SMALL, color=style.MUTED)
        centre[(col, row)] = (x, y)
    arrow = dict(arrowstyle="-|>", color=style.RULE, lw=0.8, mutation_scale=9)
    for col in range(3):
        x, y = centre[(col, 1)]
        ax.annotate("", xy=(x + 1.0, y + h / 2), xytext=(x + w, y + h / 2), arrowprops=arrow)
    x, y = centre[(3, 1)]
    ax.annotate("", xy=(x + w / 2, h), xytext=(x + w / 2, y), arrowprops=arrow)
    for col in (3, 2, 1):
        x, y = centre[(col, 0)]
        ax.annotate("", xy=(x - 1.0 + w, y + h / 2), xytext=(x, y + h / 2), arrowprops=arrow)
    ax.text(3 + w / 2 + 0.06, (h + 1.25) / 2, "Accuracy against\nfour references\n(Section 5.2)", ha="left",
            va="center", color=style.STRESS_LINE)

    months = [len(pd.period_range(a, b, freq="M")) for _, a, b in PIPELINE_PERIODS]
    x, span, y0, bar = 0.0, 3 + w, 1.25 + h + 0.12, 0.2
    for (label, _, _), n, shade in zip(PIPELINE_PERIODS, months,
                                       (C["very_light_blue"], C["mid_light_blue"], C["light_blue"])):
        width = span * n / sum(months)
        ax.add_patch(plt.Rectangle((x, y0), width, bar, facecolor=shade, edgecolor=style.STRESS_LINE, lw=0.6))
        ax.text(x + width / 2, y0 + bar / 2, label, ha="center", va="center", fontsize=SMALL)
        x += width
    ax.text(0, -0.12, "Simulation: the 311 analysis months, 2000-10 to 2026-08, drawn in 36-month blocks",
            ha="left", va="top", color=C["dark_sand"])
    table = pd.DataFrame([{"column": c, "row": r, "text": t.replace("\n", " "), "section": s}
                          for c, r, t, s in PIPELINE])
    return save(fig, "fig_5_1_pipeline", table)


def tilt_weights() -> pd.DataFrame:
    gp = pd.read_csv(PROCESSED / "static_benchmark_glidepath_model_by_age.csv", index_col="Alder")
    flat = gp.loc[TILT_AGES]
    if not flat.eq(flat.iloc[0]).all().all():
        raise AssertionError("tilt: the glide path is not the same at every age from 25 to 51")
    bench = flat.iloc[0]
    states = {"A": bench, "C, calm": portfolio.tilted_weights(bench, BAND),
              "C, stressed": portfolio.tilted_weights(bench, -BAND)}
    rows = []
    for state, w in states.items():
        if not np.isclose(w.sum(), 1, atol=1e-6):
            raise AssertionError(f"tilt: {state} does not sum to 1")
        for group, tickers in TILT_GROUPS:
            rows.append({"investor": "Sampension portfolio", "state": state, "group": group.replace("\n", " "),
                         "weight_pct": 100 * w[list(tickers)].sum()})
    eq = {s: 100 * states[s][list(portfolio.EQUITY_TICKERS)].sum() for s in states}
    if not (np.isclose(eq["C, calm"] - eq["A"], 100 * BAND) and np.isclose(eq["A"] - eq["C, stressed"], 100 * BAND)):
        raise AssertionError("tilt: the equity share does not move by the band")
    return pd.DataFrame(rows)


MECHANISM_AGES = (45, 67)
MECHANISM_PATH_FROM = 25
FIG_6_1_PATH = DATA_DIR / "fig_6_1_input_path.csv"


def fig_6_1_inputs() -> None:
    from src import variant_figures
    active = model_variants.current()
    try:
        model_variants.use(model_variants.MAIN_MODEL)
        out = simulate_strategies.out_dir()
        samples = pd.read_parquet(out / f"{simulate_strategies.SAMPLE}.parquet")
        runs = pd.read_parquet(simulate_strategies.output_paths()[0])
        for t, what in ((samples, "sample_paths.parquet"), (runs, "runs.parquet")):
            model_variants.check_tagged(t, what)
    finally:
        model_variants.use(active)
    path_id = variant_figures.illustrative_path(samples, runs, (MECHANISM_PATH_FROM - simulate_strategies.START_AGE) * 12)
    first = (MECHANISM_AGES[0] - simulate_strategies.START_AGE) * 12
    base = simulate_strategies.BASE
    c = samples[(samples["path_id"] == path_id) & (samples["strategy"] == "C") & (samples["delta_max"] == base["delta_max"])
                & (samples["rebal_freq"] == base["rebal_freq"]) & (samples["month"] >= first)].sort_values("month")
    table = pd.DataFrame({"path_id": path_id, "month": c["month"].to_numpy(), "age": c["age"].to_numpy(),
                          "glide_path_equity_pct": 100 * c["benchmark_equity_weight"].to_numpy(),
                          "consensus_equity_pct": 100 * c["equity_weight"].to_numpy(),
                          "stressed": (c["signal_label"].to_numpy() == portfolio.STRESSED).astype(int)})
    table = table.astype({"path_id": int})
    if FIG_6_1_PATH.exists():
        pd.testing.assert_frame_equal(pd.read_csv(FIG_6_1_PATH, float_precision="round_trip"), table, check_exact=True,
                                      check_dtype=False)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(FIG_6_1_PATH, index=False, float_format="%.17g")
    print(FIG_6_1_PATH.relative_to(ROOT).as_posix(), len(table), "rows, path", path_id)


def inputs() -> None:
    fig_3_1_inputs()
    fig_6_1_inputs()


def fig_6_1_mechanism(trial: str | None = None) -> Path:
    t = pd.read_csv(FIG_6_1_PATH)
    delta = simulate_strategies.BASE["delta_max"]
    months = t["month"].to_numpy()
    edges = simulate_strategies.START_AGE + np.append(months, months[-1] + 1) / 12
    bench, equity = t["glide_path_equity_pct"].to_numpy(), t["consensus_equity_pct"].to_numpy()
    stressed = t["stressed"].to_numpy()
    step = lambda y: np.append(y, y[-1])
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    spells = np.flatnonzero(np.diff(np.concatenate(([0], stressed, [0]))))
    for k, (a, b) in enumerate(zip(spells[::2], spells[1::2])):
        ax.axvspan(edges[a], edges[b], color=style.STRESS_SHADE, lw=0, zorder=1,
                   label="Consensus stressed" if k == 0 else None)
    ax.fill_between(edges, step(bench - 100 * delta), step(bench + 100 * delta), step="post", color=style.FILL["A"],
                    alpha=0.5, lw=0, zorder=2, label=f"±{100 * delta:g}pp band")
    ax.step(edges, step(bench), where="post", color=style.LINE["A"], ls=style.LINES["A"][0], lw=1.2, zorder=3,
            label="Benchmark")
    ax.step(edges, step(equity), where="post", color=style.LINE["C"], lw=1.2, zorder=4, label="Consensus")
    ax.set_xlim(*MECHANISM_AGES)
    ax.set_xticks([a for a in (25, 30, 35, 40, 45, 50, 55, 60, 67) if a >= MECHANISM_AGES[0]])
    ax.set_ylim(0, 70)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("Age")
    ax.set_ylabel("Tradable equity share, %")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=4, fontsize=SMALL)
    long = sum(b - a >= 2 for a, b in zip(spells[::2], spells[1::2]))
    print(f"mechanism: path {t['path_id'].iloc[0]}, {stressed.mean():.0%} of months stressed, "
          f"{long} spells of two months or more")
    return save(fig, "fig_6_1_mechanism", t, trial)


def fig_c_1_consensus_training() -> Path:
    return consensus_regime("training")


def consensus_regime(period: str) -> Path:
    name = model_variants.MAIN_MODEL
    first, split = pd.Timestamp("1970-01-01"), results_slides.analysis_split()
    index = results_slides.spx().loc[first:split] if period == "training" else results_slides.spx().loc[split:]
    window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
    count = results_slides.daily_count(name).loc[window]
    monthly = results_slides.labels_of(name).loc[window]
    n = len(model_variants.counted(name))
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, TWO_PANEL), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    for s, e in regime_figure.stressed_spans(monthly, "monthly"):
        axes[0].axvspan(s, e, color=style.STRESS_SHADE, lw=0, zorder=0)
    axes[0].semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=0.9)
    axes[0].set_ylabel("S&P 500 total return\n(log scale)")
    episodes = regime.TRAINING_EPISODES if period == "training" else [
        ("2018" if name == "Q4 2018" else name, s, e) for name, s, e in regime.ANALYSIS_EPISODES]
    regime_figure._mark_episodes(axes[0], episodes, index.index[0], fontsize=SMALL)
    axes[1].fill_between(count.index, 0, count.to_numpy(), step="post", color=style.STRESS_LAYER, alpha=0.6, lw=0)
    axes[1].step(count.index, count.to_numpy(), where="post", color=style.STRESS_LINE, lw=0.4)
    axes[1].set_ylim(0, n + 0.3)
    axes[1].set_yticks(range(n + 1))
    axes[1].set_ylabel("Members\nstressed")
    axes[1].set_xlim(index.index[0], index.index[-1])
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=0.9, label="S&P 500 total return index"),
               Patch(color=style.STRESS_SHADE, lw=0, label=f"Months de-risked (all {n} stressed at month end)"),
               Line2D([], [], color=regime_figure.EPISODE_COLOUR, lw=3, label="Stress episode (our list)"),
               Patch(color=style.STRESS_LAYER, alpha=0.6, lw=0, label="Members stressed that day (lower panel)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    out = pd.DataFrame({"members_stressed": count}).join(monthly.rename("month_label").resample("D").ffill(), how="left")
    stem = "fig_c_1_consensus_training" if period == "training" else "fig_5_2_consensus_analysis"
    print(f"{stem}: de-risked in {monthly.mean():.1%} of months; members agree (0 or {n}) on "
          f"{count.isin([0, n]).mean():.1%} of days")
    return save(fig, stem, out.reset_index())


def regime_trial_panels(monthly: pd.Series, lower: bool):
    index = results_slides.spx().loc[results_slides.analysis_split():]

    monthly = monthly.loc[index.index[0].to_period("M").start_time:index.index[-1] + pd.offsets.MonthEnd(0)]
    if lower:
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, TWO_PANEL), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    else:
        fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
        axes = [ax]
    for s, e in regime_figure.stressed_spans(monthly, "monthly"):
        axes[0].axvspan(s, e, color=style.STRESS_SHADE, lw=0, zorder=0)
    axes[0].semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=0.9)
    axes[0].set_ylabel("S&P 500 total return\n(log scale)")
    episodes = [("2018" if name == "Q4 2018" else name, s, e) for name, s, e in regime.ANALYSIS_EPISODES]
    regime_figure._mark_episodes(axes[0], episodes, index.index[0], fontsize=SMALL)
    axes[-1].set_xlim(index.index[0], index.index[-1])
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=0.9, label="S&P 500 total return index"),
               Line2D([], [], color=regime_figure.EPISODE_COLOUR, lw=3, label="Stress episode (our list)")]
    return fig, axes, handles, index, monthly


def share_panel(ax, series: pd.Series, line: float, label: str) -> None:
    ax.fill_between(series.index, 0, series.to_numpy(), step="post", color=style.STRESS_LAYER, alpha=0.6, lw=0)
    ax.step(series.index, series.to_numpy(), where="post", color=style.STRESS_LINE, lw=0.4)
    ax.axhline(line, color=style.RULE, lw=0.8, ls="--")
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel(label)


def trial_legend(fig, handles: list) -> None:
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)


def fig_5_hmm_analysis(trial: str | None = "") -> Path:
    return hmm_analysis(model_variants.subdir("labels", "hmm_returns"), "fig_5_hmm_analysis", trial)


def fig_5_hmm_analysis_classic() -> Path:
    return hmm_analysis(ROOT / "results" / "variants" / "hmm_raw_returns_vol" / "labels", "fig_5_hmm_analysis",
                        "classic")


def hmm_analysis(labels_dir: Path, figure: str, trial: str | None) -> Path:
    monthly_labels = pd.read_csv(labels_dir / "labels_monthly.csv", index_col="Date", parse_dates=True)["label"]
    fig, axes, handles, index, monthly = regime_trial_panels(monthly_labels.astype(int), lower=True)
    daily = pd.read_csv(labels_dir / "labels_daily.csv", index_col="Date", parse_dates=True)
    prob = daily["p_stressed"].loc[index.index[0]:index.index[-1]]
    share_panel(axes[1], prob, 0.5, "Probability\nof stress")
    handles = [handles[0], Patch(color=style.STRESS_SHADE, lw=0, label="Months labelled stressed by the HMM"),
               handles[1], Patch(color=style.STRESS_LAYER, alpha=0.6, lw=0,
                                 label="Filtered probability of the stressed state (lower panel)")]
    trial_legend(fig, handles)
    switches = int((monthly.diff().abs() == 1).sum())
    print(f"{figure}{'_' + trial if trial else ''}: stressed in {monthly.mean():.1%} of {len(monthly)} months; "
          f"{switches} switches, {12 * switches / len(monthly):.2f} a year")
    out = pd.DataFrame({"p_stressed": prob}).join(monthly.rename("month_label").resample("D").ffill(), how="left")
    return save(fig, figure, out.reset_index(), trial)


def fig_5_2_consensus_analysis_trial(kind: str) -> Path:
    name = model_variants.MAIN_MODEL
    n = len(model_variants.counted(name))
    fig, axes, handles, index, monthly = regime_trial_panels(results_slides.labels_of(name), lower=kind == "share")
    count = results_slides.daily_count(name).loc[index.index[0]:index.index[-1]]
    handles = [handles[0], Patch(color=style.STRESS_SHADE, lw=0, label=f"Months de-risked (all {n} stressed at month end)"),
               handles[1]]
    out = pd.DataFrame({"members_stressed": count, "share_stressed": count / n})
    if kind == "share":
        share_panel(axes[1], count / n, 1, "Share of members\nstressed")
        handles.append(Patch(color=style.STRESS_LAYER, alpha=0.6, lw=0,
                             label="Share of members stressed that day (lower panel)"))
    else:
        out = out[[]]
    trial_legend(fig, handles)
    out = out.join(monthly.rename("month_label").resample("D").ffill(), how="left")
    return save(fig, "fig_5_2_consensus_analysis", out.reset_index(), kind)


def references() -> pd.DataFrame:
    table = pd.read_csv(ROOT / "results" / "diagnostics" / "selection_storyline" / "tables" / "reference_phases.csv",
                        comment="#")
    out = pd.DataFrame({"reference": table["reference"].replace({"stress episodes": "Our stress episodes"}),
                        "period": table["period"], "phases": table["phases"],
                        "mean_months": table["mean_months_in_period"], "share_pct": 100 * table["share_positive"]})
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_DIR / "tab_5_1_references.csv", index=False, float_format="%.4f")
    print((DATA_DIR / "tab_5_1_references.csv").relative_to(ROOT).as_posix())
    print(out.round(1).to_string(index=False))
    return out


TRAINING, ANALYSIS = ("1970-01-01", "2000-09-01"), ("2000-10-01", "2026-08-01")
GAMMAS = (2, 5, 10)
STATE_NAMES = {0: "calm", 1: "stressed"}
STATES_YLIM = (-15, 30)

INTERVAL_STYLE = {"fmt": "none", "ecolor": style.RULE, "elinewidth": 0.9, "capsize": 3, "capthick": 0.9}


def monthly_excess(daily_returns: pd.Series, dtb3: pd.Series) -> pd.Series:
    dates = daily_returns.index
    rf = (dtb3.reindex(dates, method="ffill").shift(1) / 100 * dates.to_series().diff().dt.days / build_data.DAY_COUNT)
    month = dates.to_period("M")
    out = (1 + daily_returns).groupby(month).prod() - ((1 + rf.fillna(0)).groupby(month).prod())
    out.index = out.index.to_timestamp()
    return out


def equity_bond_monthly() -> pd.DataFrame:
    market = pd.read_csv(PROCESSED / "training_daily_market_series.csv", index_col="Date", parse_dates=True)
    spx = pd.read_csv(PROCESSED / "training_daily_spx_total_return.csv", index_col="Date", parse_dates=True)["SPX_TR"]
    dtb3 = market["DTB3"].dropna()
    equity = monthly_excess(spx.dropna().pct_change().iloc[1:], dtb3)
    bond = monthly_excess(build_data.treasury_10y_returns(market["DGS10"]).iloc[1:], dtb3)
    label = results_slides.labels_of(model_variants.MAIN_MODEL)
    return pd.DataFrame({"equity": equity, "bond": bond, "label_prev": label.shift(1, freq="MS")}).dropna(
        subset=["equity", "bond"])


def state_moments() -> pd.DataFrame:
    monthly = equity_bond_monthly()
    rows = []
    for period, (first, last) in (("1970-2000", TRAINING), ("2000-2026", ANALYSIS)):
        sample = monthly.loc[first:last].dropna(subset=["label_prev"])
        everything = monthly.loc[first:last, "equity"]
        mu_labelled = 12 * sample["equity"].mean()
        groups = [(STATE_NAMES[int(state)], group["equity"]) for state, group in sample.groupby("label_prev")]
        for state, x in [*groups, ("all months", everything)]:
            n = len(x)
            mu, sigma = 12 * x.mean(), np.sqrt(12) * x.std(ddof=1)
            row = {"period": period, "state": state, "months": n, "mu_excess": mu,
                   "mu_se": np.sqrt(12) * sigma / np.sqrt(n), "sigma": sigma, "sigma_se": sigma / np.sqrt(2 * (n - 1))}
            row.update({f"merton_gamma{g}": mu / (g * sigma**2) for g in GAMMAS})

            row.update({f"merton_common_mean_gamma{g}": mu_labelled / (g * sigma**2) for g in GAMMAS})
            rows.append(row)
        calm, stressed = (sample.loc[sample["label_prev"] == s, "equity"] for s in (0, 1))
        t = (calm.mean() - stressed.mean()) / np.sqrt(calm.var() / len(calm) + stressed.var() / len(stressed))
        print(f"tab_3_1 {period}: t (calm - stressed) = {t:.2f}, variance ratio = {stressed.var() / calm.var():.2f}")
    out = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA_DIR / "tab_3_1_merton.csv", index=False, float_format="%.6f")
    print((DATA_DIR / "tab_3_1_merton.csv").relative_to(ROOT).as_posix())
    print(out.round(3).to_string(index=False))
    return out


def fig_3_3_states(moments: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL), sharey=True)
    moments = moments[moments["state"].isin(["calm", "stressed"])]
    for value, se in (("mu_excess", "mu_se"), ("sigma", "sigma_se")):
        low, high = 100 * (moments[value] - 1.96 * moments[se]), 100 * (moments[value] + 1.96 * moments[se])
        if low.min() < STATES_YLIM[0] or high.max() > STATES_YLIM[1]:
            raise AssertionError(f"fig_3_3: an interval of {value} leaves the axis {STATES_YLIM}")
    periods = list(dict.fromkeys(moments["period"]))
    colours = {"calm": (C["sand"], C["dark_sand"]), "stressed": (C["blue"], C["dark_blue"])}
    for ax, (value, se, label) in zip(axes, (("mu_excess", "mu_se", "Mean excess return, % a year"),
                                             ("sigma", "sigma_se", "Volatility, % a year"))):
        for i, period in enumerate(periods):
            for j, state in enumerate(("calm", "stressed")):
                r = moments[(moments["period"] == period) & (moments["state"] == state)].iloc[0]
                x = i + (j - 0.5) * 0.36
                fill, edge = colours[state]
                ax.bar(x, 100 * r[value], width=0.34, color=fill, edgecolor=edge, lw=0.6,
                       label=f"After a {state} month" if i == 0 else None)
                ax.errorbar(x, 100 * r[value], yerr=196 * r[se], **INTERVAL_STYLE)
        ax.axhline(0, color=style.RULE, lw=0.7)
        ax.set_xticks(range(len(periods)), [p.replace("-", "–") for p in periods])
        ax.set_ylabel(label)
        ax.tick_params(axis="y", labelleft=True)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(*STATES_YLIM)
    axes[0].set_yticks(np.arange(STATES_YLIM[0], STATES_YLIM[1] + 1, 5))

    interval = axes[0].errorbar([np.nan], [np.nan], yerr=[1.0], label="95% confidence interval", **INTERVAL_STYLE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False,
               handler_map={type(interval): HandlerErrorbar(yerr_size=0.8)})
    return save(fig, "fig_3_3_states", moments)


def fig_3_2_frontier() -> Path:
    sample = equity_bond_monthly().loc[TRAINING[0]:TRAINING[1], ["equity", "bond"]]
    mu, cov = 12 * sample.mean().to_numpy(), 12 * sample.cov().to_numpy()
    w = np.linspace(-0.4, 1.6, 401)
    weights = np.column_stack([w, 1 - w])
    frontier_mu, frontier_sd = weights @ mu, np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
    direction = np.linalg.solve(cov, mu)
    tangency = direction / direction.sum()
    t_mu, t_sd = tangency @ mu, np.sqrt(tangency @ cov @ tangency)
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    ax.plot(100 * frontier_sd, 100 * frontier_mu, color=C["dark_sand"], lw=1.4,
            label="Frontier of the S&P 500 and the 10-year Treasury")
    reach = 1.15 * max(frontier_sd.max(), np.sqrt(direction @ cov @ direction) / min(GAMMAS))
    ax.plot([0, 100 * reach], [0, 100 * reach * t_mu / t_sd], color=C["dark_blue"], lw=1.4,
            label="Capital market line")
    ax.scatter([0], [0], color=style.RULE, zorder=5, s=18)
    ax.annotate("Risk-free asset", (0, 0), xytext=(6, 4), textcoords="offset points")
    points = [("S&P 500", 1.0), ("10-year Treasury", 0.0)]
    for name, share in points:
        x = np.array([share, 1 - share])
        ax.scatter(100 * np.sqrt(x @ cov @ x), 100 * x @ mu, color=C["dark_sand"], zorder=5, s=18)
        ax.annotate(name, (100 * np.sqrt(x @ cov @ x), 100 * x @ mu), xytext=(5, -3), textcoords="offset points")
    ax.scatter(100 * t_sd, 100 * t_mu, color=C["dark_blue"], zorder=6, s=30, marker="D")
    ax.annotate(f"Tangency portfolio\n({100 * tangency[0]:.0f}% equities)", (100 * t_sd, 100 * t_mu),
                xytext=(-8, 10), textcoords="offset points", ha="right")
    rows = []
    for gamma in GAMMAS:
        merton = direction / gamma
        sd, m = np.sqrt(merton @ cov @ merton), merton @ mu
        ax.scatter(100 * sd, 100 * m, color=C["blue"], edgecolor=C["dark_blue"], zorder=6, s=26)
        ax.annotate(f"γ = {gamma}", (100 * sd, 100 * m), xytext=(5, -11), textcoords="offset points")
        rows.append({"gamma": gamma, "equity": merton[0], "bond": merton[1], "risk_free": 1 - merton.sum(),
                     "mu_excess": m, "sigma": sd})
    ax.set_xlim(0, 100 * reach)
    ax.set_ylim(min(0, 100 * frontier_mu.min()) - 0.5, 100 * reach * t_mu / t_sd + 0.5)
    ax.set_xlabel("Volatility, % a year")
    ax.set_ylabel("Expected excess return, % a year")
    ax.legend(loc="upper left", frameon=False)
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"gamma": np.nan, "equity": tangency[0], "bond": tangency[1], "risk_free": 0.0,
                             "mu_excess": t_mu, "sigma": t_sd}
    print(f"fig_3_2: tangency {tangency.round(3)}, Sharpe ratio {t_mu / t_sd:.2f}")
    print(table.round(3).to_string(index=False))
    return save(fig, "fig_3_2_frontier", table)


FIG_3_1_PATH_ID = 3896
FIG_3_1_PATH = DATA_DIR / "fig_3_1_input_path.csv"
FIG_3_1_WEALTH = DATA_DIR / "fig_3_1_input_wealth.csv"


def fig_3_1_inputs(path_id: int = FIG_3_1_PATH_ID) -> None:
    sim = model_variants.ROOT / "results" / "variants" / model_variants.MAIN_MODEL / "simulation"

    model_variants.use(model_variants.MAIN_MODEL)
    paths = simulate_strategies.sample_paths(simulate_strategies.setup(simulate_strategies.N_PATHS), np.array([path_id]))
    one = paths[(paths["strategy"] == "A") & (paths["rebal_freq"] == "monthly") & (paths["path_id"] == path_id)]
    one = one.sort_values("month")[["path_id", "month", "monthly_return"]].reset_index(drop=True)
    runs = pd.read_parquet(sim / "runs.parquet", columns=["path_id", "strategy", "delta_max", "rebal_freq", "split",
                                                          "hedge", "alternatives", "terminal_wealth"])
    base = simulate_strategies.BASE
    wealth = runs[(runs["strategy"] == "A") & (runs["rebal_freq"] == base["rebal_freq"])
                  & (runs["split"] == base["split"]) & (runs["hedge"] == base["hedge"])
                  & (runs["alternatives"] == base["alternatives"])][["path_id", "terminal_wealth"]]
    wealth = wealth.sort_values("path_id").reset_index(drop=True)
    for table, path in ((one, FIG_3_1_PATH), (wealth, FIG_3_1_WEALTH)):
        table = table.astype({"path_id": int})
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"), table, check_exact=True, check_dtype=False)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.17g")
        print(path.relative_to(ROOT).as_posix(), len(table), "rows")


def fig_3_1_risk_measures(path_id: int = FIG_3_1_PATH_ID) -> Path:
    one = pd.read_csv(FIG_3_1_PATH, float_precision="round_trip")
    if set(one["path_id"]) != {path_id}:
        raise AssertionError(f"fig_3_1: {FIG_3_1_PATH.name} holds path {sorted(set(one['path_id']))}, not {path_id}")
    one = one.sort_values("month")
    index = np.exp(np.log1p(one["monthly_return"].to_numpy()).cumsum())
    index = np.concatenate([[1.0], index])
    age = 25 + np.arange(len(index)) / 12
    drawdown = index / np.maximum.accumulate(index) - 1
    trough = int(drawdown.argmin())
    peak = int(index[:trough + 1].argmax())
    n, final, window = len(index) - 1, simulate_strategies.FINAL_YEARS_MONTHS, 12
    starts = np.arange(n - final, n - window + 1)
    worst = int(starts[np.argmin(index[starts + window] / index[starts] - 1)])
    wealth = pd.read_csv(FIG_3_1_WEALTH, float_precision="round_trip")["terminal_wealth"].to_numpy() / 1e6
    if len(wealth) != 5000:
        raise AssertionError(f"fig_3_1: {len(wealth)} paths of Strategy A, not 5,000")
    ordered = np.sort(wealth)
    k = int(round(0.05 * len(ordered)))
    var5, cvar5 = ordered[k - 1], ordered[:k].mean()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.axvspan(age[n - final], age[n], color=style.NEUTRAL_SHADE, lw=0, zorder=0, label="Final 20 years")
    ax.plot(age, index, color=style.LINE["A"], lw=1.2, label="Return index, Strategy A")
    ax.plot([age[peak], age[trough]], [index[peak], index[trough]], color=C["dark_blue"], lw=0, marker="o", ms=4)
    ax.annotate("", xy=(age[trough], index[trough]), xytext=(age[trough], index[peak]),
                arrowprops={"arrowstyle": "<->", "color": C["dark_blue"], "lw": 1.0})
    ax.hlines(index[peak], age[peak], age[trough], color=C["dark_blue"], lw=0.7, ls=":")
    ax.annotate(f"Maximum drawdown\n{100 * drawdown[trough]:.0f}%", (age[trough], np.sqrt(index[peak] * index[trough])),
                xytext=(6, 0), textcoords="offset points", va="center", color=C["dark_blue"])
    ax.plot(age[worst:worst + window + 1], index[worst:worst + window + 1], color=C["dark_green"], lw=2.4,
            label="Worst 12 months of the final 20 years")
    ax.annotate(f"{100 * (index[worst + window] / index[worst] - 1):.0f}%", (age[worst + window], index[worst + window]),
                xytext=(4, -12), textcoords="offset points", color=C["dark_green"])
    ax.set_yscale("log")
    ax.set_xlim(25, 67)
    ax.set_xticks([25, 35, 45, 55, 67])
    ax.set_xlabel("Age")
    ax.set_ylabel("Return index (log scale)")
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    ax.hist(wealth, bins=60, color=C["sand"], edgecolor=C["dark_sand"], lw=0.3)
    ax.hist(wealth[wealth <= var5], bins=np.histogram_bin_edges(wealth, bins=60), color=C["blue"],
            edgecolor=C["dark_blue"], lw=0.3, label="Worst 5% of paths")
    for value, name, ls in ((var5, "VaR 5%", "--"), (cvar5, "CVaR 5%", "-")):
        ax.axvline(value, color=C["dark_blue"], lw=1.0, ls=ls, label=f"{name}: {value:.1f}m")
    ax.set_xlabel("Terminal wealth, m DKK (2024 prices)")
    ax.set_ylabel("Paths")
    ax.set_xlim(0, np.quantile(wealth, 0.995))
    ax.legend(loc="upper right", frameon=False)
    print(f"fig_3_1: path {path_id}: max drawdown {drawdown[trough]:.3f} at age {age[trough]:.1f}, worst 12 months "
          f"{index[worst + window] / index[worst] - 1:.3f} ending at age {age[worst + window]:.1f}; terminal wealth "
          f"median {np.median(wealth):.2f}m, VaR 5% {var5:.2f}m, CVaR 5% {cvar5:.2f}m")
    table = pd.DataFrame({"age": age, "return_index": index, "drawdown": drawdown})
    table["worst_12m_window"] = (np.arange(len(index)) >= worst) & (np.arange(len(index)) <= worst + window)
    return save(fig, "fig_3_1_risk_measures", table)


DECK = ROOT / "presentation" / "2026-10-15" / "figure_data"


BAND_EXTENSION = ROOT / "results" / "diagnostics" / "band_extension" / "tables" / "bands.csv"
BAND_RETIREMENT = ROOT / "results" / "diagnostics" / "band_retirement" / "tables" / "retirement_timing.csv"


def deck(name: str) -> pd.DataFrame:
    return pd.read_csv(DECK / f"{name}.csv", comment="#", encoding="utf-8-sig")


UTILITY = ROOT / "results" / "diagnostics" / "utility" / "tables" / "utility.csv"
CE_GAMMAS = (2, 5, 10)


def certainty_equivalent_gains() -> pd.DataFrame:
    u = pd.read_csv(UTILITY, comment="#")
    t = u[u["portfolio"] == "institutional"]
    pick = lambda v, s: t[(t["variant"] == v) & (t["strategy"] == s)].iloc[0]
    a = pick("all", "A")
    rows = []
    for s, v in (("B", "all"), ("C", model_variants.MAIN_MODEL), ("D", "all")):
        r = pick(v, s)
        for g in CE_GAMMAS:
            rows.append({"investor": "institutional", "strategy": s, "gamma": g,
                         "ce": r[f"ce_gamma{g}"] / 1e6, "ce_reference": a[f"ce_gamma{g}"] / 1e6,
                         "ce_gain": (r[f"ce_gamma{g}"] - a[f"ce_gamma{g}"]) / 1e6})
    return pd.DataFrame(rows)


CONTROL_NAMES = {"B": "B: momentum", "C": "C: Consensus", "D": "D: volatility control"}


UTILITY_GRID = ROOT / "results" / "diagnostics" / "utility" / "tables" / "grid.csv"


def fig_6_2_certainty_equivalent(trial: str | None = None) -> Path:
    grid = pd.read_csv(UTILITY_GRID, comment="#").set_index("gamma")
    check = certainty_equivalent_gains().set_index(["strategy", "gamma"])["ce_gain"]
    for (s, g), v in check.items():
        if not np.isclose(grid.loc[g, f"ce_{s}_minus_a"] / 1e6, v, rtol=1e-9):
            raise AssertionError(f"certainty equivalent: grid.csv differs from utility.csv for {s} at gamma {g}")
    table = pd.DataFrame([{"strategy": s, "gamma": g, "ce_gain": grid.loc[g, f"ce_{s}_minus_a"] / 1e6}
                          for s in ("B", "C", "D") for g in grid.index])
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    for s in ("C", "B", "D"):
        r = table[table["strategy"] == s]
        ax.plot(r["gamma"], r["ce_gain"], ls=style.LINES[s][0], color=style.LINE[s], label=CONTROL_NAMES[s],
                zorder=3 if s == "C" else 2)
    ax.axhline(0, color=style.RULE, lw=0.8)
    ax.annotate("A: the glide path", (grid.index.max(), 0), xytext=(-3, 3), textcoords="offset points", ha="right",
                va="bottom", fontsize=SMALL, color=style.MUTED)
    ticks = [1, 2, 5, 10, 15]
    ax.set_xticks(ticks, [str(g) for g in ticks])
    ax.set_xlim(grid.index.min(), grid.index.max())
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Relative risk aversion, γ")
    ax.set_ylabel("Certainty equivalent against A, m DKK")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.1f}".replace("-", "−"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=3, fontsize=SMALL)
    return save(fig, "fig_6_2_certainty_equivalent", table, trial)


TIMING_SERIES = (("Consensus", "Consensus (C)"), ("B (momentum)", "Momentum (B)"),
                 ("D (volatility control)", "Volatility control (D)"))


def fig_6_3_timing() -> Path:
    table = deck("12_timing_decomposition")
    table = table[table["strategy"].isin([key for key, _ in TIMING_SERIES]) & (table["investor"] == "institutional")]
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    t = table.set_index("strategy")
    parts = t.loc[[key for key, _ in TIMING_SERIES], ["exposure", "timing"]].astype(float) / 1e3
    lo, hi = parts.clip(upper=0).sum(axis=1).min(), parts.clip(lower=0).sum(axis=1).max()
    span = hi - lo
    for y, (key, _) in enumerate(TIMING_SERIES):
        r = t.loc[key, ["total", "exposure", "timing"]].astype(float) / 1e3
        main = key == "Consensus"
        pos = neg = 0.0
        for part, colour, text in (("exposure", style.EXPOSURE, style.TEXT), ("timing", style.TIMING, style.BACKGROUND)):
            v = r[part]
            left = pos if v >= 0 else neg
            ax.barh(y, v, left=left, height=0.55, color=colour, edgecolor=style.TEXT if main else "none",
                    lw=1.0 if main else 0, zorder=2, label=part.capitalize() if y == 1 else None)
            value = f"{v:,.0f}".replace("-", "−")
            if abs(v) >= 0.02 * len(value) * span:
                ax.text(left + v / 2, y, value, ha="center", va="center", color=text,
                        fontsize=SMALL, fontweight="bold" if main else "normal", zorder=4)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot(r["total"], y, "o", ms=5, color=style.TEXT, mec=style.BACKGROUND, mew=0.8, zorder=5,
                label="Total" if y == 1 else None)
        right = r["total"] >= 0
        ax.annotate(f"{r['total']:,.0f}".replace("-", "−"), (pos if right else neg, y),
                    xytext=(6 if right else -6, 0), textcoords="offset points", ha="left" if right else "right",
                    va="center", fontweight="bold" if main else "normal", zorder=5)
    ax.axvline(0, color=style.RULE, lw=0.8, zorder=3)
    ax.set_xlim(lo - 0.12 * span, hi + 0.1 * span)
    ax.set_ylim(len(TIMING_SERIES) - 0.4, -0.6)
    ax.set_yticks(range(len(TIMING_SERIES)), [name for _, name in TIMING_SERIES])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Terminal wealth against A, thousand DKK")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}".replace("-", "−"))
    ax.grid(axis="y", visible=False)
    for label in ax.get_yticklabels():
        if label.get_text().startswith("Consensus"):
            label.set_fontweight("bold")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("Exposure", "Timing", "Total")]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="outside lower center", ncols=3,
               frameon=False)
    return save(fig, "fig_6_3_timing", table)


def band_curves() -> pd.DataFrame:
    deck_bands = deck("13_band_sensitivity").set_index(["series", "metric", "delta_max"])["mean"]
    wide = pd.read_csv(BAND_EXTENSION, comment="#")
    series = {"C - A": "consensus_5", "B - A": "B", "D - A": "D"}
    wide = wide[wide["metric"].isin(["terminal_wealth", "max_drawdown"]) & wide["comparison"].isin(series)]
    wide = wide.assign(series=wide["comparison"].map(series))[["series", "metric", "delta_max", "mean"]]
    for _, row in wide[wide["delta_max"] <= 0.3].iterrows():
        if not np.isclose(deck_bands.loc[(row["series"], row["metric"], row["delta_max"])], row["mean"], rtol=1e-5):
            raise AssertionError(f"band: the deck and band_extension differ for {row['series']} at {row['delta_max']}")
    zero = pd.DataFrame([{"series": s, "metric": m, "delta_max": 0.0, "mean": 0.0}
                         for s in series.values() for m in ("terminal_wealth", "max_drawdown")])
    return pd.concat([zero, wide], ignore_index=True)


def fig_6_4_band() -> Path:
    table = band_curves()
    series = (("consensus_5", "C (Consensus)", "C"), ("B", "B (momentum)", "B"), ("D", "D (volatility control)", "D"))
    widest = table["delta_max"].max()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL))
    for ax, (metric, scale, label) in zip(axes, (("terminal_wealth", 1e-6, "Terminal wealth against A, m DKK"),
                                                 ("max_drawdown", 100, "Maximum drawdown against A, pp"))):
        for key, name, s in series:
            t = table[(table["series"] == key) & (table["metric"] == metric)].sort_values("delta_max")
            ls, marker = style.LINES[s]
            ax.plot(100 * t["delta_max"], scale * t["mean"], ls=ls, marker=marker, ms=4, color=style.LINE[s], label=name)
        for x, y, dy, text in ((5, 1, -10, "±5pp band"), (100 * widest, 0.6, 0, "widest band")):
            ax.axvline(x, color=style.MUTED, lw=0.8, ls=":")
            ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(3 if x < 30 else -3, dy),
                        textcoords="offset points", ha="left" if x < 30 else "right", va="baseline",
                        fontsize=SMALL, color=style.MUTED)
        ax.axhline(0, color=style.RULE, lw=0.7)
        ticks = [0, 5, 10, 20, 30, 40, 50, 100 * widest]
        ax.set_xticks(ticks, [f"{t:.0f}" for t in ticks])
        ax.set_xlabel("Band, pp")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return save(fig, "fig_6_4_band", table)


BAND_TWO_ASSET = ROOT / "results" / "diagnostics" / "band_two_asset" / "tables"


def band_sweep_figure(file: str, reference: str, series, marks, ticks, name: str, trial: str | None) -> Path:
    t = pd.read_csv(BAND_TWO_ASSET / file, comment="#")
    t = t[t["metric"].isin(["terminal_wealth", "max_drawdown"])]
    zero = pd.DataFrame([{"comparison": c, "band_pp": 0.0, "metric": m, "mean": 0.0}
                         for c in t["comparison"].unique() for m in ("terminal_wealth", "max_drawdown")])
    table = pd.concat([zero, t[["comparison", "band_pp", "metric", "mean"]]], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL))
    for ax, (metric, scale, label) in zip(axes, (("terminal_wealth", 1e-6, f"Terminal wealth against {reference}, m DKK"),
                                                 ("max_drawdown", 100, f"Maximum drawdown against {reference}, pp"))):
        for key, legend, s in series:
            r = table[(table["comparison"] == key) & (table["metric"] == metric)].sort_values("band_pp")
            ls, marker = style.LINES[s]
            ax.plot(r["band_pp"], scale * r["mean"], ls=ls, marker=marker, ms=4, color=style.LINE[s], label=legend)
        for x, y, dy, text, side in marks:
            ax.axvline(x, color=style.MUTED, lw=0.8, ls=":")
            ax.annotate(text, (x, y), xycoords=("data", "axes fraction"), xytext=(3 if side == "left" else -3, dy),
                        textcoords="offset points", ha=side, va="baseline", fontsize=SMALL, color=style.MUTED)
        ax.axhline(0, color=style.RULE, lw=0.7)
        ax.set_xticks(ticks, [f"{v:.0f}" for v in ticks])
        ax.set_xlabel("Band, pp")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return save(fig, name, table, trial)


def fig_d_1_band_two_asset(trial: str | None = None) -> Path:
    lim = pd.read_csv(BAND_TWO_ASSET / "limits.csv", comment="#")
    cap_start, free = 100 * lim["cap_start"].iloc[0], 100 * lim["free"].iloc[0]
    series = (("C2 - A2", "C2 (Consensus)", "C"), ("B2 - A2", "B2 (momentum)", "B"),
              ("D2 - A2", "D2 (volatility control)", "D"))
    marks = ((5, 1, -10, "±5pp band", "left"), (cap_start, 0.3, 0, "capped from here", "left"),
             (free, 0.45, 0, "free switching", "right"))
    return band_sweep_figure("bands.csv", "A2", series, marks, [0, 10, 20, 30, 40, 50, 60, free],
                             "fig_d_1_band_two_asset", trial)


def fig_6_4_band_fifty_fifty(trial: str | None = "") -> Path:
    series = (("C - A50", "C (Consensus)", "C"), ("B - A50", "B (momentum)", "B"),
              ("D - A50", "D (volatility control)", "D"))
    return band_sweep_figure("bands_fifty_fifty.csv", "A50", series, ((5, 1, -10, "±5pp band", "left"),),
                             [0, 5, 10, 20, 30, 40, 50], "fig_6_4_band_fifty_fifty", trial)


RETIREMENT_BANDS = (("5pp", "C, ±5pp", C["blue"]), ("30pp", "C, ±30pp", C["steel_blue"]),
                    ("50pp", "C, ±50pp", C["dark_blue"]), ("max", "C, widest (±60pp)", C["navy"]))


def retirement_rows() -> pd.DataFrame:
    base = deck("14_retirement_timing")
    base = base[base["investor"] == "institutional"].assign(panel="base")
    wide = pd.read_csv(BAND_RETIREMENT, comment="#")
    wide = wide[wide["metric"] == "worst_12m_drawdown_final20y"]
    wide = wide.assign(panel="bands", investor="institutional", series=wide["band"], years=wide["years_to_retirement"])
    c5 = base[base["series"] == "Consensus"].set_index("years")["mean"]
    for _, row in wide[wide["band"] == "5pp"].iterrows():
        if not np.isclose(c5.loc[row["years"]], row["mean"], rtol=1e-5):
            raise AssertionError(f"retirement: the deck and band_retirement differ for C at 5pp, {row['years']}")
    cols = ["panel", "investor", "series", "years", "mean", "ci95_low", "ci95_high", "n_paths"]
    return pd.concat([base[cols], wide[cols]], ignore_index=True)


RETIREMENT_LINE_COLOURS = (style.LINE["C"], C["darker_blue"], C["navy"], C["ink_blue"])


def fig_6_5_retirement(trial: str | None = None) -> Path:
    table = retirement_rows()
    buckets = ["0-5", "5-10", "10-15", "15-20"]
    markers = ("o", "s", "^", "D")
    panels = (("base", [(k, CONTROL_NAMES[s], style.LINE[s], *style.LINES[s]) for k, s in
                        (("B (momentum)", "B"), ("Consensus", "C"), ("D (volatility control)", "D"))]),
              ("bands", [(k, name, colour, "-", m) for (k, name, _), colour, m in
                         zip(RETIREMENT_BANDS, RETIREMENT_LINE_COLOURS, markers)]))
    x = np.arange(len(buckets))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL))
    for ax, (panel, series) in zip(axes, panels):
        for key, name, colour, ls, marker in series:
            t = table[(table["panel"] == panel) & (table["series"] == key)].set_index("years").loc[buckets]
            ax.plot(x, 100 * t["mean"], ls=ls, marker=marker, ms=4, color=colour, label=name, zorder=3)
        ax.axhline(0, color=style.RULE, lw=0.7)
        ax.set_xticks(x, [b.replace("-", "–") for b in buckets])
        ax.set_xlim(-0.25, len(buckets) - 0.75)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Years to retirement")
        ax.set_ylabel("Worst 12 months against A, pp")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=2, fontsize=SMALL)
    return save(fig, "fig_6_5_retirement", table, trial)


def chapter_6() -> None:
    fig_6_1_mechanism()
    tilt_weights().to_csv(DATA_DIR / "text_6_1_tilt_weights.csv", index=False, float_format="%.8g")
    fig_6_2_certainty_equivalent()
    fig_6_3_timing()
    fig_6_4_band()
    fig_d_1_band_two_asset()
    fig_6_5_retirement()


def chapter_3() -> None:
    fig_3_1_risk_measures()
    fig_3_2_frontier()
    fig_3_3_states(state_moments())


def chapter_4() -> None:
    fig_4_1_glide_path()
    fig_4_2_validation()
    fig_a_1_validation_gaps()
    fig_4_3_contributions()
    glide_rows = glide_table_latex(published_glide_path())
    (DATA_DIR / "tab_4_1_rows.tex").write_text(glide_rows + "\n", encoding="utf-8")
    print(glide_rows)
    table = descriptive()
    (DATA_DIR / "tab_4_3_4_4_rows.tex").write_text(latex_rows(table) + "\n", encoding="utf-8")
    print(latex_rows(table))


def chapter_5() -> None:
    fig_5_1_pipeline()
    references()
    consensus_regime("analysis")
    fig_c_1_consensus_training()


CANDIDATES_SCATTER = (
    ("consensus_5", "Consensus", "returns"), ("consensus_3", "Consensus (λ 5, 20, 50) and (λ 5, 50)", "returns"),
    ("consensus_2", "", "returns"), ("scaled_ensemble", "Scaled ensemble", "returns"),
    ("jump_lambda5", "λ5", "returns"), ("jump_lambda10", "λ10", "returns"), ("jump_lambda20", "λ20", "returns"),
    ("jump_lambda35", "λ35", "returns"), ("jump_lambda50", "λ50", "returns"), ("hmm_returns", "HMM", "returns"),
    ("macro_consensus_5", "Macro Consensus", "macro"), ("macro_scaled_ensemble", "Macro scaled ensemble", "macro"),
    ("jump_macro_lambda5", "Macro λ5", "macro"), ("jump_macro_lambda10", "Macro λ10", "macro"),
    ("jump_macro_lambda20", "Macro λ20", "macro"), ("jump_macro_lambda35", "Macro λ35", "macro"),
    ("jump_macro_lambda50", "Macro λ50", "macro"), ("hmm_macro", "Macro HMM", "macro"),
)
VARIANT_COMPARISON = ROOT / "results" / "comparison" / "tables" / "variant_comparison.csv"


def candidates_scatter_table() -> pd.DataFrame:
    t = pd.read_csv(VARIANT_COMPARISON, comment="#")
    t = t[(t["section"] == "paired") & (t["item"] == "C - A") & (t["statistic"] == "mean")
          & t["metric"].isin(["terminal_wealth", "max_drawdown"])].set_index("metric")
    rows = [{"candidate": column, "family": family, "wealth_m_dkk": float(t.loc["terminal_wealth", column]) / 1e6,
             "drawdown_pp": 100 * float(t.loc["max_drawdown", column])} for column, _, family in CANDIDATES_SCATTER]
    table = pd.DataFrame(rows)
    if len(table) != 18 or not np.isfinite(table[["wealth_m_dkk", "drawdown_pp"]].to_numpy()).all():
        raise AssertionError("candidates scatter: expected 18 finite candidates")
    if table.loc[table["wealth_m_dkk"].idxmax(), "candidate"] != model_variants.MAIN_MODEL:
        raise AssertionError("candidates scatter: Consensus is not the candidate with the most wealth")
    return table


def fig_candidates_scatter(trial: str | None = "") -> Path:
    table = candidates_scatter_table().set_index("candidate")
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    families = (("returns", "Returns-only models and combinations", C["dark_blue"], "o"),
                ("macro", "Macro models", C["dark_sand"], "s"))
    for family, _, colour, marker in families:
        t = table[table["family"] == family]
        ax.scatter(t["wealth_m_dkk"], t["drawdown_pp"], s=22, marker=marker, color=colour, zorder=3)
    main = table.loc[model_variants.MAIN_MODEL]
    ax.scatter([main["wealth_m_dkk"]], [main["drawdown_pp"]], s=70, marker="o", color=C["dark_blue"],
               edgecolor=style.TEXT, linewidth=1.2, zorder=4)
    ax.axhline(0, color=style.RULE, lw=0.7)
    ax.axvline(0, color=style.RULE, lw=0.7)
    ax.margins(x=0.16, y=0.1)
    ax.set_xlabel("Terminal wealth against A, m DKK")
    ax.set_ylabel("Maximum drawdown against A, pp")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = [ax.transData.transform_point((r.wealth_m_dkk, r.drawdown_pp)) for r in table.itertuples()]
    boxes = [(x - 6, y - 6, x + 6, y + 6) for x, y in taken]
    axes_box = ax.get_window_extent(renderer)
    offsets = ((7, 0, "left", "center"), (-7, 0, "right", "center"), (0, 8, "center", "bottom"),
               (0, -8, "center", "top"), (7, 7, "left", "bottom"), (-7, -7, "right", "top"), (7, -7, "left", "top"),
               (-7, 7, "right", "bottom"))
    placed = []
    for column, label, _ in CANDIDATES_SCATTER:
        if not label:
            continue
        r = table.loc[column]
        for dx, dy, ha, va in offsets:
            text = ax.annotate(label, (r["wealth_m_dkk"], r["drawdown_pp"]), xytext=(dx, dy), textcoords="offset points",
                               ha=ha, va=va, fontsize=SMALL, zorder=5,
                               fontweight="bold" if column == model_variants.MAIN_MODEL else "normal")
            e = text.get_window_extent(renderer)
            box = (e.x0 - 2, e.y0 - 2, e.x1 + 2, e.y1 + 2)
            own = (box[0] <= taken[list(table.index).index(column)][0] <= box[2]
                   and box[1] <= taken[list(table.index).index(column)][1] <= box[3])
            clash = lambda b: not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
            inside = axes_box.x0 <= e.x0 and e.x1 <= axes_box.x1 and axes_box.y0 <= e.y0 and e.y1 <= axes_box.y1
            if inside and not own and not any(clash(b) for b in boxes + placed):
                placed.append(box)
                break
            text.remove()
    handles = [Line2D([], [], ls="", marker=marker, ms=5, color=colour, label=name) for _, name, colour, marker in families]
    handles.append(Line2D([], [], ls="", marker="o", ms=8, color=C["dark_blue"], mec=style.TEXT, mew=1.2,
                          label="Consensus"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    return save(fig, "fig_candidates_scatter", table.reset_index(), trial)


SHARPE_PATHS = ROOT / "results" / "diagnostics" / "sharpe_definition" / "tables" / "paths_consensus_5.csv"
SHARPE_PAIRED = ROOT / "results" / "diagnostics" / "sharpe_definition" / "tables" / "paired_consensus_5.csv"


def sharpe_difference_table() -> pd.DataFrame:
    if "sqrt(12) * std(x)), x = r - cibor_md" not in SHARPE_PATHS.read_text(encoding="utf-8").split("\n", 2)[1]:
        raise AssertionError("sharpe difference: paths_consensus_5.csv is not on the excess-return definition")
    t = pd.read_csv(SHARPE_PATHS, comment="#")
    wide = t[t["variant"] == model_variants.MAIN_MODEL].pivot(index="path_id", columns="strategy", values="sharpe")
    if len(wide) != 5000 or wide[["A", "C"]].isna().any().any():
        raise AssertionError("sharpe difference: expected A and C on 5,000 paths")
    levels = pd.read_csv(ROOT / "results" / "variants" / model_variants.MAIN_MODEL / "tables" / "levels_all.csv", comment="#")
    levels = levels[levels["tc_bp"] == 10].set_index("strategy")["mean_sharpe"]
    for s in ("A", "C"):
        if not np.isclose(wide[s].mean(), levels[s], rtol=1e-9):
            raise AssertionError(f"sharpe difference: the mean of {s} differs from levels_all.csv")
    table = pd.DataFrame({"path_id": wide.index, "sharpe_c_minus_a": (wide["C"] - wide["A"]).to_numpy()})
    paired = pd.read_csv(SHARPE_PAIRED, comment="#")
    paired = paired[(paired["comparison"] == "C - A") & (paired["metric"] == "sharpe")].iloc[0]
    d = table["sharpe_c_minus_a"]
    if not (np.isclose(d.mean(), paired["mean"], rtol=1e-9) and np.isclose((d > 0).mean(), paired["share_above_zero"])):
        raise AssertionError("sharpe difference: the paths do not reproduce paired_consensus_5.csv")
    return table


def fig_sharpe_difference_hist(trial: str | None = "") -> Path:
    table = sharpe_difference_table()
    d = table["sharpe_c_minus_a"]
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    ax.hist(d, bins=60, color=style.FILL["C"], edgecolor=style.LINE["C"], lw=0.3, label="Paths")
    ax.axvline(0, color=style.RULE, lw=0.8, label="Zero: the same as A")
    ax.axvline(d.mean(), color=style.LINE["C"], lw=1.4, label=f"Mean: {d.mean():.3f}")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Sharpe ratio, C against A (annualised, excess over CIBOR)")
    ax.set_ylabel("Paths")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace("-", "−"))
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=3)
    print(f"fig_sharpe_difference_hist: C - A mean {d.mean():.5f}, share above zero {(d > 0).mean():.4f}")
    return save(fig, "fig_sharpe_difference_hist", table, trial)


PATH_SUMMARY_5PP = ROOT / "results" / "diagnostics" / "path_summary" / "tables" / "band_5pp.csv"


def wealth_difference_table() -> pd.DataFrame:
    t = pd.read_csv(PATH_SUMMARY_5PP, comment="#")
    if len(t) != 5000 or t[["A_wealth_m", "C_wealth_m"]].isna().any().any():
        raise AssertionError("wealth difference: expected A and C on 5,000 paths")
    table = pd.DataFrame({"path_id": t["path_id"], "wealth_c_minus_a_m": t["C_wealth_m"] - t["A_wealth_m"]})
    d = table["wealth_c_minus_a_m"]
    if not (round(d.mean(), 2) == 0.79 and round(100 * (d > 0).mean(), 1) == 97.0):
        raise AssertionError(f"wealth difference: mean {d.mean():.4f}, share above zero {(d > 0).mean():.4f} "
                             "differ from RESULTS_SUMMARY.md (+0.79m, 97.0%)")
    return table


def fig_wealth_difference_hist(trial: str | None = "") -> Path:
    table = wealth_difference_table()
    d = table["wealth_c_minus_a_m"]
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    ax.hist(d, bins=60, color=style.FILL["C"], edgecolor=style.LINE["C"], lw=0.3, label="Paths")
    ax.axvline(0, color=style.RULE, lw=0.8, label="Zero: the same as A")
    ax.axvline(d.mean(), color=style.LINE["C"], lw=1.4, label=f"Mean: {d.mean():.2f}")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Terminal wealth, C against A, m DKK")
    ax.set_ylabel("Paths")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}".replace("-", "−"))
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=3)
    print(f"fig_wealth_difference_hist: C - A mean {d.mean():.5f}, share above zero {(d > 0).mean():.4f}")
    return save(fig, "fig_wealth_difference_hist", table, trial)


def trials() -> None:
    fig_6_4_band_fifty_fifty(trial="")
    fig_candidates_scatter(trial="")
    fig_sharpe_difference_hist(trial="")
    fig_wealth_difference_hist(trial="")
    fig_4_1_glide_path_20_100()
    fig_5_hmm_analysis(trial="")
    fig_5_2_consensus_analysis_trial("shaded_only")
    fig_5_2_consensus_analysis_trial("share")
    fig_5_hmm_analysis_classic()
    step_tables_trial()
    fig_4_2_return_distribution_trial()
    fig_6_3_historical_path_age42()


STEP_STARTS = ("1980", "1985", "1990")
STEP_COMPARISONS = ("bear_f1", "bear_balanced_accuracy", "lt_bear_f1", "lt_bear_balanced_accuracy")
STEP_PERIOD = "1985-10 to 2000-09"
STEP_ROWS = {
    1: [("hmm_raw_returns_vol", "Classic HMM, raw returns (states named by volatility)"),
        ("jump_lambda20", "Jump model, returns-only"), ("jump_macro_lambda20", "Jump model, returns plus macro")],
    2: [(f"jump_lambda{lam}", f"$\\lambda = {lam}$") for lam in (5, 10, 20, 35, 50)],
    3: [("consensus_5", "Consensus"), ("consensus_3", "Consensus ($\\lambda$ 5, 20, 50)"),
        ("consensus_2", "Consensus ($\\lambda$ 5, 50)"), ("scaled_ensemble", "Scaled ensemble (majority)")],
}
STEP_CAPTIONS = {
    1: "Step 1 of the model choice: model family and features at $\\lambda = 20$",
    2: "Step 2 of the model choice: single values of $\\lambda$ for the returns-only jump model",
    3: "Step 3 of the model choice: rules for combining the five returns-only jump models",
}
STEP_LABELS = {1: "tab:choice", 2: "tab:choice_lambda", 3: "tab:choice_rule"}
STEP_PERIODS = "validation periods 1980--2000, 1985--2000 and 1990--2000"


def step_numbers(step: int) -> pd.DataFrame:
    diag = ROOT / "results" / "diagnostics"
    read = lambda path: pd.read_csv(path, comment="#")
    names = [n for n, _ in STEP_ROWS[step]]
    if step == 1:
        scores = read(diag / "selection_pre2000" / "tables" / "scores_hmm_raw_returns_vol.csv")
        rows = {}
        for start in STEP_STARTS:
            period = f"{start}-10 to 2000-09"
            s = scores[scores["period"] == period].set_index("candidate").loc[names, list(STEP_COMPARISONS)]
            rows[start] = s.round(6).rank(ascending=False, method="min").mean(axis=1)
        ranks = pd.DataFrame(rows)
        stab = pd.concat([read(diag / "selection_storyline" / "tables" / "stability.csv"),
                          read(diag / "selection_storyline" / "tables" / "stability_hmm_raw_returns_vol.csv")])
        pers = pd.concat([read(diag / "selection_storyline" / "tables" / "persistence.csv"),
                          read(diag / "selection_storyline" / "tables" / "persistence_hmm_raw_returns_vol.csv")])
    else:
        sr = read(diag / "selection_storyline" / "tables" / "step_ranks.csv")
        sr = sr[sr["table"] == STEP_LABELS[step]]
        ranks = sr.pivot(index="candidate", columns="validation_start", values="mean_rank")
        ranks.columns = ranks.columns.astype(str)
        ranks = ranks.loc[names, list(STEP_STARTS)]
        stab = read(diag / "selection_storyline" / "tables" / "stability.csv")
        pers = read(diag / "selection_storyline" / "tables" / "persistence.csv")
    pick = lambda t, col: (t[t["period"] == STEP_PERIOD].drop_duplicates("candidate")
                           .set_index("candidate").loc[names, col])
    out = pd.DataFrame({"candidate": names, "model": [m for _, m in STEP_ROWS[step]],
                        **{f"mean_rank_{s}": ranks[s].to_numpy() for s in STEP_STARTS},
                        "labels_changed_pct": 100 * pick(stab, "changed").to_numpy(),
                        "switches_per_year": pick(pers, "switches_per_year").to_numpy()})
    if step == 2:
        out = out.drop(columns="switches_per_year")
    return out


def step_table_tex(step: int, numbers: pd.DataFrame) -> str:
    switches = "switches_per_year" in numbers
    n = 3 + 1 + int(switches)
    n_models = len(numbers)
    rank_head = " & ".join(f"\\sphead{{{s}--2000}}" for s in STEP_STARTS)
    heads = [rank_head, "\\sphead{\\begin{tabular}[b]{@{}r@{}}Labels\\\\changed, \\%\\end{tabular}}"]
    if switches:
        heads.append("\\sphead{\\begin{tabular}[b]{@{}r@{}}Switches\\\\a year\\end{tabular}}")
    body = []
    for _, r in numbers.iterrows():
        cells = [f"\\num{{{r[f'mean_rank_{s}']:.2f}}}" for s in STEP_STARTS] + [f"\\num{{{r['labels_changed_pct']:.1f}}}"]
        if switches:
            cells.append(f"\\num{{{r['switches_per_year']:.2f}}}")
        body.append(f"    {r['model']} & " + " & ".join(cells) + " \\\\")
    words = {3: "three", 4: "four", 5: "five"}
    defs = (f"Mean rank: the rank among the step's {words[n_models]} candidates (1 the best, tied models sharing the "
            "better rank), averaged over F1 and balanced accuracy against the bear phases dated with the "
            "Pagan--Sossounov and Lunde--Timmermann rules. Labels changed: the share of monthly labels that differ "
            "between training starts in 1963 and 1970" + ("; switches a year: of the monthly labels; both for "
                                                          if switches else ", for ") + "1985--2000.")
    if step == 1:
        defs += (" Classic HMM: a two-state Gaussian HMM on the daily S\\&P 500 excess return, the stressed state "
                 "the one with the higher variance.")
    lines = [
        "% (src/thesis_exhibits.py, step_tables_trial): not referenced by the LaTeX files.",
        "\\begin{table}[tbp]",
        "  \\centering",
        f"  \\caption{{{STEP_CAPTIONS[step]}, {STEP_PERIODS}}}",
        f"  \\label{{{STEP_LABELS[step]}}}",
        "  \\small",
        "  \\sptablestyle",
        "  \\setlength{\\tabcolsep}{4pt}",
        f"  \\begin{{tabularx}}{{\\textwidth}}{{@{{}}>{{\\raggedright\\arraybackslash}}X{'r' * n}@{{}}}}",
        "    \\sptoprule",
        "    & \\multicolumn{3}{c}{\\sphead{Mean rank}}" + " &" * (n - 3) + " \\\\",
        "    \\cmidrule(lr){2-4}",
        "    & " + " & ".join(heads) + " \\\\",
        "    \\spmidrule",
        *body,
        "    \\bottomrule",
        "  \\end{tabularx}",
        f"  \\exhibitnote{{Note: {defs} Source: Bloomberg; FRED; our calculations.}}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def step_tables_trial() -> list[Path]:
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for step in STEP_ROWS:
        numbers = step_numbers(step)
        path = TEST_DIR / f"tab_5_step{step}_trial.tex"
        path.write_text(step_table_tex(step, numbers), encoding="utf-8")
        numbers.to_csv(TEST_DIR / f"tab_5_step{step}_trial.csv", index=False, float_format="%.6f")
        print(path.relative_to(ROOT).as_posix())
        print(numbers.round(2).to_string(index=False))
        paths.append(path)
    return paths


RETURN_BIN = 2.0
RETURN_RANGE = (-24.0, 16.0)


def fig_4_2_return_distribution_trial() -> Path:
    from scipy import stats

    from src.diagnostics import return_distribution as rd
    hist = pd.read_csv(ROOT / "results" / "diagnostics" / "significance" / "tables" / "returns.csv", comment="#")
    a = pd.Series(100 * hist["A"].to_numpy(), index=pd.PeriodIndex(hist["month"], freq="M"))
    spx = 100 * rd.spx_excess_monthly().loc["1970-01":"2026-08"]
    stored = pd.read_csv(ROOT / "results" / "diagnostics" / "return_distribution" / "tables" / "return_moments.csv",
                         comment="#")
    panels = (("Benchmark (A), historical path", a, style.FILL["A"], style.LINE["A"],
               "Benchmark, historical path, 2000\u20132026"),
              ("S&P 500 excess return", spx, style.NEUTRAL_SHADE, style.MUTED,
               "S&P 500 excess return, 1970\u20132026"))
    rows = []
    for series, x, *_ in panels:
        ref = stored[(stored["series"] == series)
                     & (stored["period"] == ("2000-10 to 2026-08" if series.startswith("Bench") else "1970-01 to 2026-08"))]
        mine = {"skewness": stats.skew(x / 100, bias=False), "excess_kurtosis": stats.kurtosis(x / 100, bias=False),
                "worst_month_pct": x.min()}
        for k, v in mine.items():
            if not np.isclose(v, ref[k].iloc[0], rtol=0, atol=1e-6):
                raise AssertionError(f"fig_4_2_return_distribution_trial: {series} {k} differs from return_moments.csv")
        rows.append({"series": series, "months": len(x), **mine, "worst_month": str(x.idxmin()),
                     "mean_pct": x.mean(), "sd_pct": x.std(ddof=1)})
    bins = np.arange(RETURN_RANGE[0], RETURN_RANGE[1] + RETURN_BIN / 2, RETURN_BIN)
    grid = np.linspace(*RETURN_RANGE, 400)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, ONE_PANEL), sharey=True)
    handles, out = [], []
    for ax, (series, x, fill, edge, label) in zip(axes, panels):
        counts, _, bars = ax.hist(x, bins=bins, density=True, color=fill, edgecolor=edge, lw=0.5, label=label)
        line, = ax.plot(grid, stats.norm.pdf(grid, x.mean(), x.std(ddof=1)), color=style.RULE, lw=1.0, ls="--",
                        label="Normal distribution, same mean and standard deviation")
        ax.set_xlim(*RETURN_RANGE)
        ax.set_xticks(range(-20, 16, 5))
        ax.set_xlabel("Monthly return, %")
        handles.append(bars[0])
        out += [{"series": series, "bin_left_pct": l, "bin_right_pct": l + RETURN_BIN, "density": c}
                for l, c in zip(bins[:-1], counts)]
    axes[0].set_ylabel("Density")
    axes[0].set_ylim(0, 0.17)
    axes[0].set_yticks([0, 0.05, 0.10, 0.15], ["0.00", "0.05", "0.10", "0.15"])
    handles.append(line)
    trial_legend(fig, handles)
    for r in rows:
        print(f"fig_4_2_return_distribution_trial: {r['series']}: skewness {r['skewness']:.2f}, excess kurtosis "
              f"{r['excess_kurtosis']:.2f}, worst month {r['worst_month']} {r['worst_month_pct']:.1f}%")
    return save(fig, "fig_4_2_return_distribution", pd.DataFrame(out), "trial")


def fig_4_2_return_distribution_benchmark_trial() -> Path:
    from scipy import stats
    hist = pd.read_csv(ROOT / "results" / "diagnostics" / "significance" / "tables" / "returns.csv", comment="#")
    a = pd.Series(100 * hist["A"].to_numpy(), index=pd.PeriodIndex(hist["month"], freq="M"))
    stored = pd.read_csv(ROOT / "results" / "diagnostics" / "return_distribution" / "tables" / "return_moments.csv",
                         comment="#")
    ref = stored[(stored["series"] == "Benchmark (A), historical path") & (stored["period"] == "2000-10 to 2026-08")]
    mine = {"skewness": stats.skew(a / 100, bias=False), "excess_kurtosis": stats.kurtosis(a / 100, bias=False),
            "worst_month_pct": a.min()}
    for k, v in mine.items():
        if not np.isclose(v, ref[k].iloc[0], rtol=0, atol=1e-6):
            raise AssertionError(f"fig_4_2_return_distribution_benchmark_trial: {k} differs from return_moments.csv")
    bins = np.arange(RETURN_RANGE[0], RETURN_RANGE[1] + RETURN_BIN / 2, RETURN_BIN)
    grid = np.linspace(*RETURN_RANGE, 400)
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    counts, _, bars = ax.hist(a, bins=bins, density=True, color=style.FILL["A"], edgecolor=style.LINE["A"], lw=0.5,
                              label="Benchmark, historical path, 2000\u20132026")
    line, = ax.plot(grid, stats.norm.pdf(grid, a.mean(), a.std(ddof=1)), color=style.RULE, lw=1.0, ls="--",
                    label="Normal distribution, same mean and standard deviation")
    ax.set_xlim(*RETURN_RANGE)
    ax.set_xticks(range(-20, 16, 5))
    ax.set_xlabel("Monthly return, %")
    ax.set_ylabel("Density")
    ax.set_ylim(0, 0.17)
    ax.set_yticks([0, 0.05, 0.10, 0.15], ["0.00", "0.05", "0.10", "0.15"])
    ax.legend(handles=[bars[0], line], loc="upper left", frameon=False, fontsize="small")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.17)
    out = [{"series": "Benchmark (A), historical path", "bin_left_pct": l, "bin_right_pct": l + RETURN_BIN,
            "density": c} for l, c in zip(bins[:-1], counts)]
    print(f"fig_4_2_return_distribution_benchmark_trial: skewness {mine['skewness']:.2f}, excess kurtosis "
          f"{mine['excess_kurtosis']:.2f}, worst month {a.idxmin()} {mine['worst_month_pct']:.1f}%")
    return save(fig, "fig_4_2_return_distribution_benchmark", pd.DataFrame(out), "trial")

def fig_4_1_glide_path_20_100() -> Path:
    return fig_4_1_glide_path(range(20, 101, 5), trial="20_100")


SAMPENSION_GROUPS = (
    ("Equities", style.ASSET_GROUP["Equities"]),
    ("Bonds", style.ASSET_GROUP["Government and mortgage bonds"]),
    ("Alternatives", style.ASSET_GROUP["Alternatives"]),
)


def sampension_grouping() -> pd.DataFrame:
    raw = pd.read_excel(ROOT / "data" / "raw" / "sampension" / "sampension_glidepath.xlsx", sheet_name="Strategisk",
                        header=3).set_index("Alder")
    base = raw[[build_data.MODEL_SOURCE[t] for t in build_data.MODEL_LOAN_BASE]].sum(axis=1)
    loan = build_data.MODEL_LOAN_RATIO * base
    equity, bonds, other = (label for label, _ in SAMPENSION_GROUPS)
    table = 100 * pd.DataFrame({
        equity: base - loan,
        bonds: raw[build_data.GOVT_CATEGORY] + loan + raw["Investment grade obligationer"],
        other: raw[["Infrastruktur", "Ejendomme", "Hedgefonde"]].sum(axis=1),
        "loan": loan,
        "published total": raw["I alt"],
    })
    if not np.allclose(table[[equity, bonds, other]].sum(axis=1), table["published total"], atol=1e-6):
        raise AssertionError("Sampension grouping: the groups do not sum to the published total")
    if not np.allclose(table.loc[25:51], table.loc[25]):
        raise AssertionError("Sampension grouping: ages 25 to 51 differ")
    table.index.name = "age"
    return table


def fig_3_1_glide_path_sampension(ages=range(20, 101, 5), trial: str | None = None) -> Path:
    ages = list(ages)
    table = sampension_grouping()
    stored = table.loc[25:66]
    weights = stored.reindex(range(min(ages), max(ages) + 1)).ffill().bfill()
    weights.index.name = "age"
    bars = weights.loc[ages]
    x = np.arange(len(bars))
    fig, ax = plt.subplots(figsize=(WIDTH, ONE_PANEL))
    bottom = np.zeros(len(bars))
    for label, colour in SAMPENSION_GROUPS:
        v = bars[label].to_numpy()
        ax.bar(x, v, 0.7, bottom=bottom, color=colour, lw=0, label=label, zorder=2)
        bottom += v
    ax.set_xticks(x, [str(a) for a in ages])
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, 104)
    ax.set_yticks(QUARTER_TICKS)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("Age")
    ax.set_ylabel("Share of the portfolio, %")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncols=len(SAMPENSION_GROUPS), fontsize=SMALL)
    return save(fig, "fig_3_1_glide_path_sampension", weights.reset_index(), trial)


def chapter_1() -> None:
    fig_3_1_glide_path_sampension()


def main(chapters: list[str]) -> None:
    style_thesis()
    for chapter in chapters or ["1", "3", "4", "5", "6"]:
        {"1": chapter_1, "3": chapter_3, "4": chapter_4, "5": chapter_5, "6": chapter_6, "thesis": thesis, "inputs": inputs,
         "trial": trials}[chapter]()


PS_COLOUR = "#3a3a3a"
PS_PHASE_NAMES = ("Dot-com", "Financial crisis", "Euro debt", "2022 rates")


def fig_5_1_consensus_labels(trial: str | None = None) -> Path:
    """Fig 5.1: the S&P 500 total return index with the months Consensus labels stressed and the bear phases dated
    with the Pagan-Sossounov rules; lower panel: the number of Consensus' five jump models stressed each day."""
    from src.diagnostics import regime_accuracy as rq
    name = model_variants.MAIN_MODEL
    split = results_slides.analysis_split()
    index = results_slides.spx().loc[split:]
    window = slice(index.index[0], index.index[-1] + pd.offsets.MonthEnd(0))
    count = results_slides.daily_count(name).loc[window]
    monthly = results_slides.labels_of(name).loc[window]
    n = len(model_variants.counted(name))
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, TWO_PANEL), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    for s, e in regime_figure.stressed_spans(monthly, "monthly"):
        axes[0].axvspan(s, e, color=style.STRESS_SHADE, lw=0, zorder=0)
    axes[0].semilogy(index.index, index.to_numpy(), color=regime_figure.INDEX_COLOUR, lw=0.9)
    axes[0].set_ylabel("S&P 500 total return\n(log scale)")
    phases = [p for p in rq.chronology()[0] if pd.Timestamp(p[2]) >= index.index[0] - pd.offsets.MonthBegin(1)]
    assert len(phases) == len(PS_PHASE_NAMES), phases
    for label, (_, start, end) in zip(PS_PHASE_NAMES, phases):
        s, e = max(pd.Timestamp(start), index.index[0]), pd.Period(end, "M").end_time
        axes[0].annotate("", xy=(s, 1.02), xytext=(e, 1.02), xycoords=("data", "axes fraction"),
                         arrowprops=dict(arrowstyle="-", color=PS_COLOUR, lw=3, shrinkA=0, shrinkB=0))
        axes[0].text(s + (e - s) / 2, 1.05, label, transform=axes[0].get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=SMALL, color=PS_COLOUR)
    axes[1].fill_between(count.index, 0, count.to_numpy(), step="post", color=style.STRESS_LAYER, alpha=0.6, lw=0)
    axes[1].step(count.index, count.to_numpy(), where="post", color=style.STRESS_LINE, lw=0.4)
    axes[1].set_ylim(0, n + 0.3)
    axes[1].set_yticks(range(n + 1))
    axes[1].set_ylabel("Models\nstressed")
    axes[1].set_xlim(index.index[0], index.index[-1])
    handles = [Line2D([], [], color=regime_figure.INDEX_COLOUR, lw=0.9, label="S&P 500 total return index"),
               Line2D([], [], color=PS_COLOUR, lw=3, label="Bear phase, Pagan\u2013Sossounov rules"),
               Patch(color=style.STRESS_SHADE, lw=0, label=f"Months labelled stressed (all {n} models stressed)"),
               Patch(color=style.STRESS_LAYER, alpha=0.6, lw=0, label="Models stressed that day (lower panel)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    out = pd.DataFrame({"models_stressed": count}).join(monthly.rename("month_label").resample("D").ffill(), how="left")
    return save(fig, "fig_5_1_consensus_labels", out.reset_index(), trial)


HISTORICAL_AGE41 = ROOT / "results" / "diagnostics" / "significance" / "tables" / "returns.csv"


def fig_6_3_historical_path(trial: str | None = None) -> Path:
    """Fig 6.3: the historical path of a saver aged 41 in October 2000, DKK 1 and no contributions, +-5pp band, after
    PAL tax and net of 10bp (src/diagnostics/significance_historical_path.py). Upper panel: cumulative return of the
    benchmark and Consensus; lower panel: Consensus' value against the benchmark's; shaded: months tilted down."""
    r = pd.read_csv(HISTORICAL_AGE41, comment="#").set_index("month")
    dates = pd.to_datetime(r.index) + pd.offsets.MonthEnd(0)
    start = dates[0] - pd.offsets.MonthEnd(1)
    x = np.concatenate([[start], dates])
    value = {s: np.concatenate([[1.0], (1 + r[s]).cumprod().to_numpy()]) for s in ("A", "C")}
    relative = 100 * (value["C"] / value["A"] - 1)
    labels = results_slides.labels_of(model_variants.MAIN_MODEL)
    labels.index = labels.index.to_period("M")
    down = (labels.shift(1).reindex(pd.PeriodIndex(r.index, freq="M")).to_numpy() == 1).astype(int)
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, TWO_PANEL), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    edges = np.flatnonzero(np.diff(np.concatenate(([0], down, [0]))))
    for ax in axes:
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(x[a], x[b], color=style.STRESS_SHADE, lw=0, zorder=0)
        ax.grid(False)
    for s, name_ in (("A", "Benchmark"), ("C", "Consensus")):
        axes[0].plot(x, 100 * (value[s] - 1), color=style.LINE[s], ls=style.LINES[s][0], lw=1.2, zorder=3, label=name_)
    axes[0].set_ylabel("Cumulative return, %")
    axes[1].plot(x, relative, color=style.LINE["C"], lw=1.2, zorder=3)
    axes[1].axhline(0, color="black", lw=0.8, zorder=2)
    axes[1].set_ylabel("Consensus against\nthe benchmark, %")
    axes[1].set_xlim(x[0], x[-1])
    handles = [Patch(color=style.STRESS_SHADE, lw=0, label="Consensus tilted down"),
               *axes[0].get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    out = pd.DataFrame({"month": np.concatenate([["2000-09"], r.index]), "benchmark": value["A"],
                        "consensus": value["C"], "consensus_against_benchmark_pct": relative,
                        "consensus_tilted_down": np.concatenate([[0], down])})
    return save(fig, "fig_6_3_historical_path", out, trial)


def thesis() -> None:
    """The ten figures of the thesis, under the names the LaTeX files use."""
    from src import figures_chapter_6
    fig_3_1_glide_path_sampension()
    fig_4_1_glide_path()
    fig_4_3_contributions()
    fig_5_1_consensus_labels()
    fig_6_1_mechanism()
    figures_chapter_6.fig_6_2_wealth_difference()
    fig_6_3_historical_path()
    figures_chapter_6.fig_6_4_timing()
    figures_chapter_6.fig_6_5_band()


if __name__ == "__main__":
    main(sys.argv[1:])


HISTORICAL_AGE42 = ROOT / "results" / "diagnostics" / "historical_path_age42" / "tables" / "path.csv"


def fig_6_3_historical_path_age42() -> Path:
    t = pd.read_csv(HISTORICAL_AGE42)
    t = t[t["start_age"] == 42]
    wide = t.pivot(index="month", columns="strategy", values="value")
    dates = pd.to_datetime(wide.index) + pd.offsets.MonthEnd(0)
    tilt = t[t["strategy"] == "C"].set_index("month")["tilt"].reindex(wide.index).to_numpy()
    ages = t[t["strategy"] == "C"].set_index("month")["age"].reindex(wide.index).to_numpy()
    start = dates[0] - pd.offsets.MonthEnd(1)
    x = np.concatenate([[start], dates])
    value = {s: np.concatenate([[1.0], wide[s].to_numpy()]) for s in ("A", "C")}
    relative = value["C"] / value["A"]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, TWO_PANEL), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    down = (tilt < 0).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], down, [0]))))
    for ax in axes:
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(x[a], x[b], color=style.STRESS_SHADE, lw=0, zorder=0)
    turns_67 = x[int(np.flatnonzero(ages >= 67)[0])]
    for s, name in (("A", "Benchmark"), ("C", "Consensus")):
        axes[0].plot(x, value[s], color=style.LINE[s], ls=style.LINES[s][0], lw=1.2, zorder=3, label=name)
    axes[0].set_ylabel("Value of DKK 1")
    axes[0].grid(axis="y")
    axes[1].plot(x, relative, color=style.LINE["C"], lw=1.2, zorder=3)
    axes[1].axhline(1, color=style.RULE, lw=0.8, zorder=2)
    axes[1].set_ylabel("Consensus /\nbenchmark")
    axes[1].grid(axis="y")
    for ax in axes:
        ax.axvline(turns_67, color=style.RULE, lw=0.8, ls=":", zorder=2)
        ax.set_axisbelow(True)
    axes[0].annotate("Age 67", (turns_67, 1), xycoords=("data", "axes fraction"), xytext=(-3, -3),
                     textcoords="offset points", ha="right", va="top", fontsize=SMALL)
    axes[1].set_xlim(x[0], x[-1])
    handles = [*axes[0].get_legend_handles_labels()[0],
               Patch(color=style.STRESS_SHADE, lw=0, label="Consensus tilted down")]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    out = pd.DataFrame({"month": np.concatenate([["2000-09"], wide.index]), "age": np.concatenate([[42], ages]),
                        "benchmark": value["A"], "consensus": value["C"], "consensus_relative": relative,
                        "consensus_tilted_down": np.concatenate([[0], down])})
    print(f"fig_6_3_historical_path_age42: A {value['A'][-1]:.2f}, C {value['C'][-1]:.2f} in {wide.index[-1]}; "
          f"turns 67 in {dates[int(np.flatnonzero(ages >= 67)[0])]:%Y-%m}")
    return save(fig, "fig_6_3_historical_path", out, "age42")
