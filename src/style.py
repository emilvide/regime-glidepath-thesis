"""Shared plotting style: colours, fonts and matplotlib settings for all figures.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


OFFICIAL = {
    "blue-100": "#E4F2FA", "blue-200": "#C9E6F4", "blue-300": "#ADD9EF", "blue-400": "#92CDE9", "blue-500": "#77C0E4",
    "cobber-100": "#F1EFEB", "cobber-200": "#E4DFD7", "cobber-300": "#D6CEC3", "cobber-400": "#C9BEB0",
    "cobber-500": "#BBAE9B", "green-200": "#A9E3AD", "green-300": "#7ED584", "green-400": "#53C75B",
    "green-500": "#28B932", "grey-200": "#EBEBEB", "grey-300": "#CACACA", "grey-500": "#6C6C6C", "black-100": "#000000",
}

SAMPLED = {
    "light_blue": "#D1E2F2", "sand": "#B8AE9C", "blue": "#80B5D9", "mid_light_blue": "#B8D2EA",
    "very_light_blue": "#E9F1F9", "green": "#62AD41", "light_green": "#AACE90", "light_sand": "#DDD8D0",
    "logo_blue": "#67BFE8", "black": "#000000",
}
SAME_COLOUR = 3.0

PALETTE = {
    "light_blue": ("#D1E2F2", "sampled (blue-200 #C9E6F4 is 4.5 away)"),
    "sand": ("#BBAE9B", "official cobber-500 (sampled #B8AE9C, 1.4 away)"),
    "blue": ("#80B5D9", "sampled (blue-500 #77C0E4 is 4.2 away)"),
    "mid_light_blue": ("#B8D2EA", "sampled (blue-300 #ADD9EF is 5.5 away)"),
    "very_light_blue": ("#E4F2FA", "official blue-100 (sampled #E9F1F9, 2.5 away)"),
    "green": ("#62AD41", "sampled (green-500 #28B932 is 5.7 away)"),
    "light_green": ("#AACE90", "sampled (green-200 #A9E3AD is 6.6 away)"),
    "light_sand": ("#E4DFD7", "official cobber-200 (sampled #DDD8D0, 1.6 away)"),
    "logo_blue": ("#77C0E4", "official blue-500 (sampled #67BFE8, 1.8 away)"),
    "black": ("#000000", "official black-100 (sampled #000000)"),
    "chart_green": ("#28B932", "official green-500, the second colour of the website's chart sequence (not sampled)"),
}

SHADES = {
    "dark_blue": ("#3F7FAF", "blue, darker"),
    "darker_blue": ("#2F5F86", "blue, darker still"),
    "navy": ("#1F4E79", "blue, darkest"),
    "steel_blue": ("#5B8DB8", "blue, between blue and dark blue"),
    "cobalt": ("#2A6FA5", "blue, deeper"),
    "ink_blue": ("#16324F", "blue, darkest of all (the timing part)"),
    "dark_sand": ("#8C8270", "sand, darker"),
    "dark_green": ("#3D7A28", "green, darker"),
    "dark_grey": ("#4D4D4D", "neutral"),
    "grey": ("#6C6C6C", "official grey-500"),
    "light_grey": ("#CACACA", "official grey-300"),
    "pale_grey": ("#EBEBEB", "official grey-200"),
    "white": ("#FFFFFF", "background"),
}
COLOURS = {k: v[0] for k, v in {**PALETTE, **SHADES}.items()}


TEXT = COLOURS["black"]
RULE = COLOURS["black"]
GRID = COLOURS["pale_grey"]
MUTED = COLOURS["grey"]
BACKGROUND = COLOURS["white"]
STRESS_SHADE = COLOURS["light_blue"]
CALM_SHADE = COLOURS["light_sand"]
TABLE_HIGHLIGHT = COLOURS["light_blue"]
TABLE_GROUP = COLOURS["light_sand"]
TABLE_STRIPE = COLOURS["very_light_blue"]
INDEX_LINE = COLOURS["black"]
EPISODE = COLOURS["dark_sand"]
STRESS_LAYER = COLOURS["blue"]
STRESS_LINE = COLOURS["dark_blue"]
NEUTRAL_SHADE = COLOURS["pale_grey"]
SUBTLE_TEXT = COLOURS["grey"]
LINK = COLOURS["darker_blue"]


FILL = {"A": COLOURS["sand"], "B": COLOURS["green"], "C": COLOURS["blue"], "D": COLOURS["light_green"]}
LINE = {"A": COLOURS["dark_sand"], "B": COLOURS["dark_green"], "C": COLOURS["dark_blue"], "D": COLOURS["dark_grey"]}
for _s in tuple(FILL):
    FILL[f"{_s}2"], LINE[f"{_s}2"] = FILL[_s], LINE[_s]
CONSENSUS_FILL, CONSENSUS_LINE = FILL["C"], LINE["C"]

LINES = {"A": ("--", "s"), "B": ("-.", "^"), "C": ("-", "o"), "D": (":", "D")}

SENSITIVITIES = (
    (COLOURS["navy"], (0, (5, 2)), "X"),
    (COLOURS["steel_blue"], (0, (1, 1.5)), "v"),
    (COLOURS["darker_blue"], (0, (5, 1.5, 1, 1.5)), "h"),
    (COLOURS["cobalt"], (0, (3, 1, 1, 1, 1, 1)), "P"),
)

EXPOSURE, TIMING = COLOURS["mid_light_blue"], COLOURS["ink_blue"]


ASSET_GROUP = {
    "Equities": COLOURS["logo_blue"], "Government and mortgage bonds": COLOURS["chart_green"],
    "Credit": COLOURS["dark_blue"], "Alternatives": COLOURS["sand"], "Loan": COLOURS["grey"],
}

BLUES = (COLOURS["very_light_blue"], COLOURS["light_blue"], COLOURS["mid_light_blue"], COLOURS["blue"],
         COLOURS["steel_blue"], COLOURS["dark_blue"])


def excel(colour: str) -> str:
    return colour.lstrip("#").upper()


def sensitivity(k: int) -> tuple[str, object, str]:
    return SENSITIVITIES[k % len(SENSITIVITIES)]


def _rgb(colour: str) -> tuple[float, float, float]:
    h = colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(colour: str) -> float:
    r, g, b = (_linear(c) for c in _rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(colour: str, background: str = "#FFFFFF") -> float:
    a, b = sorted((luminance(colour), luminance(background)))
    return (b + 0.05) / (a + 0.05)


def lab(colour: str) -> tuple[float, float, float]:
    r, g, b = (_linear(c) for c in _rgb(colour))
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def lightness(colour: str) -> float:
    return lab(colour)[0]


def delta_e(c1: str, c2: str) -> float:
    l1, a1, b1 = lab(c1)
    l2, a2, b2 = lab(c2)
    cb = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(cb ** 7 / (cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p, h2p = math.degrees(math.atan2(b1, a1p)) % 360, math.degrees(math.atan2(b2, a2p)) % 360
    dh = 0.0 if c1p * c2p == 0 else (h2p - h1p + 180) % 360 - 180
    dl, dc = l2 - l1, c2p - c1p
    dhh = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dh / 2))
    lb, cbp = (l1 + l2) / 2, (c1p + c2p) / 2
    hb = (h1p + h2p) / 2 if abs(h1p - h2p) <= 180 else (h1p + h2p + 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(hb - 30)) + 0.24 * math.cos(math.radians(2 * hb))
         + 0.32 * math.cos(math.radians(3 * hb + 6)) - 0.2 * math.cos(math.radians(4 * hb - 63)))
    sl = 1 + 0.015 * (lb - 50) ** 2 / math.sqrt(20 + (lb - 50) ** 2)
    sc, sh = 1 + 0.045 * cbp, 1 + 0.015 * cbp * t
    rt = -2 * math.sqrt(cbp ** 7 / (cbp ** 7 + 25 ** 7)) * math.sin(math.radians(60 * math.exp(-((hb - 275) / 25) ** 2)))
    return math.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dhh / sh) ** 2 + rt * (dc / sc) * (dhh / sh))


def nearest_official(colour: str) -> tuple[str, float]:
    return min(((k, delta_e(colour, v)) for k, v in OFFICIAL.items()), key=lambda kv: kv[1])


LINE_COLOURS = (*LINE.values(), *(c for c, _, _ in SENSITIVITIES), TIMING, EPISODE, MUTED, RULE)


FONT_DIR = ROOT / "src" / "fonts"
FONT_FAMILY = "Liberation Sans"


def use_font() -> None:
    import matplotlib as mpl
    from matplotlib import font_manager
    manager = font_manager.fontManager
    manager.ttflist = [f for f in manager.ttflist if f.name != FONT_FAMILY]
    for path in sorted(FONT_DIR.glob("LiberationSans-*.ttf")):
        manager.addfont(str(path))
    manager._findfont_cached.cache_clear()
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT_FAMILY]})
    for weight in ("normal", "bold"):
        found = font_manager.findfont(font_manager.FontProperties(family=FONT_FAMILY, weight=weight),
                                      fallback_to_default=False)
        if Path(found).parent != FONT_DIR:
            raise RuntimeError(f"{FONT_FAMILY} ({weight}) resolves to {found}, not to {FONT_DIR}")


def apply() -> None:
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": RULE, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.facecolor": BACKGROUND, "figure.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
        "grid.color": GRID, "legend.edgecolor": COLOURS["light_grey"], "patch.edgecolor": RULE,
        "axes.prop_cycle": cycler(color=[LINE["C"], LINE["A"], LINE["B"], LINE["D"], *(c for c, _, _ in SENSITIVITIES)]),
    })


MM = 1 / 25.4
THESIS_WIDTH = 170 * MM
THESIS_FONT_SIZE = 9
THESIS_SMALL_FONT_SIZE = 8
THESIS_HEIGHT_SHORT = 65 * MM
THESIS_HEIGHT_ONE_PANEL = 80 * MM
THESIS_HEIGHT_TWO_PANEL = 120 * MM


ROLE_TABLE = (
    ("light_blue", "Stress shading; highlighted table rows"),
    ("blue", "Consensus: fill"),
    ("dark_blue", "Consensus: lines and markers"),
    ("sand", "Strategy A: fill"),
    ("dark_sand", "Strategy A: lines and markers; stress episodes"),
    ("green", "Strategy B: fill"),
    ("dark_green", "Strategy B: lines and markers"),
    ("light_green", "Strategy D: fill"),
    ("dark_grey", "Strategy D: lines and markers"),
    ("navy", "Sensitivity 1: dashed, cross"),
    ("steel_blue", "Sensitivity 2: dotted, triangle down"),
    ("darker_blue", "Sensitivity 3: dash-dot, hexagon"),
    ("cobalt", "Sensitivity 4: dash-dot-dot, plus"),
    ("mid_light_blue", "Timing decomposition: exposure"),
    ("ink_blue", "Timing decomposition: timing"),
    ("very_light_blue", "Alternate table rows"),
    ("light_sand", "Table group headers; calm side of a score"),
    ("logo_blue", "Logo blue; equities in Fig 4.1"),
    ("chart_green", "Government and mortgage bonds in Fig 4.1"),
    ("black", "Text, rules, zero lines, the S&P 500 index"),
)


def palette_figure(path: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    apply()
    path = ROOT / "presentation" / "style" / "palette.png" if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(ROLE_TABLE)
    fig, ax = plt.subplots(figsize=(10, 0.42 * n + 0.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(n + 1.3, -1.3)
    ax.axis("off")
    for x, head in ((0.0, "Colour"), (1.25, "Hex"), (2.35, "L*"), (3.0, "Contrast on white"), (4.75, "Role")):
        ax.text(x, -0.85, head, fontsize=9, fontweight="bold", va="center")
    ax.text(0.0, n + 0.55, "Sampension's palette (src/style.py): official codes of sampension.dk's design system where a "
            "sampled colour is within 3 CIEDE2000 of one, else the sampled code; darker shades for lines (contrast at "
            "least 3:1 on white). L*: lightness in greyscale.", fontsize=7.5, va="center", color=MUTED)
    for i, (name, role) in enumerate(ROLE_TABLE):
        colour = COLOURS[name]
        ax.add_patch(Rectangle((0.0, i - 0.36), 1.05, 0.72, facecolor=colour, edgecolor=COLOURS["light_grey"], lw=0.6))
        ax.text(1.25, i, colour, fontsize=9, va="center", family="monospace")
        ax.text(2.35, i, f"{lightness(colour):.0f}", fontsize=9, va="center")
        ax.text(3.0, i, f"{contrast(colour):.1f}:1", fontsize=9, va="center")
        ax.text(4.75, i, role, fontsize=9, va="center")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    if sys.argv[1:2] != ["palette"]:
        raise SystemExit("usage: python -m src.style palette [PATH]")
    print(palette_figure(sys.argv[2] if len(sys.argv) > 2 else None).relative_to(ROOT).as_posix())
