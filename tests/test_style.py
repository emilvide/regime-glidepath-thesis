import ast
import re
from pathlib import Path

from src import style

SRC = Path(__file__).resolve().parent.parent / "src"
COLOUR_KEYWORDS = {"color", "colors", "colour", "facecolor", "facecolors", "edgecolor", "edgecolors", "mfc", "mec",
                   "markerfacecolor", "markeredgecolor", "c", "cmap", "fgColor", "bgColor", "start_color", "end_color"}
HEX = re.compile(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b")


def _offences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in COLOUR_KEYWORDS and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str) and node.value.value != "none":
            found.append(f"{path.name}:{node.lineno}: {node.arg}={node.value.value!r}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and HEX.search(node.value):
            found.append(f"{path.name}:{node.lineno}: {HEX.search(node.value).group()}")
    return found


def test_no_colour_is_named_outside_style():
    offences = [o for p in sorted(SRC.rglob("*.py")) if p.name != "style.py" for o in _offences(p)]
    assert not offences, "colours named outside src/style.py:\n" + "\n".join(offences)


def test_official_codes_where_the_sampled_colour_is_close():
    for name, sampled in style.SAMPLED.items():
        official, distance = style.nearest_official(sampled)
        used = style.PALETTE[name][0]
        if distance <= style.SAME_COLOUR:
            assert used == style.OFFICIAL[official], name
        else:
            assert used == sampled, name


def test_lines_and_markers_have_contrast_on_white():
    for colour in style.LINE_COLOURS:
        assert style.contrast(colour) >= 3.0, colour
    assert style.contrast(style.TEXT) >= 7.0


def test_lines_of_similar_lightness_differ_in_style_and_marker():
    lines = [(style.LINE[s], *style.LINES[s]) for s in ("A", "B", "C", "D")] + list(style.SENSITIVITIES)
    assert len({(str(ls), m) for _, ls, m in lines}) == len(lines)
    assert len({m for _, _, m in lines}) == len(lines)
    assert len({c for c, _, _ in lines}) == len(lines)


def test_roles():
    assert style.STRESS_SHADE == style.TABLE_HIGHLIGHT == "#D1E2F2"
    assert style.TABLE_GROUP == style.COLOURS["light_sand"] and style.TEXT == style.RULE == "#000000"
    assert style.FILL["C"] == style.COLOURS["blue"] and style.LINE["C"] == "#3F7FAF"
    assert style.FILL["A"] == style.COLOURS["sand"] and style.LINE["A"] == "#8C8270"
    assert style.LINE["C2"] == style.LINE["C"] and style.FILL["D2"] == style.FILL["D"]
    assert style.excel("#d1e2f2") == "D1E2F2"
    assert abs(style.delta_e("#B8AE9C", "#BBAE9B") - 1.4) < 0.1 and style.delta_e("#000000", "#000000") == 0


def test_palette_figure(tmp_path):
    path = style.palette_figure(tmp_path / "palette.png")
    assert path.exists() and path.stat().st_size > 10_000
