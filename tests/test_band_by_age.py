import numpy as np

from src import results_tables, variant_figures
from src.diagnostics import band_by_age as ba


def test_age_months_are_the_birthdays():
    assert ba.age_months() == [239, 359, 503]


def test_wealth_at_matches_the_net_terminal_wealth():
    rng = np.random.default_rng(0)
    sim = {"pretax_returns": rng.normal(0.005, 0.03, (4, 24)), "turnover": rng.uniform(0, 0.1, (4, 24))}
    ctx = {"contributions": np.full(24, 100.0)}
    for tc in (0, 10, 20):
        snapshots = ba.wealth_at(sim, ctx, tc, [11, 23])
        drag = sim["turnover"].sum(axis=1) / 2 * tc / 1e4 / 12
        expected = results_tables.accumulate(sim["pretax_returns"] - drag[:, None], ctx["contributions"])
        assert np.array_equal(snapshots[:, 1], expected)


def test_paired_adds_a_normal_interval():
    out = ba.paired([1.0, 2.0, 3.0, 4.0])
    half = 1.96 * np.std([1, 2, 3, 4], ddof=1) / 2
    assert np.isclose(out["ci95_low"], 2.5 - half) and np.isclose(out["ci95_high"], 2.5 + half)
    assert out["share_above_zero"] == 1.0


def test_update_captions_replaces_and_adds_sections(tmp_path):
    (tmp_path / "captions.md").write_text("# Figure captions (suggestions)\n\nHeader.\n\n"
                                          "## Figure 1: one (`fig1.pdf`)\n\nold one\n\n"
                                          "## Figure 3: three (`fig3.pdf`)\n\nold three\n", encoding="utf-8")
    variant_figures.update_captions([("Figure 3: three", [tmp_path / "fig3.pdf"], "new three"),
                             ("Figure 4: four", [tmp_path / "fig4.pdf"], "new four")], tmp_path, "unused")
    text = (tmp_path / "captions.md").read_text(encoding="utf-8")
    assert "old one" in text and "new three" in text and "new four" in text and "old three" not in text
    assert text.index("Figure 1") < text.index("Figure 3") < text.index("Figure 4")
    assert text.startswith("# Figure captions (suggestions)\n\nHeader.\n\n## Figure 1")
