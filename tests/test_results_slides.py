import pandas as pd
import pytest

from src import results_slides as pr
from src import model_variants


def test_the_main_model_and_its_sensitivities_in_order():
    assert pr.CANDIDATES == ("consensus_5", "consensus_3", "scaled_ensemble", "jump_lambda20")
    assert pr.CANDIDATES[0] == model_variants.MAIN_MODEL
    assert pr.TAGS[model_variants.ALL_THREE] == ("consensus_3", "returns_ensemble_all3", "returns_ensemble_atleast3")
    assert len({pr.CAND_STYLE[c][1] for c in pr.CANDIDATES}) == 4
    assert len({pr.CAND_COLOUR[c] for c in pr.CANDIDATES}) == 4
    assert pr.OUT.name == "2026-10-15" and pr.RECORD.name == "2026-10-12"


def test_the_12_october_deck_is_never_written(tmp_path):
    with pytest.raises(ValueError):
        pr._checked(pr.RECORD / "figures" / "x.png")
    assert pr._checked(tmp_path / "x.png") == tmp_path / "x.png"


def test_cells_too_wide_for_their_column_put_the_share_on_a_second_line():
    df = pd.DataFrame({"a": ["+0.79m (97%)", "fails"], "b": ["Reference: this row (A2)", "x"]})
    parts, heights = pr._wrapped([(None, df)], width=2.0, first_width=1.0, widths=None, row_h=0.33)
    out = parts[0][1]
    assert out.loc[0, "a"] == "+0.79m\n(97%)" and out.loc[0, "b"] == "Reference: this row (A2)"
    assert heights == [0.52]


def test_numbers_are_rounded_with_the_share_above_zero_in_brackets():
    assert pr.money(1_499_212.5, 0.8758) == "+1.50m (88%)"
    assert pr.money(-584_697.3, 0.3112) == "−0.58m (31%)"
    assert pr.pp(0.018209, 0.9566) == "+1.8pp (96%)"
    assert pr.pp(-0.0000034, 0.84) == "0.0pp (84%)"
    assert pr.money(float("nan")) == "–"
    assert pr._tick(0.25) == "+0.25" and pr._tick(-1.0) == "−1" and pr._tick(0.0) == "0"


def test_paired_reads_one_row_from_a_table_or_a_frame():
    frame = pd.DataFrame({"comparison": ["C - A", "C - A"], "metric": ["terminal_wealth"] * 2, "tc_bp": [20, 10],
                          "mean": [2.0, 1.0], "share_above_zero": [0.9, 0.8]})
    assert pr.paired(frame, "C - A", "terminal_wealth") == (1.0, 0.8)


def test_the_validation_cases_combine_both_hedge_ratios_and_the_smoothed_alternatives():
    cases = pr.validation_cases()
    assert set(cases["year"]) == {2021, 2022, 2023, 2024, 2025, 2026} and len(cases) == 24
    assert (cases["a_100"] - cases["reported"] - cases["diff_100"]).abs().max() < 1e-9
    assert (cases["a_75"] - cases["reported"] - cases["diff_75"]).abs().max() < 1e-9
    assert (cases["a_smoothed"] - cases["reported"] - cases["diff_smoothed"]).abs().max() < 1e-9


def test_the_images_carry_no_title_their_captions_are_recorded():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    pr.header(fig, "A title", "A subtitle")
    assert fig.texts == []
    assert pr._PENDING.pop(id(fig)) == ("A title", "A subtitle")
    plt.close(fig)


def test_the_timing_decomposition_has_one_colour_per_part():
    assert pr.EXPOSURE_COLOUR != pr.TIMING_COLOUR
    assert {pr.EXPOSURE_COLOUR, pr.TIMING_COLOUR}.isdisjoint(set(pr.COLOUR.values()) | set(pr.CAND_COLOUR.values()))
