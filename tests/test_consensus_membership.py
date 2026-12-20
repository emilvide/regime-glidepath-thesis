import pandas as pd

from src.diagnostics import consensus_membership as cm


def test_an_ensemble_is_stressed_only_when_every_member_is():
    table = pd.DataFrame({5: [1, 1, 0, 1], 20: [1, 0, 0, 1], 50: [1, 1, 1, 0]})
    assert cm.ensemble(table, (5, 20, 50)).tolist() == [1, 0, 0, 0]
    assert cm.ensemble(table, (5, 50)).tolist() == [1, 1, 0, 0]


def test_spells_count_the_cut_spells_at_the_ends_as_they_are():
    out = cm.spells(pd.Series([1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]))
    assert out["mean_stressed_spell"] == 1.5 and out["mean_calm_spell"] == 4.5
    assert out["share_stressed"] == 3 / 12 and out["switches_per_year"] == 3.0


def test_the_ensembles_and_the_rule_are_as_specified():
    assert cm.ENSEMBLES[cm.CONSENSUS] == (5, 20, 50)
    assert set(cm.ENSEMBLES.values()) == {(5, 20, 50), (5, 50), (5, 10, 20, 35, 50)}
    assert cm.DECIDING == "2000-2026" and len(cm.REFERENCES) * len(cm.RANKED) == 12


def test_a_tie_in_first_places_goes_to_the_ensemble_with_fewer_members():
    rows = []
    for period in cm.PERIODS:
        for name in cm.ENSEMBLES:
            row = {"ensemble": name, "period": period}
            for ref in cm.REFERENCES:
                for measure in cm.RANKED:
                    row[f"{ref}_{measure}"] = 0.5
            rows.append(row)
    table, selected = cm.ranking(pd.DataFrame(rows))
    assert selected["2000-2026"] == "Consensus (λ 5, 50)"
    assert (table[table["comparison"] == "first places (of 12)"][list(cm.ENSEMBLES)] == 12).all().all()
