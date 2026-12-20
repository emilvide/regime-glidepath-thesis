import pandas as pd

from src.diagnostics import validation_periods as sp


def test_candidate_labels_build_the_ensembles_from_the_members():
    singles = pd.DataFrame({n: [0, 0, 0] for n in sp.SINGLES})
    for lam, value in zip(sp.LAMBDAS, ([1, 1, 1], [1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 1])):
        singles[f"jump_lambda{lam}"] = value
    labels = sp.candidate_labels(singles)
    assert list(labels.columns) == list(sp.CANDIDATES)
    assert labels["consensus_5"].tolist() == [1, 0, 0]
    assert labels["consensus_3"].tolist() == [1, 0, 0]
    assert labels["consensus_2"].tolist() == [1, 0, 1]
    assert labels["scaled_ensemble"].tolist() == [1, 1, 0]
    assert labels["macro_consensus_5"].tolist() == [0, 0, 0]


def test_ranking_breaks_ties_by_members_then_mean_rank():
    rows = []

    for comparison, ranks in (("x", {"jump_lambda5": 1, "jump_lambda10": 2, "consensus_5": 3}),
                              ("y", {"jump_lambda5": 3, "jump_lambda10": 1, "consensus_5": 2}),
                              ("z", {"jump_lambda5": 3, "jump_lambda10": 2, "consensus_5": 1})):
        rows += [{"period": "p", "comparison": comparison, "candidate": n, "value": -r, "rank": r, "first": r == 1}
                 for n, r in ranks.items()]
    rank = sp.ranking(pd.DataFrame(rows))
    assert rank["candidate"].tolist() == ["jump_lambda10", "jump_lambda5", "consensus_5"]
    assert rank["tie_broken_by"].iloc[0] == "mean rank"
