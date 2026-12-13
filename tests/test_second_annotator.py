"""Tests of the second-annotator agreement."""

import pandas as pd
import pytest

from src.search.second_annotator import comparer, kappa, preparer


def test_prepare_hides_the_ai_label_and_draws_five_per_query():
    j = pd.DataFrame({"id": ["q1"] * 8 + ["q2"] * 3, "query": "x", "intent": "y",
                      "uid": [f"u{i}" for i in range(11)], "objet": "o", "relevant": [1, 0] * 5 + [1]})
    t = preparer(j)
    assert t["id"].value_counts().to_dict() == {"q1": 5, "q2": 3}
    assert (t["relevant"] == "").all()
    assert t.equals(preparer(j))


def test_kappa_and_agreement():
    assert kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert kappa([1, 1], [1, 1]) == 1.0
    p = pd.DataFrame({"id": ["a", "a", "b", "b", "c", "c"], "ai": [1, 0, 1, 1, 0, 0],
                      "human": [1, 0, 0, 1, 0, 1]})
    r = comparer(p, n=200)
    assert r["agreement"] == pytest.approx(4 / 6, abs=1e-3)
    assert (r["ai_1_human_0"], r["ai_0_human_1"]) == (1, 1)
    assert r["kappa_95"][0] <= r["kappa"] <= r["kappa_95"][1]
