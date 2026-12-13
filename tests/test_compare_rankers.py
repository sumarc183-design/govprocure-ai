"""Tests of the scoring helpers of the ranker benchmark."""

import numpy as np
import pandas as pd
import pytest

from src.search.compare_rankers import JUGEMENTS, REQUETES, intervalle, ndcg


def test_ndcg_perfect_partial_and_empty():
    assert ndcg(["a", "b", "c"], {"a", "b"}) == pytest.approx(1.0)
    assert ndcg(["x", "a"], {"a"}) == pytest.approx(1 / np.log2(3))
    assert ndcg(["x", "y"], {"a"}) == 0


def test_interval_contains_the_mean():
    bas, haut = intervalle(np.array([0.1, -0.05, 0.2, 0.0, 0.05]))
    assert bas <= 0.06 <= haut


def test_versioned_queries_and_judgements_match():
    rq, j = pd.read_csv(REQUETES), pd.read_csv(JUGEMENTS)
    assert len(rq) == 40 and rq["split"].value_counts().to_dict() == {"dev": 20, "test": 20}
    assert set(j["id"]) == set(rq["id"]) and j["relevant"].isin([0, 1]).all()
    assert not j.duplicated(["id", "uid"]).any()
