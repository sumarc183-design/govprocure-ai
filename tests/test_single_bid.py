"""Single-bid study: buyer history without the future, simple rules, capture with ties."""

import numpy as np
import pandas as pd
import pytest

from src.prediction.single_bid import (
    LISSAGE,
    ajouter_historique_acheteur,
    auc_bootstrap,
    capture,
    regle_procedure_cpv,
)


def contrats(lignes):
    return pd.DataFrame(lignes, columns=["acheteur_id", "annee", "un_seul"])


def test_buyer_history_only_uses_earlier_years():
    df = contrats([("A", 2020, 1), ("A", 2020, 1), ("B", 2020, 0), ("B", 2020, 0),
                   ("A", 2021, 0), ("B", 2021, 1), ("A", 2022, 1), ("C", 2022, 1)])
    out = ajouter_historique_acheteur(df)
    a2021 = out[(out.acheteur_id == "A") & (out.annee == 2021)].iloc[0]
    prior_2021 = 2 / 4  # 2020 only
    assert a2021.taux_acheteur == pytest.approx((2 + LISSAGE * prior_2021) / (2 + LISSAGE))
    assert a2021.historique == 2
    a2022 = out[(out.acheteur_id == "A") & (out.annee == 2022)].iloc[0]
    prior_2022 = 3 / 6  # 2020 and 2021
    assert a2022.taux_acheteur == pytest.approx((2 + LISSAGE * prior_2022) / (3 + LISSAGE))
    c2022 = out[out.acheteur_id == "C"].iloc[0]  # new buyer: the earlier global rate
    assert (c2022.taux_acheteur, c2022.historique) == (pytest.approx(prior_2022), 0)
    assert out[out.annee == 2020].taux_acheteur.isna().all()  # no earlier year to use


def test_changing_a_later_year_never_changes_earlier_features():
    df = contrats([("A", 2020, 1), ("A", 2021, 0), ("A", 2022, 1), ("B", 2021, 1)])
    changed = df.copy()
    changed.loc[changed.annee == 2022, "un_seul"] = 0
    first = ajouter_historique_acheteur(df).query("annee < 2022")
    second = ajouter_historique_acheteur(changed).query("annee < 2022")
    pd.testing.assert_frame_equal(first.drop(columns="un_seul"), second.drop(columns="un_seul"))


def test_procedure_rule_falls_back_to_the_training_rate():
    train = pd.DataFrame({"procedure_normalisee": ["p"] * 4 + ["q"] * 2,
                          "cpv_division": ["45"] * 6, "un_seul": [1, 1, 1, 0, 0, 0]})
    test = pd.DataFrame({"procedure_normalisee": ["p", "z"], "cpv_division": ["45", "45"]})
    prior = 0.5
    assert regle_procedure_cpv(train, test) == pytest.approx(
        [(3 + LISSAGE * prior) / (4 + LISSAGE), prior])


def test_capture_counts_ties_pro_rata():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    score = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    result = capture(y, score, 0.2)  # 2 contracts: the top one, then 1 of 4 tied
    assert result["contracts_reviewed"] == 2
    assert result["single_bid_found"] == pytest.approx(round((1 + 0.25) / 3, 3))


def test_bootstrap_interval_contains_the_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    score = y + rng.normal(0, 1, 400)
    intervals, _ = auc_bootstrap(y, {"s": score}, rng.integers(0, 40, 400), n=100)
    low, high = intervals["s"]
    from sklearn.metrics import roc_auc_score
    assert low <= roc_auc_score(y, score) <= high
