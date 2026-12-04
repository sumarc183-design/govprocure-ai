import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.prediction.features import CIBLE, preparer_table_prediction
from src.prediction.validation import (
    construire_pipeline,
    couverture_cible,
    decoupage_par_acheteur,
    decoupage_temporel,
    erreurs_par_segment,
    evaluer_scenario,
)


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "uid": [f"u{i}" for i in range(n)],
        "offresRecues": rng.integers(1, 12, n).astype(float),
        "montant": rng.uniform(1e3, 1e6, n),
        "dureeMois": rng.integers(1, 48, n).astype(float),
        "codeCPV": rng.choice(["45000000", "72000000", "33000000"], n),
        "procedure": rng.choice(["Procédure adaptée", "Appel d'offres ouvert"], n),
        "nature": "Marché",
        "acheteur_region_nom": rng.choice(["Bretagne", "Occitanie", None], n),
        "acheteur_id": rng.choice([f"a{i}" for i in range(40)], n),
        "dateNotification": pd.date_range("2019-01-01", periods=n, freq="5D").astype(str),
        "datePublicationDonnees": "2024-01-01",
        "titulaire_id": "t",
    })
    df.loc[0, "dateNotification"] = "0001-01-01"  # implausible date, left out
    return preparer_table_prediction(df)


def test_decoupage_temporel_respecte_l_ordre():
    table = _table()
    train, test, seuil = decoupage_temporel(table)
    d_train = pd.to_datetime(train["dateNotification"])
    d_test = pd.to_datetime(test["dateNotification"])
    assert d_train.max() < seuil <= d_test.min()
    assert len(train) + len(test) == len(table) - 1  # the year-1 row is excluded


def test_decoupage_par_acheteur_sans_acheteur_commun():
    train, test = decoupage_par_acheteur(_table())
    assert set(train["acheteur_id"]).isdisjoint(set(test["acheteur_id"]))


def test_encodage_appris_sur_le_train_et_categorie_inconnue_toleree():
    table = _table()
    train, test = table.iloc[:300].copy(), table.iloc[300:].copy()
    test["acheteur_region_nom"] = "Région jamais vue"
    pipeline = construire_pipeline(Ridge())
    pipeline.fit(train.drop(columns=[CIBLE]), train[CIBLE])
    encodeur = pipeline.named_steps["preparation"].named_transformers_["categories"]
    assert "Région jamais vue" not in np.concatenate(encodeur.categories_)
    assert np.isfinite(pipeline.predict(test)).all()


def test_evaluer_scenario_et_segments():
    table = _table()
    train, test = table.iloc[:300], table.iloc[300:]
    metriques, predictions = evaluer_scenario(train, test, {"ridge": Ridge()})
    assert set(metriques["ridge"]) >= {"r2_reel", "mae_reel"}
    segments = erreurs_par_segment(test, predictions["ridge"], "procedure_normalisee", n_min=1)
    assert sum(s["n"] for s in segments) == len(test)


def test_couverture_cible():
    df = pd.DataFrame({"procedure_normalisee": ["a", "a", "b", None],
                       "offresRecues": [1.0, None, None, 2.0]})
    res = {r["segment"]: r["taux_renseigne"] for r in couverture_cible(df)}
    assert res == {"a": 0.5, "b": 0.0, "inconnu": 1.0}
