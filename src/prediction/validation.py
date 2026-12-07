"""
Out-of-sample validation of the `offresRecues` prediction.

The historical results (R² = 0.676, MAE = 5.45 bids) come from a random
split, with the one-hot encoding built on the whole dataset. This module
checks how far they hold in two harder settings:

- temporal split: trained on the contracts notified before a cut-off date,
  evaluated on the later ones — the realistic use of a model;
- split by buyer: the buyers of the test set never appear in training — does
  the model transfer to new buyers?

In every setting, the encoding of the categories is learnt on the training
part only (scikit-learn Pipeline), so the test set brings no information to
the preparation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.prediction.features import CIBLE, FEATURES_CATEGORIELLES, FEATURES_NUMERIQUES
from src.prediction.models import RANDOM_STATE, evaluer_predictions

COLONNES_FEATURES = FEATURES_NUMERIQUES + FEATURES_CATEGORIELLES


def construire_pipeline(modele) -> Pipeline:
    """Encoding + model in one object, so that `fit` learns the categories
    from the training rows only. A category never seen in training is
    encoded as all zeros instead of raising an error."""
    preparation = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), FEATURES_CATEGORIELLES),
        ("numeriques", "passthrough", FEATURES_NUMERIQUES),
    ])
    return Pipeline([("preparation", preparation), ("modele", modele)])


def modeles_de_reference() -> dict:
    """The three models of the historical comparison, same settings."""
    return {
        "baseline_mediane": DummyRegressor(strategy="median"),
        "ridge": Ridge(random_state=RANDOM_STATE),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def decoupage_aleatoire(table: pd.DataFrame, fraction_test: float = 0.2):
    """Random split, as in the historical results."""
    return train_test_split(table, test_size=fraction_test, random_state=RANDOM_STATE)


def decoupage_temporel(
    table: pd.DataFrame,
    colonne_date: str = "dateNotification",
    fraction_test: float = 0.2,
    date_min: str = "2018-01-01",
    date_max: str | None = None,
):
    """Trains on the oldest contracts, tests on the most recent
    `fraction_test`.

    Rows without a plausible date are left out: the file holds a few hundred
    dates such as year 1 or 1899, and almost no contract before 2018.
    Returns (train, test, cut-off date); every training date is strictly
    before the cut-off and every test date is on or after it.
    """
    dates = pd.to_datetime(table[colonne_date], errors="coerce")
    plausible = dates >= pd.Timestamp(date_min)
    if date_max is not None:
        plausible &= dates <= pd.Timestamp(date_max)
    valides, dates = table[plausible], dates[plausible]
    seuil = dates.quantile(1 - fraction_test)
    return valides[dates < seuil], valides[dates >= seuil], seuil


def decoupage_temporel_nouveaux_acheteurs(table: pd.DataFrame, colonne_groupe: str = "acheteur_id"):
    """Later contracts of buyers never seen in training: the two constraints
    together. Same training set and cut-off as `decoupage_temporel`; the test
    set is its subset of unseen buyers. Returns (train, test, cut-off date)."""
    train, test, seuil = decoupage_temporel(table)
    nouveaux = test[colonne_groupe].notna() & ~test[colonne_groupe].isin(train[colonne_groupe])
    return train, test[nouveaux], seuil


def decoupage_par_acheteur(
    table: pd.DataFrame, colonne_groupe: str = "acheteur_id", fraction_test: float = 0.2
):
    """Split where no buyer appears in both train and test."""
    table = table[table[colonne_groupe].notna()]
    separateur = GroupShuffleSplit(n_splits=1, test_size=fraction_test, random_state=RANDOM_STATE)
    idx_train, idx_test = next(separateur.split(table, groups=table[colonne_groupe]))
    return table.iloc[idx_train], table.iloc[idx_test]


def evaluer_scenario(
    train: pd.DataFrame, test: pd.DataFrame, modeles: dict | None = None
) -> tuple[dict, dict]:
    """Fits each model on `train` and evaluates it on `test`.

    Returns (metrics per model, test predictions in log space per model).
    """
    modeles = modeles or modeles_de_reference()
    metriques, predictions = {}, {}
    for nom, modele in modeles.items():
        pipeline = construire_pipeline(modele)
        pipeline.fit(train[COLONNES_FEATURES], train[CIBLE])
        pred = pipeline.predict(test[COLONNES_FEATURES])
        predictions[nom] = pred
        metriques[nom] = evaluer_predictions(test[CIBLE].values, pred)
    return metriques, predictions


def erreurs_par_segment(
    test: pd.DataFrame, pred_log: np.ndarray, colonne: str, n_min: int = 200
) -> list[dict]:
    """Mean absolute error (in bids) per value of `colonne`, for the segments
    with at least `n_min` test contracts, largest segments first."""
    reel = np.expm1(test[CIBLE].to_numpy())
    predit = np.clip(np.expm1(pred_log), 0, None)
    erreurs = pd.DataFrame({
        "segment": test[colonne].to_numpy(),
        "erreur": np.abs(reel - predit),
        "reel": reel,
    })
    groupes = erreurs.groupby("segment").agg(
        n=("erreur", "size"), mae_reel=("erreur", "mean"), mediane_offres=("reel", "median")
    )
    groupes = groupes[groupes["n"] >= n_min].sort_values("n", ascending=False)
    return [
        {"segment": str(seg), "n": int(r.n), "mae_reel": round(float(r.mae_reel), 2),
         "mediane_offres": float(r.mediane_offres)}
        for seg, r in groupes.iterrows()
    ]


def couverture_cible(df: pd.DataFrame, colonne: str = "procedure_normalisee") -> list[dict]:
    """Share of contracts whose `offresRecues` is filled, per segment.

    Computed on the deduplicated contracts before the target filter: it
    shows where the model has something to learn from, and where it does
    not.
    """
    renseigne = df["offresRecues"].notna()
    groupes = renseigne.groupby(df[colonne].fillna("inconnu")).agg(["size", "mean"])
    groupes = groupes.sort_values("size", ascending=False)
    return [
        {"segment": str(seg), "n": int(r["size"]), "taux_renseigne": round(float(r["mean"]), 3)}
        for seg, r in groupes.iterrows()
    ]
