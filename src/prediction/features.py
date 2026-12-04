"""
Data preparation to predict `offresRecues` (number of bids received by a
contract) from its features.

Target choice: offresRecues is a real observed variable (not an artificially
built label), useful to the business (it measures how competitive a
contract is), and fills a skills gap identified in the project's final
summary (no supervised regression/classification existed before this
module).

Two data quality problems found alongside this module, consistent with
those already met on `montant` in block 1:
- ~60% missing values, and the missing rate depends heavily on the
  procedure type (from 31% to almost 100% depending on the procedure) — a
  real selection bias, not chance. Documented in docs/limitations.md: the
  model can only learn from the procedures where offresRecues is mostly
  filled, and will generalise poorly to the others.
- negative values (impossible for a bid count, e.g. -8) and a very skewed
  distribution (median 3, max 20,300) — the same symptoms as `montant`, the
  same fixes: filtering invalid values, log transform for training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly.features import add_cpv_division, deduplicate_marches
from src.common.text_normalization import normaliser_texte_categorie

COLONNES_REQUISES = [
    "uid", "offresRecues", "montant", "dureeMois", "codeCPV",
    "procedure", "nature", "acheteur_region_nom",
]


DUREE_MAX_PLAUSIBLE_MOIS = 240  # 20 years — see the filtrer_cible_valide docstring


def filtrer_cible_valide(df: pd.DataFrame) -> pd.DataFrame:
    """Keeps only the rows usable for training:
    - offresRecues filled and valid (positive or zero — a negative bid count
      is an invalid value, same logic as filtering negative amounts in
      block 1);
    - strictly positive amount (needed for the log1p transform; a negative
      or zero amount would crash log1p or produce an unusable value — the
      same 64,408 rows flagged as suspicious in the block 1 quality audit);
    - dureeMois within a plausible range (0, 240] months (20 years).

    The dureeMois filter was added after a bug found in cross-validation: a
    row with dureeMois=21886 (>1,800 years, obviously wrong data) made a Ridge
    prediction blow up numerically (reasonable coefficient × aberrant value =
    extreme log value, which gives an almost infinite number once converted
    back with expm1 — an R² around -10^71 was observed). Checked on the whole
    dataset: 1,042 negative/zero values and 1,864 values > 240 months (up to
    31,410 months, ~2,618 years) — 0.09% of the rows in total, a filter that
    barely reduces the training volume but protects against this kind of
    numerical instability.
    """
    df = df.dropna(subset=["offresRecues"])
    df = df[df["offresRecues"] >= 0]
    df = df[df["montant"] > 0]
    df = df[(df["dureeMois"] > 0) & (df["dureeMois"] <= DUREE_MAX_PLAUSIBLE_MOIS)]
    return df


def preparer_donnees_completes(df: pd.DataFrame) -> pd.DataFrame:
    """Full preparation pipeline, in the order that matters:

    1. Filter the valid target (before anything else, no point processing
       rows that will be excluded anyway).
    2. Deduplicate by contract through `deduplicate_marches` (anomaly
       module), rather than duplicating the same line of code here again — a
       block 1 lesson, already reapplied 3 times elsewhere in the project
       (see docs/decisions.md).
    3. Normalise the text categories (procedure, nature) through the common
       module — which also fixes a never-handled bug on `procedure` (16
       distinct values, 11 real ones once normalised).
    4. Add the CPV division (reuses the anomaly block function, same
       principle: the full CPV code is too fine, the 2-digit division gives
       reliable groups).
    """
    df = filtrer_cible_valide(df)
    df = deduplicate_marches(df)

    df["procedure_normalisee"] = df["procedure"].apply(normaliser_texte_categorie)
    df["nature_normalisee"] = df["nature"].apply(normaliser_texte_categorie)

    df = add_cpv_division(df)

    return df


FEATURES_NUMERIQUES = ["log_montant", "dureeMois"]
FEATURES_CATEGORIELLES = ["procedure_normalisee", "nature_normalisee", "cpv_division", "acheteur_region_nom"]
CIBLE = "log_offresRecues"


def preparer_table_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Prepared table, one row per contract, before any encoding.

    Keeps the raw feature columns (and any extra column such as
    `dateNotification` or `acheteur_id`) so that a split can be made first and
    the encoding learnt on the training part only — see
    src/prediction/validation.py. Nothing here is learnt from the data: the
    filters guarantee a positive amount and a duration in (0, 240] months, so
    no imputation statistic is needed.
    """
    df = preparer_donnees_completes(df)
    df["log_montant"] = np.log1p(df["montant"])
    df[CIBLE] = np.log1p(df["offresRecues"])
    for col in FEATURES_CATEGORIELLES:
        df[col] = df[col].fillna("inconnu")
    return df.reset_index(drop=True)


def construire_matrice_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Builds the feature matrix (X) and the transformed target (y) for
    training.

    log1p transform on amount and on the target (offresRecues): justified by
    their extreme skewness, same reasoning as for amounts in block 2
    (recommendation received in an external review, tested here). log1p
    rather than a plain log to handle zeros without error (log(0) is
    undefined, log1p(0) = 0).

    Returns (X, y, feature_cols) where X holds the already transformed
    numerical columns and the one-hot encoded categorical ones.

    The one-hot columns are built on the whole dataset, before any split:
    kept to reproduce the historical results (R² = 0.676). The validation in
    src/prediction/validation.py learns the encoding on the training part
    only.
    """
    df = preparer_donnees_completes(df)

    df["log_montant"] = np.log1p(df["montant"].fillna(df["montant"].median()))
    df["log_offresRecues"] = np.log1p(df["offresRecues"])

    features_numeriques = ["log_montant", "dureeMois"]
    df["dureeMois"] = df["dureeMois"].fillna(df["dureeMois"].median())

    features_categorielles = ["procedure_normalisee", "nature_normalisee", "cpv_division", "acheteur_region_nom"]
    for col in features_categorielles:
        df[col] = df[col].fillna("inconnu")

    X_categoriel = pd.get_dummies(df[features_categorielles], prefix=features_categorielles)
    X = pd.concat([df[features_numeriques].reset_index(drop=True), X_categoriel.reset_index(drop=True)], axis=1)
    y = df["log_offresRecues"].reset_index(drop=True)

    return X, y, list(X.columns)
