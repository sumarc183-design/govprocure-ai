"""
Cleaning of the DECP data, based on the rules identified during the quality
audit (see docs/data_sources.md and docs/limitations.md).

This module does not silently drop problematic data: it *flags* it (flag
columns), so that the following blocks (anomalies, search) can decide for
themselves what to do with it instead of losing the information.
"""

from __future__ import annotations

import pandas as pd

from src.common.text_normalization import retirer_accents
from src.quality.audit import DATE_MAX_PLAUSIBLE, DATE_MIN_PLAUSIBLE, MONTANT_MAX_PLAUSIBLE


def _normalize_text(value: str) -> str:
    """Normalises a categorical value: lowercase, no accents, no extra spaces."""
    if not isinstance(value, str):
        return value
    value = value.strip().lower()
    value = retirer_accents(value)
    return value


# Mapping to a readable canonical label, after normalisation.
# To be extended if new variants appear in future extractions.
NATURE_CANONICAL = {
    "marche": "Marché",
    "marche subsequent": "Marché subséquent",
    "accord-cadre": "Accord-cadre",
    "accord cadre": "Accord-cadre",
    "marche de partenariat": "Marché de partenariat",
}


def normalize_nature(df: pd.DataFrame) -> pd.DataFrame:
    """Normalises the `nature` column to canonical labels.

    Replaces case/accent variants ('MARCHE', 'marché', 'Marché') with a
    single consistent label, without losing the original information (kept
    in `nature_original`).
    """
    df = df.copy()
    if "nature" not in df.columns:
        return df

    df["nature_original"] = df["nature"]
    normalized = df["nature"].apply(_normalize_text)
    df["nature"] = normalized.map(NATURE_CANONICAL).fillna(df["nature"])
    return df


def flag_montant_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Adds flag columns on suspicious amounts, without removing them.

    - montant_negatif_ou_nul: True if amount <= 0
    - montant_extreme: True if amount > plausible threshold (EUR 1bn by default)

    These contracts stay in the dataset: it is up to the anomaly block to
    decide whether they must be excluded, fixed, or treated as cases to
    review first.
    """
    df = df.copy()
    if "montant" not in df.columns:
        return df

    df["montant_negatif_ou_nul"] = df["montant"] <= 0
    df["montant_extreme"] = df["montant"] > MONTANT_MAX_PLAUSIBLE
    return df


def flag_date_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a flag on dates outside the plausible range, column by column."""
    df = df.copy()
    for col in ("dateNotification", "datePublicationDonnees"):
        if col not in df.columns:
            continue
        flag_col = f"{col}_hors_plage"
        df[flag_col] = (df[col] < DATE_MIN_PLAUSIBLE) | (df[col] > DATE_MAX_PLAUSIBLE)
        # A missing date (NaT) is not "out of range", just absent.
        df.loc[df[col].isna(), flag_col] = False
    return df


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Applies all the cleaning rules, in order.

    Returns a dataframe enriched with flag columns, with no information
    loss compared with the original.
    """
    df = normalize_nature(df)
    df = flag_montant_issues(df)
    df = flag_date_issues(df)
    return df
