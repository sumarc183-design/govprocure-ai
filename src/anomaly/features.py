"""
Feature preparation for anomaly detection.

Principle: turn the raw DECP columns into numerical variables usable by
Isolation Forest / LOF, and compute a gap relative to "comparable"
contracts (same CPV division).

Granularity choice: grouping is done by CPV division (first 2 digits of
codeCPV, e.g. '45' = construction work), not by full CPV code.
The full code (8 digits) gives ~8,900 categories, far too fine to compute
reliable medians (some have only 1 or 2 contracts).
The CPV division gives ~174 groups, all well populated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.contracts import dedupliquer_par_marche

MIN_MARCHES_PAR_GROUPE = 30  # below this, the group median is not reliable


def add_cpv_division(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts the CPV division (first 2 digits) from codeCPV."""
    df = df.copy()
    df["cpv_division"] = df["codeCPV"].astype(str).str[:2]
    df.loc[df["codeCPV"].isna(), "cpv_division"] = np.nan
    return df


def add_comparable_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """Computes the gap of the amount and duration relative to the median
    of comparable contracts (same CPV division).

    Adds:
    - montant_ratio_mediane_cpv: amount / group median (1.0 = in line)
    - duree_ratio_mediane_cpv: same for dureeMois
    - cpv_groupe_taille: number of contracts in the group (to judge reliability)
    """
    df = add_cpv_division(df)

    group = df.groupby("cpv_division")
    montant_median = group["montant"].transform("median")
    duree_median = group["dureeMois"].transform("median")
    group_size = group["uid"].transform("size")

    # Avoid division by zero / zero median
    df["montant_ratio_mediane_cpv"] = np.where(
        montant_median > 0, df["montant"] / montant_median, np.nan
    )
    df["duree_ratio_mediane_cpv"] = np.where(
        duree_median > 0, df["dureeMois"] / duree_median, np.nan
    )
    df["cpv_groupe_taille"] = group_size
    df["cpv_groupe_fiable"] = group_size >= MIN_MARCHES_PAR_GROUPE

    return df


def deduplicate_marches(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicates by `uid` (keeps a single row per contract).

    Fix of a bug found during an external review of the project: the
    dataset has a (contract × supplier) granularity — the same co-contracted
    contract can appear up to about ten times (one row per attached
    supplier). Without this deduplication, these contracts are
    over-represented in the training of the anomaly models, which can
    distort LOF neighbourhoods and the agreement rate between methods, and
    show the same contract several times in the alerts.

    The same principle had already been identified and fixed for the search
    engine (block 3, `apply_strict_filters`) but had not been reapplied here
    before anomaly detection — an acknowledged mistake, see
    docs/decisions.md.

    The row kept for each contract follows an explicit, order-independent
    rule (most recent publication, then highest amount, then smallest
    supplier id), shared with the other blocks: see
    src/common/contracts.py.
    """
    if "uid" not in df.columns:
        return df
    return dedupliquer_par_marche(df)


def _log_signe(x: pd.Series) -> pd.Series:
    """Signed log transform: sign(x) * log1p(|x|).

    Used instead of a plain log1p because `montant` contains negative values
    (~2% of the dataset, down to EUR -7.1M, see the block 1 quality audit) —
    a standard log1p fails (undefined) for x <= -1. The signed log compresses
    the scale symmetrically on both sides of zero, keeping the original
    sign, rather than forcing negative values to be filtered out (they are
    precisely meant to stay as anomaly candidates, not to be excluded as in
    the prediction block).

    Suggestion received in an external review (log1p on amount, before
    LOF) — adapted here to handle this real case not anticipated by the
    original suggestion.
    """
    return np.sign(x) * np.log1p(np.abs(x))


def build_feature_matrix(
    df: pd.DataFrame, transformation_log: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Builds the matrix of numerical variables for the anomaly models.

    Returns (enriched_df, list_of_feature_columns).
    Missing values in the features are imputed with the column median (a
    simple, documented choice; to be refined if needed).

    Deduplicates by contract (see deduplicate_marches) before any
    computation, so that group medians and model training rely on unique
    contracts, not on (contract × supplier) rows.

    transformation_log: if True, applies a signed log transform (see
    _log_signe) to `montant` and `montant_ratio_mediane_cpv` before
    standardisation. Rationale: both variables are extremely skewed
    (amounts up to several billion), which can let a handful of extreme
    values dominate the distances computed by LOF. Disabled by default so as
    not to change the behaviour already validated in the previous blocks —
    to be enabled explicitly for comparison (see docs/limitations.md for the
    result of this comparison).
    """
    df = deduplicate_marches(df)
    df = add_comparable_deviation(df)

    feature_cols = [
        "montant",
        "dureeMois",
        "montant_ratio_mediane_cpv",
        "duree_ratio_mediane_cpv",
    ]

    df_features = df[feature_cols].copy()

    if transformation_log:
        df_features["montant"] = _log_signe(df_features["montant"])
        df_features["montant_ratio_mediane_cpv"] = _log_signe(
            df_features["montant_ratio_mediane_cpv"]
        )

    for col in feature_cols:
        median = df_features[col].median()
        df_features[col] = df_features[col].fillna(median)

    df = df.copy()
    df[feature_cols] = df_features

    return df, feature_cols
