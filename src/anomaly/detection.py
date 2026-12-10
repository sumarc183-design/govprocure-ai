"""
Anomaly detection on public contracts.

Two methods compared in depth (rather than several covered superficially):
- Isolation Forest: isolates points by recursively splitting them with
  random cuts; a point isolated quickly (few cuts needed) is considered
  anomalous. Fast, scalable, good for large volumes.
- Local Outlier Factor (LOF): compares the local density of a point with
  that of its neighbours. Detects "local" anomalies (a contract that is
  normal in absolute terms but atypical in its context) that Isolation
  Forest can miss.

Important: an anomaly detected here is NOT presented as fraud. It is only a
prioritisation of the cases to review.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.anomaly.explanation import expliquer
from src.anomaly.features import build_feature_matrix, deduplicate_marches

RANDOM_STATE = 42


def _scale_features(df_features: pd.DataFrame) -> pd.DataFrame:
    """Standardises the features (mean 0, standard deviation 1).

    Needed because amount and duration have very different scales; without
    it, the models would be dominated by the amount.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_features)
    return pd.DataFrame(scaled, columns=df_features.columns, index=df_features.index)


def detect_isolation_forest(
    df: pd.DataFrame, contamination: float = 0.05, transformation_log: bool = False
) -> pd.DataFrame:
    """Detects anomalies with Isolation Forest.

    contamination: expected share of anomalies in the data
    (0.05 = 5%, to adjust to the business context).

    transformation_log: see build_feature_matrix. Isolation Forest splits on
    thresholds over raw values (decision trees), not on distances — unlike
    LOF, it does not need this transformation in theory. The parameter is
    still exposed here to allow a symmetric comparison with detect_lof (see
    docs/decisions.md).

    Adds two columns:
    - anomaly_score_iforest: raw score (more negative = more anomalous)
    - is_anomaly_iforest: boolean based on the contamination threshold
    """
    return _isolation_forest(df, contamination, transformation_log)[0]


def _isolation_forest(df: pd.DataFrame, contamination: float, transformation_log: bool):
    """Detection result, the scaled matrix and the fitted model."""
    df, feature_cols = build_feature_matrix(df, transformation_log=transformation_log)
    X = _scale_features(df[feature_cols])

    model = IsolationForest(
        contamination=contamination, random_state=RANDOM_STATE, n_jobs=-1
    )
    predictions = model.fit_predict(X)
    scores = model.score_samples(X)

    df = df.copy()
    df["anomaly_score_iforest"] = scores
    df["is_anomaly_iforest"] = predictions == -1
    return df, X, model


def explain_isolation_forest(
    df: pd.DataFrame, contamination: float = 0.05, top: int = 10
) -> tuple[pd.DataFrame, dict]:
    """Same detection as detect_isolation_forest, plus a plain-word reason for
    the `top` most anomalous contracts (see src/anomaly/explanation.py).

    Returns (result, {row index: Explication}).
    """
    brut = deduplicate_marches(df)[["montant", "dureeMois"]]
    result, X, model = _isolation_forest(df, contamination, transformation_log=False)
    lignes = result.nsmallest(top, "anomaly_score_iforest").index
    return result, expliquer(result, X, model, lignes, brut)


def detect_lof(
    df: pd.DataFrame,
    contamination: float = 0.05,
    n_neighbors: int = 20,
    transformation_log: bool = False,
) -> pd.DataFrame:
    """Detects anomalies with Local Outlier Factor.

    n_neighbors: number of neighbours used to estimate the local density.
    Note: LOF is more expensive to compute than Isolation Forest (complexity
    between O(n log n) and O(n²) depending on the implementation) — use it
    on a sample if the dataset is very large.

    transformation_log: see build_feature_matrix. Relevant for LOF in
    particular, which relies on distances between points — without this
    transformation, extreme amounts (up to several billion) can dominate the
    neighbourhood computation.

    Adds two columns:
    - anomaly_score_lof: raw score (more negative = more anomalous)
    - is_anomaly_lof: boolean based on the contamination threshold
    """
    df, feature_cols = build_feature_matrix(df, transformation_log=transformation_log)
    X = _scale_features(df[feature_cols])

    model = LocalOutlierFactor(
        n_neighbors=n_neighbors, contamination=contamination, n_jobs=-1
    )
    predictions = model.fit_predict(X)
    scores = model.negative_outlier_factor_

    df = df.copy()
    df["anomaly_score_lof"] = scores
    df["is_anomaly_lof"] = predictions == -1
    return df


def compare_methods(
    df: pd.DataFrame, contamination: float = 0.05, transformation_log: bool = False
) -> dict:
    """Compares Isolation Forest and LOF on the same dataset.

    Returns a dict with:
    - n_total: number of contracts analysed
    - n_anomalies_iforest / n_anomalies_lof: number detected by each method
    - n_accord: number of contracts detected by both methods at once
    - taux_accord: share of contracts on which the two methods agree
      (among those detected by at least one method)

    A low agreement rate does not mean that one method is wrong: the two
    methods detect different kinds of anomalies by nature (Isolation Forest
    = global anomalies, LOF = local contextual anomalies). It is information
    to interpret, not simply a defect.
    """
    df_if = detect_isolation_forest(
        df, contamination=contamination, transformation_log=transformation_log
    )
    df_lof = detect_lof(
        df, contamination=contamination, transformation_log=transformation_log
    )

    is_anomaly_if = df_if["is_anomaly_iforest"]
    is_anomaly_lof = df_lof["is_anomaly_lof"]

    n_union = (is_anomaly_if | is_anomaly_lof).sum()
    n_accord = (is_anomaly_if & is_anomaly_lof).sum()

    return {
        "n_total": len(df),
        "n_anomalies_iforest": int(is_anomaly_if.sum()),
        "n_anomalies_lof": int(is_anomaly_lof.sum()),
        "n_accord": int(n_accord),
        "taux_accord": round(n_accord / n_union, 3) if n_union > 0 else 0.0,
    }
