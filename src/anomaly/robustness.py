"""
Stability (reproducibility) check of the anomaly detection results.

A result obtained on a single sample draw can be a stroke of luck (or bad
luck). This module repeats the analysis on several independent samples to
check that the result is stable, not an artefact of the precise draw used.
"""

from __future__ import annotations

import statistics

import pandas as pd

from src.anomaly.detection import compare_methods


def check_agreement_stability(
    df: pd.DataFrame,
    sample_size: int = 20_000,
    n_repeats: int = 5,
    contamination: float = 0.05,
    seeds: list[int] | None = None,
    transformation_log: bool = False,
) -> dict:
    """Repeats compare_methods() on several independent samples.

    Returns a dict with the mean and standard deviation of the agreement
    rate between Isolation Forest and LOF, plus the per-draw detail.

    A low standard deviation (relative to the mean) indicates a stable,
    reproducible result. A high standard deviation would on the contrary
    indicate that the result depends heavily on the draw — a sign that the
    method should be revisited or the sample size increased.

    transformation_log: see build_feature_matrix (src/anomaly/features.py).
    Compares stability with and without the log transform of amounts before
    LOF (see docs/limitations.md for the result).
    """
    seeds = seeds or list(range(n_repeats))
    resultats = []

    for seed in seeds:
        sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
        result = compare_methods(
            sample, contamination=contamination, transformation_log=transformation_log
        )
        resultats.append({"seed": seed, **result})

    taux_accord_list = [r["taux_accord"] for r in resultats]

    return {
        "n_repeats": len(seeds),
        "sample_size": sample_size,
        "taux_accord_moyen": round(statistics.mean(taux_accord_list), 4),
        "taux_accord_ecart_type": round(statistics.stdev(taux_accord_list), 4)
        if len(taux_accord_list) > 1
        else 0.0,
        "detail_par_tirage": resultats,
    }


def _jaccard(a: set, b: set) -> float:
    return round(len(a & b) / len(a | b), 4) if (a | b) else 1.0


def stabilite_lof(
    df: pd.DataFrame,
    voisinages: tuple[int, ...] = (10, 20, 35, 50),
    reference: int = 20,
    contamination: float = 0.05,
) -> dict:
    """How much the LOF alerts depend on the number of neighbours and on
    identical profiles.

    LOF compares the density around a contract with that of its neighbours.
    When many contracts share exactly the same feature values (same amount,
    duration and CPV ratios), their distances are zero and scikit-learn warns
    that the scores become unreliable. This function measures:

    - how many contracts share their exact profile with another one;
    - the Jaccard overlap between the alerts obtained with each number of
      neighbours and those of the reference setting (20, the default);
    - the overlap with a variant fitted on unique profiles only, each
      contract then taking the alert of its profile.
    """
    import warnings

    from sklearn.neighbors import LocalOutlierFactor

    from src.anomaly.detection import _scale_features
    from src.anomaly.features import build_feature_matrix

    marches, colonnes = build_feature_matrix(df)
    X = _scale_features(marches[colonnes])
    dupliques = X.duplicated(keep=False)
    taille_groupes = X.groupby(colonnes).size()

    def alertes(matrice: pd.DataFrame, k: int) -> pd.Series:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the duplicate warning is what we measure
            pred = LocalOutlierFactor(n_neighbors=k, contamination=contamination).fit_predict(matrice)
        return pd.Series(pred == -1, index=matrice.index)

    ids = marches["uid"]
    par_k = {k: set(ids[alertes(X, k)]) for k in voisinages}
    ref = par_k[reference]

    uniques = X.drop_duplicates()
    alerte_profil = alertes(uniques, reference)
    cle = pd.MultiIndex.from_frame(uniques[colonnes])
    table_alertes = pd.Series(alerte_profil.to_numpy(), index=cle)
    alerte_par_marche = table_alertes.reindex(pd.MultiIndex.from_frame(X[colonnes])).to_numpy()
    profils_uniques = set(ids[alerte_par_marche])

    return {
        "n_marches": int(len(X)),
        "part_profils_partages": round(float(dupliques.mean()), 4),
        "plus_grand_groupe_identique": int(taille_groupes.max()),
        "n_alertes_reference": len(ref),
        "jaccard_vs_reference": {str(k): _jaccard(par_k[k], ref) for k in voisinages},
        "jaccard_profils_uniques": _jaccard(profils_uniques, ref),
    }
