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
