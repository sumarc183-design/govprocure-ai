"""
Compares equal-weight RRF fusion (the default) with weighted fusions (in
favour of BM25, then of the embeddings), on the 4 difficult themes (see
docs/limitations.md, "RRF weighting" section).

Generalisation: the first version of this script only tested the weighting
on "travaux_voirie_difficile" (the only theme where equal weights degraded a
BM25 result that was correct by coincidence). Left open at the time: does a
given weight (BM25 x3 or embeddings x3) generalise to the other 3 themes, or
is it specific to that precise case? This script answers the question by
testing the 3 configurations on the 4 difficult themes rather than one.

Run: python -m src.search.compare_weighted_rrf

Needs the embedding model (internet access the first time).
"""

import pandas as pd

from src.quality.loader import load_current_only
from src.search.engine import search
from src.search.evaluation import (
    REQUETES_TEST_DIFFICILES,
    evaluer_requete,
    taille_echantillon_pour,
)

CONFIGURATIONS = [
    ("egal", None),
    ("bm25_x3", (3.0, 1.0)),
    ("embeddings_x3", (1.0, 3.0)),
]


def evaluer_theme(df: pd.DataFrame, requete_test) -> list[dict]:
    """Evaluates the 3 weighting configurations for a given theme.

    A separate sample per theme (size centralised in evaluation.py): same
    principle as run_evaluation.py, not a single sample shared across themes.
    """
    sample = df.sample(n=taille_echantillon_pour(requete_test.nom), random_state=42)

    lignes = []
    for nom_config, poids in CONFIGURATIONS:
        result, _ = search(sample, requete_test.requete, top_k=20, poids_fusion=poids)
        metriques = evaluer_requete(result, requete_test, k_values=[5, 10], df_corpus=sample)
        lignes.append({"theme": requete_test.nom, "configuration": nom_config, **metriques})
    return lignes


def main():
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])

    toutes_lignes = []
    for requete_test in REQUETES_TEST_DIFFICILES:
        print(f"Theme: {requete_test.nom} — query: {requete_test.requete}")
        lignes = evaluer_theme(df, requete_test)
        toutes_lignes.extend(lignes)
        for ligne in lignes:
            print(f"  {ligne['configuration']:>15}  P@5={ligne['precision@5']}  P@10={ligne['precision@10']}")
        print()

    resultats = pd.DataFrame(toutes_lignes)
    print("=" * 70)
    print("Full summary")
    print("=" * 70)
    print(resultats.to_string(index=False))

    resultats.to_csv("data/processed/comparaison_rrf_pondere.csv", index=False)
    print("\nResults saved to data/processed/comparaison_rrf_pondere.csv")


if __name__ == "__main__":
    main()
