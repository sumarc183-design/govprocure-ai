"""
Compares the current embedding model (MiniLM, lightweight) with a larger
multilingual model on the 4 difficult themes — a concrete answer to the
lead noted in docs/limitations.md ("test a larger embedding model"),
following the failure observed on "espaces verts" (0.0 on both sides, BM25
and full pipeline), where the hypothesis was that MiniLM does not capture
well enough the semantic proximity between "maintenance des parcs
municipaux" and "espaces verts"/"tonte"/"élagage".

Larger model chosen: paraphrase-multilingual-mpnet-base-v2 (~278M
parameters, against ~118M for MiniLM; same sentence-transformers family,
hence a comparison with the same methodology, only the model size changes).

Run: python -m src.search.compare_embedding_models

WARNING before running:
- downloads a new model (~1 GB) on first run — full internet access needed,
  as for MiniLM at the time;
- re-encodes all candidate contracts with the larger model (the existing
  MiniLM cache cannot be reused: different dimensions) — slower than MiniLM
  per text; on a CPU with no guaranteed GPU, expect several times the time
  already measured for MiniLM (see docs/limitations.md, "Response time"
  section);
- each model uses a dedicated cache file (never shared between models:
  mixing vectors of different dimensions in the same cache would silently
  break the similarity computations).
"""

import pandas as pd

from src.quality.loader import load_current_only
from src.search.engine import search
from src.search.evaluation import (
    REQUETES_TEST_DIFFICILES,
    evaluer_requete,
    taille_echantillon_pour,
)

MODELE_ACTUEL = "paraphrase-multilingual-MiniLM-L12-v2"
MODELE_PLUS_GRAND = "paraphrase-multilingual-mpnet-base-v2"

CACHE_PAR_MODELE = {
    MODELE_ACTUEL: "data/processed/embeddings_cache.npz",
    MODELE_PLUS_GRAND: "data/processed/embeddings_cache_mpnet.npz",
}


def evaluer_theme_pour_modele(df: pd.DataFrame, requete_test, model_name: str) -> dict:
    sample = df.sample(n=taille_echantillon_pour(requete_test.nom), random_state=42)
    result, _ = search(
        sample,
        requete_test.requete,
        top_k=20,
        cache_embeddings_path=CACHE_PAR_MODELE[model_name],
        embedding_model_name=model_name,
    )
    metriques = evaluer_requete(result, requete_test, k_values=[5, 10], df_corpus=sample)
    metriques["modele"] = model_name
    return metriques


def main():
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])

    toutes_lignes = []
    for requete_test in REQUETES_TEST_DIFFICILES:
        print(f"Theme: {requete_test.nom} — query: {requete_test.requete}")
        for model_name in (MODELE_ACTUEL, MODELE_PLUS_GRAND):
            print(f"  Model: {model_name} ...")
            ligne = evaluer_theme_pour_modele(df, requete_test, model_name)
            toutes_lignes.append(ligne)
            print(f"    P@5={ligne['precision@5']}  P@10={ligne['precision@10']}  NDCG@5={ligne['ndcg@5']}")
        print()

    resultats = pd.DataFrame(toutes_lignes)
    print("=" * 70)
    print("Full summary")
    print("=" * 70)
    print(resultats.to_string(index=False))

    resultats.to_csv("data/processed/comparaison_modeles_embeddings.csv", index=False)
    print("\nResults saved to data/processed/comparaison_modeles_embeddings.csv")


if __name__ == "__main__":
    main()
