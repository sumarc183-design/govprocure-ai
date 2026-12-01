"""
Response time measurement of the search pipeline.

Run: python -m src.search.benchmark

Measures separately:
- BM25 index construction (depends on the size of the filtered subset);
- the BM25 search itself (fast, structure already built);
- embedding index construction (the most expensive: encodes all the texts
  of the filtered subset);
- the embedding search itself;
- the full end-to-end pipeline (engine.search).

Why measure separately rather than just the total time: to know WHICH step
dominates the response time. If index construction dominates (the expected
case for embeddings), the real optimisation in production is to
precompute/cache the corpus embeddings once and for all, not to optimise
the search itself — a decision already noted as a lead in
docs/limitations.md; this benchmark puts a figure on it instead of leaving
it as an intuition.
"""

import os
import time

from src.quality.loader import load_current_only
from src.search.bm25_search import BM25Index
from src.search.embeddings_search import EmbeddingIndex
from src.search.engine import apply_strict_filters, search
from src.search.filters import parse_query

REQUETE_BENCHMARK = "marchés de cybersécurité en Île-de-France de montant élevé"


def mesurer(label: str, fonction) -> float:
    t0 = time.perf_counter()
    fonction()
    duree = time.perf_counter() - t0
    print(f"  {label:<40} {duree:>8.3f} s")
    return duree


def main():
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])

    for taille in [10_000, 50_000, 100_000]:
        print(f"\n{'=' * 60}")
        print(f"Sample: {taille:,} contracts")
        print("=" * 60)

        sample = df.sample(n=min(taille, len(df)), random_state=42)
        parsed = parse_query(REQUETE_BENCHMARK)
        df_filtre = apply_strict_filters(sample, parsed)
        print(f"  Candidates after strict filter: {len(df_filtre)}")
        print()

        # BM25: construction + search separately
        bm25_index_holder = {}
        mesurer("BM25 index construction", lambda: bm25_index_holder.update(
            idx=BM25Index(df_filtre)
        ))
        mesurer("Recherche BM25", lambda: bm25_index_holder["idx"].search(
            parsed.texte_libre, top_k=20
        ))

        # Embeddings: construction + search separately
        embedding_index_holder = {}
        mesurer("Embedding index construction", lambda: embedding_index_holder.update(
            idx=EmbeddingIndex(df_filtre)
        ))
        mesurer("Recherche embeddings", lambda: embedding_index_holder["idx"].search(
            parsed.texte_libre, top_k=20
        ))

        # Full end-to-end pipeline, WITHOUT cache (cache_embeddings_path=None)
        # — keeps the "no optimisation" reference measurement already
        # documented in docs/limitations.md. The cache demonstration
        # is done separately below.
        mesurer("Full pipeline (search(), no cache)", lambda: search(
            sample, REQUETE_BENCHMARK, top_k=20, cache_embeddings_path=None
        ))

    # Embedding cache demonstration: the first call is "cold"
    # (nothing cached), the second "warm" (everything already computed) — on the
    # same 100,000 sample, to measure the real gain of the cache
    # mechanism added in block 5 (see docs/decisions.md).
    print(f"\n{'=' * 60}")
    print("Embedding cache demonstration (100,000 sample)")
    print("=" * 60)
    sample = df.sample(n=min(100_000, len(df)), random_state=42)
    chemin_cache = "data/processed/embeddings_cache_demo.npz"
    if os.path.exists(chemin_cache):
        os.remove(chemin_cache)  # start from an empty cache for the demo

    def recherche_avec_cache():
        return search(sample, REQUETE_BENCHMARK, top_k=20, cache_embeddings_path=chemin_cache)

    duree_froide = mesurer("Cold search (empty cache)", recherche_avec_cache)
    duree_chaude = mesurer("Warm search (filled cache)", recherche_avec_cache)
    if duree_chaude > 0:
        print(f"\n  Speed-up: {duree_froide / duree_chaude:.1f}x faster when warm")


if __name__ == "__main__":
    main()
