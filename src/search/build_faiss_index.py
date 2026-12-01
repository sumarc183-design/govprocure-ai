"""
Builds a real FAISS index on a realistic sample of unique contracts, and
compares it with the numpy brute force currently used by `EmbeddingIndex`
(embeddings_search.py) — a concrete answer to the lead noted in
docs/limitations.md ("build a real FAISS/Qdrant index", so far only a .npz
disk cache, see docs/decisions.md for the reasoning behind that
intermediate choice).

Run: python -m src.search.build_faiss_index

Encodes a new sample of TAILLE_ECHANTILLON contracts (beyond the 15,402
already in embeddings_cache.npz — too small for a representative test).
First run is slow (CPU, several minutes); later runs reuse
data/processed/embeddings_cache_faiss_demo.npz.

What is NOT done here (accepted limitation, consistent with
docs/decisions.md): precomputing the 1.73M unique contracts of the full
corpus, estimated at several hours on this machine. This script
demonstrates the index at a scale comparable to the one already tested
elsewhere in the project ("unfiltered" samples of 15,000 to 100,000 rows),
not on the whole corpus.
"""

from __future__ import annotations

import time

from src.anomaly.features import deduplicate_marches
from src.quality.loader import load_current_only
from src.search.embeddings_search import EmbeddingIndex, _get_model
from src.search.faiss_index import FaissEmbeddingIndex, recherche_bruteforce

TAILLE_ECHANTILLON = 50_000
CHEMIN_CACHE = "data/processed/embeddings_cache_faiss_demo.npz"
CHEMIN_INDEX_FAISS = "data/processed/faiss_index_demo.bin"
REQUETE_BENCHMARK = "entretien des espaces verts et tonte"
N_REPETITIONS = 20


def mesurer(label: str, fonction, n_repeats: int = N_REPETITIONS):
    t0 = time.perf_counter()
    resultat = None
    for _ in range(n_repeats):
        resultat = fonction()
    duree = (time.perf_counter() - t0) / n_repeats
    print(f"  {label:<45} {duree * 1000:>9.4f} ms")
    return duree, resultat


def main():
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])
    df = deduplicate_marches(df)
    sample = df.sample(n=min(TAILLE_ECHANTILLON, len(df)), random_state=7)
    print(f"Corpus: {len(sample):,} unique contracts")

    t0 = time.perf_counter()
    embedding_index = EmbeddingIndex(sample, cache_path=CHEMIN_CACHE)
    print(f"Encoding/loading the cache: {time.perf_counter() - t0:.1f}s\n")

    embeddings = embedding_index.embeddings.astype("float32")
    sample_ordonne = embedding_index.df

    model = _get_model()
    query_embedding = model.encode([REQUETE_BENCHMARK], normalize_embeddings=True)[0].astype("float32")

    print(f'Benchmark query: "{REQUETE_BENCHMARK}"')
    print(f"Search repeated {N_REPETITIONS}x over {len(sample):,} vectors (mean time):\n")

    duree_bf, (idx_bf, _scores_bf) = mesurer(
        "Bruteforce numpy (actuel)",
        lambda: recherche_bruteforce(embeddings, query_embedding, top_k=20),
    )

    index_flat = FaissEmbeddingIndex(sample_ordonne, embeddings, use_ivf=False)
    duree_flat, result_flat = mesurer(
        "FAISS IndexFlatIP (exact)",
        lambda: index_flat.search(query_embedding, top_k=20),
    )

    index_ivf = FaissEmbeddingIndex(sample_ordonne, embeddings, use_ivf=True, nlist=100)
    duree_ivf, result_ivf = mesurer(
        "FAISS IndexIVFFlat (approx, nlist=100)",
        lambda: index_ivf.search(query_embedding, top_k=20),
    )

    # Correctness check: IndexFlatIP must return the same
    # contracts as the brute force (same mathematical method, only the
    # speed changes) — not just "faster", also correct. IVF is
    # approximate: a partial overlap is expected, not a defect.
    uids_bruteforce = set(sample_ordonne.iloc[idx_bf]["uid"])
    uids_flat = set(result_flat["uid"])
    uids_ivf = set(result_ivf["uid"])
    accord_flat = len(uids_bruteforce & uids_flat) / len(uids_bruteforce)
    accord_ivf = len(uids_bruteforce & uids_ivf) / len(uids_bruteforce)

    print("\nAgreement with the brute force (top-20 overlap):")
    print(f"  FAISS Flat (exact)                     {accord_flat:.0%}")
    print(f"  FAISS IVF (approx, nlist=100)           {accord_ivf:.0%}")

    print(f"\nFAISS Flat vs brute-force speed-up: {duree_bf / duree_flat:.2f}x")
    print(f"FAISS IVF vs brute-force speed-up  : {duree_bf / duree_ivf:.2f}x")

    index_flat.save(CHEMIN_INDEX_FAISS)
    print(f"\nFAISS index saved: {CHEMIN_INDEX_FAISS} ({len(sample):,} vectors)")


if __name__ == "__main__":
    main()
