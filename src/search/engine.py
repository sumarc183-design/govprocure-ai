"""
Hybrid search engine: orchestrates the whole pipeline.

1. Parse the natural-language query (strict filters + free text)
2. Apply the strict filters to the dataset (reduction before search)
3. BM25 search on the filtered subset
4. Embedding search on the same filtered subset
5. Fusion of the two rankings with RRF
6. Return the top K with an explanation of the criteria used

See docs/decisions.md for the detailed reasoning behind this architecture.
"""

from __future__ import annotations

import pandas as pd

from src.anomaly.features import deduplicate_marches
from src.search.bm25_search import BM25Index
from src.search.embeddings_search import EmbeddingIndex
from src.search.filters import ParsedQuery, parse_query
from src.search.fusion import reciprocal_rank_fusion

# Best MiniLM similarity under which an unfiltered query is flagged as a weak
# match (likely off-topic). Calibrated on 24 procurement and 24 unrelated
# queries over the demo sample (python -m src.search.calibrate_abstention):
# held-out half, 11/12 in-scope queries above, 10/12 unrelated ones below.
# Not applied when strict filters are used: a smaller subset lowers the best
# similarity of legitimate queries, and that case is not calibrated.
SEUIL_CORRESPONDANCE_FAIBLE = 0.73


def apply_strict_filters(df: pd.DataFrame, parsed: ParsedQuery) -> pd.DataFrame:
    """Keeps one row per contract, then applies the strict filters extracted
    from the query.

    In that order: filtering first could keep a secondary row of a contract
    whose reference row does not pass the filter, and would compute the amount
    percentile on supplier rows. Pass contracts loaded with `load_contracts`,
    so that the reference row is the one of the other modules.

    The qualitative amount ("montant élevé") is resolved here as a
    percentile of the dataset *already reduced by the other filters* (e.g. the
    90th percentile of contracts in Île-de-France, not of the whole dataset)
    — more relevant than an absolute threshold that would ignore the
    regional/sector context.

    Deduplication by `uid` (through `deduplicate_marches`, anomaly module):
    consistent with the block 1 finding (the same contract can have several
    rows, one per supplier, in case of co-contracting/multi-award framework
    agreement — see docs/decisions.md). Without this deduplication, a user
    would see the same contract appear several times identically in the
    search results, which degrades the experience while the search relevance
    (subject, amount, region) is identical for all these rows.
    """
    result = deduplicate_marches(df)

    if parsed.region is not None and "acheteur_region_nom" in result.columns:
        result = result[result["acheteur_region_nom"] == parsed.region]

    if parsed.montant_min is not None:
        result = result[result["montant"] >= parsed.montant_min]
    elif parsed.montant_eleve_qualitatif and len(result) > 0:
        seuil = result["montant"].quantile(0.90)
        result = result[result["montant"] >= seuil]

    return result


def search(
    df: pd.DataFrame,
    query: str,
    top_k: int = 20,
    bm25_candidates: int = 200,
    embedding_candidates: int = 200,
    cache_embeddings_path: str | None = "data/processed/embeddings_cache.npz",
    poids_fusion: tuple[float, float] | None = None,
    embedding_model_name: str | None = None,
    cache_lecture_seule: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Runs the full hybrid search pipeline.

    Returns (results, explanation) where explanation details the criteria
    used (filters applied, size of the resulting subset), to meet the
    mission's transparency requirement.

    bm25_candidates / embedding_candidates: number of candidates kept by each
    method before fusion. Larger than top_k to give the RRF fusion a real
    choice among several candidates of each method, not just the top_k
    already truncated by each.

    cache_embeddings_path: embedding cache file (see embeddings_search.py).
    Enabled by default — each contract already met in a previous search
    reuses its vector instead of recomputing it. Pass None to disable it
    (useful in tests, so as not to leave a cache file behind).

    poids_fusion: (bm25_weight, embeddings_weight) for the RRF fusion. None
    (default) = equal weights, original behaviour unchanged. Added after the
    block 5 finding ("travaux de voirie" case) where equal-weight fusion
    degraded a BM25 result that was correct by coincidence — see
    docs/decisions.md for the empirical result of the comparison.

    embedding_model_name: None (default) = MiniLM (see
    embeddings_search._MODEL_NAME), original behaviour unchanged. Makes it
    possible to test a larger embedding model (see
    compare_embedding_models.py) without duplicating the full pipeline.

    cache_lecture_seule: True to use the cache without writing to it (the
    versioned demo cache); missing vectors are then computed in memory.
    """
    parsed = parse_query(query)
    df_filtre = apply_strict_filters(df, parsed)

    explication = {
        "region_filtree": parsed.region,
        "montant_min_applique": parsed.montant_min,
        "montant_eleve_qualitatif": parsed.montant_eleve_qualitatif,
        "texte_recherche": parsed.texte_libre,
        "n_marches_avant_filtre": len(df),
        "n_marches_apres_filtre_strict": len(df_filtre),
    }

    if len(df_filtre) == 0:
        return df_filtre.head(top_k), explication

    if not parsed.texte_libre.strip():
        # Filters only, nothing to rank by relevance: the largest contracts
        # first, then by uid, an explicit order rather than the file order.
        explication["ordre"] = "amount, largest first (query without free text)"
        ordonne = df_filtre.sort_values(
            ["montant", "uid"], ascending=[False, True], na_position="last", kind="mergesort"
        )
        return ordonne.head(top_k).reset_index(drop=True), explication

    bm25_index = BM25Index(df_filtre)
    ranking_bm25 = bm25_index.search(parsed.texte_libre, top_k=bm25_candidates)

    if embedding_model_name is not None:
        embedding_index = EmbeddingIndex(
            df_filtre,
            cache_path=cache_embeddings_path,
            model_name=embedding_model_name,
            cache_read_only=cache_lecture_seule,
        )
    else:
        embedding_index = EmbeddingIndex(
            df_filtre, cache_path=cache_embeddings_path, cache_read_only=cache_lecture_seule
        )
    ranking_embeddings = embedding_index.search(
        parsed.texte_libre, top_k=embedding_candidates
    )

    weights = list(poids_fusion) if poids_fusion is not None else None
    fused = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings], weights=weights)
    fused_top = fused.head(top_k)

    result = df_filtre[df_filtre["uid"].isin(fused_top["uid"])].merge(
        fused_top, on="uid"
    )
    result = result.sort_values(
        ["rrf_score", "uid"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)

    explication["ordre"] = "relevance (RRF fusion of BM25 and embeddings)"
    explication["n_candidats_bm25"] = len(ranking_bm25)
    explication["n_candidats_embeddings"] = len(ranking_embeddings)
    meilleur = float(ranking_embeddings["embedding_score"].max()) if len(ranking_embeddings) else None
    explication["meilleur_score_embeddings"] = meilleur
    # Weak-match flag: only for the default model and an unfiltered query,
    # the only calibrated case (see SEUIL_CORRESPONDANCE_FAIBLE). None means
    # "not assessed", not "strong match".
    sans_filtre = parsed.region is None and parsed.montant_min is None and not parsed.montant_eleve_qualitatif
    explication["correspondance_faible"] = (
        meilleur is not None and meilleur < SEUIL_CORRESPONDANCE_FAIBLE
        if sans_filtre and embedding_model_name is None
        else None
    )

    return result, explication
