"""
Fusion of several rankings through Reciprocal Rank Fusion (RRF).

Why RRF rather than a weighted average of raw scores: see
docs/decisions.md, section "Block 3 — Hybrid search". In short, BM25 and the
cosine similarity of embeddings do not share the same scale; RRF only
compares ranks (positions in each ranking), which avoids the normalisation
problem and arbitrary weighting.

Formula: for a document at rank r in a ranking, its RRF score for that
ranking is weight * 1 / (k + r). k is a constant (60 by default, the
standard value in the literature) that dampens the gap between the very
first ranks — without k, the difference between rank 1 and rank 2 would be
disproportionate compared with the difference between rank 50 and rank 51.

Weighting (weights): added after the block 5 finding ("travaux de voirie",
road works, case) where equal-weight fusion degraded a BM25 result that was
correct thanks to a lexical coincidence. Equal weights (1.0, 1.0) by
default — reproduces the original behaviour unchanged. See
docs/decisions.md for the empirical result of the weighted/unweighted
comparison on this precise case.
"""

from __future__ import annotations

import pandas as pd

RRF_K = 60  # standard constant, see the module docstring


def reciprocal_rank_fusion(
    rankings: list[pd.DataFrame],
    id_column: str = "uid",
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> pd.DataFrame:
    """Fuses several rankings (dataframes sorted by relevance) into one.

    Each dataframe in `rankings` must be sorted from most to least relevant
    (the row order is what counts, not a particular score column) and
    contain the `id_column` column to identify contracts uniquely.

    weights: weight applied to each ranking (same order as `rankings`). None
    (default) = equal weights (1.0 each), identical behaviour to the original
    unweighted version. A higher weight gives more importance to the
    corresponding ranking in the final fusion.

    A contract missing from a ranking (e.g. filtered upstream, or zero score)
    simply does not contribute to the RRF score for that ranking — it is not
    penalised beyond its absence.

    Returns a dataframe with the columns [id_column, rrf_score], sorted by
    decreasing rrf_score.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(
            f"weights must have the same length as rankings "
            f"({len(weights)} given for {len(rankings)} ranking(s))"
        )

    scores: dict = {}

    for ranking, poids in zip(rankings, weights):
        for rang, uid in enumerate(ranking[id_column].tolist(), start=1):
            scores[uid] = scores.get(uid, 0.0) + poids * (1.0 / (k + rang))

    result = pd.DataFrame(
        [{"uid": uid, "rrf_score": score} for uid, score in scores.items()]
    )
    result = result.rename(columns={"uid": id_column})
    if result.empty:
        return pd.DataFrame(columns=[id_column, "rrf_score"])
    # Equal scores are ordered by id, so the fused ranking never depends on
    # the order in which contracts were met.
    result = result.sort_values(
        ["rrf_score", id_column], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    return result
