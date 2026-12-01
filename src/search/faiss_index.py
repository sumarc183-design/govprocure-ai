"""
Real FAISS semantic similarity index, precomputed once for a subset of
contracts, as opposed to the on-disk cache of `embeddings_search.py` (which
recomputes a dot product in pure numpy over the vectors of the filtered
subset at each search).

Why a separate module rather than changing `EmbeddingIndex`:
`EmbeddingIndex` remains the path used by `engine.search()` in production
(fast and enough for filtered subsets of a few hundred thousand rows, see
docs/decisions.md for the reasoned choice of the cache over FAISS by
default). This module is the prototype requested in docs/limitations.md
("build a real FAISS/Qdrant index") to measure concretely what a dedicated
index brings, sized to what can actually be computed on this machine (see
build_faiss_index.py — precomputing the 1.73M unique contracts of the full
corpus would still take several hours, not redone here, see the estimate
already documented).

IndexFlatIP: exact dot-product search (equivalent to cosine similarity here,
as the vectors are normalised) — gives exactly the same results as the
current numpy brute force, only the speed changes. IndexIVFFlat:
approximate search (clustering), faster at large scale but may miss a few
close neighbours — only useful beyond a number of vectors large enough for
clustering to make sense (see `nlist`).
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pandas as pd


class FaissEmbeddingIndex:
    """Wraps a FAISS index built on already computed embeddings.

    Unlike `EmbeddingIndex` (embeddings_search.py), it computes no embedding
    itself: it takes an already encoded matrix as input (see
    build_faiss_index.py for building the encoded corpus) and only indexes
    and searches it. Deliberately separates "encoding text" (expensive,
    transformer model) from "indexing vectors" (fast, FAISS) — the two must
    not be redone together for each index test.
    """

    def __init__(self, df: pd.DataFrame, embeddings: np.ndarray, use_ivf: bool = False, nlist: int = 100):
        self.df = df.reset_index(drop=True)
        self.embeddings = np.ascontiguousarray(embeddings, dtype="float32")
        dim = self.embeddings.shape[1]

        self.index: faiss.Index
        if use_ivf and len(self.embeddings) >= nlist * 40:
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(self.embeddings)
            self.index.nprobe = max(1, nlist // 10)
        else:
            self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 50) -> pd.DataFrame:
        """Returns the top_k rows semantically closest to the already encoded
        query (same convention as EmbeddingIndex.search, but encoding the
        query is left to the caller here so as not to reload the model in
        this module dedicated to the index).
        """
        query = np.ascontiguousarray(query_embedding, dtype="float32").reshape(1, -1)
        scores, indices = self.index.search(query, top_k)

        result = self.df.iloc[indices[0]].copy()
        result["embedding_score"] = scores[0]
        return result

    def save(self, chemin: str | Path) -> None:
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(chemin))


def recherche_bruteforce(
    embeddings: np.ndarray, query_embedding: np.ndarray, top_k: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Dot-product search in pure numpy — same logic as
    `EmbeddingIndex.search` (embeddings_search.py), extracted here to compare
    its speed with FAISS on exactly the same vectors.
    """
    scores = embeddings @ query_embedding
    top_indices = np.argsort(-scores)[:top_k]
    return top_indices, scores[top_indices]
