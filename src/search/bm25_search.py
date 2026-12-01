"""
Keyword search (BM25) on the `objet` field of contracts.

BM25: a classic text search algorithm (the default in Elasticsearch, among
others). It scores a document by the frequency of the query words it
contains, weighted by how rare these words are in the whole corpus (a rare
matching word counts more than a very common word such as "de" or "et").

Known limitation: it captures no synonym or rephrasing — precisely the gap
the embeddings (embeddings_search.py) fill.
"""

from __future__ import annotations

import re

import pandas as pd
from rank_bm25 import BM25Okapi

from src.common.text_normalization import retirer_accents


def _normaliser_accents(text: str) -> str:
    """Removes accents (é -> e, à -> a, etc.).

    Needed because part of the corpus is written in capitals without
    accents (e.g. "SECURITE DES SYSTEMES D INFORMATION"), a common legacy
    data-entry practice in this kind of administrative dataset. Without this
    normalisation, "sécurité" (query) and "securite" (raw data) are two
    different tokens for BM25 — found concretely while testing on real data
    (see docs/limitations.md). Same principle as the normalisation of
    `nature` in block 1 (cleaning.py), reapplied here for the same reason —
    both modules now delegate to the same shared primitive (see
    `src/common/text_normalization.py::retirer_accents`).
    """
    return retirer_accents(text)


# Basic French stop words to ignore (a short, pragmatic list,
# not an exhaustive NLP list — enough to improve relevance
# without needless complexity). Normalised without accents to be
# compared with text already passed through _normaliser_accents.
STOPWORDS_FR = {
    _normaliser_accents(w) for w in [
        "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "à",
        "au", "aux", "en", "pour", "sur", "dans", "par", "avec", "ce", "ces",
        "sa", "son", "ses", "est", "sont",
    ]
}


# Common compound prefixes in administrative/technical French, for
# which the prefix is split from the rest of the word (e.g. "cybersécurité" ->
# "cyber" + "sécurité"). Without this, BM25 treats "cybersécurité" as a
# token completely different from "sécurité", although semantically
# they share most of their meaning — a problem found concretely while
# testing on real data (see docs/limitations.md, "Third
# observation"). Normalised without accents, same reason as STOPWORDS_FR.
# Accepted limitation: a manual, non-exhaustive list, to be extended if other
# similar cases are found. Not a general solution for
# morphological decomposition.
PREFIXES_COMPOSES = [
    _normaliser_accents(p) for p in [
        "cyber", "télé", "multi", "pluri", "auto", "socio", "géo", "bio",
        "éco", "micro", "macro", "inter", "intra", "pré", "post", "sous",
        "sur", "anti", "pro", "co",
    ]
]


def _decomposer_mots_composes(words: list[str]) -> list[str]:
    """Adds the prefix and the stem separately for recognised compound words,
    in addition to the original word (the original word is kept so as not to
    lose a possible score on the exact term).
    """
    result = []
    for word in words:
        result.append(word)
        for prefixe in PREFIXES_COMPOSES:
            if word.startswith(prefixe) and len(word) > len(prefixe) + 3:
                radical = word[len(prefixe):]
                result.append(prefixe)
                result.append(radical)
                break  # only one recognised prefix per word, the first one that matches
    return result


def _tokenize(text: str) -> list[str]:
    """Splits a text into simple words, lowercase, without accents, without
    stop words.

    Deliberately simple splitting (regex on alphanumeric characters) rather
    than a full linguistic tokenizer — enough for BM25 on this corpus, and
    much faster to run on millions of rows.

    Recognised compound words (e.g. "cybersécurité") are additionally split
    into prefix + stem, to share tokens with their non-compound equivalents
    (e.g. "sécurité").
    """
    text = _normaliser_accents(text.lower())
    words = re.findall(r"\b\w+\b", text)
    words = [w for w in words if w not in STOPWORDS_FR and len(w) > 1]
    return _decomposer_mots_composes(words)


class BM25Index:
    """Wraps a BM25 index built on the `objet` column of a dataframe.

    The index must be rebuilt when the dataframe changes (no incremental
    update) — acceptable for this project, where search runs on an already
    filtered subset (see engine.py), so the index is small and quick to build
    for each query.
    """

    def __init__(self, df: pd.DataFrame, text_column: str = "objet"):
        self.df = df.reset_index(drop=True)
        self.text_column = text_column
        corpus = self.df[text_column].fillna("").astype(str).tolist()
        self.tokenized_corpus = [_tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 50) -> pd.DataFrame:
        """Returns the top_k rows best scored by BM25, with their score.

        If the query is empty (no free text left after filter extraction),
        returns an empty dataframe rather than crashing or returning an
        arbitrary ranking.
        """
        if not query.strip():
            return self.df.iloc[0:0].copy()

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        result = self.df.copy()
        result["bm25_score"] = scores
        # Only documents sharing at least one term with the query are
        # candidates: a zero score is no lexical signal, and giving such
        # documents a rank would let them weigh in the RRF fusion (independent
        # audit, 1 December 2026).
        result = result[result["bm25_score"] > 0]
        return trier_par_score(result, "bm25_score").head(top_k)


def trier_par_score(df: pd.DataFrame, score_column: str, id_column: str = "uid") -> pd.DataFrame:
    """Sorts by decreasing score; equal scores are ordered by id (when the
    column exists) so that the ranking never depends on the row order."""
    if id_column in df.columns:
        return df.sort_values([score_column, id_column], ascending=[False, True], kind="mergesort")
    return df.sort_values(score_column, ascending=False, kind="mergesort")
