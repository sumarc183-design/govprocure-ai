"""
Semantic similarity search (embeddings) on the `objet` field.

Model used: paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers).
Chosen for two reasons:
- multilingual, hence suited to French without fine-tuning;
- small model (~118M parameters): fast to run on CPU, which matters since no
  GPU is guaranteed in the deployment environment.

On-disk embedding cache (see EmbeddingIndex, cache_path parameter):
measured in block 5 (docs/limitations.md), recomputing the embeddings at
every search dominates almost all of the response time (~28 seconds on a
typical use case). The cache solves this for contracts already met in a
previous search: their vector is stored on disk and reused, and only
never-seen contracts are actually encoded.

Accepted limitation of this solution: a local cache (.npz file) remains an
intermediate solution, suited to a reasonable subset (a few hundred
thousand contracts). Truly scaling to the 1.73M unique contracts of the
full corpus would need a batch computation (possibly hours on a machine
without a GPU, estimated proportionally from the existing benchmark) and a
dedicated index (FAISS/Qdrant), not just a cache file — see
docs/decisions.md. Prototype of a real FAISS index: see
src/search/faiss_index.py and src/search/build_faiss_index.py.

Configurable model (model_name): added to compare MiniLM with a larger model
(see src/search/compare_embedding_models.py), following the limitation
observed in block 5 (docs/limitations.md) on the "espaces verts" (green
spaces) theme, where MiniLM does not capture the semantic proximity between
"maintenance des parcs municipaux" and "espaces verts"/"tonte"/"élagage".
The model cache is now a dict keyed by name (rather than a single global
variable) so that several models can stay loaded in memory during a
comparison, without reloading the default model at each switch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.search.bm25_search import trier_par_score

_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
_model_cache: dict[str, SentenceTransformer] = {}


def _get_model(model_name: str = _MODEL_NAME) -> SentenceTransformer:
    """Loads the model only once per process and per name (expensive to
    reload) — a dict rather than a single global variable so as not to lose
    the already loaded default model when testing another one.
    """
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def charger_cache_embeddings(chemin: str | Path) -> dict[str, np.ndarray]:
    """Loads an embedding cache from a .npz file.

    Returns an empty dict if the file does not exist yet (first run) — not an
    error, an empty cache is a normal state.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        return {}
    data = np.load(chemin, allow_pickle=False)
    return {uid: data[uid] for uid in data.files}


def sauver_cache_embeddings(cache: dict[str, np.ndarray], chemin: str | Path) -> None:
    """Saves the cache to disk, one array named by uid in a .npz file.

    Overwrites the existing file with the updated version (cumulative cache:
    contracts already present stay, new ones are added).
    """
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    np.savez(chemin, **cast(dict[str, Any], cache))


def identifier_uids_manquants(uids: list[str], cache: dict[str, np.ndarray]) -> list[str]:
    """Returns the uids present in `uids` but missing from the cache.

    Pure logic, testable without a model or network — separates the decision
    "what to encode" from the encoding computation itself.
    """
    return [uid for uid in uids if uid not in cache]


class EmbeddingIndex:
    """Wraps a semantic similarity index on the `objet` column.

    cache_path (optional): if provided, reuses the embeddings already
    computed for contracts already met (identified by `uid`), and only
    encodes the new ones. The cache is updated and saved at each call — it
    grows over successive searches.

    model_name (optional): name of the sentence-transformers model to use
    (default: MiniLM, see _MODEL_NAME). A cache_path combined with a
    model_name other than the default would mix incomparable vectors
    (different dimensions/spaces depending on the model) — use a dedicated
    cache_path per model, never shared between different models (see
    compare_embedding_models.py).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        text_column: str = "objet",
        cache_path: str | Path | None = None,
        id_column: str = "uid",
        model_name: str = _MODEL_NAME,
    ):
        self.df = df.reset_index(drop=True)
        self.text_column = text_column
        self.cache_path = cache_path
        self.model_name = model_name
        model = _get_model(model_name)

        if cache_path is not None and id_column in self.df.columns:
            cache = charger_cache_embeddings(cache_path)
            uids = self.df[id_column].astype(str).tolist()
            uids_manquants = identifier_uids_manquants(uids, cache)

            if uids_manquants:
                textes_manquants = (
                    self.df[self.df[id_column].astype(str).isin(uids_manquants)]
                    [text_column].fillna("").astype(str).tolist()
                )
                nouveaux_vecteurs = model.encode(
                    textes_manquants, show_progress_bar=False, normalize_embeddings=True
                )
                for uid, vecteur in zip(uids_manquants, nouveaux_vecteurs):
                    cache[uid] = vecteur
                sauver_cache_embeddings(cache, cache_path)

            self.embeddings = np.array([cache[uid] for uid in uids])
        else:
            texts = self.df[text_column].fillna("").astype(str).tolist()
            self.embeddings = model.encode(
                texts, show_progress_bar=False, normalize_embeddings=True
            )

    def search(self, query: str, top_k: int = 50) -> pd.DataFrame:
        """Returns the top_k rows semantically closest to the query.

        Cosine similarity: since the embeddings are normalised
        (normalize_embeddings=True), a plain dot product is enough
        (equivalent to cosine similarity without an extra division).
        """
        if not query.strip():
            return self.df.iloc[0:0].copy()

        model = _get_model(self.model_name)
        query_embedding = model.encode([query], normalize_embeddings=True)[0]

        scores = self.embeddings @ query_embedding  # dot product = cosine here

        result = self.df.copy()
        result["embedding_score"] = scores
        return trier_par_score(result, "embedding_score").head(top_k)
