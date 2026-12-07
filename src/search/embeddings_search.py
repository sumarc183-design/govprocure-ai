"""
Semantic similarity search (embeddings) on the `objet` field.

Model used: paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers).
Chosen for two reasons:
- multilingual, hence suited to French without fine-tuning;
- small model (~118M parameters): fast to run on CPU, which matters since no
  GPU is guaranteed in the deployment environment.
The model revision is pinned (see _MODEL_REVISIONS), so that the vectors do
not change silently when the model is updated on the Hugging Face Hub.

On-disk embedding cache (see EmbeddingIndex, cache_path parameter):
measured in block 5 (docs/limitations.md), recomputing the embeddings at
every search dominates almost all of the response time (~28 seconds on a
typical use case). The cache solves this for texts already met in a
previous search: their vector is stored on disk and reused, and only
never-seen texts are actually encoded.

Cache format 2 (independent audit of 1 December 2026):
- each vector is keyed by a SHA-256 fingerprint of the text, not by the
  contract uid, so a subject corrected under the same uid gets a new vector;
- the file records the model, its revision and the format version, and a
  cache written for another model or format is ignored rather than mixed in;
- writes are atomic (temporary file, then replace) and merged with whatever
  another session wrote in the meantime;
- a cache can be opened read-only (the versioned demo cache).

Accepted limitation of this solution: a local cache (.npz file) remains an
intermediate solution, suited to a reasonable subset (a few hundred
thousand contracts). Truly scaling to the full corpus would need a batch
computation (possibly hours on a machine without a GPU, estimated
proportionally from the existing benchmark) and a dedicated index
(FAISS/Qdrant), not just a cache file — see docs/decisions.md. Prototype of
a real FAISS index: see src/search/faiss_index.py and
src/search/build_faiss_index.py.

Configurable model (model_name): added to compare MiniLM with a larger model
(see src/search/compare_embedding_models.py), following the limitation
observed in block 5 (docs/limitations.md) on the "espaces verts" (green
spaces) theme, where MiniLM does not capture the semantic proximity between
"maintenance des parcs municipaux" and "espaces verts"/"tonte"/"élagage".
The model cache is a dict keyed by name so that several models can stay
loaded in memory during a comparison.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from filelock import FileLock
from sentence_transformers import SentenceTransformer

from src.search.bm25_search import trier_par_score

_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
# Pinned Hugging Face revisions (commit of the model repository). A model
# absent from this dict is loaded at its latest revision, recorded as None.
_MODEL_REVISIONS: dict[str, str] = {
    _MODEL_NAME: "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
}
CACHE_FORMAT = 2
_META_KEY = "__meta__"
_model_cache: dict[str, SentenceTransformer] = {}


def _get_model(model_name: str = _MODEL_NAME) -> SentenceTransformer:
    """Loads the model only once per process and per name (expensive to
    reload), at its pinned revision when one is known.
    """
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(
            model_name, revision=_MODEL_REVISIONS.get(model_name)
        )
    return _model_cache[model_name]


def empreinte_texte(texte: str) -> str:
    """Cache key of a text: SHA-256 fingerprint (valid .npz entry name)."""
    return "t" + hashlib.sha256(texte.encode("utf-8")).hexdigest()


def _meta_attendue(model_name: str) -> dict[str, Any]:
    return {
        "format": CACHE_FORMAT,
        "model": model_name,
        "revision": _MODEL_REVISIONS.get(model_name),
    }


def charger_cache_embeddings(
    chemin: str | Path, model_name: str = _MODEL_NAME
) -> dict[str, np.ndarray]:
    """Loads an embedding cache from a .npz file.

    Returns an empty dict if the file does not exist yet (an empty cache is a
    normal state), or if it was written for another model, revision or
    format: such vectors are never mixed with the current ones.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        return {}
    with np.load(chemin, allow_pickle=False) as data:
        if _META_KEY not in data.files:
            return {}
        meta = json.loads(str(data[_META_KEY]))
        if meta != _meta_attendue(model_name):
            return {}
        return {cle: data[cle] for cle in data.files if cle != _META_KEY}


def sauver_cache_embeddings(
    cache: dict[str, np.ndarray], chemin: str | Path, model_name: str = _MODEL_NAME
) -> None:
    """Saves the cache atomically, merged with the file's current content.

    The entries already on disk (possibly added by another session since this
    one loaded the cache) are kept; the file is written to a temporary file in
    the same folder, then swapped in with os.replace, so a reader never sees a
    half-written file. The whole read-merge-write sequence holds a lock shared
    between processes (`<cache>.lock`): two sessions saving at the same time
    would otherwise both start from the same content, and the last one would
    erase the vectors of the other.
    """
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{chemin}.lock"):
        _fusionner_et_ecrire(cache, chemin, model_name)


def _fusionner_et_ecrire(cache: dict[str, np.ndarray], chemin: Path, model_name: str) -> None:
    fusion = {**charger_cache_embeddings(chemin, model_name), **cache}
    contenu: dict[str, Any] = dict(fusion)
    contenu[_META_KEY] = np.array(json.dumps(_meta_attendue(model_name)))

    fd, tmp = tempfile.mkstemp(prefix=chemin.name, suffix=".tmp", dir=chemin.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **contenu)
        os.replace(tmp, chemin)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def identifier_textes_manquants(cles: list[str], cache: dict[str, np.ndarray]) -> list[str]:
    """Returns the keys absent from the cache, without duplicates, in order.

    Pure logic, testable without a model or network — separates the decision
    "what to encode" from the encoding computation itself.
    """
    return list(dict.fromkeys(cle for cle in cles if cle not in cache))


class EmbeddingIndex:
    """Wraps a semantic similarity index on the `objet` column.

    cache_path (optional): if provided, reuses the embeddings already
    computed for texts already met, and only encodes the new ones. The cache
    is updated and saved after each call, unless cache_read_only is True (the
    missing vectors are then computed in memory only).

    model_name (optional): name of the sentence-transformers model to use
    (default: MiniLM, see _MODEL_NAME). The cache file records the model it
    was written for and is ignored for any other model.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        text_column: str = "objet",
        cache_path: str | Path | None = None,
        model_name: str = _MODEL_NAME,
        cache_read_only: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.text_column = text_column
        self.cache_path = cache_path
        self.model_name = model_name
        model = _get_model(model_name)
        texts = self.df[text_column].fillna("").astype(str).tolist()

        if cache_path is None:
            self.embeddings = model.encode(
                texts, show_progress_bar=False, normalize_embeddings=True
            )
            return

        cache = charger_cache_embeddings(cache_path, model_name)
        cles = [empreinte_texte(t) for t in texts]
        manquantes = identifier_textes_manquants(cles, cache)
        if manquantes:
            texte_par_cle = dict(zip(cles, texts))
            nouveaux = model.encode(
                [texte_par_cle[c] for c in manquantes],
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            nouveaux_par_cle = dict(zip(manquantes, nouveaux))
            cache.update(nouveaux_par_cle)
            if not cache_read_only:
                sauver_cache_embeddings(nouveaux_par_cle, cache_path, model_name)
        self.embeddings = np.array([cache[c] for c in cles], dtype=np.float32)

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
