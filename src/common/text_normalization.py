"""
Centralised text normalisation.

Created to implement recommendation no. 2 of docs/synthese_finale.md: the
same lesson (raw text categories contain case/accent/punctuation variants
that should be one and the same category) was learned independently three
times in this project:
- block 1: normalisation of `nature` (cleaning.py)
- block 3: accent normalisation for BM25 (bm25_search.py)
- prediction block: discovery that `procedure` has exactly the same
  problem, never fixed (16 distinct values that boil down to 9 real
  categories once normalised — different apostrophes and missing accents).

Rather than duplicating this logic a fourth time, it is centralised here and
reused wherever relevant.
"""

from __future__ import annotations

import unicodedata


def retirer_accents(texte: str) -> str:
    """Removes the accents from a text (NFKD: splits "é" into "e" + accent,
    then keeps only ASCII characters).

    Primitive shared by `normaliser_texte_categorie` below, and by
    `src/quality/cleaning.py` and `src/search/bm25_search.py`, which each
    duplicated this same transformation (see docs/decisions.md,
    "recommendation no. 2" — centralisation was only partial until now).
    """
    return unicodedata.normalize("NFKD", texte).encode("ascii", errors="ignore").decode("ascii")


def normaliser_texte_categorie(texte: str) -> str:
    """Normalises a text categorical value for comparison/grouping:
    lowercase, no accents, unified apostrophes, extra spaces collapsed.

    Does NOT change the value shown to the user (see the calling modules
    for the logic that keeps the original, e.g. `nature_original` in
    cleaning.py) — this function is only used for comparison/grouping.
    """
    if not isinstance(texte, str):
        return texte

    texte = texte.strip().lower()

    # Unify apostrophe variants (straight ', typographic ') and
    # a missing apostrophe before an isolated space (e.g. "d offres" vs
    # "d'offres") — without this, "Appel d'offres" and "Appel d offres" remain
    # two different categories despite accent normalisation.
    texte = texte.replace("’", "'")

    # Remove the accents (see retirer_accents above).
    texte = retirer_accents(texte)

    # After removing the accents, the straight apostrophe is already
    # preserved by the ascii encoding (it is already ASCII). Normalise the
    # special case "d offres" (space) -> "d'offres" (apostrophe):
    # replaces an isolated space between "d" and a vowel with an apostrophe,
    # a pattern specific to the administrative French of this corpus.
    texte = texte.replace(" d ", " d'")

    # Collapse the remaining multiple spaces
    texte = " ".join(texte.split())

    return texte
