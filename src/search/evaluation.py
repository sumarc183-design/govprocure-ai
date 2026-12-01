"""
Search engine evaluation metrics: Precision@K and NDCG@K.

Accepted methodology and honest limitation: without human annotation
(costly and beyond reasonable scope for this project), the "ground truth" is
built from keywords — a contract is considered relevant for a test query if
its `objet` contains one of the associated keywords. This is an
approximation, not a perfect ground truth:
- It may underestimate relevance (a relevant contract phrased differently
  from the chosen keywords will count as not relevant).
- It may slightly favour BM25 (which also matches keywords) over the
  embeddings (which might capture synonyms not covered by the keyword list).
Despite this limitation, it measures objectively whether the pipeline
improves or degrades across iterations — more useful than no measure at all.

The test queries and keywords are in French, like the corpus.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import pandas as pd


def _normaliser(text: str) -> str:
    """Same normalisation (lowercase, no accents) as bm25_search.py, so that the
    ground truth and the search engine judge the text the same way.

    Bug found while extending the manual annotation to 80 examples: the
    typographic apostrophe (’, U+2019) is not decomposed by NFKD and was
    therefore silently dropped by the ASCII encoding, gluing the words
    together ("D’INFORMATION" -> "dinformation" instead of "d information")
    and breaking matches with keywords containing a space at that position
    ("securite des systemes d information"). Replaced with a space before
    encoding so that both forms converge to the same normalised string.
    """
    text = text.lower().replace("’", " ").replace("'", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", errors="ignore").decode("ascii")
    return " ".join(text.split())


def est_pertinent(objet: str, mots_cles: list[str]) -> bool:
    """A contract is judged relevant if its subject contains at least one of the
    keywords (normalised, case/accent-insensitive)."""
    objet_norm = _normaliser(str(objet))
    return any(_normaliser(mc) in objet_norm for mc in mots_cles)


def precision_at_k(objets_retournes: list[str], mots_cles: list[str], k: int) -> float:
    """Share of relevant results among the first k returned.

    Standard definition in information retrieval: always divide by k, not by
    the actual number of results returned. If the engine returns only 2
    results for k=10, the 8 missing positions count as not relevant
    (penalised precision), instead of being ignored.

    Fix after an external review: the previous version divided by
    len(top_k) (the actual number of results), which silently hid the cases
    where the engine returns too few results — an engine returning a single,
    perfectly relevant result got Precision@10 = 1.0 instead of 0.1.
    """
    top_k = objets_retournes[:k]
    if k == 0:
        return 0.0
    n_pertinents = sum(1 for o in top_k if est_pertinent(o, mots_cles))
    return n_pertinents / k


def ndcg_at_k(
    objets_retournes: list[str],
    mots_cles: list[str],
    k: int,
    n_pertinents_corpus: int,
) -> float:
    """NDCG@K with binary relevance (1 = relevant, 0 = not relevant).

    DCG: sum of relevances weighted by position (1/log2(rank+1)), to value a
    relevant result found early more than one found late.

    IDCG: DCG of the ideal ranking, which must account for the TOTAL number
    of relevant documents in the corpus (n_pertinents_corpus), not only those
    actually found in the top k. The ideal ranking holds
    min(n_pertinents_corpus, k) relevant results at the top.

    n_pertinents_corpus is therefore a required parameter, deliberately
    without a default value: NDCG cannot be computed correctly without
    knowing this number.

    Fix after an external review: the previous version computed the IDCG
    from the number of relevant results *found* in the top k
    (n_pertinents = sum(pertinences)), which gave NDCG=1.0 as soon as all the
    found results were well ranked — even if the engine had missed many
    others present in the corpus. This explained cases seen in practice such
    as Precision@10=0.7 with NDCG@10=1.0 (inconsistent: a ranking that misses
    30% of the relevant documents should never get a perfect NDCG).

    NDCG = DCG / IDCG, between 0 and 1. Returns 0 if IDCG = 0 (no relevant
    document in the corpus for this query).
    """
    top_k = objets_retournes[:k]
    pertinences = [1 if est_pertinent(o, mots_cles) else 0 for o in top_k]

    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(pertinences))

    n_ideal = min(n_pertinents_corpus, k)
    idcg = sum(1 / math.log2(i + 2) for i in range(n_ideal))

    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RequeteTest:
    nom: str
    requete: str
    mots_cles_pertinence: list[str]


# Set of test queries, built from the manual explorations
# done on real data in block 3 (cybersecurity theme) and from
# similar checks on other themes of the DECP corpus.
#
# WARNING - acknowledged leakage bias (data leakage): the ground-truth
# keywords of the "cybersécurité" theme were chosen after seeing
# the BM25 search results during the manual exploration of block 3
# (e.g. "sécurité des systèmes d'information" was identified by observing
# the engine's output, not chosen a priori). This is a
# methodological leak: it artificially favours the method that was used
# to discover these keywords. The other themes (roads, catering,
# green spaces) are less at risk but share the same construction
# principle. See REQUETES_TEST_DIFFICILES below, designed
# specifically to limit this bias.
REQUETES_TEST = [
    RequeteTest(
        nom="cybersecurite",
        requete="marchés de cybersécurité en Île-de-France de montant élevé",
        mots_cles_pertinence=[
            "securite des systemes d information", "cybersecurite",
            "cyber securite", "securite du si", "securite informatique",
        ],
    ),
    RequeteTest(
        nom="travaux_voirie",
        requete="travaux de voirie et de chaussée",
        mots_cles_pertinence=["voirie", "chaussee", "trottoir", "revetement"],
    ),
    RequeteTest(
        nom="restauration_scolaire",
        requete="marchés de restauration scolaire et cantine",
        mots_cles_pertinence=["restauration scolaire", "cantine", "repas"],
    ),
    RequeteTest(
        nom="espaces_verts",
        requete="entretien des espaces verts et tonte",
        mots_cles_pertinence=["espaces verts", "tonte", "elagage", "espaces naturels"],
    ),
]


# "Difficult" queries: same themes and same ground truth (keywords)
# as REQUETES_TEST, but rephrased with a vocabulary that deliberately
# shares NO word with the ground-truth keywords. Goal:
# specifically test the embeddings' ability to find a relevant document
# through semantic similarity, with no lexical overlap with BM25
# or with the ground truth itself — fixes the acknowledged leakage bias
# above. On this query set, the embeddings should in
# theory beat BM25 alone; if they do not in practice,
# it is a result to document honestly, not to ignore.
REQUETES_TEST_DIFFICILES = [
    RequeteTest(
        nom="cybersecurite_difficile",
        # Keeps the same filter (region + amount) as the easy version —
        # fixed bug: the first rephrasing ("protection des
        # systèmes informatiques") had also removed the
        # geographic/amount filter, not only the thematic vocabulary,
        # which mixed two different difficulty factors
        # (no lexical overlap AND no filter)
        # instead of isolating only the first one. Found by comparing n_pertinents
        # between easy (4, after filter) and difficult (37, without filter)
        # for the same theme supposed to be filtered identically.
        requete="protection des systèmes informatiques en Île-de-France de montant élevé",
        mots_cles_pertinence=REQUETES_TEST[0].mots_cles_pertinence,
    ),
    RequeteTest(
        nom="travaux_voirie_difficile",
        requete="entretien des routes communales",
        mots_cles_pertinence=REQUETES_TEST[1].mots_cles_pertinence,
    ),
    RequeteTest(
        nom="restauration_scolaire_difficile",
        # Rephrased to avoid any lexical leak with the ground-truth
        # keywords ("repas", "cantine", "restauration scolaire") —
        # the first version ("repas pour les élèves") literally contained
        # "repas", which artificially inflated the BM25-only score
        # on this supposedly "difficult" query.
        requete="nourriture destinée aux enfants dans les établissements primaires",
        mots_cles_pertinence=REQUETES_TEST[2].mots_cles_pertinence,
    ),
    RequeteTest(
        nom="espaces_verts_difficile",
        requete="maintenance des parcs municipaux",
        mots_cles_pertinence=REQUETES_TEST[3].mots_cles_pertinence,
    ),
]


# Raw sample size adapted per theme, centralised here to be
# reused by every script that samples on these same themes
# (run_evaluation.py, run_annotation.py, compare_weighted_rrf.py).
#
# Why a different size per theme rather than a single size:
# only the "cybersécurité" theme has a strict filter (region + amount) that
# reduces the volume before any expensive computation (BM25/embeddings) — it therefore
# needs a large raw sample (100,000) to keep enough
# candidates after filtering. The other 3 themes have no strict filter
# (nothing is reduced by apply_strict_filters) and are common themes
# of the corpus (thousands of relevant contracts): a smaller
# sample (15,000) is plenty and avoids needlessly encoding
# tens of thousands of texts for each query.
#
# This slowness problem (~20-30 minutes with a single size of 100,000)
# was found and fixed twice independently (run_evaluation.py
# first, then the same bug reproduced in run_annotation.py) before
# finally being centralised here — see docs/limitations.md, which already flagged this
# risk of recurrence as long as the logic stayed copied script by
# script rather than shared.
TAILLE_ECHANTILLON_PAR_THEME = {
    "cybersecurite": 100_000,
    "travaux_voirie": 15_000,
    "restauration_scolaire": 15_000,
    "espaces_verts": 15_000,
}


def taille_echantillon_pour(nom_requete: str, defaut: int = 15_000) -> int:
    """Finds the sample size suited to a theme, whether the query is its
    "easy" or "difficult" version (the `_difficile` suffix is removed before
    the lookup in TAILLE_ECHANTILLON_PAR_THEME).
    """
    theme = nom_requete.replace("_difficile", "")
    return TAILLE_ECHANTILLON_PAR_THEME.get(theme, defaut)


def evaluer_requete(
    df_resultats: pd.DataFrame,
    requete_test: RequeteTest,
    k_values: list[int] | None = None,
    colonne_objet: str = "objet",
    df_corpus: pd.DataFrame | None = None,
) -> dict:
    """Computes Precision@K and (if df_corpus is given) Recall@K and NDCG@K,
    from the results already returned by the search engine.

    Does not run the search itself (see engine.search) — takes the already
    ranked results dataframe as input, to decouple the metric computation
    (testable without network) from running the full pipeline (which needs
    the embedding model).

    df_corpus: dataframe of the full corpus submitted to the search (before
    filtering/ranking), used to count the total number of relevant
    contracts, compute Recall@K, and compute NDCG@K correctly (see
    ndcg_at_k). Without df_corpus, NDCG cannot be computed correctly (it
    needs the total number of relevant documents in the corpus) — in that
    case, `ndcg@k` is `None` rather than a silently biased figure.
    """
    k_values = k_values or [5, 10, 20]
    objets = df_resultats[colonne_objet].astype(str).tolist()

    resultat = {"nom": requete_test.nom, "n_resultats": len(objets)}

    n_pertinents_corpus = None
    if df_corpus is not None:
        n_pertinents_corpus = int(
            df_corpus[colonne_objet].astype(str)
            .apply(lambda o: est_pertinent(o, requete_test.mots_cles_pertinence))
            .sum()
        )
        resultat["n_pertinents_corpus"] = n_pertinents_corpus

    for k in k_values:
        resultat[f"precision@{k}"] = round(
            precision_at_k(objets, requete_test.mots_cles_pertinence, k), 3
        )

        if n_pertinents_corpus is not None:
            resultat[f"ndcg@{k}"] = round(
                ndcg_at_k(objets, requete_test.mots_cles_pertinence, k, n_pertinents_corpus), 3
            )
            if n_pertinents_corpus > 0:
                n_trouves = sum(
                    1 for o in objets[:k]
                    if est_pertinent(o, requete_test.mots_cles_pertinence)
                )
                resultat[f"recall@{k}"] = round(n_trouves / n_pertinents_corpus, 3)
            else:
                resultat[f"recall@{k}"] = None
        else:
            resultat[f"ndcg@{k}"] = None

    return resultat
