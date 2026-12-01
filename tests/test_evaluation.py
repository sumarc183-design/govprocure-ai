import pandas as pd
import pytest

from src.search.evaluation import (
    REQUETES_TEST,
    RequeteTest,
    est_pertinent,
    evaluer_requete,
    ndcg_at_k,
    precision_at_k,
)


def test_est_pertinent_insensible_accents_casse():
    assert est_pertinent("SECURITE DES SYSTEMES D INFORMATION", ["sécurité"])
    assert est_pertinent("Sécurité des systèmes", ["securite"])
    assert not est_pertinent("Travaux de voirie", ["cybersécurité"])


def test_est_pertinent_apostrophe_typographique_ne_colle_pas_les_mots():
    """Bug found during the 80-example manual annotation: the typographic
    apostrophe (’) was removed without being replaced by a space, gluing
    "d'information" into "dinformation" and breaking the match with a
    keyword containing a space at that position.
    """
    assert est_pertinent(
        "SECURITE DES SYSTEMES D’INFORMATION", ["securite des systemes d information"]
    )
    assert est_pertinent(
        "Sécurité des systèmes d'information", ["securite des systemes d information"]
    )


def test_precision_at_k_cas_parfait():
    objets = ["sécurité informatique A", "sécurité informatique B", "travaux voirie"]
    # 2 relevant among the first 2 -> precision@2 = 1.0
    assert precision_at_k(objets, ["sécurité"], k=2) == 1.0


def test_precision_at_k_cas_partiel():
    objets = ["sécurité informatique", "travaux voirie", "travaux voirie 2"]
    # 1 relevant among the first 3 -> precision@3 = 1/3
    assert precision_at_k(objets, ["sécurité"], k=3) == pytest.approx(1 / 3)


def test_precision_at_k_moins_de_k_resultats_divise_par_k():
    """Fix after an external review: Precision@K must divide by k (standard
    definition), not by the actual number of results returned. A single
    relevant result for k=10 must give 0.1, not 1.0 — otherwise an engine
    returning too few results is wrongly rewarded.
    """
    objets = ["sécurité informatique"]
    assert precision_at_k(objets, ["sécurité"], k=10) == pytest.approx(0.1)


def test_precision_at_k_liste_vide():
    assert precision_at_k([], ["sécurité"], k=10) == 0.0


def test_ndcg_at_k_classement_ideal_avec_corpus_complet():
    """NDCG = 1.0 only if the ranking is ideal AND all the relevant documents
    of the corpus are in the top k.
    """
    objets = ["sécurité A", "sécurité B", "travaux voirie"]
    # 2 relevant found, and the corpus only holds 2 in total -> ideal
    assert ndcg_at_k(objets, ["sécurité"], k=3, n_pertinents_corpus=2) == pytest.approx(1.0)


def test_ndcg_at_k_penalise_documents_pertinents_manques():
    """Fix after an external review: if the corpus holds more relevant
    documents than those found in the top k, NDCG must be strictly below 1.0
    — reproduces the case seen in practice (Precision@10=0.7 with
    NDCG@10=1.0, inconsistent with the old computation).
    """
    objets = ["sécurité A", "sécurité B", "travaux voirie"]
    # 2 relevant found, but the corpus holds 10 in total -> penalised
    ndcg = ndcg_at_k(objets, ["sécurité"], k=3, n_pertinents_corpus=10)
    assert ndcg < 1.0


def test_ndcg_at_k_classement_inverse_penalise():
    """The same number of relevant results, but ranked last, must give an
    NDCG strictly below the ideal ranking.
    """
    ideal = ["sécurité A", "sécurité B", "travaux voirie", "travaux X"]
    inverse = ["travaux voirie", "travaux X", "sécurité A", "sécurité B"]
    ndcg_ideal = ndcg_at_k(ideal, ["sécurité"], k=4, n_pertinents_corpus=2)
    ndcg_inverse = ndcg_at_k(inverse, ["sécurité"], k=4, n_pertinents_corpus=2)
    assert ndcg_ideal == pytest.approx(1.0)
    assert ndcg_inverse < ndcg_ideal


def test_ndcg_at_k_aucun_pertinent_dans_corpus_retourne_zero():
    objets = ["travaux voirie", "travaux voirie 2"]
    assert ndcg_at_k(objets, ["sécurité"], k=2, n_pertinents_corpus=0) == 0.0


def test_evaluer_requete_structure_resultat():
    requete = RequeteTest(
        nom="test", requete="sécurité", mots_cles_pertinence=["sécurité"]
    )
    df = pd.DataFrame({"objet": ["sécurité A", "travaux voirie"]})
    df_corpus = pd.DataFrame({"objet": ["sécurité A", "travaux voirie"]})
    resultat = evaluer_requete(df, requete, k_values=[1, 2], df_corpus=df_corpus)

    assert resultat["nom"] == "test"
    assert resultat["n_resultats"] == 2
    assert "precision@1" in resultat
    assert "ndcg@1" in resultat
    assert "precision@2" in resultat
    assert "ndcg@2" in resultat


def test_evaluer_requete_ndcg_none_sans_corpus():
    """Without df_corpus, NDCG cannot be computed correctly (it needs
    n_pertinents_corpus) — it must be None rather than a silently biased
    figure.
    """
    requete = RequeteTest(
        nom="test", requete="sécurité", mots_cles_pertinence=["sécurité"]
    )
    df = pd.DataFrame({"objet": ["sécurité A", "travaux voirie"]})
    resultat = evaluer_requete(df, requete, k_values=[2])
    assert resultat["ndcg@2"] is None
    assert resultat["precision@2"] is not None  # precision stays computable without a corpus


def test_requetes_test_predefinies_non_vides():
    """Checks that the predefined set of test queries is well formed
    (non-regression if someone changes REQUETES_TEST by mistake).
    """
    assert len(REQUETES_TEST) >= 3
    for rt in REQUETES_TEST:
        assert rt.requete.strip() != ""
        assert len(rt.mots_cles_pertinence) > 0


def test_requetes_difficiles_meme_verite_terrain_que_faciles():
    """The difficult queries must share the ground truth (keywords) of their
    easy equivalent, but their text must contain none of the ground-truth
    keywords — this is the property that matters to test what the embeddings
    bring without any possible lexical overlap with BM25.

    Does NOT compare the easy text with the difficult text directly: both
    may legitimately share the same filter (region/amount, e.g. "en
    Île-de-France de montant élevé") — only the thematic vocabulary must
    change. Fixed bug: the first version of this test compared the two full
    texts, which would have prevented keeping a common filter deliberately
    identical between easy and difficult.
    """
    from src.search.evaluation import REQUETES_TEST_DIFFICILES, _normaliser

    assert len(REQUETES_TEST_DIFFICILES) == len(REQUETES_TEST)
    for facile, difficile in zip(REQUETES_TEST, REQUETES_TEST_DIFFICILES):
        assert facile.mots_cles_pertinence == difficile.mots_cles_pertinence
        requete_difficile_norm = _normaliser(difficile.requete)
        for mot_cle in difficile.mots_cles_pertinence:
            assert _normaliser(mot_cle) not in requete_difficile_norm, (
                f"The ground-truth keyword '{mot_cle}' appears "
                f"literally in the difficult query '{difficile.requete}'"
            )


def test_evaluer_requete_calcule_recall_si_corpus_fourni():
    requete = RequeteTest(
        nom="test", requete="sécurité", mots_cles_pertinence=["sécurité"]
    )
    df_resultats = pd.DataFrame({"objet": ["sécurité A", "travaux voirie"]})
    df_corpus = pd.DataFrame({
        "objet": ["sécurité A", "sécurité B", "sécurité C", "travaux voirie"]
    })
    resultat = evaluer_requete(df_resultats, requete, k_values=[2], df_corpus=df_corpus)

    assert resultat["n_pertinents_corpus"] == 3  # A, B, C in the corpus
    # only 1 relevant found out of 3 in the corpus -> recall@2 = 1/3 (rounded to 3 decimals)
    assert resultat["recall@2"] == round(1 / 3, 3)


def test_evaluer_requete_recall_none_si_pas_de_pertinent_dans_corpus():
    requete = RequeteTest(
        nom="test", requete="sécurité", mots_cles_pertinence=["inexistant_xyz"]
    )
    df_resultats = pd.DataFrame({"objet": ["travaux voirie"]})
    df_corpus = pd.DataFrame({"objet": ["travaux voirie"]})
    resultat = evaluer_requete(df_resultats, requete, k_values=[5], df_corpus=df_corpus)
    assert resultat["n_pertinents_corpus"] == 0
    assert resultat["recall@5"] is None
