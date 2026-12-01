import pandas as pd
import pytest

from src.search.fusion import reciprocal_rank_fusion


def test_rrf_favors_document_ranked_high_in_both():
    """A document ranked 1st in both rankings must dominate the result."""
    ranking_bm25 = pd.DataFrame({"uid": ["a", "b", "c"]})
    ranking_embeddings = pd.DataFrame({"uid": ["a", "c", "b"]})

    result = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings])
    assert result.iloc[0]["uid"] == "a"


def test_rrf_handles_disjoint_rankings():
    """A document present in a single ranking must still appear, with a lower
    score than a document present in both.
    """
    ranking_bm25 = pd.DataFrame({"uid": ["a", "b"]})
    ranking_embeddings = pd.DataFrame({"uid": ["c", "d"]})

    result = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings])
    assert set(result["uid"]) == {"a", "b", "c", "d"}
    # "a" and "c" are 1st in their respective ranking -> same score, tied
    top_uids = set(result.iloc[0:2]["uid"])
    assert top_uids == {"a", "c"}


def test_rrf_document_in_both_beats_document_in_one():
    ranking_bm25 = pd.DataFrame({"uid": ["a", "b"]})
    ranking_embeddings = pd.DataFrame({"uid": ["b", "c"]})

    result = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings])
    # "b" appears in both rankings -> must be 1st
    assert result.iloc[0]["uid"] == "b"


def test_rrf_score_column_present_and_sorted():
    ranking = pd.DataFrame({"uid": ["a", "b", "c"]})
    result = reciprocal_rank_fusion([ranking])
    assert "rrf_score" in result.columns
    scores = result["rrf_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_rrf_poids_egaux_par_defaut_identique_a_avant():
    """Non-regression: without weights, the behaviour must be strictly
    identical to the original unweighted version.
    """
    ranking_bm25 = pd.DataFrame({"uid": ["a", "b", "c"]})
    ranking_embeddings = pd.DataFrame({"uid": ["a", "c", "b"]})

    sans_weights = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings])
    avec_poids_egaux = reciprocal_rank_fusion(
        [ranking_bm25, ranking_embeddings], weights=[1.0, 1.0]
    )
    pd.testing.assert_frame_equal(sans_weights, avec_poids_egaux)


def test_rrf_poids_plus_eleve_favorise_le_classement_correspondant():
    """A higher weight on BM25 must bring up the documents ranked well by BM25,
    even if they are ranked poorly by the embeddings.
    """
    ranking_bm25 = pd.DataFrame({"uid": ["a", "b", "c"]})  # "a" at the top for BM25
    ranking_embeddings = pd.DataFrame({"uid": ["c", "b", "a"]})  # "a" last for embeddings

    resultat_poids_egaux = reciprocal_rank_fusion([ranking_bm25, ranking_embeddings])
    resultat_bm25_favorise = reciprocal_rank_fusion(
        [ranking_bm25, ranking_embeddings], weights=[5.0, 1.0]
    )

    rang_a_egal = resultat_poids_egaux[resultat_poids_egaux["uid"] == "a"].index[0]
    rang_a_favorise = resultat_bm25_favorise[resultat_bm25_favorise["uid"] == "a"].index[0]
    assert rang_a_favorise <= rang_a_egal  # "a" rises (or stays) when BM25 is favoured


def test_rrf_weights_longueur_incorrecte_leve_erreur():
    ranking = pd.DataFrame({"uid": ["a", "b"]})
    with pytest.raises(ValueError, match="same length"):
        reciprocal_rank_fusion([ranking, ranking], weights=[1.0])
