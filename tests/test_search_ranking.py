"""Ranking rules added after the independent audit of 1 December 2026:
no candidate without lexical signal, deterministic ties, explicit order for
filter-only queries."""

import pandas as pd

from src.search.bm25_search import BM25Index, trier_par_score
from src.search.engine import search
from src.search.fusion import reciprocal_rank_fusion


def _corpus() -> pd.DataFrame:
    return pd.DataFrame({
        "uid": ["m3", "m1", "m2"],
        "objet": [
            "fourniture de papier",
            "travaux de voirie communale",
            "entretien des espaces verts",
        ],
        "montant": [5_000.0, 90_000.0, 20_000.0],
        "acheteur_region_nom": ["Bretagne", "Bretagne", "Normandie"],
    })


def test_bm25_ne_renvoie_aucun_document_sans_terme_commun():
    index = BM25Index(_corpus())
    assert index.search("cybersécurité informatique").empty


def test_bm25_ne_garde_que_les_documents_avec_un_signal_lexical():
    result = BM25Index(_corpus()).search("travaux voirie")
    assert result["uid"].tolist() == ["m1"]
    assert (result["bm25_score"] > 0).all()


def test_egalites_departagees_par_uid():
    df = pd.DataFrame({"uid": ["b", "a", "c"], "score": [1.0, 1.0, 2.0]})
    assert trier_par_score(df, "score")["uid"].tolist() == ["c", "a", "b"]


def test_fusion_ordre_stable_et_independant_de_l_ordre_de_rencontre():
    r1 = pd.DataFrame({"uid": ["x", "y"]})
    r2 = pd.DataFrame({"uid": ["y", "x"]})
    assert reciprocal_rank_fusion([r1, r2])["uid"].tolist() == ["x", "y"]
    assert reciprocal_rank_fusion([r2, r1])["uid"].tolist() == ["x", "y"]


def test_fusion_de_classements_vides():
    vide = pd.DataFrame({"uid": []})
    result = reciprocal_rank_fusion([vide, vide])
    assert result.empty
    assert list(result.columns) == ["uid", "rrf_score"]


def test_requete_limitee_aux_filtres_triee_par_montant():
    result, explication = search(_corpus(), "en Bretagne", cache_embeddings_path=None)
    assert explication["texte_recherche"] == ""
    assert result["uid"].tolist() == ["m1", "m3"]
    assert explication["ordre"].startswith("amount")


def test_correspondance_faible_signalee_sans_filtre_seulement(monkeypatch):
    import pandas as pd

    from src.search import engine

    class FauxIndex:
        def __init__(self, df, **kwargs):
            self.df = df

        def search(self, texte, top_k=10):
            return pd.DataFrame({"uid": self.df["uid"].head(1), "embedding_score": [0.40]})

    monkeypatch.setattr(engine, "EmbeddingIndex", FauxIndex)
    df = pd.DataFrame({
        "uid": ["a", "b"], "objet": ["travaux de voirie", "nettoyage des locaux"],
        "montant": [1e5, 2e5], "acheteur_region_nom": ["Bretagne", "Occitanie"],
    })
    _, sans_filtre = engine.search(df, "recette de la tarte aux pommes", cache_embeddings_path=None)
    assert sans_filtre["correspondance_faible"] is True
    _, avec_filtre = engine.search(df, "recette de la tarte aux pommes en Bretagne", cache_embeddings_path=None)
    assert avec_filtre["correspondance_faible"] is None
