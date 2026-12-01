from src.common.text_normalization import normaliser_texte_categorie


def test_normalise_casse():
    assert normaliser_texte_categorie("MARCHE") == normaliser_texte_categorie("marché")


def test_normalise_accents():
    assert normaliser_texte_categorie("Procedure") == normaliser_texte_categorie("Procédure")


def test_normalise_apostrophes_variantes():
    """Bug found while building the prediction block: 'procedure' had 3
    apostrophe variants never normalised (straight ', typographic ',
    missing) — which nature/bm25_search already normalised for accents, but
    not for this precise case.
    """
    v1 = normaliser_texte_categorie("Appel d'offres ouvert")
    v2 = normaliser_texte_categorie("Appel d’offres ouvert")
    v3 = normaliser_texte_categorie("Appel d offres ouvert")
    assert v1 == v2 == v3


def test_normalise_espaces_superflus():
    assert normaliser_texte_categorie("  Marché   Public  ") == normaliser_texte_categorie("Marché Public")


def test_normalise_gere_valeur_non_string():
    """Must not crash on a missing (NaN) or non-text value."""
    assert normaliser_texte_categorie(None) is None
    import math
    resultat = normaliser_texte_categorie(float("nan"))
    assert math.isnan(resultat)
