import pandas as pd
import pytest

from src.search.bm25_search import BM25Index, _tokenize
from src.search.filters import extract_montant_filter, extract_region, parse_query


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "uid": ["a", "b", "c"],
        "objet": [
            "Analyse et remédiation des événements de sécurité des systèmes d'information",
            "Fourniture de matériel de bureau et papeterie",
            "Travaux de rénovation de la toiture du bâtiment municipal",
        ],
        "montant": [50000.0, 5000.0, 200000.0],
    })


# --- Tests filters.py ---

def test_extract_region_found():
    region, remaining = extract_region("marchés en Bretagne pour travaux")
    assert region == "Bretagne"
    assert "Bretagne" not in remaining


def test_extract_region_not_found():
    region, remaining = extract_region("marchés pour travaux")
    assert region is None
    assert remaining == "marchés pour travaux"


def test_extract_montant_explicite():
    montant, qualitatif, remaining = extract_montant_filter(
        "marchés supérieur à 100000 euros"
    )
    assert montant == 100000.0
    assert qualitatif is False


def test_extract_montant_qualitatif():
    montant, qualitatif, remaining = extract_montant_filter(
        "marchés de montant élevé en informatique"
    )
    assert montant is None
    assert qualitatif is True


def test_parse_query_full_example():
    """Reproduces the exact example of the initial business need."""
    result = parse_query(
        "Affiche les marchés informatiques de montant élevé conclus en "
        "Île-de-France et similaires aux prestations de cybersécurité"
    )
    assert result.region == "Île-de-France"
    assert result.montant_eleve_qualitatif is True
    assert result.montant_min is None
    assert "cybersécurité" in result.texte_libre.lower()


def test_parse_query_no_orphan_connector_words():
    """Non-regression: bug found while testing on real data — the linking
    words ('en', 'de') around the extracted region/amount stayed orphaned in
    the free text (e.g. 'marchés de cybersécurité en de'), polluting the
    query sent to BM25/embeddings.
    """
    result = parse_query(
        "marchés de cybersécurité en Île-de-France de montant élevé"
    )
    assert not result.texte_libre.lower().startswith(("en ", "de ", "du "))
    assert not result.texte_libre.lower().endswith((" en", " de", " du"))
    assert "cybersécurité" in result.texte_libre.lower()


# --- Tests bm25_search.py ---

def test_tokenize_removes_stopwords():
    tokens = _tokenize("Le marché de la sécurité et des systèmes")
    assert "le" not in tokens
    assert "de" not in tokens
    assert "securite" in tokens  # normalised accents: "sécurité" -> "securite"
    assert "systemes" in tokens


def test_tokenize_ignores_accents():
    """Non-regression: bug found while testing on real data — part of the
    corpus is written in capitals without accents (e.g. 'SECURITE DES
    SYSTEMES D INFORMATION'). Without normalisation, this spelling never
    matched a query in normal French ('sécurité').
    """
    tokens_accentues = _tokenize("Sécurité")
    tokens_sans_accent = _tokenize("SECURITE")
    assert tokens_accentues == tokens_sans_accent


def test_tokenize_decomposes_compound_prefix():
    """Non-regression: 'cybersécurité' must share a token with 'sécurité' so
    that BM25 can bring them together.
    """
    tokens = _tokenize("cybersécurité")
    assert "securite" in tokens
    assert "cyber" in tokens


def test_bm25_ranks_relevant_document_first(sample_df):
    index = BM25Index(sample_df)
    result = index.search("sécurité systèmes information", top_k=3)
    assert result.iloc[0]["uid"] == "a"


def test_bm25_empty_query_returns_empty(sample_df):
    index = BM25Index(sample_df)
    result = index.search("", top_k=5)
    assert len(result) == 0


def test_bm25_score_column_present(sample_df):
    index = BM25Index(sample_df)
    result = index.search("travaux rénovation", top_k=3)
    assert "bm25_score" in result.columns


# --- engine.py tests (apply_strict_filters only: the rest of the
# pipeline depends on downloading the embedding model, not testable
# in this sandboxed environment without access to huggingface.co — to validate
# locally, see docs/limitations.md) ---

def test_apply_strict_filters_by_region():
    from src.search.engine import apply_strict_filters
    from src.search.filters import ParsedQuery

    df = pd.DataFrame({
        "uid": ["a", "b", "c"],
        "montant": [1000.0, 2000.0, 3000.0],
        "acheteur_region_nom": ["Bretagne", "Île-de-France", "Bretagne"],
    })
    parsed = ParsedQuery(
        region="Bretagne", montant_min=None,
        montant_eleve_qualitatif=False, texte_libre="",
    )
    result = apply_strict_filters(df, parsed)
    assert set(result["uid"]) == {"a", "c"}


def test_apply_strict_filters_montant_qualitatif_uses_percentile():
    from src.search.engine import apply_strict_filters
    from src.search.filters import ParsedQuery

    df = pd.DataFrame({
        "uid": [f"m{i}" for i in range(10)],
        "montant": [float(i) * 1000 for i in range(10)],  # 0 to 9000
        "acheteur_region_nom": ["Bretagne"] * 10,
    })
    parsed = ParsedQuery(
        region=None, montant_min=None,
        montant_eleve_qualitatif=True, texte_libre="",
    )
    result = apply_strict_filters(df, parsed)
    # 90th percentile of [0..9000] -> keeps only the largest amounts
    assert result["montant"].min() >= df["montant"].quantile(0.90)


def test_apply_strict_filters_deduplicates_cotraitance():
    """Non-regression: bug found while testing on real data — a co-contracted
    contract (several suppliers, same uid) appeared several times
    identically in the search results. Consistent with the block 1 finding
    (group_by_marche): deduplication by uid must also apply before the
    search, not only in the quality audit.
    """
    from src.search.engine import apply_strict_filters
    from src.search.filters import ParsedQuery

    df = pd.DataFrame({
        "uid": ["m1", "m1", "m1", "m2"],  # m1 co-contracted, 3 suppliers
        "titulaire_id": ["t1", "t2", "t3", "t4"],
        "montant": [100000.0, 100000.0, 100000.0, 50000.0],
        "acheteur_region_nom": ["Bretagne"] * 4,
    })
    parsed = ParsedQuery(
        region=None, montant_min=None,
        montant_eleve_qualitatif=False, texte_libre="",
    )
    result = apply_strict_filters(df, parsed)
    assert len(result) == 2  # one per uid, not one per supplier
    assert set(result["uid"]) == {"m1", "m2"}
