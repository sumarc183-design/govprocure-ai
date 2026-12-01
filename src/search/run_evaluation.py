"""
Search engine evaluation script on the set of test queries.

Run: python -m src.search.run_evaluation

Shows Precision@K, Recall@K and NDCG@K for BM25 alone and for the full
hybrid pipeline (BM25 + embeddings + RRF), on:
- REQUETES_TEST: "easy" queries (vocabulary close to the ground-truth
  keywords);
- REQUETES_TEST_DIFFICILES: the same themes rephrased with no lexical
  overlap with the ground truth, to evaluate specifically what the
  embeddings bring (see docs/decisions.md, Block 5 section).

Needs internet access the first time (embedding model download) for the
full pipeline part.

Sample size PER QUERY (not a single size for all): see
`src.search.evaluation.TAILLE_ECHANTILLON_PAR_THEME` for the detail and the
reasoning (centralised there, also reused by run_annotation.py and
compare_weighted_rrf.py, so that this slowness problem already met once
here does not recur in a similar script — which did happen once before this
centralisation).
"""

from src.quality.loader import load_current_only
from src.search.bm25_search import BM25Index
from src.search.engine import apply_strict_filters, search
from src.search.evaluation import (
    REQUETES_TEST,
    REQUETES_TEST_DIFFICILES,
    evaluer_requete,
    taille_echantillon_pour,
)
from src.search.filters import parse_query


def _afficher_tableau(titre, lignes):
    print()
    print("=" * 78)
    print(titre)
    print("=" * 78)
    print(f"{'Query':<30} {'n_samp':>7} {'n_rel':>7} {'P@5':>6} {'R@5':>6} {'NDCG@5':>8} {'P@10':>6} {'R@10':>6}")
    for r in lignes:
        print(
            f"{r['nom']:<30} {r.get('n_echantillon', '-'):>7} {r.get('n_pertinents_corpus', '-'):>7} "
            f"{r['precision@5']:>6} {r.get('recall@5', '-'):>6} {r['ndcg@5']:>8} "
            f"{r['precision@10']:>6} {r.get('recall@10', '-'):>6}"
        )


def evaluer_bm25_seul(df, requetes):
    lignes = []
    for rt in requetes:
        taille = taille_echantillon_pour(rt.nom)
        sample = df.sample(n=min(taille, len(df)), random_state=42)
        bm25 = BM25Index(sample)
        result = bm25.search(rt.requete, top_k=20)
        r = evaluer_requete(result, rt, k_values=[5, 10], df_corpus=sample)
        r["n_echantillon"] = len(sample)
        lignes.append(r)
    return lignes


def evaluer_pipeline_complet(df, requetes):
    lignes = []
    for rt in requetes:
        taille = taille_echantillon_pour(rt.nom)
        sample = df.sample(n=min(taille, len(df)), random_state=42)

        parsed = parse_query(rt.requete)
        df_filtre = apply_strict_filters(sample, parsed)
        result, explication = search(sample, rt.requete, top_k=20)
        r = evaluer_requete(result, rt, k_values=[5, 10], df_corpus=df_filtre)
        r["n_echantillon"] = len(sample)
        lignes.append(r)
    return lignes


def main():
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])
    print(f"Available corpus: {len(df):,} contracts (sample size adapted per theme, see the script header)")

    _afficher_tableau("BM25 only — easy queries", evaluer_bm25_seul(df, REQUETES_TEST))
    _afficher_tableau("BM25 only — difficult queries (no lexical overlap)", evaluer_bm25_seul(df, REQUETES_TEST_DIFFICILES))
    _afficher_tableau("Full pipeline (BM25+embeddings+RRF) — easy queries", evaluer_pipeline_complet(df, REQUETES_TEST))
    _afficher_tableau("Full pipeline (BM25+embeddings+RRF) — difficult queries", evaluer_pipeline_complet(df, REQUETES_TEST_DIFFICILES))


if __name__ == "__main__":
    main()
