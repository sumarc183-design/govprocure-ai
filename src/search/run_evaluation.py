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

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

from src.quality.loader import load_contracts, load_current_only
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


SOURCES = {
    "complet": ("data/raw/decp.parquet", "data/processed/embeddings_cache.npz", False),
    # Versioned corpus and embeddings: anyone can recompute these results.
    "demo": ("data/demo/decp_demo.parquet", "data/demo/embeddings_demo.npz", True),
}


def _sorties(result) -> list[dict]:
    """Top 20 returned, kept so the metrics can be recomputed or re-judged."""
    return [{"uid": str(u), "objet": str(o)} for u, o in zip(result["uid"], result["objet"])]


def _echantillon(df, rt):
    taille = taille_echantillon_pour(rt.nom)
    # sorted by uid, so the draw does not depend on the row order of the file
    return df.sort_values("uid", kind="mergesort").sample(n=min(taille, len(df)), random_state=42)


def evaluer_bm25_seul(df, requetes):
    lignes = []
    for rt in requetes:
        sample = _echantillon(df, rt)
        bm25 = BM25Index(sample)
        result = bm25.search(rt.requete, top_k=20)
        r = evaluer_requete(result, rt, k_values=[5, 10], df_corpus=sample)
        r["n_echantillon"] = len(sample)
        r["top20"] = _sorties(result)
        lignes.append(r)
    return lignes


def evaluer_pipeline_complet(df, requetes, cache=None, lecture_seule=False):
    lignes = []
    for rt in requetes:
        sample = _echantillon(df, rt)

        parsed = parse_query(rt.requete)
        df_filtre = apply_strict_filters(sample, parsed)
        result, explication = search(sample, rt.requete, top_k=20,
                                     cache_embeddings_path=cache, cache_lecture_seule=lecture_seule)
        r = evaluer_requete(result, rt, k_values=[5, 10], df_corpus=df_filtre)
        r["n_echantillon"] = len(sample)
        r["top20"] = _sorties(result)
        lignes.append(r)
    return lignes


def _empreinte(chemin: str) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--donnees", choices=sorted(SOURCES), default="complet",
                        help="full local snapshot, or the versioned demo sample")
    args = parser.parse_args()
    chemin, cache, lecture_seule = SOURCES[args.donnees]

    df = load_contracts(chemin, columns=["uid", "objet", "montant", "acheteur_region_nom"])
    n_marches = len(df)
    df = df.dropna(subset=["objet"])
    print(f"Available corpus: {len(df):,} contracts (sample size adapted per theme, see the script header)")

    blocs = {
        "bm25_faciles": evaluer_bm25_seul(df, REQUETES_TEST),
        "bm25_difficiles": evaluer_bm25_seul(df, REQUETES_TEST_DIFFICILES),
        "hybride_faciles": evaluer_pipeline_complet(df, REQUETES_TEST, cache, lecture_seule),
        "hybride_difficiles": evaluer_pipeline_complet(df, REQUETES_TEST_DIFFICILES, cache, lecture_seule),
    }
    titres = {
        "bm25_faciles": "BM25 only — easy queries",
        "bm25_difficiles": "BM25 only — difficult queries (no lexical overlap)",
        "hybride_faciles": "Full pipeline (BM25+embeddings+RRF) — easy queries",
        "hybride_difficiles": "Full pipeline (BM25+embeddings+RRF) — difficult queries",
    }
    for cle, lignes in blocs.items():
        _afficher_tableau(titres[cle], lignes)

    import sklearn

    from src.search.embeddings_search import _MODEL_NAME, _MODEL_REVISIONS

    sortie = Path(f"reports/search_evaluation_{args.donnees}.json")
    sortie.parent.mkdir(exist_ok=True)
    sortie.write_text(json.dumps({
        "corpus": {"fichier": chemin, "sha256": _empreinte(chemin), "unite": "contract (uid), current version, one row each",
                   "lignes_fournisseurs_actuelles": len(load_current_only(chemin, ["uid"])),
                   "marches": n_marches, "marches_avec_objet": len(df),
                   "echantillon": "contracts sorted by uid, df.sample(n=taille par theme, random_state=42)"},
        "modele_embeddings": {"nom": _MODEL_NAME, "revision": _MODEL_REVISIONS.get(_MODEL_NAME)},
        "environnement": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "pertinence": "keyword rules (src/search/evaluation.py); human judgements in docs/annotations/",
        "requetes": [asdict(r) for r in REQUETES_TEST + REQUETES_TEST_DIFFICILES],
        "resultats": blocs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Written: {sortie}")


if __name__ == "__main__":
    main()
