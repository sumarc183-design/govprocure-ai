"""
Stronger embeddings and rerankers, compared on 40 queries judged by hand.

The earlier search evaluation had 4 themes and a keyword ground truth, which
favours BM25. This benchmark uses the versioned demo corpus (20,000 contracts)
and 40 queries written before any result was seen
(docs/annotations/search_queries_v2.csv): half literal, half paraphrased, half
for development and half for the final test.

Protocol, fixed before the first run:
1. `pool`: every system returns its top 10 for every query; the union is
   written without the system names and in random order, to be judged blind
   (relevant 1 / not relevant 0) against the intent written with the query.
2. `score`: NDCG@10 and P@10 per system. A system replaces the current hybrid
   (BM25 + MiniLM, RRF) only if, on the development queries, its NDCG@10 is
   higher by at least 0.03 and it fits the online demo: model under 500 MB and
   under 2 s per query on CPU. The chosen system is then measured once on the
   test queries, with a 95% interval that resamples queries.

Queries with no relevant contract in the pool are left out of NDCG and counted.

Run: python -m src.search.compare_rankers pool
     python -m src.search.compare_rankers score
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.common.contracts import dedupliquer_par_marche
from src.search.bm25_search import BM25Index
from src.search.fusion import reciprocal_rank_fusion

CORPUS = Path("data/demo/decp_demo.parquet")
REQUETES = Path("docs/annotations/search_queries_v2.csv")
JUGEMENTS = Path("docs/annotations/search_judgements_v2.csv")
POOL = Path("reports/search_pool_v2.json")  # rankings of every system, versioned
SORTIE = Path("reports/search_rankers.json")
VECTEURS = Path("data/processed")
K = 10
CANDIDATS = 200      # per method before the fusion, as in src/search/engine.py
PROFONDEUR_RERANK = 50
GAIN_MINIMAL = 0.03
TAILLE_MAX_MO = 500
LATENCE_MAX_S = 2.0

# name: (Hugging Face id, revision, size of the weights in MB, query prefix, passage prefix)
ENCODEURS: dict[str, tuple[str, str, int, str, str]] = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", 470, "", ""),
    "e5_small": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3", 470,
                 "query: ", "passage: "),
    "e5_base": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a", 1110,
                "query: ", "passage: "),
}
RERANKEURS: dict[str, tuple[str, str, int]] = {
    "mmarco": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825", 470),
    "bge_m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", 2270),
}


def corpus() -> pd.DataFrame:
    df = dedupliquer_par_marche(pd.read_parquet(CORPUS, columns=["uid", "objet", "datePublicationDonnees", "montant",
                                                                 "titulaire_id"]))
    return df[["uid", "objet"]].sort_values("uid").reset_index(drop=True)


def requetes() -> pd.DataFrame:
    return pd.read_csv(REQUETES)


class Systemes:
    """Builds every ranking on one corpus; models are loaded once."""

    def __init__(self, df: pd.DataFrame):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.df = df
        self.textes = df["objet"].fillna("").astype(str).tolist()
        self.bm25 = BM25Index(df)
        self.encodeurs: dict[str, Any] = {}
        self.vecteurs: dict[str, np.ndarray] = {}
        for nom, (hf, rev, _, _, prefixe) in ENCODEURS.items():
            self.encodeurs[nom] = SentenceTransformer(hf, revision=rev, device="cpu")
            chemin = VECTEURS / f"bench_v2_{nom}.npy"
            if chemin.exists():
                self.vecteurs[nom] = np.load(chemin)
            else:
                print(f"Encoding {len(self.textes):,} subjects with {nom}...", flush=True)
                self.vecteurs[nom] = self.encodeurs[nom].encode(
                    [prefixe + t for t in self.textes], batch_size=64, normalize_embeddings=True,
                    show_progress_bar=False).astype(np.float32)
                np.save(chemin, self.vecteurs[nom])
        self.rerankeurs = {nom: CrossEncoder(hf, revision=rev, device="cpu", max_length=256)
                           for nom, (hf, rev, _) in RERANKEURS.items()}

    def lexical(self, q: str, n: int = CANDIDATS) -> pd.DataFrame:
        return self.bm25.search(q, top_k=n)[["uid"]]

    def semantique(self, nom: str, q: str, n: int = CANDIDATS) -> pd.DataFrame:
        v = self.encodeurs[nom].encode([ENCODEURS[nom][3] + q], normalize_embeddings=True)[0]
        scores = self.vecteurs[nom] @ v
        ordre = np.lexsort((self.df["uid"].to_numpy(), -scores))[:n]
        return self.df.iloc[ordre][["uid"]]

    def hybride(self, nom: str, q: str) -> pd.DataFrame:
        return reciprocal_rank_fusion([self.lexical(q), self.semantique(nom, q)])[["uid"]]

    def rerank(self, base: pd.DataFrame, rerankeur: str, q: str) -> pd.DataFrame:
        uids = base["uid"].head(PROFONDEUR_RERANK).tolist()
        texte = dict(zip(self.df["uid"], self.textes, strict=True))
        scores = self.rerankeurs[rerankeur].predict([(q, texte[u]) for u in uids], show_progress_bar=False)
        ordre = sorted(range(len(uids)), key=lambda i: (-float(scores[i]), uids[i]))
        return pd.DataFrame({"uid": [uids[i] for i in ordre]})

    def hybride_rerank(self, nom: str, rerankeur: str, q: str) -> pd.DataFrame:
        return self.rerank(self.hybride(nom, q), rerankeur, q)

    def tous(self) -> dict[str, Callable[[str], pd.DataFrame]]:
        s: dict[str, Callable[[str], pd.DataFrame]] = {"bm25": self.lexical}
        for nom in ENCODEURS:
            s[nom] = partial(self.semantique, nom)
            s[f"hybrid_{nom}"] = partial(self.hybride, nom)
        for r in RERANKEURS:
            for nom in ("minilm", "e5_small"):
                s[f"hybrid_{nom}+{r}"] = partial(self.hybride_rerank, nom, r)
        return s


def classements() -> tuple[dict[str, dict[str, list[str]]], dict[str, float]]:
    df, rq = corpus(), requetes()
    systemes = Systemes(df).tous()
    sortie: dict[str, dict[str, list[str]]] = {}
    latence: dict[str, float] = {}
    for nom, f in systemes.items():
        debut = time.perf_counter()
        sortie[nom] = {r.id: f(r.query)["uid"].head(K).tolist() for r in rq.itertuples()}
        latence[nom] = round((time.perf_counter() - debut) / len(rq), 3)
        print(f"{nom}: {latence[nom]} s per query", flush=True)
    return sortie, latence


def pool() -> None:
    sortie, latence = classements()
    POOL.write_text(json.dumps({"rankings": sortie, "latency_s": latence}), encoding="utf-8")
    df, rq = corpus(), requetes().set_index("id")
    objet = dict(zip(df["uid"], df["objet"], strict=True))
    paires = sorted({(q, u) for s in sortie.values() for q, uids in s.items() for u in uids})
    deja = pd.read_csv(JUGEMENTS) if JUGEMENTS.exists() else pd.DataFrame(columns=["id", "uid", "relevant"])
    connues = set(zip(deja["id"], deja["uid"]))
    neuves = pd.DataFrame([{"id": q, "query": rq.loc[q, "query"], "intent": rq.loc[q, "intent"], "uid": u,
                            "objet": " ".join(str(objet[u]).split()), "relevant": ""}
                           for q, u in paires if (q, u) not in connues])
    if len(neuves):
        neuves = neuves.sample(frac=1, random_state=7)  # blind: no system, no rank
        pd.concat([deja, neuves], ignore_index=True).to_csv(JUGEMENTS, index=False)
    print(f"{len(paires)} pairs in the pool, {len(neuves)} to judge -> {JUGEMENTS}")


def ndcg(uids: list[str], pertinents: set[str], k: int = K) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, u in enumerate(uids[:k]) if u in pertinents)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(pertinents))))
    return dcg / ideal


def intervalle(ecarts: np.ndarray, n: int = 5000) -> list[float]:
    rng = np.random.default_rng(42)
    tirages = rng.choice(ecarts, size=(n, len(ecarts))).mean(axis=1)
    return [round(float(np.percentile(tirages, 2.5)), 3), round(float(np.percentile(tirages, 97.5)), 3)]


def score() -> None:
    donnees = json.loads(POOL.read_text(encoding="utf-8"))
    rq = requetes().set_index("id")
    j = pd.read_csv(JUGEMENTS)
    if j["relevant"].isna().any():
        raise SystemExit(f"{int(j['relevant'].isna().sum())} pairs still to judge in {JUGEMENTS}")
    pertinents = {q: set(g.loc[g["relevant"] == 1, "uid"]) for q, g in j.groupby("id")}
    tailles: dict[str, int] = {**{s: v[2] for s, v in ENCODEURS.items()}, **{s: v[2] for s, v in RERANKEURS.items()}}

    def taille(systeme: str) -> int:
        return sum(t for nom, t in tailles.items() if nom in systeme.replace("hybrid_", "").split("+"))

    def en_plus(systeme: str) -> int:
        """Weights the demo would have to load beyond MiniLM, which it already has."""
        return taille(systeme) - tailles["minilm"] * ("minilm" in systeme)

    def mesures(split: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        ids = [q for q in rq.index[rq["split"] == split] if pertinents.get(q)]
        res, par_requete = {}, {}
        for s, cl in donnees["rankings"].items():
            n = np.array([ndcg(cl[q], pertinents[q]) for q in ids])
            p = np.array([sum(u in pertinents[q] for u in cl[q][:K]) / K for q in ids])
            par_requete[s] = n
            res[s] = {"ndcg10": round(float(n.mean()), 3), "p10": round(float(p.mean()), 3)}
            for kind in ("literal", "paraphrase"):
                m = [i for i, q in enumerate(ids) if rq.loc[q, "kind"] == kind]
                res[s][f"ndcg10_{kind}"] = round(float(n[m].mean()), 3)
        return {"queries": len(ids), "without_relevant": int((rq["split"] == split).sum()) - len(ids),
                "systems": res}, par_requete

    reference = "hybrid_minilm"
    dev, par_dev = mesures("dev")
    eligibles = {s: v["ndcg10"] - dev["systems"][reference]["ndcg10"] for s, v in dev["systems"].items()
                 if s != reference and en_plus(s) <= TAILLE_MAX_MO
                 and donnees["latency_s"][s] <= LATENCE_MAX_S}
    meilleur = max(eligibles, key=lambda s: eligibles[s]) if eligibles else None
    choisi = meilleur if meilleur and eligibles[meilleur] >= GAIN_MINIMAL else None
    rapport: dict[str, Any] = {
        "corpus": {"file": str(CORPUS), "contracts": len(corpus())},
        "queries": str(REQUETES), "judgements": {"file": str(JUGEMENTS), "pairs": len(j),
                                                  "relevant": int(j["relevant"].sum()),
                                                  "judge": "Claude (AI assistant), blind to the system"},
        "environment": {"python": platform.python_version()},
        "rule": f"NDCG@10 gain >= {GAIN_MINIMAL} over {reference} on dev, weights <= {TAILLE_MAX_MO} MB "
                f"beyond MiniLM, <= {LATENCE_MAX_S} s per query",
        "latency_s": donnees["latency_s"], "weights_mb": {s: taille(s) for s in donnees["rankings"]},
        "development": dev, "best_eligible_on_dev": meilleur, "selected": choisi,
    }
    test, par_test = mesures("test")
    rapport["test"] = test
    if choisi:
        ecarts = par_test[choisi] - par_test[reference]
        rapport["test_gain"] = {"system": choisi, "value": round(float(ecarts.mean()), 3),
                                "95": intervalle(ecarts)}
    SORTIE.write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for split, r in (("dev", dev), ("test", test)):
        print(f"\n{split}: {r['queries']} queries ({r['without_relevant']} without a relevant contract)")
        for s, v in sorted(r["systems"].items(), key=lambda x: -x[1]["ndcg10"]):
            print(f"  {s:28} NDCG@10 {v['ndcg10']:.3f}  P@10 {v['p10']:.3f}  literal {v['ndcg10_literal']:.3f}"
                  f"  paraphrase {v['ndcg10_paraphrase']:.3f}  {donnees['latency_s'][s]:.2f} s")
    print("\nselected:", choisi, rapport.get("test_gain"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("step", choices=["pool", "score"])
    {"pool": pool, "score": score}[parser.parse_args().step]()
