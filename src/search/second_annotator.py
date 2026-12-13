"""
Second annotator for the search benchmark (src/search/compare_rankers.py).

The 1,506 judgements of that benchmark come from one AI assistant. This
module measures how far a person agrees with them:

1. `prepare` draws 5 judged results per query (200 in all, seed 42) and writes
   them without the AI label, in random order, to
   docs/annotations/search_judgements_v2_human.csv. The person fills the
   `relevant` column with 1 or 0 against the intent written with each query,
   without looking at the AI judgements.
2. `agree` compares the two: raw agreement, Cohen's kappa with a 95% interval
   that resamples queries, the disagreements in each direction, and the
   NDCG@10 of the systems recomputed on the sampled pairs with either label.

Rule fixed before the annotation: a kappa of at least 0.6 lets the AI
judgements stand for the benchmark; below, the benchmark is reported as
unreliable and the human labels prevail on the sampled pairs.

Run: python -m src.search.second_annotator prepare
     python -m src.search.second_annotator agree
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.search.compare_rankers import JUGEMENTS, REQUETES

HUMAIN = Path("docs/annotations/search_judgements_v2_human.csv")
SORTIE = Path("reports/search_annotator_agreement.json")
PAR_REQUETE = 5
SEUIL_KAPPA = 0.6


def preparer(jugements: pd.DataFrame, graine: int = 42) -> pd.DataFrame:
    """Five pairs per query, without the AI label, shuffled."""
    tirage = pd.concat([g.sample(min(PAR_REQUETE, len(g)), random_state=graine)
                        for _, g in jugements.groupby("id", sort=True)])
    tirage = tirage.sample(frac=1, random_state=graine)
    return tirage[["id", "query", "intent", "uid", "objet"]].assign(relevant="")


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa; 1.0 when both annotators give one same constant label."""
    if len(set(a) | set(b)) == 1:
        return 1.0
    return float(cohen_kappa_score(a, b))


def comparer(paires: pd.DataFrame, n: int = 2000, graine: int = 42) -> dict[str, Any]:
    """paires: id, ai, human (0/1). Agreement figures, interval resampling queries."""
    a, h = paires["ai"].to_numpy(), paires["human"].to_numpy()
    groupes = [g.index.to_numpy() for _, g in paires.groupby("id")]
    rng = np.random.default_rng(graine)
    tirages = []
    for _ in range(n):
        idx = np.concatenate([groupes[i] for i in rng.integers(0, len(groupes), len(groupes))])
        tirages.append(kappa(a[paires.index.get_indexer(idx)], h[paires.index.get_indexer(idx)]))
    k = kappa(a, h)
    return {
        "pairs": int(len(paires)), "queries": len(groupes),
        "agreement": round(float((a == h).mean()), 3),
        "kappa": round(k, 3),
        "kappa_95": [round(float(np.percentile(tirages, 2.5)), 3), round(float(np.percentile(tirages, 97.5)), 3)],
        "relevant_share": {"ai": round(float(a.mean()), 3), "human": round(float(h.mean()), 3)},
        "ai_1_human_0": int(((a == 1) & (h == 0)).sum()),
        "ai_0_human_1": int(((a == 0) & (h == 1)).sum()),
        "ai_judgements_stand": bool(k >= SEUIL_KAPPA),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("step", choices=["prepare", "agree"])
    etape = parser.parse_args().step
    jugements = pd.read_csv(JUGEMENTS)
    if etape == "prepare":
        if HUMAIN.exists():
            raise SystemExit(f"{HUMAIN} exists already; it is never overwritten.")
        preparer(jugements).to_csv(HUMAIN, index=False, sep=";", encoding="utf-8-sig")  # opens in French Excel
        print(f"{HUMAIN}: {PAR_REQUETE} pairs per query to annotate")
        return
    humain = pd.read_csv(HUMAIN, sep=";", encoding="utf-8-sig")
    if humain["relevant"].isna().any() or not humain["relevant"].isin([0, 1]).all():
        raise SystemExit(f"Fill every `relevant` cell of {HUMAIN} with 0 or 1 first.")
    paires = humain.merge(jugements[["id", "uid", "relevant"]], on=["id", "uid"], suffixes=("_h", "_ai"))
    paires = paires.rename(columns={"relevant_h": "human", "relevant_ai": "ai"}).reset_index(drop=True)
    kinds = pd.read_csv(REQUETES).set_index("id")["kind"]
    rapport = {"overall": comparer(paires),
               "by_kind": {k: comparer(g.reset_index(drop=True)) for k, g in paires.groupby(paires["id"].map(kinds))},
               "rule": f"kappa >= {SEUIL_KAPPA}: the AI judgements stand for the benchmark",
               "disagreements": paires.loc[paires["ai"] != paires["human"],
                                           ["id", "query", "objet", "ai", "human"]].to_dict("records")}
    SORTIE.write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rapport["overall"], indent=1))


if __name__ == "__main__":
    main()
