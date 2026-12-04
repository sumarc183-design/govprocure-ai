"""
Measures the stability of the LOF alerts (number of neighbours, identical
profiles) on five samples of 20,000 current contracts, the size used by the
dashboard. Writes reports/lof_stability.json.

Run: python -m src.anomaly.run_lof_stability   (needs data/raw/decp.parquet)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from src.anomaly.robustness import stabilite_lof
from src.common.contracts import dedupliquer_par_marche
from src.quality.loader import load_current_only

SORTIE = Path("reports/lof_stability.json")
COLONNES = ["uid", "montant", "dureeMois", "codeCPV", "datePublicationDonnees",
            "titulaire_id", "donneesActuelles"]


def main() -> None:
    df = load_current_only("data/raw/decp.parquet", columns=COLONNES)
    df = dedupliquer_par_marche(df.dropna(subset=["montant", "codeCPV"]))
    tirages = []
    for graine in range(5):
        echantillon = df.sample(n=20_000, random_state=graine)
        res = stabilite_lof(echantillon)
        tirages.append({"graine": graine, **res})
        print(graine, res["part_profils_partages"], res["jaccard_vs_reference"], res["jaccard_profils_uniques"])

    def moyenne(cle, sous=None):
        vals = [t[cle][sous] if sous else t[cle] for t in tirages]
        return round(statistics.mean(vals), 3)

    synthese = {
        "part_profils_partages": moyenne("part_profils_partages"),
        "jaccard_vs_reference": {k: moyenne("jaccard_vs_reference", k) for k in tirages[0]["jaccard_vs_reference"]},
        "jaccard_profils_uniques": moyenne("jaccard_profils_uniques"),
    }
    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text(json.dumps({"synthese": synthese, "tirages": tirages}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print("synthesis", synthese)


if __name__ == "__main__":
    main()
