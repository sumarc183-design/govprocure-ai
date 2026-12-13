"""
Trends per year and per buyer's departement, built from the full dataset.

For each notification year (2019 onwards: earlier years hold too few
contracts, the obligation to publish being recent) and each departement of
the buyer, the file keeps: contracts, median plausible amount, share awarded
without competition, and single-bid share among competitive contracts with a
filled bid count, with that count, so that the dashboard can grey out shares
resting on too few contracts. The same figures are kept nationally and for
every year at once.

The online demo reads the built file (reports/trends.json) and draws the map
from data/geo/departements.geojson (Natural Earth, public domain).

Run: python -m src.trends.build   (needs data/raw/decp.parquet)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.prediction.run_validation import empreinte_fichier
from src.profiles.build import preparer
from src.quality.loader import load_contracts

CHEMIN_DONNEES = "data/raw/decp.parquet"
SORTIE = Path("reports/trends.json")
PREMIERE_ANNEE = 2019
COLONNES = ["uid", "montant", "codeCPV", "procedure", "offresRecues", "dateNotification",
            "acheteur_departement_nom", "acheteur_region_nom"]


def codes_departements(chemin: str) -> dict[str, str]:
    """Departement name -> code, read apart: the code is not a core column."""
    paires = pd.read_parquet(chemin, columns=["acheteur_departement_nom", "acheteur_departement_code"]).dropna()
    return (paires.groupby("acheteur_departement_nom")["acheteur_departement_code"]
            .agg(lambda s: s.mode().iloc[0]).to_dict())


def indicateurs(d: pd.DataFrame) -> dict[str, Any]:
    connus = d["un_seul"].dropna()
    mediane = d["montant_plausible"].median()
    return {
        "contracts": int(len(d)),
        "amount_median": None if pd.isna(mediane) else round(float(mediane), 0),
        "without_competition": round(float(d["sans_concurrence"].mean()), 4),
        "single_bid_known": int(len(connus)),
        "single_bid_rate": round(float(connus.mean()), 4) if len(connus) else None,
    }


def construire(contrats: pd.DataFrame, derniere_annee: int) -> dict[str, Any]:
    d = contrats[contrats["annee"].between(PREMIERE_ANNEE, derniere_annee)].copy()
    d["departement"] = d["acheteur_departement_code"].astype("string")
    annees = list(range(PREMIERE_ANNEE, derniere_annee + 1))
    noms = (d.dropna(subset=["departement"]).groupby("departement")
            .agg(name=("acheteur_departement_nom", lambda s: s.mode().iloc[0] if s.notna().any() else ""),
                 region=("acheteur_region_nom", lambda s: s.mode().iloc[0] if s.notna().any() else "")))
    return {
        "years": annees,
        "national": {"all": indicateurs(d), **{str(a): indicateurs(g) for a, g in d.groupby("annee")}},
        "departements": {
            str(code): {"name": str(noms.loc[code, "name"]), "region": str(noms.loc[code, "region"]),
                        "all": indicateurs(g),
                        **{str(int(a)): indicateurs(h) for a, h in g.groupby("annee")}}
            for code, g in d.dropna(subset=["departement"]).groupby("departement")
        },
        "without_departement": int(d["departement"].isna().sum()),
    }


def main() -> None:
    contrats = preparer(load_contracts(CHEMIN_DONNEES, columns=COLONNES))
    contrats["acheteur_departement_code"] = contrats["acheteur_departement_nom"].map(codes_departements(CHEMIN_DONNEES))
    publication = contrats["dateNotification"].max()
    derniere = int(contrats.loc[contrats["annee"] <= pd.Timestamp.today().year, "annee"].max())
    rapport = {"data": {"sha256": empreinte_fichier(CHEMIN_DONNEES), "latest_notification": str(publication)[:10]},
               **construire(contrats, derniere)}
    SORTIE.write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rapport['departements'])} departements, years {rapport['years'][0]}-{rapport['years'][-1]} "
          f"-> {SORTIE} ({SORTIE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
