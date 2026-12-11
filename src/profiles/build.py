"""
Buyer and supplier profiles, built from the full dataset.

A profile sums up what the open data says about one buyer or one supplier:
volume per year, amounts, purchase categories, procedures, single-bid share
among its competitive contracts, and its main counterparts. Only aggregates
are kept, for the 500 buyers and the 500 suppliers with the most contracts,
identified by a valid SIRET (14 digits): masked identifiers such as "Donnée
protégée" are left out.

The online demo reads the built file (reports/profiles.json), since its
20,000-contract sample holds about four contracts per buyer.

Run: python -m src.profiles.build   (needs data/raw/decp.parquet)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.anomaly.explanation import nom_division
from src.common.text_normalization import normaliser_texte_categorie
from src.prediction.run_validation import empreinte_fichier
from src.prediction.single_bid import PROCEDURES_SANS_CONCURRENCE
from src.quality.audit import MONTANT_MAX_PLAUSIBLE
from src.quality.loader import load_contracts, load_current_only

CHEMIN_DONNEES = "data/raw/decp.parquet"
SORTIE = Path("reports/profiles.json")
N_PROFILS = 500
TOP = 5
ANNEES_PLAUSIBLES = (2015, 2026)
SIRET = r"^\d{14}$"
COLONNES = ["uid", "acheteur_id", "acheteur_nom", "titulaire_id", "titulaire_nom", "montant",
            "codeCPV", "procedure", "offresRecues", "dateNotification", "acheteur_region_nom", "titulaire_region_nom"]


def preparer(df: pd.DataFrame) -> pd.DataFrame:
    """Adds the year, the CPV division, the normalised procedure, a plausible
    amount (positive, at most EUR 1bn, as in the quality audit) and the
    single-bid flag of competitive contracts with a filled bid count."""
    df = df.copy()
    df["annee"] = pd.to_datetime(df["dateNotification"], errors="coerce").dt.year
    df["division"] = df["codeCPV"].astype("string").str[:2]
    df["procedure_normalisee"] = df["procedure"].map(normaliser_texte_categorie)
    df["montant_plausible"] = df["montant"].where(
        (df["montant"] > 0) & (df["montant"] <= MONTANT_MAX_PLAUSIBLE))
    concurrence = (df["procedure_normalisee"].notna()
                   & ~df["procedure_normalisee"].isin(PROCEDURES_SANS_CONCURRENCE))
    df["sans_concurrence"] = df["procedure_normalisee"].isin(PROCEDURES_SANS_CONCURRENCE)
    connu = concurrence & (df["offresRecues"] >= 1)
    df["un_seul"] = np.where(connu, (df["offresRecues"] == 1).astype(float), np.nan)
    return df


def _parts(serie: pd.Series, libelle=str) -> list[dict]:
    parts = serie.value_counts(normalize=True).head(TOP)
    return [{"name": libelle(k), "share": round(float(v), 3)} for k, v in parts.items()]


def _contreparties(d: pd.DataFrame, cle: str, nom: str) -> list[dict]:
    valides = d[d[cle].astype("string").str.match(SIRET, na=False)]
    if valides.empty:
        return []
    g = valides.groupby(cle).agg(name=(nom, "first"), contracts=("uid", "nunique"),
                                 amount=("montant_plausible", "sum"))
    total = d["montant_plausible"].sum()
    g = g.sort_values(["contracts", "amount"], ascending=False).head(TOP)
    return [{"id": str(i), "name": str(r["name"]), "contracts": int(r["contracts"]),
             "share_of_amount": round(float(r["amount"] / total), 3) if total > 0 else None}
            for i, r in g.iterrows()]


def profil(d: pd.DataFrame, cle: str, nom: str, autre_cle: str, autre_nom: str) -> dict:
    """Profile of one buyer or supplier from its rows (one per contract)."""
    region = "acheteur_region_nom" if cle == "acheteur_id" else "titulaire_region_nom"
    annees = d["annee"].dropna().astype(int)
    annees = annees[annees.between(*ANNEES_PLAUSIBLES)]  # the file holds years such as 8 or 203
    connus = d["un_seul"].dropna()
    return {
        "id": str(d[cle].iloc[0]),
        "name": str(d[nom].mode().iloc[0]) if d[nom].notna().any() else "",
        "region": str(d[region].mode().iloc[0]) if d[region].notna().any() else None,
        "contracts": int(d["uid"].nunique()),
        "per_year": {str(a): int(n) for a, n in annees.value_counts().sort_index().items()},
        "amount_total": round(float(d["montant_plausible"].sum()), 0),
        "amount_median": round(float(d["montant_plausible"].median()), 0)
        if d["montant_plausible"].notna().any() else None,
        "implausible_amounts": int(d["montant"].notna().sum() - d["montant_plausible"].notna().sum()),
        "divisions": _parts(d["division"].dropna(), nom_division),
        "without_competition": round(float(d["sans_concurrence"].mean()), 3),
        "single_bid": {"known": int(len(connus)),
                       "rate": round(float(connus.mean()), 3) if len(connus) else None},
        "counterparts": _contreparties(d, autre_cle, autre_nom),
    }


def profils(df: pd.DataFrame, cle: str, nom: str, autre_cle: str, autre_nom: str,
            n: int = N_PROFILS) -> list[dict]:
    valides = df[df[cle].astype("string").str.match(SIRET, na=False)]
    principaux = valides.groupby(cle)["uid"].nunique().sort_values(ascending=False).head(n).index
    garde = valides[valides[cle].isin(principaux)]
    sortie = [profil(d, cle, nom, autre_cle, autre_nom) for _, d in garde.groupby(cle)]
    return sorted(sortie, key=lambda p: -p["contracts"])


def main() -> None:
    contrats = preparer(load_contracts(CHEMIN_DONNEES, columns=COLONNES))
    # supplier side: one row per contract and supplier, current versions only
    lignes = preparer(load_current_only(CHEMIN_DONNEES, COLONNES).drop_duplicates(["uid", "titulaire_id"]))
    connus = contrats["un_seul"].dropna()
    rapport: dict[str, Any] = {
        "data": {"sha256": empreinte_fichier(CHEMIN_DONNEES), "contracts": int(len(contrats))},
        "national": {"single_bid_rate": round(float(connus.mean()), 3), "single_bid_known": int(len(connus)),
                     "without_competition": round(float(contrats["sans_concurrence"].mean()), 3),
                     "amount_median": round(float(contrats["montant_plausible"].median()), 0)},
        "buyers": profils(contrats, "acheteur_id", "acheteur_nom", "titulaire_id", "titulaire_nom"),
        "suppliers": profils(lignes, "titulaire_id", "titulaire_nom", "acheteur_id", "acheteur_nom"),
    }
    SORTIE.write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rapport['buyers'])} buyers, {len(rapport['suppliers'])} suppliers -> {SORTIE} "
          f"({SORTIE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
