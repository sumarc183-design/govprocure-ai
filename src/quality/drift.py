"""
Drift report between two downloads of the DECP file.

The source is rebuilt every day. Before using a new download, this report says
what changed: schema, volume, missing values, distributions, sources that
shrink, and, for the contracts present in both files, the fields whose value
was revised. Each check has a fixed threshold and ends in "ok", "warning" or
"alert"; an alert means "look before using this file", and the command then
exits with code 1.

Run: python -m src.quality.drift --old data/raw/decp.parquet --new data/raw/decp_new.parquet
     add --sensitivity to also break the new file on purpose and list what is caught
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.contracts import dedupliquer_par_marche
from src.common.text_normalization import normaliser_texte_categorie
from src.prediction.run_validation import empreinte_fichier
from src.quality.audit import MONTANT_MAX_PLAUSIBLE
from src.quality.loader import CORE_COLUMNS, load_raw

SORTIE = Path("reports/data_drift.json")

# (warning, alert). Shares are fractions, so 0.01 is one percentage point.
SEUILS: dict[str, tuple[float, float]] = {
    "contracts_lost": (0.001, 0.01),        # share of the old contracts absent from the new file
    "volume_drop": (0.001, 0.01),           # net fall in the number of contracts
    "volume_growth": (0.05, 0.20),          # net rise: a source loaded twice looks like this
    "missing_rate": (0.01, 0.05),           # absolute change of a column's missing rate
    "psi": (0.10, 0.25),                    # usual reading of the population stability index
    "source_drop": (0.05, 0.50),            # rows lost by one source
    "revised": (0.01, 0.05),                # share of the common contracts whose value changed
    "implausible_amounts": (0.005, 0.02),   # absolute change of the implausible share
    "median_amount": (0.05, 0.20),          # relative change of the median plausible amount
}
MIN_LIGNES_SOURCE = 100  # smaller sources move too much to be checked one by one
CHAMPS_REVISES = ["montant", "titulaire_id", "procedure", "dureeMois", "offresRecues", "dateNotification",
                  "objet", "codeCPV"]


@dataclass
class Controle:
    check: str
    subject: str
    value: float
    status: str


def statut(valeur: float, seuil: str) -> str:
    attention, alerte = SEUILS[seuil]
    return "alert" if valeur >= alerte else "warning" if valeur >= attention else "ok"


def psi(ancien: pd.Series, nouveau: pd.Series) -> float:
    """Population stability index between two category distributions. A category
    missing on one side counts as 1 in 100,000, so that the logarithm exists."""
    p, q = ancien.value_counts(normalize=True).align(nouveau.value_counts(normalize=True), fill_value=0.0)
    p, q = p.clip(lower=1e-5), q.clip(lower=1e-5)
    return float(((q - p) * np.log(q / p)).sum())


def _plausible(df: pd.DataFrame) -> pd.Series:
    return df["montant"].where((df["montant"] > 0) & (df["montant"] <= MONTANT_MAX_PLAUSIBLE))


def _categorie(s: pd.Series) -> pd.Series:
    valeurs = {v: normaliser_texte_categorie(str(v)) for v in s.dropna().unique()}
    return s.map(valeurs).fillna("missing")


def distributions(contrats: pd.DataFrame, bornes: np.ndarray) -> dict[str, pd.Series]:
    """Categories compared by PSI. Amounts are cut at the old file's deciles;
    missing values are a category of their own."""
    return {
        "nature": _categorie(contrats["nature"]),
        "type": _categorie(contrats["type"]),
        "procedure": _categorie(contrats["procedure"]),
        "CPV division": contrats["codeCPV"].astype("string").str[:2].fillna("missing"),
        "buyer region": contrats["acheteur_region_nom"].astype("string").fillna("missing"),
        "source": contrats["sourceDataset"].astype("string").fillna("missing"),
        "notification year": contrats["dateNotification"].dt.year.fillna(-1).astype(int),
        "amount": pd.Series(np.where(_plausible(contrats).isna(), -1,
                                     np.searchsorted(bornes, contrats["montant"])), index=contrats.index),
    }


def _contrats(brut: pd.DataFrame) -> pd.DataFrame:
    return dedupliquer_par_marche(brut[brut["donneesActuelles"] == True]).set_index("uid")  # noqa: E712


def _differe(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a != b) & ~(a.isna() & b.isna())


def comparer(ancien: pd.DataFrame, nouveau: pd.DataFrame, schema_ancien: dict[str, str],
             schema_nouveau: dict[str, str]) -> dict[str, Any]:
    """Compares two raw files (core columns) and returns the checks and figures."""
    controles: list[Controle] = []

    # Schema: a core column that disappears or changes type breaks the pipeline.
    perdues = [c for c in schema_ancien if c not in schema_nouveau]
    changees = [c for c in schema_ancien if c in schema_nouveau and schema_ancien[c] != schema_nouveau[c]]
    for c in perdues + changees:
        quoi = "column removed" if c in perdues else "column type changed"
        controles.append(Controle(quoi, c, 1.0, "alert" if c in CORE_COLUMNS else "warning"))
    sortie: dict[str, Any] = {"schema": {"added": [c for c in schema_nouveau if c not in schema_ancien],
                                         "removed": perdues, "type_changed": changees}}
    if any(c in CORE_COLUMNS for c in perdues):
        return _conclure(sortie, controles)  # nothing else can be compared

    a, b = _contrats(ancien), _contrats(nouveau)
    nouveaux, disparus, communs = b.index.difference(a.index), a.index.difference(b.index), a.index.intersection(b.index)

    # Volume
    evolution = len(b) / len(a) - 1
    for nom, valeur in (("contracts_lost", len(disparus) / len(a)), ("volume_drop", max(0.0, -evolution)),
                        ("volume_growth", max(0.0, evolution))):
        controles.append(Controle(nom, "contracts", valeur, statut(valeur, nom)))

    # The uid holds the CPV code: a corrected CPV shows up as one contract lost and one new.
    def cle(d: pd.DataFrame) -> set[tuple[str, str]]:
        return set(zip(d["acheteur_id"].astype(str), d["id"].astype(str), strict=True))
    renumerotes = cle(a.loc[disparus]) & cle(b.loc[nouveaux])
    sortie["volume"] = {
        "raw_rows": [len(ancien), len(nouveau)], "contracts": [len(a), len(b)],
        "new": len(nouveaux), "lost": len(disparus), "renumbered": len(renumerotes),
        "new_by_source": {str(k): int(v) for k, v in b.loc[nouveaux, "sourceDataset"].value_counts().head(5).items()},
        "lost_by_source": {str(k): int(v) for k, v in a.loc[disparus, "sourceDataset"].value_counts().head(5).items()},
    }

    # Missing values
    sortie["missing"] = {}
    for c in CORE_COLUMNS:
        if c not in a.columns:
            continue
        x, y = float(a[c].isna().mean()), float(b[c].isna().mean())
        z = float(b.loc[nouveaux, c].isna().mean()) if len(nouveaux) else None
        sortie["missing"][c] = {"old": x, "new": y, "new_contracts": z}
        controles.append(Controle("missing_rate", c, abs(y - x), statut(abs(y - x), "missing_rate")))

    # Distributions
    plausible_a, plausible_b = _plausible(a), _plausible(b)
    bornes = np.unique(np.nanquantile(plausible_a, np.linspace(0.1, 0.9, 9))) if plausible_a.notna().any() else np.array([])
    avant, apres = distributions(a, bornes), distributions(b, bornes)
    for nom in avant:
        valeur = psi(avant[nom], apres[nom])
        controles.append(Controle("psi", nom, valeur, statut(valeur, "psi")))
    mediane = [float(plausible_a.median()), float(plausible_b.median())]
    douteux = [float((plausible_a.isna() & a["montant"].notna()).mean()),
               float((plausible_b.isna() & b["montant"].notna()).mean())]
    sortie["amount"] = {"median": mediane, "implausible_share": douteux}
    for nom, valeur in (("median_amount", abs(mediane[1] / mediane[0] - 1)),
                        ("implausible_amounts", abs(douteux[1] - douteux[0]))):
        controles.append(Controle(nom, "montant", valeur, statut(valeur, nom)))

    # Sources that shrink
    lignes_a, lignes_b = ancien["sourceDataset"].value_counts(), nouveau["sourceDataset"].value_counts()
    for source, n in lignes_a[lignes_a >= MIN_LIGNES_SOURCE].items():
        valeur = max(0.0, 1 - int(lignes_b.get(source, 0)) / n)
        controles.append(Controle("source_drop", str(source), valeur, statut(valeur, "source_drop")))

    # Values revised on the contracts present in both files
    x, y = a.loc[communs], b.loc[communs]
    sortie["revised"] = {"common": len(communs), "fields": {}}
    for c in CHAMPS_REVISES:
        # a relabelled procedure ("Appel d'offres" / "APPEL D'OFFRES") is the same one for the pipeline
        n = int(_differe(*((_categorie(d[c]) for d in (x, y)) if c == "procedure" else (x[c], y[c]))).sum())
        valeur = n / len(communs) if len(communs) else 0.0
        sortie["revised"]["fields"][c] = n
        controles.append(Controle("revised", c, valeur, statut(valeur, "revised")))
    change = _differe(x["montant"], y["montant"])
    u = communs[change]
    na, nb = (d[d["uid"].isin(u)].groupby("uid").size() for d in (ancien, nouveau))
    sortie["revised"]["amount_changed_with_same_row_count"] = int((na.reindex(u) == nb.reindex(u)).sum())
    return _conclure(sortie, controles)


def _conclure(sortie: dict[str, Any], controles: list[Controle]) -> dict[str, Any]:
    rang = {"ok": 0, "warning": 1, "alert": 2}
    sortie["status"] = max((c.status for c in controles), key=rang.__getitem__, default="ok")
    sortie["counts"] = {s: sum(c.status == s for c in controles) for s in rang}
    sortie["checks"] = [{**asdict(c), "value": round(c.value, 6)} for c in controles]
    return sortie


def pannes(nouveau: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Plausible breakages applied to the new file, to see which ones are caught."""
    def modifie(masque, colonne, valeur):
        d = nouveau.copy()
        d.loc[masque, colonne] = valeur(d.loc[masque, colonne])
        return d
    source = nouveau["sourceDataset"]
    cents = lambda s: s * 100  # noqa: E731
    graine = np.random.default_rng(42)
    hasard = pd.Series(graine.random(nouveau["uid"].nunique()), index=nouveau["uid"].unique())
    return {
        "source decp_colmo missing": nouveau[source != "decp_colmo"],
        "source edf missing": nouveau[source != "edf"],
        "2% of the contracts missing at random": nouveau[nouveau["uid"].map(hasard) >= 0.02],
        "all amounts in cents": modifie(source.notna(), "montant", cents),
        "aife_dume amounts in cents": modifie(source == "aife_dume", "montant", cents),
        "bid counts emptied": modifie(source.notna(), "offresRecues", lambda s: np.nan),
        "durations in days": modifie(source.notna(), "dureeMois", lambda s: s * 30),
        "procedures relabelled in capitals": modifie(source.notna(), "procedure", lambda s: s.str.upper()),
        "CPV codes cut to two digits": modifie(source.notna(), "codeCPV", lambda s: s.str[:2]),
        "subjects masked": modifie(source.notna(), "objet", lambda s: "Donnée protégée"),
        "current-version flags inverted": nouveau.assign(
            donneesActuelles=~nouveau["donneesActuelles"].fillna(False).astype(bool)),
    }


def schema(path: str) -> dict[str, str]:
    return {f.name: str(f.type) for f in pq.read_schema(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--output", type=Path, default=SORTIE)
    args = parser.parse_args()

    sa, sb = schema(args.old), schema(args.new)
    manquantes = [c for c in CORE_COLUMNS if c not in sb]
    ancien = load_raw(args.old)
    nouveau = ancien if manquantes else load_raw(args.new)
    rapport: dict[str, Any] = {
        "old": {"file": Path(args.old).name, "sha256": empreinte_fichier(args.old)},
        "new": {"file": Path(args.new).name, "sha256": empreinte_fichier(args.new)},
        "thresholds": {k: {"warning": w, "alert": a} for k, (w, a) in SEUILS.items()},
        **comparer(ancien, nouveau, sa, sb),
    }
    if args.sensitivity and not manquantes:
        # against the new file itself, so that only the breakage counts
        rapport["sensitivity"] = []
        for nom, casse in pannes(nouveau).items():
            r = comparer(nouveau, casse, sb, sb)
            touches = [f"{c['check']}: {c['subject']} ({c['status']})" for c in r["checks"] if c["status"] != "ok"]
            rapport["sensitivity"].append({"breakage": nom, "status": r["status"], "raised": touches})
            print(f"{nom}: {r['status']} {touches[:4]}", flush=True)
    args.output.write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Status: {rapport['status']} {rapport['counts']} -> {args.output}")
    for c in rapport["checks"]:
        if c["status"] != "ok":
            print(f"  [{c['status']}] {c['check']} {c['subject']}: {c['value']:.4f}")
    return 1 if rapport["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
