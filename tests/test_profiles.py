"""Buyer and supplier profiles: masked identifiers, plausible amounts and years, single bid."""

import numpy as np
import pandas as pd
import pytest

from src.profiles.build import preparer, profils

ACHETEUR, AUTRE = "21750001600019", "20005801400016"
FOURNISSEURS = ["35205106400041", "Donnée protégée", "00001"]


def contrats():
    lignes = []
    for i in range(12):
        lignes.append({
            "uid": f"u{i}", "acheteur_id": ACHETEUR if i < 10 else AUTRE,
            "acheteur_nom": "Ville", "titulaire_id": FOURNISSEURS[i % 3],
            "titulaire_nom": f"T{i % 3}", "montant": [50_000, -10, 2e9][i % 3],
            "codeCPV": "45000000" if i % 2 else "72000000",
            "procedure": "Appel d'offres ouvert" if i < 8 else "Marché passé sans publicité ni mise en concurrence préalable",
            "offresRecues": [1, 3, np.nan][i % 3], "dateNotification": "2024-05-01" if i else "0203-01-01",
            "acheteur_region_nom": "Île-de-France", "titulaire_region_nom": "Bretagne",
        })
    return preparer(pd.DataFrame(lignes))


def test_masked_identifiers_never_get_a_profile_or_appear_as_counterparts():
    df = contrats()
    fournisseurs = profils(df, "titulaire_id", "titulaire_nom", "acheteur_id", "acheteur_nom")
    assert [p["id"] for p in fournisseurs] == ["35205106400041"]
    acheteur = profils(df, "acheteur_id", "acheteur_nom", "titulaire_id", "titulaire_nom", n=1)[0]
    assert {c["id"] for c in acheteur["counterparts"]} == {"35205106400041"}


def test_buyer_profile_counts_and_rates():
    p = profils(contrats(), "acheteur_id", "acheteur_nom", "titulaire_id", "titulaire_nom", n=1)[0]
    assert p["id"] == ACHETEUR and p["contracts"] == 10
    assert p["per_year"] == {"2024": 9}  # year 203 left out
    assert p["implausible_amounts"] == 6  # -10 and 2e9
    assert p["amount_total"] == 4 * 50_000
    # competitive (i < 8) with a filled bid count: i = 0, 1, 3, 4, 6, 7 -> one bid for 0, 3, 6
    assert p["single_bid"] == {"known": 6, "rate": 0.5}
    assert p["without_competition"] == pytest.approx(0.2)
    assert p["region"] == "Île-de-France"


def test_supplier_profile_uses_the_supplier_region():
    p = profils(contrats(), "titulaire_id", "titulaire_nom", "acheteur_id", "acheteur_nom")[0]
    assert p["region"] == "Bretagne"
