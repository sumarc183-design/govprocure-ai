"""Tests of the drift report between two downloads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.quality.drift import comparer, psi, statut
from src.quality.loader import CORE_COLUMNS

SCHEMA = dict.fromkeys(CORE_COLUMNS, "string")


@pytest.fixture
def brut() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    return pd.DataFrame({
        "uid": [f"u{i}" for i in range(n)], "id": [f"m{i}" for i in range(n)],
        "nature": "Marché", "acheteur_id": "21750001600019", "acheteur_nom": "Ville",
        "titulaire_id": "1", "titulaire_nom": "Entreprise", "objet": "Travaux",
        "montant": rng.lognormal(11, 1, n), "type": "Travaux",
        "codeCPV": rng.choice(["45000000", "71000000"], n), "procedure": "Appel d'offres",
        "dureeMois": 12, "offresRecues": rng.integers(1, 6, n).astype(float),
        "dateNotification": pd.Timestamp("2025-03-01"), "datePublicationDonnees": pd.Timestamp("2025-04-01"),
        "acheteur_region_nom": "Bretagne", "acheteur_departement_nom": "Finistère",
        "titulaire_region_nom": "Bretagne", "modification_id": 0, "donneesActuelles": True,
        "sourceDataset": np.where(np.arange(n) < 1800, "grande", "petite"),
    })[CORE_COLUMNS]


def leves(rapport: dict) -> set[tuple[str, str, str]]:
    return {(c["check"], c["subject"], c["status"]) for c in rapport["checks"] if c["status"] != "ok"}


def test_identical_files_and_row_order_raise_nothing(brut):
    r = comparer(brut, brut.sample(frac=1, random_state=1), SCHEMA, SCHEMA)
    assert r["status"] == "ok" and not leves(r)
    assert r["volume"]["new"] == r["volume"]["lost"] == 0


def test_missing_core_column_stops_the_comparison(brut):
    reste = {k: v for k, v in SCHEMA.items() if k != "montant"}
    r = comparer(brut, brut, SCHEMA, reste)
    assert leves(r) == {("column removed", "montant", "alert")}
    r = comparer(brut, brut, SCHEMA, {**SCHEMA, "ajoute_le": "date"})
    assert r["status"] == "ok" and r["schema"]["added"] == ["ajoute_le"]


def test_source_that_disappears(brut):
    r = comparer(brut, brut[brut["sourceDataset"] != "petite"], SCHEMA, SCHEMA)
    assert ("source_drop", "petite", "alert") in leves(r)
    assert ("contracts_lost", "contracts", "alert") in leves(r)


def test_amounts_in_cents_and_emptied_column(brut):
    r = comparer(brut, brut.assign(montant=brut["montant"] * 100), SCHEMA, SCHEMA)
    assert {("median_amount", "montant", "alert"), ("revised", "montant", "alert")} <= leves(r)
    r = comparer(brut, brut.assign(offresRecues=np.nan), SCHEMA, SCHEMA)
    assert ("missing_rate", "offresRecues", "alert") in leves(r)


def test_cut_cpv_is_caught_and_relabelled_procedure_is_not(brut):
    r = comparer(brut, brut.assign(codeCPV=brut["codeCPV"].str[:2]), SCHEMA, SCHEMA)
    assert leves(r) == {("revised", "codeCPV", "alert")}
    r = comparer(brut, brut.assign(procedure="APPEL D’OFFRES"), SCHEMA, SCHEMA)
    assert r["status"] == "ok"


def test_renumbered_contract_is_not_mistaken_for_a_new_one(brut):
    apres = brut.copy()
    apres.loc[0, "uid"] = "u0_autre_cpv"
    r = comparer(brut, apres, SCHEMA, SCHEMA)
    assert (r["volume"]["new"], r["volume"]["lost"], r["volume"]["renumbered"]) == (1, 1, 1)


def test_psi_and_thresholds():
    a, b = pd.Series(["x", "y"] * 50), pd.Series(["x"] * 90 + ["y"] * 10)
    assert psi(a, a) == 0
    assert psi(a, b) == pytest.approx(0.4 * np.log(0.9 / 0.5) - 0.4 * np.log(0.1 / 0.5))
    assert [statut(v, "psi") for v in (0.05, 0.10, 0.25)] == ["ok", "warning", "alert"]
