"""Tests of the trends file and of its dashboard tab."""

import json

import pandas as pd
import pytest

from src.dashboard.trends_tab import GEO, MIN_CONNUS, REPORT, series, tableau_departements
from src.trends.build import construire


def test_build_counts_per_year_and_departement():
    d = pd.DataFrame({
        "annee": [2023, 2024, 2024, 2024, 2025, 2018],
        "acheteur_departement_code": ["75", "75", "75", None, "13", "75"],
        "acheteur_departement_nom": ["Paris", "Paris", "Paris", None, "Bouches-du-Rhône", "Paris"],
        "acheteur_region_nom": ["Île-de-France"] * 3 + [None, "PACA", "Île-de-France"],
        "montant_plausible": [10.0, 20.0, 40.0, 5.0, None, 1.0],
        "sans_concurrence": [False, True, False, False, False, False],
        "un_seul": [1.0, 0.0, float("nan"), 1.0, 1.0, 0.0],
    })
    r = construire(d, 2025)
    assert r["years"] == list(range(2019, 2026))
    assert r["national"]["all"]["contracts"] == 5  # 2018 is left out
    assert r["departements"]["75"]["2024"] == {"contracts": 2, "amount_median": 30.0, "without_competition": 0.5,
                                               "single_bid_known": 1, "single_bid_rate": 0.0}
    assert r["departements"]["13"]["2025"]["amount_median"] is None
    assert r["without_departement"] == 1


def test_built_file_matches_the_map_and_hides_thin_shares():
    rapport = json.loads(REPORT.read_text(encoding="utf-8"))
    codes = {f["properties"]["code"] for f in json.loads(GEO.read_text(encoding="utf-8"))["features"]}
    assert len(codes) == 96 and codes <= set(rapport["departements"])
    t = tableau_departements(rapport, "2025", "single_bid_rate", True)
    peu = t["Filled bid counts"] < MIN_CONNUS
    assert peu.any() and t.loc[peu, "value"].isna().all()
    s = series(rapport, "75")
    assert set(s["Series"]) == {"France", "Paris"}
    minces = [a for a in rapport["years"] if rapport["departements"]["75"][str(a)]["single_bid_known"] < MIN_CONNUS]
    assert minces and s.loc[(s["Series"] == "Paris") & s["Year"].isin(minces), "Single-bid share"].isna().all()


def test_tab_renders():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def _tab():
        from src.dashboard.trends_tab import onglet_tendances
        onglet_tendances()

    at = AppTest.from_function(_tab, default_timeout=30)
    at.run()
    assert not at.exception
    assert "2024" in at.warning[0].value
    at.radio[0].set_value("Contracts").run()
    assert not at.exception
    at.selectbox[1].set_value("75").run()
    assert not at.exception
