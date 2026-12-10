"""Plain-word reasons of the Isolation Forest alerts."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly.detection import explain_isolation_forest
from src.anomaly.explanation import _euros, nom_division, part_par_raison, tableau


def contrats(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "uid": [f"m{i}" for i in range(n)],
        "montant": rng.normal(100_000, 10_000, n).clip(min=1_000),
        "dureeMois": rng.normal(12, 2, n).clip(min=1),
        "codeCPV": ["45000000"] * (n // 2) + ["72000000"] * (n - n // 2),
    })


def raison(df, uid):
    result, explications = explain_isolation_forest(df, top=5)
    ligne = result.index[result["uid"] == uid][0]
    assert ligne in explications, "the planted contract should be among the top alerts"
    return explications[ligne]


def test_the_reason_follows_the_feature_that_was_changed():
    df = contrats()
    df.loc[0, "montant"] = 90_000_000
    df.loc[1, "dureeMois"] = 240
    assert raison(df, "m0").feature in {"montant", "montant_ratio_mediane_cpv"}
    duree = raison(df, "m1")
    assert duree.feature in {"dureeMois", "duree_ratio_mediane_cpv"}
    assert duree.reason.startswith("Duration 240 months")
    assert "division 45 construction work" in duree.reason


def test_notes_flag_inputs_that_deserve_caution():
    df = contrats()
    df.loc[0, "montant"] = -5_000_000
    df.loc[1, ["montant", "dureeMois"]] = [3e9, np.nan]
    df.loc[2, ["montant", "codeCPV"]] = [80_000_000, "99000000"]  # a division of one contract
    result, explications = explain_isolation_forest(df, top=10)
    notes = {result.at[i, "uid"]: e.notes for i, e in explications.items()}
    assert notes["m0"] == ["negative amount: probably an entry error"]
    assert notes["m1"] == ["duration missing, filled with the median",
                           "above €1bn, an amount the quality audit already treats as suspicious"]
    assert any("fewer than 30 contracts" in n for n in notes["m2"])


def test_table_and_shares():
    df = contrats()
    df.loc[0, "montant"] = 90_000_000
    _, explications = explain_isolation_forest(df, top=4)
    assert list(tableau(explications).columns) == ["Main reason", "Notes"]
    assert sum(part_par_raison(explications).values()) == pytest.approx(1)


@pytest.mark.parametrize(("value", "text"), [
    (450, "€450"), (999_960, "€1.0M"), (12_345, "€12.3k"), (3e9, "€3.0bn"), (-7.1e6, "-€7.1M")])
def test_amounts_are_short(value, text):
    assert _euros(value) == text


def test_unknown_divisions_keep_their_code():
    assert nom_division("45") == "45 construction work"
    assert nom_division("99") == "99"
    assert nom_division(np.nan) == "unknown"
