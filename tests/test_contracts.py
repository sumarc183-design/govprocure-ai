"""Contract-level deduplication: explicit rule, independent of row order."""

import numpy as np
import pandas as pd
import pytest

from src.common.contracts import dedupliquer_par_marche


def _cotraitance() -> pd.DataFrame:
    return pd.DataFrame({
        "uid": ["m1", "m1", "m1", "m2", "m3", "m3"],
        "titulaire_id": ["t3", "t1", "t2", "t9", "t5", "t4"],
        "montant": [100.0, 250.0, 250.0, 40.0, 80.0, 80.0],
        "datePublicationDonnees": pd.to_datetime(
            ["2024-01-01", "2024-03-01", "2024-03-01", "2024-02-01", "2023-06-01", "2023-06-01"]
        ),
        "objet": ["ancien objet", "objet corrige", "objet corrige", "seul", "a", "b"],
    })


def test_garde_une_ligne_par_marche():
    result = dedupliquer_par_marche(_cotraitance())
    assert sorted(result["uid"]) == ["m1", "m2", "m3"]


def test_publication_la_plus_recente_puis_montant_puis_titulaire():
    result = dedupliquer_par_marche(_cotraitance()).set_index("uid")
    # m1: the two 2024-03-01 rows beat the older one; same amount -> smallest titulaire_id
    assert result.loc["m1", "titulaire_id"] == "t1"
    assert result.loc["m1", "montant"] == 250.0
    # m3: same date and amount -> smallest titulaire_id
    assert result.loc["m3", "titulaire_id"] == "t4"


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_resultat_independant_de_l_ordre_des_lignes(seed):
    df = _cotraitance()
    reference = dedupliquer_par_marche(df).sort_values("uid").reset_index(drop=True)
    shuffled = df.sample(frac=1.0, random_state=seed)
    result = dedupliquer_par_marche(shuffled).sort_values("uid").reset_index(drop=True)
    pd.testing.assert_frame_equal(result, reference)


def test_valeurs_manquantes_passent_en_dernier():
    df = pd.DataFrame({
        "uid": ["m1", "m1"],
        "montant": [np.nan, 10.0],
        "titulaire_id": ["t1", "t2"],
    })
    result = dedupliquer_par_marche(df)
    assert result["montant"].tolist() == [10.0]


def test_fonctionne_sans_les_colonnes_de_la_regle():
    df = pd.DataFrame({"uid": ["m1", "m1", "m2"], "objet": ["b", "a", "c"]})
    result = dedupliquer_par_marche(df).set_index("uid")
    assert result.loc["m1", "objet"] == "a"
    assert len(result) == 2


def test_sans_colonne_uid_ou_vide_renvoie_une_copie():
    df = pd.DataFrame({"montant": [1.0, 2.0]})
    pd.testing.assert_frame_equal(dedupliquer_par_marche(df), df)
    vide = pd.DataFrame({"uid": [], "montant": []})
    assert dedupliquer_par_marche(vide).empty
