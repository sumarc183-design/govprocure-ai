"""Contract-level deduplication: explicit rule, independent of row order."""

import numpy as np
import pandas as pd
import pytest

from src.common.contracts import dedupliquer_par_marche
from src.quality.loader import CORE_COLUMNS, load_contracts, load_current_only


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


def test_index_repete_apres_concatenation():
    df = pd.DataFrame({"uid": ["m1", "m2"], "montant": [1.0, 5.0]})
    autre = pd.DataFrame({"uid": ["m1", "m3"], "montant": [2.0, 7.0]})
    result = dedupliquer_par_marche(pd.concat([df, autre]))
    assert result.set_index("uid")["montant"].to_dict() == {"m1": 2.0, "m2": 5.0, "m3": 7.0}


@pytest.fixture
def fichier_decp(tmp_path):
    """m1: the latest publication has the LOWEST amount; m2: historical version
    with a larger amount; m3: the reference row has no subject."""
    lignes = [
        {"uid": "m1", "montant": 100.0, "objet": "ancien", "datePublicationDonnees": "2024-01-01"},
        {"uid": "m1", "montant": 90.0, "objet": "recent", "datePublicationDonnees": "2024-06-01"},
        {"uid": "m2", "montant": 10.0, "objet": "actuel", "datePublicationDonnees": "2024-01-01"},
        {"uid": "m2", "montant": 999.0, "objet": "historique", "datePublicationDonnees": "2025-01-01",
         "donneesActuelles": False},
        {"uid": "m3", "montant": 5.0, "objet": "perime", "datePublicationDonnees": "2023-01-01"},
        {"uid": "m3", "montant": 5.0, "objet": None, "datePublicationDonnees": "2024-01-01"},
    ]
    df = pd.DataFrame([{"donneesActuelles": True, **ligne} for ligne in lignes]).reindex(columns=CORE_COLUMNS)
    chemin = tmp_path / "decp.parquet"
    df.to_parquet(chemin)
    return chemin


@pytest.mark.parametrize("colonnes", [
    ["uid", "objet", "montant"], ["uid", "montant"], ["montant", "uid", "objet", "dureeMois"], None,
])
def test_meme_ligne_quelles_que_soient_les_colonnes(fichier_decp, colonnes):
    marches = load_contracts(fichier_decp, colonnes).set_index("uid")
    assert marches["montant"].to_dict() == {"m1": 90.0, "m2": 10.0, "m3": 5.0}
    if colonnes is None or "objet" in colonnes:
        assert marches.loc["m1", "objet"] == "recent"
        assert pd.isna(marches.loc["m3", "objet"])


def test_versions_historiques_ecartees_meme_sans_demander_la_colonne(fichier_decp):
    df = load_current_only(fichier_decp, columns=["uid", "montant"])
    assert list(df.columns) == ["uid", "montant"]
    assert 999.0 not in df["montant"].tolist()


def test_colonne_hors_du_socle_refusee(fichier_decp):
    with pytest.raises(ValueError, match="CORE_COLUMNS"):
        load_contracts(fichier_decp, ["uid", "inconnue"])


def test_filtre_de_montant_applique_a_la_ligne_de_reference():
    from src.search.engine import apply_strict_filters
    from src.search.filters import ParsedQuery

    df = pd.DataFrame({
        "uid": ["m1", "m1"], "montant": [100.0, 90.0],
        "datePublicationDonnees": pd.to_datetime(["2024-01-01", "2024-06-01"]),
    })
    requete = ParsedQuery(region=None, montant_min=95.0, montant_eleve_qualitatif=False, texte_libre="")
    assert apply_strict_filters(df, requete).empty


def test_interface_et_moteur_decrivent_les_memes_marches():
    """On the versioned demo sample, every projection used by a module agrees
    with the full contract table."""
    demo = "data/demo/decp_demo.parquet"
    reference = load_contracts(demo).set_index("uid")
    for colonnes in (["uid", "objet", "montant", "acheteur_region_nom", "dureeMois", "codeCPV"],
                     ["uid", "montant", "dureeMois", "codeCPV"]):
        projection = load_contracts(demo, colonnes).set_index("uid")
        pd.testing.assert_frame_equal(projection, reference[colonnes[1:]])
    assert len(reference) == 20_000
