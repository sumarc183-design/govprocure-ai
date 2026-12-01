import pandas as pd

from src.dashboard.export import csv_securise, neutraliser_cellule


def test_cellules_interpretees_comme_formules_sont_neutralisees():
    for valeur in ["=HYPERLINK(\"http://x\")", "+1+1", "-2+3", "@SUM(A1)", "\tx", "\rx"]:
        assert neutraliser_cellule(valeur) == "'" + valeur


def test_texte_ordinaire_et_nombres_inchanges():
    assert neutraliser_cellule("Travaux de voirie") == "Travaux de voirie"
    assert neutraliser_cellule(-1500.0) == -1500.0
    assert neutraliser_cellule(None) is None


def test_csv_securise_garde_les_montants_negatifs_numeriques():
    df = pd.DataFrame({"objet": ["=1+1", "Maintenance"], "montant": [-10.5, 200.0]})
    lignes = csv_securise(df).decode("utf-8").splitlines()
    assert lignes[0] == "objet,montant"
    assert lignes[1] == "'=1+1,-10.5"
    assert lignes[2] == "Maintenance,200.0"
