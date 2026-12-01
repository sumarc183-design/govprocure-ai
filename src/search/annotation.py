"""
Human annotation tool, to validate (or invalidate) the keyword-based ground
truth used so far in evaluation.py.

All the block 5 metrics rely on an approximate ground truth (a contract is
"relevant" if it contains certain keywords). This approximation had never
been compared with a real human judgement. This module makes it possible to:
1. generate a CSV file with the search results to annotate manually
   (empty `pertinent` column, to fill with 0 or 1);
2. reload this file once annotated, and compare the human judgement with
   the keyword-based ground truth (agreement rate, precise disagreements).

Does not run the search itself: takes already computed results as input
(see src/search/run_annotation.py for the script that actually calls
engine.search() and generates the file).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.search.evaluation import RequeteTest, est_pertinent


def generer_fichier_annotation(
    resultats_par_requete: dict[str, pd.DataFrame],
    chemin_sortie: str | Path,
    top_k: int = 8,
    colonne_objet: str = "objet",
) -> pd.DataFrame:
    """Builds a CSV to annotate manually from the search results already
    obtained for several queries.

    resultats_par_requete: dict {query_name: results dataframe already
    ranked by the engine}. Takes the first top_k results of each query.

    The `pertinent` column is left empty — to be filled manually with 0 (not
    relevant) or 1 (relevant) after reading each `objet`.
    """
    lignes = []
    for nom_requete, df_resultats in resultats_par_requete.items():
        top = df_resultats.head(top_k)
        for rang, (_, row) in enumerate(top.iterrows(), start=1):
            lignes.append({
                "requete": nom_requete,
                "rang": rang,
                "objet": row.get(colonne_objet, ""),
                "montant": row.get("montant", ""),
                "region": row.get("acheteur_region_nom", ""),
                "pertinent": "",  # to fill: 0 or 1
            })

    df_annotation = pd.DataFrame(lignes)
    df_annotation.to_csv(chemin_sortie, index=False, encoding="utf-8-sig")
    return df_annotation


def charger_annotations(chemin: str | Path) -> pd.DataFrame:
    """Reloads the annotated file (CSV or Excel .xlsx, detected automatically
    from the extension). For CSV, the separator (`,` or `;`) is also detected
    automatically — Excel in French exports with `;` by default, which would
    break a plain pd.read_csv(sep=',').

    Raises a clear error if some rows were not annotated (empty `pertinent`
    column), to avoid computing metrics on a partially filled file without
    noticing.
    """
    chemin = Path(chemin)
    if chemin.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(chemin)
    else:
        # sep=None + engine="python": pandas detects the
        # separator (comma or semicolon) automatically instead of imposing one.
        df = pd.read_csv(chemin, encoding="utf-8-sig", sep=None, engine="python")

    n_vides = df["pertinent"].isna().sum() + (df["pertinent"] == "").sum()
    if n_vides > 0:
        raise ValueError(
            f"{n_vides} row(s) not annotated (empty 'pertinent' column). "
            "Fill every row before comparing."
        )
    df["pertinent"] = df["pertinent"].astype(int)
    return df


def comparer_annotation_vs_motscles(
    df_annote: pd.DataFrame,
    requetes_test: list[RequeteTest],
) -> pd.DataFrame:
    """Compares the human judgement with the keyword-based ground truth, query
    by query.

    Returns a dataframe with, for each query: the agreement rate between the
    two judgements, and the number of disagreements in each direction
    (keywords say relevant but the human says no, and vice versa).
    """
    mots_cles_par_nom = {rt.nom: rt.mots_cles_pertinence for rt in requetes_test}

    resultats = []
    for nom_requete in df_annote["requete"].unique():
        sous_df = df_annote[df_annote["requete"] == nom_requete]
        mots_cles = mots_cles_par_nom.get(nom_requete)
        if mots_cles is None:
            continue

        jugement_motscles = sous_df["objet"].astype(str).apply(
            lambda o: int(est_pertinent(o, mots_cles))
        )
        jugement_humain = sous_df["pertinent"]

        accord = (jugement_motscles == jugement_humain).mean()
        # Keywords say relevant, human says not relevant (keyword false positive)
        faux_positifs_motscles = ((jugement_motscles == 1) & (jugement_humain == 0)).sum()
        # Keywords say not relevant, human says relevant (keyword false negative)
        faux_negatifs_motscles = ((jugement_motscles == 0) & (jugement_humain == 1)).sum()

        resultats.append({
            "requete": nom_requete,
            "n_lignes": len(sous_df),
            "taux_accord": round(accord, 3),
            "faux_positifs_motscles": int(faux_positifs_motscles),
            "faux_negatifs_motscles": int(faux_negatifs_motscles),
        })

    return pd.DataFrame(resultats)
