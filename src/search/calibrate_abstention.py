"""
Calibrates the semantic abstention threshold of the search.

For a set of procurement queries (in scope) and of unrelated queries (out of
scope), records the best embedding similarity and the number of BM25
candidates on the versioned demo sample. The queries are split in two
halves: the threshold is chosen on the calibration half (best balanced
accuracy) and then measured on the test half, which played no part in the
choice. Writes reports/abstention_calibration.json.

Run: python -m src.search.calibrate_abstention
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.contracts import dedupliquer_par_marche
from src.quality.loader import load_current_only
from src.search.bm25_search import BM25Index
from src.search.embeddings_search import EmbeddingIndex
from src.search.filters import parse_query

DONNEES = "data/demo/decp_demo.parquet"
CACHE = "data/demo/embeddings_demo.npz"
SORTIE = Path("reports/abstention_calibration.json")

# Queries are in French, like the data.
DANS_LE_PERIMETRE = [
    "marchés de cybersécurité", "travaux de voirie et de chaussée",
    "restauration scolaire et cantine", "entretien des espaces verts et tonte",
    "protection des systèmes informatiques", "entretien des routes communales",
    "repas pour les élèves des écoles primaires", "maintenance des parcs municipaux",
    "nettoyage des locaux administratifs", "fourniture de papier et de consommables de bureau",
    "assurance de la flotte automobile", "maintenance des ascenseurs",
    "transport scolaire par autocar", "réfection de la toiture d'un gymnase",
    "achat d'ordinateurs portables", "collecte et traitement des déchets ménagers",
    "éclairage public et candélabres", "location de véhicules utilitaires",
    "mobilier scolaire", "gardiennage et surveillance de bâtiments",
    "formation des agents territoriaux", "assistance juridique et conseil",
    "fourniture de carburant", "construction d'une crèche",
]
HORS_PERIMETRE = [
    "recette de la tarte aux pommes", "résultat du match de football d'hier soir",
    "horoscope du signe du lion", "comment apprendre la guitare rapidement",
    "météo de demain à Brest", "meilleur film de science-fiction de l'année",
    "paroles d'une chanson d'amour", "cours du bitcoin aujourd'hui",
    "pourquoi mon chat miaule la nuit", "idée de cadeau pour un anniversaire",
    "biographie de Napoléon Bonaparte", "comment faire du pain au levain",
    "signification des rêves de serpent", "blague drôle pour un enfant",
    "vacances pas chères en Grèce", "règles du jeu d'échecs",
    "quel âge a la tour Eiffel", "exercice de musculation pour les bras",
    "traduction de bonjour en japonais", "astuces pour mieux dormir",
    "histoire de la mythologie grecque", "programme télé de ce soir",
    "comment tricoter une écharpe", "poème sur l'automne",
]


def mesurer(df: pd.DataFrame, requetes: list[str], dans_perimetre: bool) -> list[dict]:
    bm25 = BM25Index(df)
    index = EmbeddingIndex(df, cache_path=CACHE, cache_read_only=True)
    lignes = []
    for requete in requetes:
        texte = parse_query(requete).texte_libre
        meilleur = float(index.search(texte, top_k=1)["embedding_score"].max())
        lignes.append({
            "requete": requete, "dans_perimetre": dans_perimetre,
            "meilleur_score_embeddings": round(meilleur, 4),
            "n_candidats_bm25": int(len(bm25.search(texte, top_k=200))),
        })
    return lignes


def choisir_seuil(scores: np.ndarray, positifs: np.ndarray) -> tuple[float, float]:
    """Threshold maximising the balanced accuracy (accept if score >= threshold);
    among equal thresholds, the midpoint of the best interval."""
    candidats = np.unique(scores)
    meilleurs, meilleure_ba = [], -1.0
    for s in candidats:
        acc = scores >= s
        ba = (acc[positifs].mean() + (~acc[~positifs]).mean()) / 2
        if ba > meilleure_ba + 1e-12:
            meilleurs, meilleure_ba = [s], ba
        elif abs(ba - meilleure_ba) <= 1e-12:
            meilleurs.append(s)
    haut = max(meilleurs)
    sous = candidats[candidats < haut]
    bas = sous.max() if len(sous) else haut
    return float((bas + haut) / 2), float(meilleure_ba)


def main() -> None:
    df = dedupliquer_par_marche(load_current_only(DONNEES).dropna(subset=["objet"]))
    lignes = mesurer(df, DANS_LE_PERIMETRE, True) + mesurer(df, HORS_PERIMETRE, False)
    table = pd.DataFrame(lignes)
    # Alternate assignment within each group: calibration / test halves.
    table["moitie"] = table.groupby("dans_perimetre").cumcount() % 2
    cal, test = table[table.moitie == 0], table[table.moitie == 1]

    seuil, ba_cal = choisir_seuil(cal.meilleur_score_embeddings.to_numpy(), cal.dans_perimetre.to_numpy())
    acc = test.meilleur_score_embeddings >= seuil
    resultats = {
        "seuil": round(seuil, 4),
        "precision_equilibree_calibration": round(ba_cal, 3),
        "test": {
            "acceptes_dans_perimetre": f"{int(acc[test.dans_perimetre].sum())}/{int(test.dans_perimetre.sum())}",
            "refuses_hors_perimetre": f"{int((~acc[~test.dans_perimetre]).sum())}/{int((~test.dans_perimetre).sum())}",
        },
        "hors_perimetre_avec_candidat_bm25": int((table[~table.dans_perimetre].n_candidats_bm25 > 0).sum()),
        "requetes": lignes,
    }
    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in resultats.items() if k != "requetes"})
    print(table.groupby("dans_perimetre").meilleur_score_embeddings.describe())


if __name__ == "__main__":
    main()
