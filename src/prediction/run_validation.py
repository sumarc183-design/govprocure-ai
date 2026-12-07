"""
Runs the out-of-sample validation of the prediction (random, temporal,
by-buyer, and later contracts of new buyers) and writes the results to reports/prediction_validation.json.

Run: python -m src.prediction.run_validation   (needs data/raw/decp.parquet)
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import sklearn

from src.common.text_normalization import normaliser_texte_categorie
from src.prediction.features import preparer_table_prediction
from src.prediction.validation import (
    couverture_cible,
    decoupage_aleatoire,
    decoupage_par_acheteur,
    decoupage_temporel,
    decoupage_temporel_nouveaux_acheteurs,
    erreurs_par_segment,
    evaluer_scenario,
)
from src.quality.loader import load_contracts

CHEMIN_DONNEES = "data/raw/decp.parquet"
SORTIE = Path("reports/prediction_validation.json")
COLONNES = [
    "uid", "offresRecues", "montant", "dureeMois", "codeCPV", "procedure", "nature",
    "acheteur_region_nom", "acheteur_id", "dateNotification",
]
TAILLE_ECHANTILLON = 200_000  # same size as the historical hyperparameter search


def empreinte_fichier(chemin: str) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main() -> None:
    df = load_contracts(CHEMIN_DONNEES, columns=COLONNES)
    marches = df.copy()
    marches["procedure_normalisee"] = marches["procedure"].apply(normaliser_texte_categorie)

    table = preparer_table_prediction(df)
    echantillon = table.sample(n=min(TAILLE_ECHANTILLON, len(table)), random_state=42)
    print(f"Usable contracts: {len(table):,} — sample: {len(echantillon):,}")

    resultats: dict = {
        "donnees": {
            "sha256": empreinte_fichier(CHEMIN_DONNEES),
            "marches_courants": int(len(marches)),
            "marches_avec_cible_valide": int(len(table)),
            "echantillon": int(len(echantillon)),
        },
        "environnement": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "couverture_cible_par_procedure": couverture_cible(marches),
        "scenarios": {},
    }

    train, test = decoupage_aleatoire(echantillon)
    scenarios: dict[str, tuple] = {"aleatoire": (train, test, {})}
    train, test, seuil = decoupage_temporel(echantillon)
    scenarios["temporel"] = (train, test, {"date_seuil": str(seuil.date())})
    train, test = decoupage_par_acheteur(echantillon)
    scenarios["nouveaux_acheteurs"] = (train, test, {})
    train, test, seuil = decoupage_temporel_nouveaux_acheteurs(echantillon)
    scenarios["temporel_nouveaux_acheteurs"] = (train, test, {"date_seuil": str(seuil.date())})

    for nom, (train, test, extra) in scenarios.items():
        metriques, predictions = evaluer_scenario(train, test)
        resultats["scenarios"][nom] = {
            "n_train": int(len(train)), "n_test": int(len(test)), **extra,
            "metriques": metriques,
            "erreurs_rf_par_procedure": erreurs_par_segment(
                test, predictions["random_forest"], "procedure_normalisee"
            ),
        }
        rf = metriques["random_forest"]
        print(f"{nom:<20} train {len(train):>7,} test {len(test):>7,} "
              f"RF R² {rf['r2_reel']:.3f} MAE {rf['mae_reel']:.2f}")

    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Written: {SORTIE}")


if __name__ == "__main__":
    main()
