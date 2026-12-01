"""
Hyperparameter search with an increased budget for Random Forest
(`offresRecues`) — answer to the lead noted in docs/decisions.md /
docs/limitations.md ("increase the search budget: more iterations, the full
dataset rather than a 50,000 subsample").

Context: the initial search (15 iterations, 50,000 subsample, internal cv=3)
gave a counter-intuitive result — the selected model stayed worse than the
default configuration, even with a scorer fixed to real space. Left open at
the time: too limited a budget, or already good default parameters? This
script settles it with a much larger budget, on a real test set held out of
the search (RandomizedSearchCV retrains its best model on everything it is
given — giving it the full test set would have biased the comparison in its
favour).

Run (default budget, see the constants below to adjust):
    python -m src.prediction.run_hyperparameter_search

Default parameters: n_iter=60 (x4 vs the initial 15), 200,000 subsample (x4
vs 50,000) — not the full dataset (656,023 valid rows): with up to 300 trees
and 60 x 3 = 180 forest trainings in total, the expected order of magnitude
on this machine (12 cores) is tens of minutes to a few hours — an accepted
budget/time trade-off rather than a hidden choice. TAILLE_ECHANTILLON can be
raised up to the full dataset size if time allows.
"""

from __future__ import annotations

import time

from src.prediction.features import construire_matrice_features
from src.prediction.models import (
    SCORER_ESPACE_REEL,
    evaluer_predictions,
    rechercher_hyperparametres,
    separer_train_test,
)
from src.quality.loader import load_current_only

COLONNES = [
    "uid", "offresRecues", "montant", "dureeMois", "codeCPV",
    "procedure", "nature", "acheteur_region_nom", "donneesActuelles",
]

TAILLE_ECHANTILLON = 200_000
N_ITER = 60


def main():
    print("Loading the data...")
    df = load_current_only("data/raw/decp.parquet", columns=COLONNES)

    print("Building the features...")
    X, y, _feature_cols = construire_matrice_features(df)
    print(f"Usable dataset: {len(X):,} rows")

    taille = min(TAILLE_ECHANTILLON, len(X))
    idx_echantillon = X.sample(n=taille, random_state=42).index
    X_sample, y_sample = X.loc[idx_echantillon], y.loc[idx_echantillon]
    print(f"Subsample used: {len(X_sample):,} rows")

    # Test set held out BEFORE the search — RandomizedSearchCV
    # (refit=True by default) retrains its best model on everything
    # it is given. Passing it this test set would have biased
    # the final comparison in favour of the "optimised" model (evaluated on
    # data it would already have seen during training).
    X_train, X_test, y_train, y_test = separer_train_test(X_sample, y_sample)
    print(f"Train: {len(X_train):,} — Test (held out of the search): {len(X_test):,}\n")

    print("=" * 60)
    print(f"Hyperparameter search — n_iter={N_ITER} (budget x4 vs the initial 15)")
    print("=" * 60)
    t0 = time.perf_counter()
    resultat_recherche = rechercher_hyperparametres(X_train, y_train, n_iter=N_ITER, scoring=SCORER_ESPACE_REEL)
    duree = time.perf_counter() - t0
    print(f"Done in {duree:.1f}s ({duree / 60:.1f} min)")
    print(f"Best parameters: {resultat_recherche['meilleurs_parametres']}")
    print(f"Best internal cross-validation score (real-space R²): {resultat_recherche['meilleur_score_cv']}")

    print("\n" + "=" * 60)
    print("Final comparison on the held-out test set")
    print("=" * 60)

    from sklearn.ensemble import RandomForestRegressor

    from src.prediction.models import RANDOM_STATE

    modele_defaut = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1)
    modele_defaut.fit(X_train, y_train)
    metriques_defaut = evaluer_predictions(y_test.values, modele_defaut.predict(X_test))
    print(f"Default Random Forest    — real R²: {metriques_defaut['r2_reel']}")

    modele_optimise = resultat_recherche["modele"]
    metriques_optimise = evaluer_predictions(y_test.values, modele_optimise.predict(X_test))
    print(f"Optimised Random Forest  — real R²: {metriques_optimise['r2_reel']} (budget x4, n_iter={N_ITER})")

    print("\nTo document in docs/limitations.md once this result is obtained:")
    if metriques_optimise["r2_reel"] > metriques_defaut["r2_reel"]:
        print("- the optimised model BEATS the default: the initial budget (15 iter, 50,000")
        print("  rows) was indeed the limiting factor, not the default parameters.")
    else:
        print("- the optimised model stays worse (or equal) despite a x4 budget: this")
        print("  strengthens the hypothesis that the default configuration was already a")
        print("  good configuration for this problem, rather than a search budget")
        print("  that was too small.")


if __name__ == "__main__":
    main()
