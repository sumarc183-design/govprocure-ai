"""
Training and comparison of models to predict `offresRecues`.

Three models compared, from simplest to most complex (same principle as the
Isolation Forest / LOF comparison in block 2: compare rather than pick a
single model blindly):
- Naive baseline: always predicts the median. Used to check that the next
  models really bring something — a model that does not beat this baseline
  is worthless.
- Ridge (regularised linear regression): simple, fast, interpretable
  (directly readable coefficients).
- Random Forest: captures non-linear relationships, gives feature
  importances.

Metrics: R² (explained variance), RMSE and MAE, computed in log space (the
training space) AND converted back to real space (number of bids) through
expm1, to stay interpretable for the business ("the model is off by X bids
on average", not just "by X in log").
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split

RANDOM_STATE = 42


def separer_train_test(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    """Train/test split.

    No co-contracting leakage risk here: X and y come from
    `construire_matrice_features`, which already deduplicates by contract
    upstream (one `uid` per row) — the same contract therefore cannot end up
    both in train and in test.
    """
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def evaluer_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Computes the metrics in log space (training) and in real space (expm1,
    number of bids) to stay interpretable for the business.

    Clip at 0 after expm1: the model can predict a slightly negative log
    value (noise), which would give a bid count < 0 after conversion — a
    business nonsense, fixed with a floor at 0.

    Made public (`_` prefix removed) when run_hyperparameter_search.py needed
    it to evaluate a model on a held-out test set — same principle as
    `retirer_accents()` in the search/prediction blocks: a function used in a
    single module at first, turned into a shared API as soon as a second
    module needs it, rather than duplicated.
    """
    y_true_reel = np.expm1(y_true_log)
    y_pred_reel = np.clip(np.expm1(y_pred_log), 0, None)

    return {
        "r2_log": round(r2_score(y_true_log, y_pred_log), 3),
        "rmse_log": round(np.sqrt(mean_squared_error(y_true_log, y_pred_log)), 3),
        "r2_reel": round(r2_score(y_true_reel, y_pred_reel), 3),
        "rmse_reel": round(np.sqrt(mean_squared_error(y_true_reel, y_pred_reel)), 2),
        "mae_reel": round(mean_absolute_error(y_true_reel, y_pred_reel), 2),
    }


def entrainer_et_comparer(X: pd.DataFrame, y: pd.Series) -> dict:
    """Trains the baseline, Ridge and Random Forest, and returns their metrics
    compared on the same test set.
    """
    X_train, X_test, y_train, y_test = separer_train_test(X, y)

    resultats = {}

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    resultats["baseline_mediane"] = evaluer_predictions(y_test.values, baseline.predict(X_test))

    ridge = Ridge(random_state=RANDOM_STATE)
    ridge.fit(X_train, y_train)
    resultats["ridge"] = evaluer_predictions(y_test.values, ridge.predict(X_test))

    rf = RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    resultats["random_forest"] = evaluer_predictions(y_test.values, rf.predict(X_test))

    resultats["_rf_feature_importance"] = pd.Series(
        rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    return resultats


def validation_croisee(X: pd.DataFrame, y: pd.Series, modele, n_splits: int = 5) -> dict:
    """K-fold cross-validation for a given model (not a single train/test
    split).

    Why: the result of a single train/test split (see entrainer_et_comparer)
    could be luck or bad luck depending on which contracts land in the test
    set — same principle as the stability check already done for anomaly
    detection in block 2 (several draws rather than one).

    Returns the mean metrics and the standard deviation over the n_splits
    folds, in real space (interpretable for the business), plus the per-fold
    detail.
    """
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    resultats_par_pli = []
    for train_idx, test_idx in kfold.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        modele.fit(X_train, y_train)
        pred = modele.predict(X_test)
        resultats_par_pli.append(evaluer_predictions(y_test.values, pred))

    r2_reel_list = [r["r2_reel"] for r in resultats_par_pli]
    mae_reel_list = [r["mae_reel"] for r in resultats_par_pli]

    return {
        "n_splits": n_splits,
        "r2_reel_moyen": round(float(np.mean(r2_reel_list)), 3),
        "r2_reel_ecart_type": round(float(np.std(r2_reel_list)), 3),
        "mae_reel_moyen": round(float(np.mean(mae_reel_list)), 2),
        "mae_reel_ecart_type": round(float(np.std(mae_reel_list)), 2),
        "detail_par_pli": resultats_par_pli,
    }


def _r2_espace_reel(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """R² computed in real space (number of bids) rather than in log space.

    To be used as the scoring function of the hyperparameter search (through
    make_scorer), after finding that optimising R² in log space can select a
    model that is worse in real space — see docs/decisions.md, section
    "Hyperparameter search: optimising in log space can degrade the real
    result".
    """
    y_true_reel = np.expm1(y_true_log)
    y_pred_reel = np.clip(np.expm1(y_pred_log), 0, None)
    return r2_score(y_true_reel, y_pred_reel)


SCORER_ESPACE_REEL = make_scorer(_r2_espace_reel, greater_is_better=True)


def rechercher_hyperparametres(
    X: pd.DataFrame, y: pd.Series, n_iter: int = 15, scoring=SCORER_ESPACE_REEL
) -> dict:
    """Hyperparameter search for Random Forest through RandomizedSearchCV.

    RandomizedSearchCV rather than an exhaustive GridSearchCV: with 4
    hyperparameters to explore, a full grid would be time-consuming; a random
    draw of n_iter combinations is a good exploration/compute-time trade-off,
    consistent with the time constraint already met elsewhere in this
    project (e.g. the sample size of the search block).

    scoring: SCORER_ESPACE_REEL by default (not the standard scikit-learn R²,
    which scores in log space). Changed after finding that optimising R² in
    log space can select a model that is worse in real space (see
    docs/decisions.md) — fixed here by scoring directly in the space that
    matters for business use.
    """
    parametres = {
        "n_estimators": [50, 100, 200, 300],
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", "log2", 0.5],
    }

    recherche = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=parametres,
        n_iter=n_iter,
        cv=3,
        scoring=scoring,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    recherche.fit(X, y)

    return {
        "meilleurs_parametres": recherche.best_params_,
        "meilleur_score_cv": round(recherche.best_score_, 3),
        "modele": recherche.best_estimator_,
    }
