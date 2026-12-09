"""
Single-bid risk: which competitive tenders are likely to attract only one bid?

A tender that receives a single bid had no real competition; the share of such
contracts is a common indicator of risk in public procurement. This module
ranks contracts by that risk using only what the buyer knows before the bids
arrive: procedure, type of purchase, amount, duration, price form, clauses,
region and kind of buyer, and the buyer's single-bid rate in earlier years.
The awarded amount stands in for the estimated amount, which is not published.

Scope: current contracts notified in 2021-2025 (2020 only feeds the buyer history), awarded through a competitive
procedure (contracts awarded without publicity or competition get one bid by
design), with a filled bid count of at least 1.

Protocol, like the Medicare benchmark of FraudScope: the candidates are
compared on 2024 after training on 2021-2023, and the best one by AUC is
selected. The final test (--final) trains it on 2021-2024 and scores 2025
once, against two simple rules. Confidence intervals resample buyers, since
contracts of one buyer are not independent.

Run: python -m src.prediction.single_bid [--final]   (needs data/raw/decp.parquet)
Writes reports/single_bid.json.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.anomaly.features import add_cpv_division
from src.common.contracts import dedupliquer_par_marche
from src.common.text_normalization import normaliser_texte_categorie
from src.prediction.run_validation import empreinte_fichier
from src.quality.loader import CORE_COLUMNS, load_current_only

CHEMIN_DONNEES = "data/raw/decp.parquet"
SORTIE = Path("reports/single_bid.json")
SEED = 42

# Columns outside CORE_COLUMNS, published with each contract and fixed before the bids.
COLONNES_EN_PLUS = ["techniques", "formePrix", "ccag", "acheteur_categorie",
                    "considerationsSociales", "considerationsEnvironnementales",
                    "marcheInnovant", "attributionAvance"]
PROCEDURES_SANS_CONCURRENCE = {
    "marche passe sans publicite ni mise en concurrence prealable",
    "marche negocie sans publicite ni mise en concurrence prealable",
}
CATEGORIES = ["procedure_normalisee", "nature_normalisee", "cpv_division", "acheteur_region_nom",
              "acheteur_categorie", "techniques", "formePrix", "ccag", "considerationsSociales",
              "considerationsEnvironnementales", "marcheInnovant", "attributionAvance"]
NUMERIQUES = ["log_montant", "dureeMois", "taux_acheteur", "log_historique_acheteur"]
LISSAGE = 10  # pseudo-contracts at the earlier global rate, for buyers with little history

PREMIERE_ANNEE = 2020  # only used as buyer history
DEVELOPPEMENT = {"train": (2021, 2023), "validation": 2024}
FINAL = {"train": (2021, 2024), "test": 2025}
PARTS = (0.05, 0.10, 0.20)


def charger(chemin: str = CHEMIN_DONNEES) -> pd.DataFrame:
    """Competitive contracts with a filled bid count, one row per contract.

    The row of each contract is the one `load_contracts` keeps (rule applied on
    CORE_COLUMNS only), with the extra columns of that same row.
    """
    brut = load_current_only(chemin, CORE_COLUMNS + COLONNES_EN_PLUS)
    df = brut.loc[dedupliquer_par_marche(brut[CORE_COLUMNS]).index]
    df = df.assign(annee=df["dateNotification"].dt.year,
                   procedure_normalisee=df["procedure"].map(normaliser_texte_categorie),
                   nature_normalisee=df["nature"].map(normaliser_texte_categorie))
    df = df[df["annee"].between(2020, FINAL["test"]) & (df["offresRecues"] >= 1)
            & df["procedure_normalisee"].notna()
            & ~df["procedure_normalisee"].isin(PROCEDURES_SANS_CONCURRENCE)]
    df = add_cpv_division(df.copy())
    df["un_seul"] = (df["offresRecues"] == 1).astype(int)
    df["log_montant"] = np.log1p(df["montant"].clip(lower=0))
    df["dureeMois"] = df["dureeMois"].where(df["dureeMois"].between(0, 240))
    for col in CATEGORIES:
        df[col] = df[col].astype("string").fillna("inconnu")
    df = ajouter_historique_acheteur(df)
    return df[df["annee"] > PREMIERE_ANNEE].reset_index(drop=True)


def ajouter_historique_acheteur(df: pd.DataFrame) -> pd.DataFrame:
    """Buyer's single-bid rate over the years before the contract's year.

    Smoothed towards the global rate of those same earlier years, so a buyer
    with no history gets that rate. Nothing from the contract's own year or
    later is used.
    """
    par_an = df.groupby(["acheteur_id", "annee"])["un_seul"].agg(["sum", "size"]).reset_index()
    global_an = df.groupby("annee")["un_seul"].agg(["sum", "size"])
    lignes = []
    for annee in sorted(df["annee"].unique()):
        avant = par_an[par_an["annee"] < annee].groupby("acheteur_id")[["sum", "size"]].sum()
        g = global_an[global_an.index < annee]
        prior = g["sum"].sum() / g["size"].sum() if len(g) else np.nan
        avant["taux_acheteur"] = (avant["sum"] + LISSAGE * prior) / (avant["size"] + LISSAGE)
        avant["historique"] = avant["size"]
        avant["annee"], avant["prior"] = annee, prior
        lignes.append(avant.reset_index())
    hist = pd.concat(lignes, ignore_index=True)
    df = df.merge(hist[["acheteur_id", "annee", "taux_acheteur", "historique"]],
                  on=["acheteur_id", "annee"], how="left")
    prior_an = {int(t["annee"].iloc[0]): t["prior"].iloc[0] for t in lignes if len(t)}
    sans = df["taux_acheteur"].isna()
    # the first year has no earlier year: its rows keep NaN and only serve as history
    df.loc[sans, "taux_acheteur"] = df.loc[sans, "annee"].map(prior_an)
    df["historique"] = df["historique"].fillna(0)
    df["log_historique_acheteur"] = np.log1p(df["historique"])
    return df


def regle_procedure_cpv(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Simple rule 1: single-bid rate of the procedure and CPV division in training."""
    prior = train["un_seul"].mean()
    taux = train.groupby(["procedure_normalisee", "cpv_division"])["un_seul"].agg(["sum", "size"])
    taux = (taux["sum"] + LISSAGE * prior) / (taux["size"] + LISSAGE)
    cle = pd.MultiIndex.from_frame(test[["procedure_normalisee", "cpv_division"]])
    return taux.reindex(cle).fillna(prior).to_numpy()


def regle_acheteur(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Simple rule 2: the buyer's single-bid rate in earlier years."""
    return test["taux_acheteur"].to_numpy()


def candidats() -> dict:
    def logistique():
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORIES),
            ("num", Pipeline([("imp", _Imputer()), ("sc", StandardScaler())]), NUMERIQUES)])
        return Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=2000, C=1.0))])

    def boosting(**kw):
        return _Boosting(**kw)

    return {
        "logistic_regression": logistique,
        "gradient_boosting": lambda: boosting(),
        "gradient_boosting_large": lambda: boosting(max_leaf_nodes=63, learning_rate=0.05,
                                                    max_iter=600, l2_regularization=1.0),
    }


class _Imputer(sklearn.base.BaseEstimator, sklearn.base.TransformerMixin):
    """Median imputation learnt on the training rows."""

    def fit(self, X, y=None):
        self.medianes_ = np.nanmedian(np.asarray(X, dtype=float), axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        trous = np.isnan(X)
        X[trous] = np.take(self.medianes_, np.nonzero(trous)[1])
        return X


class _Boosting:
    """Histogram gradient boosting on native categories (codes learnt on training)."""

    def __init__(self, **kw):
        self.kw = kw

    def _matrice(self, df):
        X = df[CATEGORIES + NUMERIQUES].copy()
        for col in CATEGORIES:
            X[col] = pd.Categorical(X[col], categories=self.categories_[col])
        return X

    def fit(self, df, y):
        self.categories_ = {c: sorted(df[c].unique()) for c in CATEGORIES}
        self.m = HistGradientBoostingClassifier(categorical_features="from_dtype",
                                                random_state=SEED, early_stopping=False, **self.kw)
        self.m.fit(self._matrice(df), y)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(self._matrice(df))


def capture(y: np.ndarray, score: np.ndarray, part: float) -> dict:
    """Share of single-bid contracts among the top `part` of scores, ties pro rata."""
    k = int(round(part * len(y)))
    ordre = np.sort(score)[::-1]
    seuil = ordre[k - 1]
    dessus = score > seuil
    egaux = score == seuil
    poids = (k - dessus.sum()) / egaux.sum()
    trouves = y[dessus].sum() + poids * y[egaux].sum()
    return {"share_reviewed": part, "contracts_reviewed": k,
            "single_bid_found": round(float(trouves / y.sum()), 3),
            "precision": round(float(trouves / k), 3)}


def auc_bootstrap(y, scores: dict, groupes, n: int = 300) -> tuple[dict, dict]:
    """AUC per score, with 95% intervals that resample buyers (with replacement)."""
    codes, inverse = np.unique(groupes, return_inverse=True)
    rng = np.random.default_rng(SEED)
    tirages: dict[str, list[float]] = {nom: [] for nom in scores}
    for _ in range(n):
        poids = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))[inverse]
        if poids[y == 1].sum() == 0 or poids[y == 0].sum() == 0:
            continue
        for nom, s in scores.items():
            tirages[nom].append(roc_auc_score(y, s, sample_weight=poids))
    return {nom: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
            for nom, v in tirages.items()}, tirages


def evaluer(train: pd.DataFrame, test: pd.DataFrame, modeles: dict, bootstrap: bool) -> dict[str, Any]:
    y = test["un_seul"].to_numpy()
    scores = {"rule_procedure_cpv": regle_procedure_cpv(train, test),
              "rule_buyer_history": regle_acheteur(train, test)}
    for nom, fabrique in modeles.items():
        m = fabrique().fit(train, train["un_seul"].to_numpy())
        scores[nom] = m.predict_proba(test)[:, 1]
        print(f"  {nom}: AUC {roc_auc_score(y, scores[nom]):.3f}", flush=True)
    resultats: dict[str, Any] = {nom: {"auc": round(float(roc_auc_score(y, s)), 3),
                       "average_precision": round(float(average_precision_score(y, s)), 3),
                       "capture": [capture(y, s, p) for p in PARTS]}
                 for nom, s in scores.items()}
    if bootstrap:
        groupes = test["acheteur_id"].fillna("sans_id").to_numpy()
        intervalles, tirages = auc_bootstrap(y, scores, groupes)
        for nom, iv in intervalles.items():
            resultats[nom]["auc_95"] = iv
        modele = next(iter(modeles))
        regle = max(("rule_procedure_cpv", "rule_buyer_history"), key=lambda r: resultats[r]["auc"])
        ecarts = np.array(tirages[modele]) - np.array(tirages[regle])
        resultats["gain_over_best_rule"] = {
            "rule": regle, "value": round(resultats[modele]["auc"] - resultats[regle]["auc"], 3),
            "95": [round(float(np.percentile(ecarts, 2.5)), 3),
                   round(float(np.percentile(ecarts, 97.5)), 3)]}
    return resultats


def periode(df, annees):
    return df[df["annee"].between(*annees)] if isinstance(annees, tuple) else df[df["annee"] == annees]


def resume(df: pd.DataFrame, annees) -> dict:
    d = periode(df, annees)
    return {"contracts": int(len(d)), "single_bid": int(d["un_seul"].sum()),
            "single_bid_rate": round(float(d["un_seul"].mean()), 3),
            "buyers": int(d["acheteur_id"].nunique())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true", help="score 2025 once with the selected model")
    args = parser.parse_args()

    df = charger()
    rapport = json.loads(SORTIE.read_text(encoding="utf-8")) if args.final else {}
    if not args.final:
        train = periode(df, DEVELOPPEMENT["train"])
        val = periode(df, DEVELOPPEMENT["validation"])
        print(f"Development: train {len(train):,}, validation {len(val):,}", flush=True)
        res = evaluer(train, val, candidats(), bootstrap=False)
        choisi = max(candidats(), key=lambda n: res[n]["auc"])
        rapport = {
            "data": {"sha256": empreinte_fichier(CHEMIN_DONNEES)},
            "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
            "scope": "current contracts, competitive procedures, bid count filled, notified 2021-2025; 2020 only as buyer history",
            "features": CATEGORIES + NUMERIQUES,
            "development": {"train": resume(df, DEVELOPPEMENT["train"]),
                            "validation": resume(df, DEVELOPPEMENT["validation"]),
                            "results": res, "selected": choisi},
        }
    else:
        if rapport["data"]["sha256"] != empreinte_fichier(CHEMIN_DONNEES):
            raise SystemExit("The data file changed since the development run.")
        choisi = rapport["development"]["selected"]
        train, test = periode(df, FINAL["train"]), periode(df, FINAL["test"])
        print(f"Final: train {len(train):,}, test {len(test):,}, model {choisi}", flush=True)
        rapport["final_test"] = {"train": resume(df, FINAL["train"]), "test": resume(df, FINAL["test"]),
                                 "results": evaluer(train, test, {choisi: candidats()[choisi]},
                                                    bootstrap=True)}
    SORTIE.write_text(json.dumps(rapport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rapport.items() if k in ("development", "final_test")},
                     indent=1)[:3000])


if __name__ == "__main__":
    main()
