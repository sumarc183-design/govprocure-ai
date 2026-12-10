"""
Explanation of the Isolation Forest alerts, in plain words.

For each alert, every feature is set back to the median of the analysed
contracts, one at a time, and the anomaly score is computed again. The feature
whose reset makes the contract look most normal is its main reason. This is a
measure on the fitted model, not a separate rule, so the reason given is the
one the model reacts to. The sentence then describes that feature against the
contracts of the same CPV division.

Notes are added when the input deserves caution: a missing duration filled
with the median, a negative, zero or implausible amount (above EUR 1bn, as in
the quality audit), or a CPV division too small for a reliable median.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.anomaly.features import MIN_MARCHES_PAR_GROUPE
from src.quality.audit import MONTANT_MAX_PLAUSIBLE

# Short names of the 45 divisions of the Common Procurement Vocabulary (CPV 2008).
DIVISIONS_CPV = {
    "03": "agricultural and farming products", "09": "fuel and energy",
    "14": "mining and basic metals", "15": "food and beverages",
    "16": "agricultural machinery", "18": "clothing and footwear",
    "19": "leather, textiles, plastic and rubber", "22": "printed matter",
    "24": "chemical products", "30": "office and computing equipment",
    "31": "electrical equipment and lighting", "32": "telecommunication equipment",
    "33": "medical equipment and pharmaceuticals", "34": "transport equipment",
    "35": "security and defence equipment", "37": "sport goods, games and art materials",
    "38": "laboratory and precision equipment", "39": "furniture and cleaning products",
    "41": "water", "42": "industrial machinery", "43": "mining and construction machinery",
    "44": "construction materials", "45": "construction work",
    "48": "software packages", "50": "repair and maintenance",
    "51": "installation services", "55": "hotel and catering",
    "60": "transport services", "63": "transport support and travel agencies",
    "64": "postal and telecommunication services", "65": "public utilities",
    "66": "financial and insurance services", "70": "real estate services",
    "71": "architecture and engineering", "72": "IT services",
    "73": "research and development", "75": "administration services",
    "76": "oil and gas services", "77": "agricultural and forestry services",
    "79": "business services", "80": "education and training",
    "85": "health and social work", "90": "sewage, waste and cleaning",
    "92": "recreational and cultural services", "98": "other community services",
}

LIBELLES = {
    "montant": "amount", "dureeMois": "duration",
    "montant_ratio_mediane_cpv": "amount against its division",
    "duree_ratio_mediane_cpv": "duration against its division",
}


@dataclass
class Explication:
    feature: str  # main reason, one of the model features
    reason: str
    notes: list[str]


def nom_division(code) -> str:
    code = "" if pd.isna(code) else str(code)
    return f"{code} {DIVISIONS_CPV[code]}" if code in DIVISIONS_CPV else f"{code or 'unknown'}"


def contributions(model, X: pd.DataFrame, lignes: pd.Index) -> pd.DataFrame:
    """Gain of normality score when each feature of each row is set to the
    median of X (in the scaled space the model was fitted on)."""
    base = model.score_samples(X.loc[lignes])
    medianes = X.median()
    gains = {}
    for col in X.columns:
        modifie = X.loc[lignes].copy()
        modifie[col] = medianes[col]
        gains[col] = model.score_samples(modifie) - base
    return pd.DataFrame(gains, index=lignes)


def _fois(ratio: float) -> str:
    if ratio >= 1:
        return f"{ratio:,.0f}×" if ratio >= 10 else f"{ratio:.1f}×"
    return f"1/{1 / ratio:,.0f}" if ratio > 0 else "0×"


def _euros(x: float) -> str:
    signe, x = ("-" if x < 0 else ""), abs(x)
    for seuil, unite in ((1e9, "bn"), (1e6, "M"), (1e3, "k")):
        if round(x / seuil * 10) >= 10:  # 999,960 is shown as €1.0M, not €1,000.0k
            return f"{signe}€{x / seuil:,.1f}{unite}"
    return f"{signe}€{x:,.0f}"


def phrase(feature: str, ligne: pd.Series, medianes: pd.Series) -> str:
    """Plain-word description of a feature of one contract."""
    division = f"division {nom_division(ligne['cpv_division'])} ({int(ligne['cpv_groupe_taille']):,} contracts)"
    if feature in ("montant", "montant_ratio_mediane_cpv"):
        ratio = ligne["montant_ratio_mediane_cpv"]
        texte = f"Amount {_euros(ligne['montant_brut'])}"
        if pd.notna(ratio) and ratio > 0:
            texte += f", {_fois(ratio)} the median of {division}"
        if feature == "montant":
            texte += f"; median of all analysed contracts {_euros(medianes['montant'])}"
        return texte
    duree = ligne["duree_brute"]
    if pd.isna(duree):
        return "Duration missing"
    ratio = ligne["duree_ratio_mediane_cpv"]
    texte = f"Duration {duree:,.0f} months"
    if pd.notna(ratio) and ratio > 0:
        texte += f", {_fois(ratio)} the median of {division}"
    if feature == "dureeMois":
        texte += f"; median of all analysed contracts {medianes['dureeMois']:,.0f} months"
    return texte


def remarques(ligne: pd.Series) -> list[str]:
    notes = []
    if pd.isna(ligne["duree_brute"]):
        notes.append("duration missing, filled with the median")
    if ligne["montant_brut"] < 0:
        notes.append("negative amount: probably an entry error")
    elif ligne["montant_brut"] == 0:
        notes.append("zero amount: probably an entry error")
    elif ligne["montant_brut"] > MONTANT_MAX_PLAUSIBLE:
        notes.append("above €1bn, an amount the quality audit already treats as suspicious")
    if ligne["cpv_groupe_taille"] < MIN_MARCHES_PAR_GROUPE:
        notes.append(f"fewer than {MIN_MARCHES_PAR_GROUPE} contracts in its division: "
                     "the median is not reliable")
    return notes


def expliquer(df: pd.DataFrame, X: pd.DataFrame, model, lignes: pd.Index,
              brut: pd.DataFrame) -> dict:
    """Explanation of each row of `lignes`.

    `df` is the result of the detection (with the group columns), `X` the
    scaled matrix the model was fitted on, `brut` the analysed contracts
    before imputation, indexed like `df`.
    """
    gains = contributions(model, X, lignes)
    medianes = brut[["montant", "dureeMois"]].median()
    out = {}
    for i in lignes:
        ligne = df.loc[i].copy()
        ligne["montant_brut"], ligne["duree_brute"] = brut.at[i, "montant"], brut.at[i, "dureeMois"]
        feature = str(gains.loc[i].idxmax())
        out[i] = Explication(feature, phrase(feature, ligne, medianes), remarques(ligne))
    return out


def tableau(explications: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "Main reason": [e.reason for e in explications.values()],
        "Notes": ["; ".join(e.notes) for e in explications.values()],
    }, index=list(explications))


def part_par_raison(explications: dict) -> dict[str, float]:
    """Share of alerts per main reason, to check the explanations are not all alike."""
    if not explications:
        return {}
    valeurs = pd.Series([LIBELLES[e.feature] for e in explications.values()])
    return {k: round(float(v), 3) for k, v in valeurs.value_counts(normalize=True).items()}

