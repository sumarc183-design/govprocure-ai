"""
Extraction of strict filters (region, amount) from a natural-language query.

Limitation accepted from the start (MVP): this is a simple rule-based
extraction (known-region matching + regular expressions for amounts), NOT a
full natural-language understanding system. A truly robust extraction would
need a trained NER (Named Entity Recognition) model or a dedicated LLM — out
of reasonable scope for this project. Documented as a limitation in
docs/limitations.md.

The queries are in French, like the data: the region names, amount patterns
and linking words below therefore stay in French.

The text left after filter extraction is used as the free-text search query
for BM25 and the embeddings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Regions actually present in the DECP dataset (see acheteur_region_nom).
# Sorted by decreasing length to match the most specific names first
# (so that a short name does not wrongly match inside a longer one).
REGIONS_CONNUES = sorted([
    "Auvergne-Rhône-Alpes", "Bourgogne-Franche-Comté", "Bretagne",
    "Centre-Val de Loire", "Corse", "Grand Est", "Guadeloupe", "Guyane",
    "Hauts-de-France", "La Réunion", "Martinique", "Mayotte", "Normandie",
    "Nouvelle-Aquitaine", "Nouvelle-Calédonie", "Occitanie",
    "Pays de la Loire", "Polynésie française", "Provence-Alpes-Côte d'Azur",
    "Saint-Barthélemy", "Saint-Martin", "Saint-Pierre-et-Miquelon",
    "Wallis-et-Futuna", "Île-de-France",
], key=len, reverse=True)

# Threshold used to interpret a qualitative expression ("montant élevé", high amount)
# since no precise threshold can be derived from natural language.
# Deliberately arbitrary choice: 90th percentile computed on the filtered dataset
# at search time (see engine.py), not a fixed value here.
MONTANT_ELEVE_PERCENTILE = 0.90


@dataclass
class ParsedQuery:
    region: str | None
    montant_min: float | None
    montant_eleve_qualitatif: bool
    texte_libre: str


def extract_region(query: str) -> tuple[str | None, str]:
    """Looks for a known region in the query (case-insensitive).

    Returns (region found or None, query stripped of that mention).
    """
    query_lower = query.lower()
    for region in REGIONS_CONNUES:
        if region.lower() in query_lower:
            # Remove the mention from the query (case-insensitive)
            pattern = re.compile(re.escape(region), re.IGNORECASE)
            remaining = pattern.sub("", query)
            return region, remaining
    return None, query


def extract_montant_filter(query: str) -> tuple[float | None, bool, str]:
    """Looks for an explicit or qualitative amount constraint.

    Returns (explicit montant_min or None, montant_eleve_qualitatif,
    cleaned query).

    Handles two cases (French queries):
    - explicit: "montant supérieur à 100000 euros", "plus de 50000€"
    - qualitative: "montant élevé" (no precise value) -> flag to be
      interpreted by the caller through a percentile of the filtered dataset.
    """
    # Explicit case: a number followed or preceded by amount cues
    pattern_explicite = re.compile(
        r"(?:sup[ée]rieur[e]?\s+[àa]|plus\s+de)\s+([\d\s]+(?:[.,]\d+)?)\s*(?:€|euros?)?",
        re.IGNORECASE,
    )
    match = pattern_explicite.search(query)
    if match:
        valeur_str = match.group(1).replace(" ", "").replace(",", ".")
        try:
            valeur = float(valeur_str)
            remaining = pattern_explicite.sub("", query)
            return valeur, False, remaining
        except ValueError:
            pass

    # Qualitative case: "montant élevé" / "gros montant" with no precise value
    pattern_qualitatif = re.compile(
        r"montants?\s+[ée]lev[ée]s?|gros\s+montants?", re.IGNORECASE
    )
    if pattern_qualitatif.search(query):
        remaining = pattern_qualitatif.sub("", query)
        return None, True, remaining

    return None, False, query


# Linking words that may be left "orphaned" after extracting a
# region or an amount (e.g. "en Île-de-France" -> "en" is left alone once
# "Île-de-France" is removed). Cleaned at the end of parsing so as not to
# pollute the free-text query passed to BM25/embeddings.
MOTS_LIAISON_ORPHELINS = {"en", "de", "du", "des", "et", "à", "au", "aux"}


def _nettoyer_mots_orphelins(text: str) -> str:
    """Removes isolated linking words at the start/end of the text or repeated,
    left behind by region/amount extraction. Does not touch linking words in
    the middle of a meaningful expression (e.g. "systèmes d'information"
    stays intact).
    """
    mots = text.split()
    # Only removes linking words at the start or end of the string,
    # repeatedly (e.g. "en de cybersécurité de" -> "cybersécurité")
    while mots and mots[0].lower() in MOTS_LIAISON_ORPHELINS:
        mots.pop(0)
    while mots and mots[-1].lower() in MOTS_LIAISON_ORPHELINS:
        mots.pop()
    return " ".join(mots)


def parse_query(query: str) -> ParsedQuery:
    """Parses a natural-language query into strict filters + free text.

    The qualitative amount ("montant élevé") is resolved into a precise
    montant_min by the caller (engine.py), which has access to the dataset to
    compute the appropriate percentile — this module stays independent of the
    data.
    """
    region, remaining = extract_region(query)
    montant_min, montant_eleve, remaining = extract_montant_filter(remaining)

    # Cleanup: multiple spaces, leftover punctuation, then orphaned
    # linking words left by region/amount extraction.
    texte_libre = re.sub(r"\s+", " ", remaining).strip(" ,.")
    texte_libre = _nettoyer_mots_orphelins(texte_libre)

    return ParsedQuery(
        region=region,
        montant_min=montant_min,
        montant_eleve_qualitatif=montant_eleve,
        texte_libre=texte_libre,
    )
