"""
Safe CSV export of search results.

The `objet` field comes from external data (DECP). A cell starting with
"=", "+", "-", "@", a tab or a carriage return can be interpreted as a
formula when the CSV is opened in a spreadsheet (CSV / formula injection).
Following the OWASP recommendation, such text cells are prefixed with a
single quote, which spreadsheets display as plain text. Numbers are left
untouched, so a negative amount stays a number.
"""

from __future__ import annotations

import pandas as pd

_DEBUTS_DANGEREUX = ("=", "+", "-", "@", "\t", "\r")


def neutraliser_cellule(valeur: object) -> object:
    """Prefixes a text cell that a spreadsheet would read as a formula."""
    if isinstance(valeur, str) and valeur.startswith(_DEBUTS_DANGEREUX):
        return "'" + valeur
    return valeur


def csv_securise(df: pd.DataFrame) -> bytes:
    """Returns the dataframe as UTF-8 CSV bytes, with text cells neutralised."""
    securise = df.copy()
    for col in securise.columns:
        if securise[col].dtype == object or pd.api.types.is_string_dtype(securise[col]):
            securise[col] = securise[col].map(neutraliser_cellule)
    return securise.to_csv(index=False).encode("utf-8")
