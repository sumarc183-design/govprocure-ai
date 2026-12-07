"""
Contract-level deduplication shared by the quality, anomaly and search blocks.

The DECP data has a (contract x supplier) granularity: a co-contracted
contract appears once per attached supplier, under the same `uid`. Most
fields are identical across these rows, but not always: on the full current
snapshot, 631 uids have several distinct amounts, 1,433 several subjects and
1,011 several publication dates (independent audit of 1 December 2026).

Keeping "the first row" therefore made the result depend on the row order of
the file. `dedupliquer_par_marche` applies an explicit, order-independent
business rule instead (see docs/decisions.md):

1. the most recently published row (`datePublicationDonnees`, latest first);
2. then the highest amount (`montant`);
3. then the smallest supplier identifier (`titulaire_id`);
4. remaining ties are broken by the other columns, compared as text.

Missing values always come last. Columns absent from the dataframe are
skipped, so the function works on any subset of the DECP columns, but the row
kept can then differ from one subset to another. To get the same row
everywhere, load the contracts with `src.quality.loader.load_contracts`, which
applies the rule on all the core columns, before any projection or filter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (column, ascending) — the business rule, in priority order.
_REGLE_CANONIQUE: list[tuple[str, bool]] = [
    ("datePublicationDonnees", False),
    ("montant", False),
    ("titulaire_id", True),
]


def dedupliquer_par_marche(df: pd.DataFrame, id_column: str = "uid") -> pd.DataFrame:
    """Keeps one row per contract, chosen by the canonical rule above.

    The returned rows keep their original index and relative order (sorted
    by first appearance of each uid is NOT guaranteed; callers that need an
    order sort explicitly). The result is identical whatever the row order of
    the input.
    """
    if id_column not in df.columns or df.empty:
        return df.copy()

    # Only the contracts with several rows need sorting. Rows are tracked by
    # position, not by index label: labels can repeat after a concatenation.
    ids = df[id_column].astype(str)
    en_double = ids.duplicated(keep=False).to_numpy()
    if not en_double.any():
        return df.copy()
    doubles = df.loc[en_double].reset_index(drop=True)

    regle = [(col, asc) for col, asc in _REGLE_CANONIQUE if col in df.columns and col != id_column]
    autres = [c for c in df.columns if c != id_column and c not in {col for col, _ in regle}]

    cles = pd.DataFrame({"__id": ids[en_double].to_numpy()})
    colonnes_tri = ["__id"]
    sens_tri = [True]
    for i, (col, asc) in enumerate(regle):
        cles[f"__r{i}"] = doubles[col]
        colonnes_tri.append(f"__r{i}")
        sens_tri.append(asc)
    for i, col in enumerate(autres):
        cles[f"__a{i}"] = doubles[col].astype(str)
        colonnes_tri.append(f"__a{i}")
        sens_tri.append(True)

    ordre = cles.sort_values(colonnes_tri, ascending=sens_tri, na_position="last", kind="mergesort")
    gardees = ordre.drop_duplicates(subset="__id", keep="first").index.to_numpy()
    garder = ~en_double
    garder[np.flatnonzero(en_double)[gardees]] = True
    return df.loc[garder].copy()
