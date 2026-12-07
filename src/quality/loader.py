"""
Loading of the DECP data (Données Essentielles de la Commande Publique, the
French public procurement open data).

Point found during the initial audit:
- The file granularity is (contract x supplier), not (contract).
  The same `uid` can appear several times when several suppliers are
  attached to the same contract (co-contracting / consortium). This is NOT
  a duplicate to remove.
- The `donneesActuelles` field separates the current version of a contract
  from its historical versions (amendments). For a "current state" view,
  filter on donneesActuelles == True.
"""

from pathlib import Path

import pandas as pd

from src.common.contracts import dedupliquer_par_marche

# Columns deemed essential for the quality audit and the following blocks.
# Loading all 58 columns at once is avoided to keep memory reasonable.
CORE_COLUMNS = [
    "uid",
    "id",
    "nature",
    "acheteur_id",
    "acheteur_nom",
    "titulaire_id",
    "titulaire_nom",
    "objet",
    "montant",
    "type",
    "codeCPV",
    "procedure",
    "dureeMois",
    "offresRecues",
    "dateNotification",
    "datePublicationDonnees",
    "acheteur_region_nom",
    "acheteur_departement_nom",
    "titulaire_region_nom",
    "modification_id",
    "donneesActuelles",
    "sourceDataset",
]


def load_raw(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Loads the DECP Parquet file as is, without any cleaning.

    Useful for the quality audit, which precisely needs to see the raw data.
    """
    columns = columns or CORE_COLUMNS
    df = pd.read_parquet(path, columns=columns)

    # Dates are sometimes mistyped when missing or aberrant
    # (e.g. 0001-01-01). They are converted cleanly; invalid values
    # become NaT instead of crashing the rest of the pipeline.
    for date_col in ("dateNotification", "datePublicationDonnees"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    return df


def load_current_only(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Loads only the current version of each contract.

    Filters on donneesActuelles == True. Useful for any analysis that wants a
    "current state" view rather than the full history of amendments.

    The flag is always read, even when `columns` does not ask for it: without
    it, the historical versions would silently stay in the result.
    """
    demandees = columns or CORE_COLUMNS
    df = load_raw(path, columns=list(dict.fromkeys([*demandees, "donneesActuelles"])))
    df = df[df["donneesActuelles"] == True]  # noqa: E712
    return df[demandees]


def load_contracts(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Current contracts, one row per uid, with the same row for every caller.

    The row of each contract is chosen on all CORE_COLUMNS, before keeping
    `columns` and before any filter of the caller: search, anomalies and
    prediction therefore describe a contract with the same subject, amount and
    duration. Use `load_current_only` when the supplier rows are needed.
    """
    demandees = columns or CORE_COLUMNS
    inconnues = sorted(set(demandees) - set(CORE_COLUMNS))
    if inconnues:
        raise ValueError(f"Columns outside CORE_COLUMNS: {inconnues}")
    return dedupliquer_par_marche(load_current_only(path, CORE_COLUMNS))[demandees].reset_index(drop=True)


def group_by_marche(df: pd.DataFrame) -> pd.DataFrame:
    """Groups the (contract x supplier) rows at contract level (uid).

    Useful to analyse a contract only once, regardless of the number of
    attached suppliers (co-contracting/consortium).
    Amount, date, etc. are usually identical across the suppliers of a
    contract, but not always (631 uids with several amounts on the current
    snapshot). The row kept follows the explicit, order-independent rule of
    src/common/contracts.py; the number of suppliers is aggregated.
    """
    if "uid" not in df.columns:
        raise ValueError("The 'uid' column is required to group by contract.")

    agg = df.groupby("uid").agg(
        nb_titulaires=("titulaire_id", "nunique"),
    )
    first_values = dedupliquer_par_marche(df).set_index("uid")
    result = first_values.join(agg, how="left")
    return result.reset_index()
