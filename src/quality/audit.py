"""
Quality audit of the DECP data.

Produces a quality score per variable, based on the rules identified during
the initial audit of the dataset:
- missing values;
- aberrant dates (outside a plausible range);
- inconsistent amounts (negative, zero or extreme);
- poorly normalised categories (inconsistent case);
- consistency of the donneesActuelles / modification_id field.

Usage:
    python -m src.quality.audit --input data/raw/decp.parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import pandas as pd

from src.quality.loader import load_raw

# Date range deemed plausible for a contract award notice.
# To be adjusted if the project must cover a different period.
DATE_MIN_PLAUSIBLE = pd.Timestamp("2000-01-01")
DATE_MAX_PLAUSIBLE = pd.Timestamp("2027-12-31")

# Threshold above which an amount is considered suspicious (in euros).
MONTANT_MAX_PLAUSIBLE = 1_000_000_000  # 1 milliard d'euros


@dataclass
class ColumnQualityReport:
    column: str
    missing_rate: float
    n_missing: int
    n_total: int
    issues: list[str] = field(default_factory=list)

    @property
    def quality_score(self) -> float:
        """Simple score between 0 and 1: 1 = complete with no anomaly detected.

        Penalises missing values and each type of detected problem.
        This is a deliberately simple starting score; to be refined with
        business weights if needed.
        """
        score = 1.0 - self.missing_rate
        score -= 0.05 * len(self.issues)
        return max(0.0, round(score, 3))


def audit_missing_values(df: pd.DataFrame) -> dict[str, ColumnQualityReport]:
    n_total = len(df)
    reports = {}
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        reports[col] = ColumnQualityReport(
            column=col,
            missing_rate=round(n_missing / n_total, 4) if n_total else 0.0,
            n_missing=n_missing,
            n_total=n_total,
        )
    return reports


def audit_dates(df: pd.DataFrame, reports: dict[str, ColumnQualityReport]) -> None:
    for col in ("dateNotification", "datePublicationDonnees"):
        if col not in df.columns:
            continue
        dates = df[col].dropna()
        n_aberrant = int(
            ((dates < DATE_MIN_PLAUSIBLE) | (dates > DATE_MAX_PLAUSIBLE)).sum()
        )
        if n_aberrant > 0:
            reports[col].issues.append(
                f"{n_aberrant} dates outside the plausible range "
                f"[{DATE_MIN_PLAUSIBLE.date()}, {DATE_MAX_PLAUSIBLE.date()}]"
            )


def audit_montant(df: pd.DataFrame, reports: dict[str, ColumnQualityReport]) -> None:
    if "montant" not in df.columns:
        return
    montant = df["montant"].dropna()
    n_negatif_ou_nul = int((montant <= 0).sum())
    n_extreme = int((montant > MONTANT_MAX_PLAUSIBLE).sum())

    if n_negatif_ou_nul > 0:
        reports["montant"].issues.append(
            f"{n_negatif_ou_nul} negative or zero amounts"
        )
    if n_extreme > 0:
        reports["montant"].issues.append(
            f"{n_extreme} amounts > EUR {MONTANT_MAX_PLAUSIBLE:,.0f} (to check)"
        )


def audit_categories(df: pd.DataFrame, reports: dict[str, ColumnQualityReport]) -> None:
    """Detects categories that differ only by case/spaces
    (e.g. 'Marché', 'MARCHE', 'marché' for the nature column).
    """
    for col in ("nature", "procedure", "type"):
        if col not in df.columns:
            continue
        values = df[col].dropna().astype(str)
        n_variantes_distinctes = values.nunique()
        n_variantes_normalisees = (
            values.str.lower().str.strip().str.normalize("NFKD")
            .str.encode("ascii", errors="ignore").str.decode("ascii")
            .nunique()
        )
        if n_variantes_distinctes > n_variantes_normalisees:
            reports[col].issues.append(
                f"{n_variantes_distinctes} distinct variants boil down to "
                f"{n_variantes_normalisees} after normalisation (case/accents) — "
                "to normalise before any groupby"
            )


def audit_versioning(df: pd.DataFrame, reports: dict[str, ColumnQualityReport]) -> None:
    """Checks the consistency of the donneesActuelles / uid mechanism.

    Reminder: several rows can share the same uid when several suppliers
    are attached (co-contracting) — this is not a duplicate. This checks
    that the flag itself is consistent.
    """
    if "donneesActuelles" not in df.columns:
        return
    n_null = int(df["donneesActuelles"].isna().sum())
    if n_null > 0:
        reports["donneesActuelles"].issues.append(
            f"{n_null} null values for a field supposed to be boolean"
        )


def run_full_audit(df: pd.DataFrame) -> dict[str, ColumnQualityReport]:
    reports = audit_missing_values(df)
    audit_dates(df, reports)
    audit_montant(df, reports)
    audit_categories(df, reports)
    audit_versioning(df, reports)
    return reports


def print_report(reports: dict[str, ColumnQualityReport]) -> None:
    print(f"{'Column':<30} {'Score':>6} {'% Missing':>12}  Detected problems")
    print("-" * 100)
    for col, r in sorted(reports.items(), key=lambda x: x[1].quality_score):
        issues_str = "; ".join(r.issues) if r.issues else "-"
        print(f"{col:<30} {r.quality_score:>6.2f} {r.missing_rate*100:>11.2f}%  {issues_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality audit of the DECP data")
    parser.add_argument(
        "--input", type=str, default="data/raw/decp.parquet",
        help="Path to the DECP Parquet file",
    )
    args = parser.parse_args()

    df = load_raw(args.input)
    print(f"Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns\n")

    reports = run_full_audit(df)
    print_report(reports)


if __name__ == "__main__":
    main()
