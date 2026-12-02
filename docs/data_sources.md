# Data sources

## Public procurement data (open data)

- Main source considered: data.economie.gouv.fr (données essentielles de la commande publique, the French public procurement "essential data")
- To check before freezing the architecture (week 0.5):
  - actual granularity (individual contract vs aggregated);
  - time coverage (number of years available, continuity);
  - completeness of the key fields (amount, duration, category/CPV, location, procedure);
  - update frequency;
  - available format(s) (CSV, JSON, API).

## Audit notes

**Chosen source**: consolidated Parquet file, decp.info / data.gouv.fr
("données essentielles de la commande publique consolidées, format tabulaire").
Chosen over the ministry's official `decp_augmente` file (obsolete) because it
is more exhaustive and directly usable as Parquet.

**Volume**: 3,141,176 rows, 58 columns (22 columns kept for the analysis).

**Actual granularity**: 1 row = (contract × supplier), not 1 row = 1 contract.
The same `uid` can appear several times when several suppliers are attached to
the same contract (co-contracting / consortium). This is **not** a duplicate —
checked by comparing `titulaire_id` across rows sharing a uid. After grouping
(`group_by_marche`), there are about 1.73M unique contracts (on the "current"
version of the dataset).

**Versioning**: the `donneesActuelles` field (bool) separates the current
version of a contract from its historical versions (amendments, through
`modification_id`). Filter on `donneesActuelles == True` for a "current state"
view.

**Quality audit results (`src/quality/audit.py`)** — see also
[limitations.md](limitations.md):

| Column | Score | % missing | Main problem |
|---|---|---|---|
| `offresRecues` | 0.40 | ~60% | Very high share of missing values |
| `montant` | 0.88 | ~2% | Negative/zero values + extreme values (>EUR 1bn) |
| `procedure` | 0.90 | ~5% | Case variants to normalise |
| `datePublicationDonnees` | 0.90 | ~5% | A few dates outside the plausible range |
| `dateNotification` | 0.94 | ~1% | A few dates outside the plausible range |
| `donneesActuelles` | 0.94 | ~1% | Null values on a field supposed to be boolean |
| `nature` | 0.95 | <1% | Case variants to normalise (e.g. "Marché"/"MARCHE"/"marché") |

The other kept columns have a score ≥ 0.96.

**Decisions taken after the audit**:
- Never deduplicate naively on `uid` alone (risk of losing legitimate
  co-contracting suppliers).
- Normalise `nature` and `procedure` (case, accents) before any grouping.
- Treat negative/zero amounts and amounts > EUR 1bn as prime candidates for
  the anomaly detection block (block 2), rather than simply excluding them —
  to be decided case by case.
- `offresRecues`: decide whether its completeness rate (~40%) makes it usable
  as is or only as a partial signal.

## Demo sample

`data/demo/decp_demo.parquet` holds a fixed random sample (seed 42) of 20,000
contracts (uids) in their current version, with all their supplier rows (23,062
rows), and `data/demo/embeddings_demo.npz` the precomputed embeddings of their
subjects (cache format 2, opened read-only by the dashboard); both are built by
`python -m src.dashboard.build_demo_data`. The sample is drawn by contract, not by
row, so that it matches the number of contracts it announces.

**Snapshot checked on 1 December 2026**: 3,408,114 raw rows, 2,182,220 current rows
and 1,895,961 current contracts. The figures elsewhere in the documentation (3.14M
rows, ~1.73M contracts) come from the earlier audited snapshot.
The DECP data is published under the Licence Ouverte / Open Licence 2.0
(Etalab), which allows reuse provided the source is credited.
