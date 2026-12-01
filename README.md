# GovProcure AI

[![Tests](https://github.com/sumarc183-design/govprocure-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/govprocure-ai/actions/workflows/tests.yml)

> Analysis platform for French public procurement contracts: data quality control, anomaly detection, natural-language hybrid search and prediction of the number of bids received.

**Status: v1.0 — functional scope completed.** The project is designed as a reproducible, documented technical demonstration, not as an automated decision tool in production. See the [delivery status](docs/project_status.md) for the exact scope and the validations carried out.

## Why this project

GovProcure AI applies data science and information retrieval methods to **3.14 million** rows of open public procurement data (DECP, published on data.gouv.fr). The goal is to make this data easier to explore while spelling out the methodological limits: a statistical anomaly is never equated with fraud, and the results remain meant for human review.

The data, the search queries and the evaluation sets are in **French**, like the source; the code, interface and documentation are in English.

| Area | Delivered result |
|---|---|
| Data | 3.14M rows; ~1.73M contracts after grouping co-contractors |
| Quality | Reliability score per column and detection of 64,408 inconsistent amounts |
| Anomalies | Isolation Forest and LOF, with a stability comparison and traceable alerts |
| Search | Filters, BM25, embeddings and RRF; on-disk cache measured 47× faster on a repeated query |
| Prediction | Random Forest on `offresRecues`: R² = 0.676; MAE = 5.45 bids |
| Software quality | Tests, lint, type checking, dependency audit and GitHub Actions CI |

## Preview

**Live demo: [govprocure-ai.streamlit.app](https://govprocure-ai.streamlit.app/)**. It runs on a fixed random sample of 20,000 contracts (`data/demo/`), with precomputed embeddings; the full project processes the 3.14M rows locally. The app may take about thirty seconds to wake up after a period of inactivity.

| Data quality | Anomaly detection | Hybrid search |
|---|---|---|
| ![Data quality](docs/images/dashboard-qualite-donnees.png) | ![Anomaly detection](docs/images/dashboard-anomalies-resultats.png) | ![Hybrid search](docs/images/dashboard-recherche-resultats.png) |

## Features

1. **Data audit and quality** — completeness scores and explicit rules for amounts, dates and categories.
2. **Anomaly detection** — two complementary methods, run on contracts deduplicated before analysis.
3. **Hybrid search** — business filters, BM25 lexical search, embedding-based semantic search and Reciprocal Rank Fusion.
4. **Streamlit dashboard** — three-tab interface with CSV export of the results.
5. **Supervised prediction** — comparison of a baseline, Ridge and Random Forest for `offresRecues`.

## Quick start

### Requirements

- Python 3.11 or later
- ~250 MB free for the Parquet dataset

### Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Getting the data

The dataset is not versioned, to keep the repository small. Download the Parquet file from [data.gouv.fr](https://www.data.gouv.fr/api/1/datasets/r/11cea8e8-df3e-4ed1-932b-781e2635e432), rename it `decp.parquet`, then place it here:

```text
data/raw/decp.parquet
```

The source is updated frequently: the documented figures match the audited version and may vary slightly after a new download. Details are in the [data sources](docs/data_sources.md). Without this file, the dashboard falls back to the versioned demo sample.

### Running the application

```bash
streamlit run src/dashboard/app.py
```

## Checks and quality

```bash
# Unit and integration suite, no browser
pytest tests/ -v

# Code quality
ruff check src/ tests/
mypy --ignore-missing-imports src/
```

The five functional dashboard tests need the local dataset and Playwright:

```bash
pip install -r requirements-dev.txt
playwright install chromium
pytest tests/test_dashboard_functional.py -v
```

CI runs the suite that works without the local dataset, lint, type checking and a dependency audit (`pip-audit`) on every push and pull request.

## Architecture

```text
src/
├── common/       # shared text normalisation
├── quality/      # audit, loading and cleaning
├── anomaly/      # features, Isolation Forest, LOF, robustness
├── search/       # filters, BM25, embeddings, RRF and evaluation
├── dashboard/    # Streamlit interface
└── prediction/   # features, training and evaluation
```

## Documentation

- [Delivery status](docs/project_status.md) — delivered scope, validation and operating conditions.
- [Final summary](docs/synthese_finale.md) — results, limitations and production recommendations.
- [Roadmap](docs/roadmap.md) — what v1.0 delivered and the prioritised post-v1.0 topics.
- [Technical decisions](docs/decisions.md) — architecture choices and documented bug fixes.
- [Detailed limitations and results](docs/limitations.md) — robustness, biases and known limitations.
- [Data sources](docs/data_sources.md) — provenance, granularity and audit of the dataset.
- [Relevance annotations](docs/annotations/) — the completed manual relevance judgements (in French, like the data).
- [Changelog](CHANGELOG.md) — version and maintenance history.

## Scope and limitations

- Anomalies are used to **prioritise a human review**; they are not fraud detection.
- The prediction model suffers from a selection bias, because `offresRecues` is incomplete.
- The first embedding computation on an uncached subset remains expensive on CPU.
- The project provides no API, authentication, SLA or production infrastructure.

These limitations are not hidden: they are detailed in the [final summary](docs/synthese_finale.md) and in the [limitations](docs/limitations.md).

## License

Personal project created as part of a job application. All rights reserved — no open-source licence is granted at this stage. The DECP data used is available under the [Licence Ouverte / Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence).
