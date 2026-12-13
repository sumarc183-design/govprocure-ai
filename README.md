# GovProcure AI

[![Tests](https://github.com/sumarc183-design/govprocure-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/govprocure-ai/actions/workflows/tests.yml)

> Analysis platform for French public procurement contracts: data quality control, anomaly detection, natural-language hybrid search, single-bid risk and prediction of the number of bids received.

**Status: v1.1 — functional scope completed, independent audit fixes applied.** The project is designed as a reproducible, documented technical demonstration, not as an automated decision tool in production. See the [delivery status](docs/project_status.md) for the exact scope and the validations carried out.

## Why this project

GovProcure AI applies data science and information retrieval methods to **3.14 million** rows of open public procurement data (DECP, published on data.gouv.fr). The goal is to make this data easier to explore while spelling out the methodological limits: a statistical anomaly is never equated with fraud, and the results remain meant for human review.

The data, the search queries and the evaluation sets are in **French**, like the source; the code, interface and documentation are in English.

| Area | Delivered result |
|---|---|
| Data | 3.14M rows; ~1.73M contracts after grouping co-contractors |
| Quality | Reliability score per column and detection of 64,408 inconsistent amounts |
| Anomalies | Isolation Forest and LOF, with a stability comparison; each top alert comes with its main reason in plain words, measured on the model |
| Search | Filters, BM25, embeddings and RRF; on-disk cache measured 47× faster on a repeated query |
| Prediction | Exploratory Random Forest on `offresRecues`: 3–5% better than the median (MAE) on later contracts or on new buyers, and no better on later contracts of new buyers; the historical R² of 0.676 comes from a random split |
| Single-bid risk | Gradient boosting tested once on the 228,069 competitive contracts of 2025: AUC 0.712, against 0.631 for the buyer's earlier single-bid rate; reviewing the top 10% finds 25% of the single-bid tenders (52% precision) |
| Map and trends | Departement map and yearly trends of volume, amounts, procedures without competition and single bids, with the 2024 change of data format marked |
| Profiles | Precomputed profiles of the 500 buyers and 500 suppliers with the most contracts: volume per year, amounts, categories, single-bid share and main counterparts |
| Software quality | Tests, lint, type checking, dependency audit and GitHub Actions CI |

## Preview

**Live demo: [govprocure-ai.streamlit.app](https://govprocure-ai.streamlit.app/)**. It runs on a fixed random sample of 20,000 contracts (`data/demo/`), with precomputed embeddings; the full project processes the 3.14M rows locally.

- **Waking the app up**: after a period of inactivity, Streamlit shows a sleep screen with a button to wake the app up; it then takes about thirty seconds to a minute. If the page stays blank, reload it.
- **Suggested walkthrough**: open the *Data quality* tab, run the detection in *Anomaly detection*, then in *Search* try `marchés de cybersécurité en Île-de-France de montant élevé` and export the results as CSV.
- **Single-bid risk** tab: the aggregated results of the study on the full dataset, read from `reports/single_bid.json`.
- **Profiles** tab: a buyer or a supplier among the 500 with the most contracts, built on the full dataset (`reports/profiles.json`).
- **Map and trends** tab: a departement map for 2024 onwards and yearly trends, built on the full dataset (`reports/trends.json`).
- **Not in the interface**: the prediction of the number of bids is an analysis module run from the command line (`src/prediction/`).

| Data quality | Anomaly detection | Hybrid search |
|---|---|---|
| ![Data quality](docs/images/dashboard-qualite-donnees.png) | ![Anomaly detection](docs/images/dashboard-anomalies-resultats.png) | ![Hybrid search](docs/images/dashboard-recherche-resultats.png) |

![Single-bid risk tab: share of the 2025 single-bid tenders found by the model and two simple rules](docs/images/dashboard-candidat-unique.png)

## Features

1. **Data audit and quality** — completeness scores and explicit rules for amounts, dates and categories.
2. **Anomaly detection** — two complementary methods, run on contracts deduplicated before analysis. Each of the top Isolation Forest alerts gets a main reason, for example "Amount €62.6M, 515× the median of division 45 construction work", and notes on doubtful inputs.
3. **Hybrid search** — business filters, BM25 lexical search, embedding-based semantic search and Reciprocal Rank Fusion.
4. **Streamlit dashboard** — three-tab interface with CSV export of the results.
5. **Single-bid risk** — ranks competitive tenders by their risk of receiving one bid, from what the buyer knows before the bids arrive; chosen on 2024, tested once on 2025 (`python -m src.prediction.single_bid [--final]`).
6. **Buyer and supplier profiles** — what the open data says about one buyer or supplier: contracts per year, plausible amounts, CPV divisions, contracts without competition, single-bid share and main counterparts, against the whole dataset (`python -m src.profiles.build`).
7. **Map and trends** — by departement of the buyer and year of notification: contracts, median amount, share without competition and single-bid share, on a map from 2024 and as yearly lines; the 2024 change of data format is marked and shares resting on too few filled bid counts are not drawn (`python -m src.trends.build`).
8. **Supervised prediction** — comparison of a baseline, Ridge and Random Forest for `offresRecues`; an analysis module run from the command line, not part of the dashboard.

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

The source is updated frequently: the documented figures match the audited snapshot (3.14M rows) and change with a new download — the snapshot checked on 1 December 2026 has 3.41M rows, 2.18M current rows and 1.90M current contracts. Details are in the [data sources](docs/data_sources.md). Without this file, the dashboard falls back to the versioned demo sample.

Before replacing the file with a newer download, compare the two: the report covers schema, volume, missing values, distributions, shrinking sources and revised values, and the command exits with code 1 on an alert (last run in `reports/data_drift.json`).

```bash
python -m src.quality.drift --old data/raw/decp.parquet --new data/raw/decp_new.parquet
```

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

CI runs the suite that works without the local dataset, lint, type checking and a dependency audit (`pip-audit`) on every push and pull request. A second job installs the online demo's own manifest and runs a browser test of the demo path (first screen, anomaly detection, search, CSV export, weak-match warning); locally:

```bash
GOVPROCURE_DEMO_BROWSER_TEST=1 pytest tests/test_dashboard_demo.py -v
```

## Architecture

```text
src/
├── common/       # shared text normalisation
├── quality/      # audit, loading, cleaning and drift report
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
- Off-topic queries are flagged, not refused: without filters, a best semantic similarity under 0.73 triggers a "weak match" warning; filtered queries are shown as "not assessed" (calibrated on 48 queries; see the [limitations](docs/limitations.md#search-weak-match-flag-for-off-topic-queries)).
- LOF alerts are sensitive to the number of neighbours: with 10 or 50 instead of 20, only about 32% of the alerts stay the same (Jaccard, 5 samples of 20,000 contracts). See the [LOF stability](docs/limitations.md#lof-stability-number-of-neighbours-and-identical-profiles).
- The single-bid study only uses the contracts whose bid count is filled, about four in ten; its gain over the buyer's own history is real (+0.081 AUC, 95% interval +0.071 to +0.091, resampling buyers) but the ranking stays modest: half of the top 10% did get several bids. See the [limitations](docs/limitations.md#single-bid-risk-december-2026).
- The prediction model suffers from a selection bias, because `offresRecues` is incomplete.
- The first embedding computation on an uncached subset remains expensive on CPU.
- Search quality is measured in two separate ways: Precision@K, Recall@K and NDCG@K against **keyword rules**, and an agreement check of those rules against **80 human relevance judgements**. The first is reproducible but favours BM25; the second is small. Each run saves its corpus fingerprint, model revision, queries and top-20 results (`reports/search_evaluation_*.json`); `python -m src.search.run_evaluation --donnees demo` recomputes them from the versioned demo sample. A second benchmark (`python -m src.search.compare_rankers`) judges the pooled results of 11 systems on 40 fixed queries, blind but by an AI assistant: no stronger model or reranker confirmed a gain on its test queries, so the engine keeps MiniLM. See the [limitations](docs/limitations.md).
- The prediction is exploratory: on a temporal split or on new buyers, the Random Forest is only 3–5% better than predicting the median (MAE 4.73 against 4.87 bids on the temporal test), and on later contracts of buyers it has never seen it is slightly worse (4.39 against 4.30). See the [out-of-sample validation](docs/limitations.md#out-of-sample-validation-of-the-prediction-december-2026).
- The project provides no API, authentication, SLA or production infrastructure.

These limitations are not hidden: they are detailed in the [final summary](docs/synthese_finale.md) and in the [limitations](docs/limitations.md).

## License

- **Code**: personal project, all rights reserved — no open-source licence is granted at this stage (see [LICENSE](LICENSE)). GitHub therefore shows no standard licence for the repository.
- **Data**: the DECP data used, including the demo sample in `data/demo/`, is published by data.gouv.fr under the [Licence Ouverte / Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence). This licence covers the data only, not the code.
- **Embedding model**: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers, Apache 2.0 licence), pinned to a fixed revision.
