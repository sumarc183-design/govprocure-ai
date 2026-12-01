# Delivery status

## Executive summary

**GovProcure AI v1.0 is completed as a professional demonstrator of data science applied to public procurement.** It provides a coherent chain from data audit to dashboard, with explicit documentation of the trade-offs and limitations.

| Item | Status |
|---|---|
| v1.0 functional scope | Done |
| Product and technical documentation | Available |
| Tests, lint and typing | Part of the GitHub Actions CI |
| Dataset | External and not versioned; download procedure documented; a 20,000-contract demo sample is versioned |
| Online demo | [govprocure-ai.streamlit.app](https://govprocure-ai.streamlit.app/) |
| Public deployment / production | Out of scope |

## What is delivered

- Quality audit and non-destructive cleaning of the DECP data.
- Anomaly detection with Isolation Forest and LOF, interpreted as a human prioritisation aid.
- Hybrid search combining filters, BM25, multilingual embeddings and Reciprocal Rank Fusion.
- Search evaluation with Precision@K, Recall@K and NDCG@K.
- Streamlit interface and CSV export.
- Regression model for `offresRecues`, compared with a baseline and Ridge.
- Automated tests, Ruff lint, Mypy type checking and CI.

## Reproduction conditions

1. Install the dependencies with `pip install -r requirements.txt`.
2. Download the DECP Parquet file and place it in `data/raw/decp.parquet` (otherwise the dashboard uses the demo sample).
3. Run `streamlit run src/dashboard/app.py` or each module's scripts.
4. Run `pytest tests/ -v`, `ruff check src/ tests/` and `mypy --ignore-missing-imports src/`.

The functional dashboard tests deliberately depend on the local dataset and Playwright. They are therefore separate from the checks run in CI without the dataset.

## Delivery validation

The v1.0 delivery is considered complete when:

- the dependencies can be resolved with pinned versions;
- CI is green on the main branch;
- the README explains installation, data, usage and limitations;
- the figures and methodological choices remain traceable in `docs/`;
- no announced feature turns a statistical anomaly into evidence of fraud.

## Important limitations

- The results depend on the downloaded version of a frequently updated dataset.
- The supervised model only covers contracts where `offresRecues` is filled; this subset is biased.
- The embeddings are computed on CPU, and the first call on a new subset remains expensive.
- A production release would notably need a vector index, a refresh mechanism, business validation, authentication and monitoring.

For the detailed results, see the [final summary](synthese_finale.md), the [limitations](limitations.md) and the [roadmap](roadmap.md).
