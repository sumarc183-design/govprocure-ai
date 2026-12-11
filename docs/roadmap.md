# Product and technical roadmap

## Current status

**Version: v1.0 — completed**
**Positioning: reproducible data/AI demonstrator for analysing French public procurement.**

Version v1.0 covers the announced scope. The items below are delivered, documented and covered by the repository's quality chain. The post-v1.0 leads are identified improvements; they are not presented as features already available.

## Delivered in v1.0

| Area | Status | Deliverable | Evidence / documentation |
|---|---|---|---|
| Foundations | Done | Python repository, pinned dependencies, CI, documented external data | `README.md`, `.github/workflows/tests.yml` |
| Data quality | Done | Per-column audit, normalisation and consistency rules | `src/quality/`, `docs/data_sources.md` |
| Anomalies | Done | Isolation Forest + LOF, deduplication by contract, stability tests | `src/anomaly/`, `docs/limitations.md` |
| Hybrid search | Done | Filters, BM25, embeddings, RRF and evaluation metrics | `src/search/`, `docs/decisions.md` |
| Interface | Done | Streamlit dashboard and CSV export; online demo on a 20,000-contract sample ([govprocure-ai.streamlit.app](https://govprocure-ai.streamlit.app/)) | `src/dashboard/` |
| Prediction | Done | Baseline, Ridge and Random Forest on `offresRecues` | `src/prediction/` |
| Consolidation | Done | Bias documentation, methodological fixes, tests and CI validation | `docs/synthese_finale.md`, `tests/` |

## Post-v1.0 improvements

| Priority | Topic | Goal | Completion criterion |
|---|---|---|---|
| High | Persistent vector index | Precompute the embeddings of the whole corpus in FAISS or Qdrant | Semantic search on the full corpus with no recomputation at query time |
| High | Human evaluation set | Extend the annotation and separate it from the person who builds the queries (80 judgements today, 1 annotator, 4 easy queries) | Versioned test set, annotation protocol and measured inter-annotator agreement |
| Medium | Embedding model | Compare a stronger multilingual model with the lightweight CPU model | Quality gain measured on the difficult queries, with a documented cost |
| Medium | Rank fusion | Evaluate the RRF weights on a larger query set | Weights selected on validation, without degrading the reference queries |
| Medium | Data observability | Track volume, schema, missing rates and drift between two downloads | Done (December 2026): `python -m src.quality.drift`, thresholds in the module |
| Low | Deployment | Add an API, authentication, storage and monitoring | Architecture, security and SLA defined before any external release |

## Out of scope for v1.0

The following topics need a product decision, more data or dedicated infrastructure. They are not part of the current deliverable:

- legal qualification or automatic fraud detection;
- automated decision on a public contract;
- real-time data updates;
- a complete, hosted vector index;
- user management, access rights, public API and SLA.

## Evolution principles

Any significant change must:

1. start from a business need or a documented limitation;
2. include quantified success criteria;
3. preserve the traceability of data and decisions;
4. be tested in CI and documented in the changelog;
5. never turn a statistical anomaly into a fraud accusation.
