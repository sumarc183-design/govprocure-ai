# Changelog

All notable changes to the project are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added (9 December 2026)

- **Single-bid risk** (`python -m src.prediction.single_bid`): competitive tenders ranked by
  their risk of receiving one bid, from what the buyer knows before the bids arrive. Tested
  once on 2025: AUC 0.712, against 0.631 for the buyer's earlier single-bid rate.
- **Dashboard**: a fourth tab shows the aggregated results, read from the report.
- **Profiles** (`python -m src.profiles.build`): the 500 buyers and 500 suppliers with the
  most contracts, with volume per year, amounts, categories, single-bid share and main
  counterparts; a fifth dashboard tab shows them.
- **Map and trends** (`python -m src.trends.build`): a sixth dashboard tab maps each
  departement from 2024 and draws yearly lines, with the 2024 change of data format marked;
  map outline from Natural Earth (public domain).
- **Second annotator** (`python -m src.search.second_annotator`): 200 of the benchmark's
  AI judgements, drawn 5 per query and stripped of their label, for a person to judge;
  agreement measured by Cohen's kappa, with the threshold (0.6) fixed before annotating.
- **Search benchmark** (`python -m src.search.compare_rankers`): 40 queries written before any
  result, 1,506 pooled results judged blind (by an AI assistant), 11 systems including
  multilingual-e5 and two rerankers. The system chosen on the development queries
  (BM25 + e5-small) did not confirm its gain on the test queries; the default is unchanged.
- **Drift report** (`python -m src.quality.drift`): compares two downloads of the source
  (schema, volume, missing values, distributions, shrinking sources, revised values) with
  fixed thresholds; first run on 30 November against 11 December 2026.
- **Anomaly reasons**: each of the top Isolation Forest alerts gets its main reason in plain
  words, measured on the model by resetting one feature at a time, and notes on doubtful
  inputs (missing duration, negative or implausible amount, small CPV division).

### Fixed (7 December 2026)

- **Same row for a contract everywhere**: `load_contracts` chooses it before any projection
  or filter, for the search, the anomalies and the prediction.
- **Historical versions excluded**: the current-version filter was skipped when its column
  was not requested, so local searches and anomalies on the full file also read old versions.
- **Deduplication** no longer depends on a unique pandas index; **embedding cache** written
  under a lock shared between processes.
- **Search evaluation** drawn and counted in contracts; weak-match check shown as weak,
  passed or not assessed.
- **Prediction**: later contracts of unseen buyers added. Reports recomputed: 3–5% better
  than the median on later contracts or new buyers, no gain on both at once.

### Fixed (independent audit of 1 December 2026, continued)

- **Search evaluation recorded**: `run_evaluation` saves the corpus SHA-256, the model
  revision, the queries with their relevance keywords, the metrics and the top 20 per
  query (`reports/search_evaluation_*.json`); `--donnees demo` runs it on the versioned
  demo sample, so anyone can recompute it.
- **Demo manifest fully pinned**: `src/dashboard/requirements.txt` now pins all 72
  packages (transitive ones included) for Linux x86_64, generated from
  `src/dashboard/requirements.in`; checked to resolve identically on Python 3.11 to 3.13.

- **Prediction validated out of sample**: encoding and model in one pipeline
  fitted on the training part only (`src/prediction/validation.py`); random,
  temporal and new-buyer splits compared by `python -m src.prediction.run_validation`,
  results in `reports/prediction_validation.json`. On later contracts or new
  buyers, the Random Forest is only 4–5% better than the median (MAE); the
  README and the limitations now say so.
- **Weak-match flag for off-topic searches**: threshold 0.73 on the best
  semantic similarity, calibrated on 24 procurement and 24 unrelated queries
  with a held-out half (`python -m src.search.calibrate_abstention`); the
  dashboard warns instead of refusing, and only for unfiltered queries.
- **Browser test of the demo in CI**: a `demo-browser` job installs
  `src/dashboard/requirements.txt` (the manifest of the online demo), records
  the resolved versions and runs `tests/test_dashboard_demo.py` — first screen,
  anomaly detection, search, CSV export without formula cells, weak-match
  warning. `GOVPROCURE_DEMO=1` forces the demo mode.
- **LOF stability measured**: `stabilite_lof` and `python -m src.anomaly.run_lof_stability`
  (results in `reports/lof_stability.json`): with 10 or 50 neighbours instead of
  20, only 31–45% of the alerts stay the same; 14.5% of contracts share their
  exact profile. The dashboard states this next to the anomaly results.

## [1.1.0] — 2026-12-02

### Security

- `.claude/settings.local.json` removed from Git tracking; the file stays ignored and local.
- `pip-audit` added to CI on the pinned dependencies.
- Update of 30 November 2026: `streamlit` 1.64 → 1.67, which unlocks `pillow` 13
  (42 known vulnerabilities in `pillow` 12.3); `pip-audit` no longer reports anything.

### Online demo

- Versioned demo sample (`data/demo/`): 20,000 contracts drawn at random (seed 42) from
  the current versions, and their MiniLM embeddings precomputed as float16. Script:
  `python -m src.dashboard.build_demo_data`.
- The dashboard falls back to this sample when `data/raw/decp.parquet` is missing, with a
  banner saying so and crediting the source (Licence Ouverte 2.0). Search takes about
  2.7 s, as only the query is encoded.
- `src/dashboard/requirements.txt`: Streamlit Community Cloud dependencies, with the CPU
  build of torch.
- `use_container_width` (deprecated) replaced with `width="stretch"`.

### Changed

- Code, interface and documentation translated into English; the data, the search
  queries, the evaluation sets and the relevance annotations stay in French, like the
  source.

### Fixed (independent audit of 1 December 2026)

- **Contract deduplication**: rows of the same `uid` do not always agree (631 uids with
  several amounts on the current snapshot). The row kept is now chosen by an explicit,
  order-independent rule (most recent publication, then highest amount, then smallest
  supplier id), shared by the quality, anomaly and search blocks
  (`src/common/contracts.py`).
- **Demo sample**: now drawn by contract — 20,000 contracts (23,062 rows), all their
  supplier rows kept. The dashboard shows rows and contracts separately, and the anomaly
  and search samples are drawn by contract.
- **Search**: zero-score BM25 documents are no longer candidates (they used to get a rank
  in the RRF fusion); equal scores are ordered by `uid`; a filter-only query is ordered
  by amount; the explanation reports the best semantic similarity. Demo searches now take
  0.8 to 1.3 s.
- **Embedding cache (format 2)**: keyed by a SHA-256 fingerprint of the text rather than
  by `uid`, so a corrected subject is re-encoded; the file records the model, its
  revision and the format, and an incompatible cache is ignored; writes are atomic and
  merged with concurrent ones; the versioned demo cache is opened read-only. The
  embedding model is pinned to a fixed Hugging Face revision.
- **CSV export**: text cells a spreadsheet would read as formulas are neutralised.
- **CI**: `pip-audit` also runs on `src/dashboard/requirements.txt`, the manifest the online
  demo installs from.
- **README and GitHub page**: the repository description no longer mentions RAG (the
  project does hybrid search); the demo URL is set; the README explains the demo wake-up,
  states that prediction is not in the interface, separates the code rights from the data
  licence, and distinguishes keyword-rule metrics from human annotations.

### Housekeeping

- The completed relevance annotations moved from the repository root to
  `docs/annotations/` (`annotations_pertinence_top20.csv`, 80 rows;
  `annotations_pertinence_top8_v1.csv`, 32 rows). `run_annotation.py` now writes its
  draft to `annotation_a_remplir.csv` (ignored by Git), refuses to overwrite an existing
  draft, and `--comparer` reads the completed annotations by default: a regeneration can
  no longer overwrite the 80 annotations.

### Dependencies

- Dependabot updates #19 to #22 grouped: `scikit-learn` 1.9.1, `sentence-transformers`
  6.1.0, `ruff` 0.16.9, `mypy` 2.3.1.
- Then #23 to #26: `pandas` 3.1.1, `sentence-transformers` 6.3.0, `ruff` 0.17.6,
  `mypy` 2.4.1 (checked together: audit, ruff, mypy and 107 tests green).
- `numpy` 2.4.4 → 2.4.6 rather than 2.5.3 (#18): numpy 2.5 requires Python 3.12, while
  the project and CI stay on Python 3.11. Dependabot now ignores numpy ≥ 2.5.

## [1.0.0] — 2026-09-16

### Added

- Delivery status documentation and prioritised post-v1.0 roadmap.
- Restructured README: positioning, quick start, architecture, validation and limitations.

### Changed

- Dependency upgrade and resolution: PyArrow 25.0.1, Streamlit 1.64.0, scikit-learn 1.9.0, Requests 2.34.2, Playwright 1.61.0 and Ruff 0.16.0.
- GitHub Actions `checkout` and `setup-python` upgraded to v7.

### Validated

- Full dependency resolution.
- GitHub Actions CI run successfully on the `main` branch.

## Earlier history

Decisions, experimental results and fixes prior to v1.0 are documented in [docs/decisions.md](docs/decisions.md) and [docs/limitations.md](docs/limitations.md).
