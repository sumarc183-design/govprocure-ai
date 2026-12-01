# Changelog

All notable changes to the project are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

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
