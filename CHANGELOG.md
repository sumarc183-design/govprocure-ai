# Changelog

Toutes les évolutions significatives du projet sont consignées dans ce document.

Le format s'inspire de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) et le versioning suit les principes de [Semantic Versioning](https://semver.org/lang/fr/).

## [Unreleased]

### Sécurité

- Retrait de `.claude/settings.local.json` du suivi Git ; le fichier reste ignoré et local.
- Ajout de `pip-audit` à la CI sur les dépendances épinglées.
- Mise à jour du 30 novembre 2026 : `streamlit` 1.64 → 1.67, qui débloque `pillow` 13
  (42 vulnérabilités connues dans `pillow` 12.3) ; `pip-audit` ne signale plus rien.

### Démo en ligne

- Échantillon de démonstration versionné (`data/demo/`) : 20 000 marchés tirés au hasard
  (graine 42) parmi les versions actuelles, et leurs embeddings MiniLM calculés d'avance
  en float16. Script : `python -m src.dashboard.build_demo_data`.
- Le dashboard bascule sur cet échantillon quand `data/raw/decp.parquet` est absent, avec
  un bandeau qui le signale et cite la source (Licence Ouverte 2.0). Recherche en 2,7 s
  environ, la requête seule étant encodée.
- `src/dashboard/requirements.txt` : dépendances de Streamlit Community Cloud, avec torch
  en version CPU.
- `use_container_width` (obsolète) remplacé par `width="stretch"`.

### Rangement

- Les annotations de pertinence terminées passent de la racine à `docs/annotations/`
  (`annotations_pertinence_top20.csv`, 80 lignes ; `annotations_pertinence_top8_v1.csv`,
  32 lignes). `run_annotation.py` écrit désormais son brouillon dans
  `annotation_a_remplir.csv` (ignoré par Git), refuse d'écraser un brouillon existant, et
  `--comparer` lit par défaut les annotations terminées : une régénération ne peut plus
  écraser les 80 annotations.

### Dépendances

- Regroupement des mises à jour Dependabot #19 à #22 : `scikit-learn` 1.9.1,
  `sentence-transformers` 6.1.0, `ruff` 0.16.9, `mypy` 2.3.1.
- Puis #23 à #26 : `pandas` 3.1.1, `sentence-transformers` 6.3.0, `ruff` 0.17.6,
  `mypy` 2.4.1 (contrôlés ensemble : audit, ruff, mypy et 107 tests au vert).
- `numpy` 2.4.4 → 2.4.6 plutôt que 2.5.3 (#18) : numpy 2.5 exige Python 3.12, alors que
  le projet et la CI restent en Python 3.11. Dependabot ignore désormais numpy ≥ 2.5.

## [1.0.0] — 2026-09-16

### Ajouté

- Documentation de statut de livraison et roadmap post-v1.0 priorisée.
- README restructuré : positionnement, démarrage rapide, architecture, validation et limites.

### Modifié

- Mise à niveau et résolution des dépendances : PyArrow 25.0.1, Streamlit 1.64.0, scikit-learn 1.9.0, Requests 2.34.2, Playwright 1.61.0 et Ruff 0.16.0.
- Actions GitHub `checkout` et `setup-python` mises à niveau vers v7.

### Validé

- Résolution complète des dépendances.
- CI GitHub Actions exécutée avec succès sur la branche `main`.

## Historique antérieur

Les décisions, résultats expérimentaux et corrections antérieures à v1.0 sont documentés dans [docs/decisions.md](docs/decisions.md) et [docs/limitations.md](docs/limitations.md).
