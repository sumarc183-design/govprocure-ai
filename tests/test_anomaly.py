import numpy as np
import pandas as pd
import pytest

from src.anomaly.detection import compare_methods, detect_isolation_forest, detect_lof
from src.anomaly.features import add_comparable_deviation, add_cpv_division


@pytest.fixture
def synthetic_df():
    """Synthetic dataset: 100 "normal" contracts + 5 obvious anomalies.

    The anomalies have an extreme amount (100x the median) so that both
    methods detect them unambiguously.
    """
    rng = np.random.default_rng(42)
    n_normal = 100

    normal = pd.DataFrame({
        "uid": [f"normal_{i}" for i in range(n_normal)],
        "montant": rng.normal(100_000, 15_000, n_normal).clip(min=1000),
        "dureeMois": rng.normal(12, 3, n_normal).clip(min=1),
        "codeCPV": ["45000000"] * n_normal,
    })

    anomalies = pd.DataFrame({
        "uid": [f"anomalie_{i}" for i in range(5)],
        "montant": [10_000_000.0] * 5,  # 100x the median
        "dureeMois": [12.0] * 5,
        "codeCPV": ["45000000"] * 5,
    })

    return pd.concat([normal, anomalies], ignore_index=True)


def test_cpv_division_extraction():
    df = pd.DataFrame({"codeCPV": ["45452100", "71200000", None]})
    result = add_cpv_division(df)
    assert result.loc[0, "cpv_division"] == "45"
    assert result.loc[1, "cpv_division"] == "71"
    assert pd.isna(result.loc[2, "cpv_division"])


def test_comparable_deviation_flags_group_reliability():
    df = pd.DataFrame({
        "uid": ["a", "b", "c"],
        "montant": [100.0, 200.0, 300.0],
        "dureeMois": [1.0, 2.0, 3.0],
        "codeCPV": ["45000000", "45000000", "71000000"],
    })
    result = add_comparable_deviation(df)
    # Group 45 has 2 contracts, group 71 has 1 — both are below the reliability threshold (30)
    assert not result["cpv_groupe_fiable"].any()
    assert result.loc[0, "cpv_groupe_taille"] == 2
    assert result.loc[2, "cpv_groupe_taille"] == 1


def test_isolation_forest_detects_synthetic_anomalies(synthetic_df):
    result = detect_isolation_forest(synthetic_df, contamination=0.05)
    anomalies_detectees = result[result["is_anomaly_iforest"]]["uid"].tolist()
    # The 5 synthetic anomalies (extreme amount) must mostly be detected
    n_vraies_anomalies_detectees = sum(
        1 for uid in anomalies_detectees if uid.startswith("anomalie_")
    )
    assert n_vraies_anomalies_detectees >= 4  # at least 4 out of 5


def test_lof_detects_synthetic_anomalies(synthetic_df):
    result = detect_lof(synthetic_df, contamination=0.05, n_neighbors=10)
    anomalies_detectees = result[result["is_anomaly_lof"]]["uid"].tolist()
    n_vraies_anomalies_detectees = sum(
        1 for uid in anomalies_detectees if uid.startswith("anomalie_")
    )
    assert n_vraies_anomalies_detectees >= 4


def test_compare_methods_returns_expected_keys(synthetic_df):
    result = compare_methods(synthetic_df, contamination=0.05)
    expected_keys = {
        "n_total", "n_anomalies_iforest", "n_anomalies_lof",
        "n_accord", "taux_accord",
    }
    assert expected_keys == set(result.keys())
    assert result["n_total"] == len(synthetic_df)
    assert 0.0 <= result["taux_accord"] <= 1.0


def test_build_feature_matrix_imputes_missing_values():
    """Non-regression: build_feature_matrix must return a dataframe whose
    features are properly imputed (fixed bug: the imputation was computed
    but never put back into the returned dataframe).
    """
    from src.anomaly.features import build_feature_matrix

    df = pd.DataFrame({
        "uid": ["a", "b", "c", "d"],
        "montant": [100.0, 200.0, None, 400.0],
        "dureeMois": [1.0, None, 3.0, 4.0],
        "codeCPV": ["45000000", "45000000", "45000000", "45000000"],
    })
    df_result, feature_cols = build_feature_matrix(df)
    assert df_result[feature_cols].isna().sum().sum() == 0


def test_build_feature_matrix_deduplique_par_marche():
    """Non-regression: bug found during an external review — a co-contracted
    contract (several suppliers, same uid) was counted several times in the
    training of the anomaly models, distorting the group medians and the LOF
    neighbourhoods. Same principle as the deduplication already applied to
    the search engine (block 3).
    """
    from src.anomaly.features import build_feature_matrix

    df = pd.DataFrame({
        "uid": ["m1", "m1", "m1", "m2", "m3"],  # m1 co-contracted, 3 suppliers
        "titulaire_id": ["t1", "t2", "t3", "t4", "t5"],
        "montant": [100000.0, 100000.0, 100000.0, 50000.0, 75000.0],
        "dureeMois": [12.0, 12.0, 12.0, 6.0, 24.0],
        "codeCPV": ["45000000"] * 5,
    })
    df_result, _ = build_feature_matrix(df)
    assert len(df_result) == 3  # one per contract (m1, m2, m3), not 5
    assert set(df_result["uid"]) == {"m1", "m2", "m3"}


def test_log_signe_gere_les_valeurs_negatives():
    """The signed log transform must stay defined for negative amounts (~2% of
    the real dataset, down to EUR -7.1M) — a plain log1p would fail
    (undefined for x <= -1).
    """
    from src.anomaly.features import _log_signe

    valeurs = pd.Series([-7_000_000.0, -1.0, 0.0, 1.0, 7_000_000.0])
    resultat = _log_signe(valeurs)
    assert not resultat.isna().any()
    # The original sign must be preserved
    assert resultat.iloc[0] < 0
    assert resultat.iloc[4] > 0
    assert resultat.iloc[2] == 0.0


def test_log_signe_compresse_les_valeurs_extremes():
    """The transform must reduce the relative gap between a normal value and
    an extreme value (that is the whole point of the transform).
    """
    from src.anomaly.features import _log_signe

    valeurs = pd.Series([100_000.0, 100_000_000_000.0])  # ratio brut : 1 000 000x
    resultat = _log_signe(valeurs)
    ratio_brut = valeurs.iloc[1] / valeurs.iloc[0]
    ratio_apres_log = resultat.iloc[1] / resultat.iloc[0]
    assert ratio_apres_log < ratio_brut


def test_build_feature_matrix_transformation_log_desactivee_par_defaut():
    """Non-regression: the default behaviour (without transformation_log) must
    not change compared with the previous, already validated blocks.
    """
    from src.anomaly.features import build_feature_matrix

    df = pd.DataFrame({
        "uid": ["m1", "m2"],
        "montant": [100_000.0, 200_000.0],
        "dureeMois": [12.0, 24.0],
        "codeCPV": ["45000000", "45000000"],
    })
    df_defaut, _ = build_feature_matrix(df)
    df_explicite, _ = build_feature_matrix(df, transformation_log=False)
    pd.testing.assert_frame_equal(df_defaut, df_explicite)


def test_build_feature_matrix_transformation_log_change_les_valeurs():
    from src.anomaly.features import build_feature_matrix

    df = pd.DataFrame({
        "uid": ["m1", "m2"],
        "montant": [100_000.0, 200_000_000.0],
        "dureeMois": [12.0, 24.0],
        "codeCPV": ["45000000", "45000000"],
    })
    df_sans_log, _ = build_feature_matrix(df, transformation_log=False)
    df_avec_log, _ = build_feature_matrix(df, transformation_log=True)
    assert not df_sans_log["montant"].equals(df_avec_log["montant"])


def test_deduplicate_marches_garde_une_ligne_par_uid():
    from src.anomaly.features import deduplicate_marches

    df = pd.DataFrame({
        "uid": ["m1", "m1", "m2"],
        "montant": [100.0, 100.0, 200.0],
    })
    result = deduplicate_marches(df)
    assert len(result) == 2
    assert set(result["uid"]) == {"m1", "m2"}


def test_deduplicate_marches_sans_colonne_uid_ne_plante_pas():
    from src.anomaly.features import deduplicate_marches

    df = pd.DataFrame({"montant": [100.0, 200.0]})
    result = deduplicate_marches(df)
    assert len(result) == 2  # unchanged, no error


def test_stabilite_lof_mesure_profils_partages_et_recouvrement(synthetic_df):
    from src.anomaly.robustness import stabilite_lof

    doublons = synthetic_df.iloc[:10].copy()
    doublons["uid"] = [f"copie_{i}" for i in range(10)]
    doublons[["montant", "dureeMois"]] = [50_000.0, 6.0]  # ten identical profiles
    df = pd.concat([synthetic_df, doublons], ignore_index=True)

    res = stabilite_lof(df, voisinages=(10, 20), reference=20)
    assert res["n_marches"] == len(df)
    assert res["plus_grand_groupe_identique"] >= 10
    assert res["part_profils_partages"] >= 10 / len(df)
    assert res["jaccard_vs_reference"]["20"] == 1.0
    assert 0.0 <= res["jaccard_profils_uniques"] <= 1.0
