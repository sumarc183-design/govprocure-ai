import numpy as np

from src.search.embeddings_search import (
    charger_cache_embeddings,
    empreinte_texte,
    identifier_textes_manquants,
    sauver_cache_embeddings,
)


def test_charger_cache_fichier_absent_retourne_dict_vide(tmp_path):
    """First run: the cache file does not exist yet.
    This is not an error, just an empty cache.
    """
    assert charger_cache_embeddings(tmp_path / "cache_inexistant.npz") == {}


def test_sauver_puis_charger_cache_conserve_les_vecteurs(tmp_path):
    chemin = tmp_path / "cache.npz"
    sauver_cache_embeddings({"t1": np.array([0.1, 0.2, 0.3]), "t2": np.array([0.4, 0.5, 0.6])}, chemin)

    cache_charge = charger_cache_embeddings(chemin)
    assert set(cache_charge.keys()) == {"t1", "t2"}
    np.testing.assert_array_almost_equal(cache_charge["t1"], [0.1, 0.2, 0.3])


def test_sauver_cache_cree_le_dossier_parent_sans_fichier_temporaire(tmp_path):
    chemin = tmp_path / "sous_dossier" / "cache.npz"
    sauver_cache_embeddings({"t1": np.array([1.0])}, chemin)
    assert chemin.exists()
    # filelock removes the lock file on Windows but leaves it on Linux.
    assert {p.name for p in chemin.parent.iterdir()} - {"cache.npz.lock"} == {"cache.npz"}


def test_cache_d_un_autre_modele_est_ignore(tmp_path):
    chemin = tmp_path / "cache.npz"
    sauver_cache_embeddings({"t1": np.array([1.0])}, chemin, model_name="autre-modele")
    assert charger_cache_embeddings(chemin) == {}
    assert set(charger_cache_embeddings(chemin, model_name="autre-modele")) == {"t1"}


def test_ancien_format_sans_metadonnees_est_ignore(tmp_path):
    chemin = tmp_path / "cache.npz"
    np.savez(chemin, marche_1=np.array([1.0]))  # format 1: keyed by uid, no metadata
    assert charger_cache_embeddings(chemin) == {}


def test_ecritures_successives_fusionnees(tmp_path):
    """Two sessions loaded the same cache, then each saves its own new
    vectors: the second save must not erase the first one's."""
    chemin = tmp_path / "cache.npz"
    sauver_cache_embeddings({"commun": np.array([0.0])}, chemin)

    session_a = charger_cache_embeddings(chemin)
    session_b = charger_cache_embeddings(chemin)
    session_a["a"] = np.array([1.0])
    session_b["b"] = np.array([2.0])
    sauver_cache_embeddings(session_a, chemin)
    sauver_cache_embeddings(session_b, chemin)

    assert set(charger_cache_embeddings(chemin)) == {"commun", "a", "b"}


def test_empreinte_change_quand_le_texte_change():
    assert empreinte_texte("Travaux de voirie") == empreinte_texte("Travaux de voirie")
    assert empreinte_texte("Travaux de voirie") != empreinte_texte("Travaux de voirie communale")


def test_identifier_textes_manquants_sans_doublon_dans_l_ordre():
    cache = {"b": np.array([1.0])}
    assert identifier_textes_manquants(["a", "b", "c", "a"], cache) == ["a", "c"]
    assert identifier_textes_manquants(["b"], cache) == []


def test_ecritures_simultanees_gardent_les_deux_ajouts(tmp_path, monkeypatch):
    """Two writers overlap for real: each read is slowed down, so that without
    a lock both would start from the same content."""
    import threading
    import time

    from src.search import embeddings_search

    chemin = tmp_path / "cache.npz"
    sauver_cache_embeddings({"commun": np.array([0.0])}, chemin)
    lecture = embeddings_search.charger_cache_embeddings

    def lecture_lente(*args, **kwargs):
        contenu = lecture(*args, **kwargs)
        time.sleep(0.3)
        return contenu

    monkeypatch.setattr(embeddings_search, "charger_cache_embeddings", lecture_lente)
    depart = threading.Barrier(2)

    def ecrire(cle):
        depart.wait()
        embeddings_search.sauver_cache_embeddings({cle: np.array([1.0])}, chemin)

    fils = [threading.Thread(target=ecrire, args=(cle,)) for cle in ("a", "b")]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join()
    assert set(lecture(chemin)) == {"commun", "a", "b"}
