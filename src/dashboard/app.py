"""
GovProcure AI dashboard — brings blocks 1 (quality), 2 (anomalies) and 3
(search), the single-bid study and the buyer and supplier profiles together in a single Streamlit interface.

Run: streamlit run src/dashboard/app.py

Deliberately simple choice, consistent with the roadmap (block 4 = assembly,
not new technical research): a single page with tabs rather than several
separate Streamlit pages, to avoid loading the data several times across
pages.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Makes src.* importable when `streamlit run` is launched from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.anomaly.detection import detect_lof, explain_isolation_forest
from src.anomaly.explanation import tableau
from src.dashboard.export import csv_securise
from src.dashboard.profiles_tab import onglet_profils
from src.dashboard.single_bid_tab import onglet_candidat_unique
from src.dashboard.trends_tab import onglet_tendances
from src.quality.audit import run_full_audit
from src.quality.loader import load_contracts, load_current_only
from src.search.engine import search

FULL_DATA_PATH = "data/raw/decp.parquet"
DEMO_DATA_PATH = "data/demo/decp_demo.parquet"

# Full file (3.14M contracts, not versioned) when present; otherwise the versioned
# 20,000-contract sample (online demo), with its precomputed embeddings.
# GOVPROCURE_DEMO=1 forces the demo mode (browser test of the demo in CI or locally).
DEMO_MODE = os.environ.get("GOVPROCURE_DEMO") == "1" or not Path(FULL_DATA_PATH).exists()
DATA_PATH = DEMO_DATA_PATH if DEMO_MODE else FULL_DATA_PATH
EMBEDDINGS_CACHE_PATH = "data/demo/embeddings_demo.npz" if DEMO_MODE else "data/processed/embeddings_cache.npz"

st.set_page_config(page_title="GovProcure AI", layout="wide")


@st.cache_data
def charger_donnees_qualite() -> pd.DataFrame:
    """Loads the columns needed for the quality audit.

    Cached: without it, Streamlit reloads the full Parquet file at every
    interaction (each click reruns the script), which would be far too slow
    on a 3M-row file.
    """
    from src.quality.loader import CORE_COLUMNS

    return load_current_only(DATA_PATH, columns=CORE_COLUMNS)


@st.cache_data
def charger_donnees_recherche() -> pd.DataFrame:
    """One row per contract, with the columns needed for search."""
    df = load_contracts(
        DATA_PATH,
        columns=["uid", "objet", "montant", "acheteur_region_nom", "dureeMois", "codeCPV"],
    )
    return df.dropna(subset=["objet"])


def echantillon_de_marches(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Fixed sample of `n` contracts from an already deduplicated dataframe.

    Sorted by uid first, so the sample does not depend on the row order of
    the file; the whole dataframe is returned when it is smaller than `n`.
    """
    ordonne = df.sort_values("uid", kind="mergesort")
    if len(ordonne) <= n:
        return ordonne
    return ordonne.sample(n=n, random_state=42)


def onglet_qualite():
    st.header("Data quality")
    st.caption(
        "Score per column: 1 = complete with no structural anomaly detected. "
        "See docs/limitations.md for the full methodology."
    )

    with st.spinner("Loading and auditing the data..."):
        df = charger_donnees_qualite()
        reports = run_full_audit(df)

    lignes = []
    for col, r in sorted(reports.items(), key=lambda x: x[1].quality_score):
        lignes.append({
            "Column": col,
            "Quality score": r.quality_score,
            "% missing": round(r.missing_rate * 100, 2),
            "Detected problems": "; ".join(r.issues) if r.issues else "-",
        })

    st.dataframe(pd.DataFrame(lignes), width="stretch", hide_index=True)
    st.caption(
        f"{len(df):,} rows analysed, i.e. {df['uid'].nunique():,} contracts "
        "(one row per contract and supplier; current version only)."
    )


def onglet_anomalies():
    st.header("Anomaly detection")
    st.caption(
        "⚠️ A detected anomaly is never evidence of fraud — "
        "only a prioritisation of cases to review."
    )

    maximum = 20_000 if DEMO_MODE else 50_000
    taille_echantillon = st.slider(
        "Number of contracts analysed", 1_000, maximum, min(20_000, maximum), step=1_000,
        help="LOF is memory-hungry on large volumes (see docs/limitations.md) "
        "— the size is deliberately limited here.",
    )

    if st.button("Run the detection"):
        with st.spinner("Loading the data..."):
            df = load_contracts(
                DATA_PATH, columns=["uid", "montant", "dureeMois", "codeCPV"]
            ).dropna(subset=["montant", "codeCPV"])
            sample = echantillon_de_marches(df, taille_echantillon)

        with st.spinner("Isolation Forest..."):
            result_if, explications = explain_isolation_forest(sample, contamination=0.05)
        with st.spinner("Local Outlier Factor..."):
            result_lof = detect_lof(sample, contamination=0.05)

        n_accord = (result_if["is_anomaly_iforest"] & result_lof["is_anomaly_lof"]).sum()
        n_union = (result_if["is_anomaly_iforest"] | result_lof["is_anomaly_lof"]).sum()
        taux_accord = round(n_accord / n_union, 3) if n_union > 0 else 0.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Anomalies (Isolation Forest)", int(result_if["is_anomaly_iforest"].sum()))
        col2.metric("Anomalies (LOF)", int(result_lof["is_anomaly_lof"].sum()))
        col3.metric("Agreement rate between the 2 methods", f"{taux_accord*100:.1f}%")

        st.caption(
            "A low agreement rate is normal and expected: the two methods "
            "detect different kinds of anomalies (see docs/decisions.md)."
        )
        st.caption(
            "LOF alerts depend on its settings: with 10 or 50 neighbours instead of 20, only about "
            "a third of the alerts stay the same, and 15% of contracts share their exact profile "
            "with another one. Treat them as leads to review, not as a stable list "
            "(see docs/limitations.md)."
        )

        st.subheader("Top 10 anomalies (Isolation Forest)")
        top_if = result_if.nsmallest(10, "anomaly_score_iforest")
        raisons = top_if[["uid"]].rename(columns={"uid": "Contract"}).join(tableau(explications))
        st.table(raisons.set_index("Contract"))
        st.caption(
            "Main reason: the feature that, set back to the median of the analysed contracts, "
            "makes the contract look most normal to the model. It explains why the model flags "
            "the contract, not whether the contract is wrong."
        )


def onglet_recherche():
    st.header("Contract search")
    st.caption(
        "Hybrid search: strict filters (region, amount) + BM25 + "
        "semantic embeddings, fused with Reciprocal Rank Fusion. Queries are in French, like the data. "
        "See docs/decisions.md for the full architecture."
    )

    requete = st.text_input(
        "Natural-language query (in French)",
        placeholder="e.g. marchés de cybersécurité en Île-de-France de montant élevé",
    )
    if DEMO_MODE:
        taille_echantillon = 20_000  # the whole sample: its embeddings are already computed
    else:
        taille_echantillon = st.slider(
            "Number of contracts searched", 5_000, 200_000, 100_000, step=5_000,
        )

    if requete and st.button("Search"):
        with st.spinner("Loading the data..."):
            df = charger_donnees_recherche()
            sample = echantillon_de_marches(df, taille_echantillon)

        with st.spinner("Searching (the first run downloads the embedding model)..."):
            result, explication = search(sample, requete, top_k=20,
                                         cache_embeddings_path=EMBEDDINGS_CACHE_PATH,
                                         cache_lecture_seule=DEMO_MODE)

        st.subheader("Applied criteria")
        col1, col2, col3 = st.columns(3)
        col1.metric("Filtered region", explication["region_filtree"] or "—")
        col2.metric("High amount requested", "Yes" if explication["montant_eleve_qualitatif"] else "No")
        col3.metric("Contracts after strict filter", explication["n_marches_apres_filtre_strict"])
        st.caption(f"Interpreted search text: “{explication['texte_recherche']}”")

        faible = explication.get("correspondance_faible")
        if faible:
            st.warning(
                "Weak match: no contract is semantically close to this query "
                f"(best similarity {explication['meilleur_score_embeddings']:.2f}, below 0.73). "
                "The results below are probably off-topic."
            )
        elif faible is None:
            st.info(
                "Match not assessed: the weak-match check is only calibrated for text queries "
                "without a region or amount filter. Judge the relevance of the results yourself."
            )
        else:
            st.caption(
                f"Match check passed (best similarity {explication['meilleur_score_embeddings']:.2f}, "
                "at least 0.73): the topic exists in the data, not every result is relevant."
            )
        st.subheader(f"Results ({len(result)})")
        if len(result) == 0:
            st.info("No results. Try a less restrictive query.")
        else:
            colonnes_affichees = [c for c in ["objet", "montant", "acheteur_region_nom", "rrf_score"] if c in result.columns]
            st.dataframe(result[colonnes_affichees], width="stretch", hide_index=True)

            csv = csv_securise(result[colonnes_affichees])
            st.download_button(
                "Export as CSV", csv, "search_results.csv", "text/csv",
            )


def main():
    st.title("GovProcure AI")
    st.caption("French public procurement analysis platform — open public procurement data")
    if DEMO_MODE:
        st.info(
            "Online demo on a **fixed random sample of 20,000 contracts** (current version), "
            "drawn from the 3.14 million DECP rows. The quality and anomaly figures refer to "
            "this sample. The full project runs locally: see the "
            "[GitHub repository](https://github.com/sumarc183-design/govprocure-ai). "
            "Source: data.gouv.fr, Données essentielles de la commande publique "
            "(Licence Ouverte / Open Licence 2.0)."
        )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["Data quality", "Anomaly detection", "Search", "Single-bid risk", "Profiles", "Map and trends"])
    with tab1:
        onglet_qualite()
    with tab2:
        onglet_anomalies()
    with tab3:
        onglet_recherche()
    with tab4:
        onglet_candidat_unique()
    with tab5:
        onglet_profils()
    with tab6:
        onglet_tendances()


if __name__ == "__main__":
    main()
