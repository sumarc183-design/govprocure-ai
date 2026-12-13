"""
Dashboard tab: map by buyer's departement and national trends, read from
reports/trends.json (built on the full dataset by python -m src.trends.build)
and drawn on data/geo/departements.geojson (Natural Earth, public domain).
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[2]
REPORT = RACINE / "reports" / "trends.json"
GEO = RACINE / "data" / "geo" / "departements.geojson"
COLOR = "#257de0"
GREY = "#8a8984"
NO_DATA = "#d9d8d4"
NOUVEAU_FORMAT = 2024     # sources and fields change with the 2024 data format
MIN_CONNUS = 200          # fewer filled bid counts: no share shown
MIN_COUVERTURE = 0.5      # national or departement line: bid count filled for at least half
# label: (field, format, is a share of filled bid counts)
INDICATEURS = {
    "Single-bid share": ("single_bid_rate", ".0%", True),
    "Awarded without competition": ("without_competition", ".1%", False),
    "Median amount (€)": ("amount_median", ",.0f", False),
    "Contracts": ("contracts", ",", False),
}


@st.cache_data
def _donnees() -> tuple[dict, dict]:
    return (json.loads(REPORT.read_text(encoding="utf-8")),
            json.loads(GEO.read_text(encoding="utf-8")))


def tableau_departements(rapport: dict, annee: str, champ: str, part_des_connus: bool) -> pd.DataFrame:
    lignes = []
    for code, d in rapport["departements"].items():
        v = d.get(annee, {})
        valeur = v.get(champ)
        if part_des_connus and v.get("single_bid_known", 0) < MIN_CONNUS:
            valeur = None
        lignes.append({"code": code, "Departement": d["name"], "Region": d["region"],
                       "value": valeur, "Contracts": v.get("contracts", 0),
                       "Filled bid counts": v.get("single_bid_known", 0)})
    return pd.DataFrame(lignes).sort_values("code").reset_index(drop=True)


def series(rapport: dict, code: str | None) -> pd.DataFrame:
    lignes = []
    sources = [("France", rapport["national"])]
    if code:
        sources.append((rapport["departements"][code]["name"], rapport["departements"][code]))
    for nom, d in sources:
        for a in rapport["years"]:
            v = d.get(str(a))
            if not v:
                continue
            connus = v["single_bid_known"]
            lignes.append({"Series": nom, "Year": a, "Contracts": v["contracts"],
                           "Median amount (€)": v["amount_median"],
                           "Awarded without competition": v["without_competition"],
                           "Single-bid share": v["single_bid_rate"]
                           if connus >= MIN_CONNUS and connus >= MIN_COUVERTURE * v["contracts"] else None,
                           "Bid count filled": connus / v["contracts"] if v["contracts"] else None})
    return pd.DataFrame(lignes)


def _carte(geo: dict, table: pd.DataFrame, label: str, fmt: str) -> alt.TopLevelMixin:
    fond = alt.Data(values=geo["features"])
    champs = ["value", "Departement", "Contracts", "Filled bid counts"]
    base = alt.Chart(fond).transform_lookup(
        lookup="properties.code", from_=alt.LookupData(table, "code", champs))
    vides = base.transform_filter("datum.value == null").mark_geoshape(
        fill=NO_DATA, stroke="white", strokeWidth=0.5).encode(
        tooltip=[alt.Tooltip("Departement:N"), alt.Tooltip("Contracts:Q", format=",")])
    pleins = base.transform_filter("datum.value != null").mark_geoshape(
        stroke="white", strokeWidth=0.5).encode(
        color=alt.Color("value:Q", title=label, scale=alt.Scale(scheme="blues", zero=False),
                        legend=alt.Legend(format=fmt, orient="bottom", gradientLength=260)),
        tooltip=[alt.Tooltip("Departement:N"), alt.Tooltip("value:Q", title=label, format=fmt),
                 alt.Tooltip("Contracts:Q", format=","),
                 alt.Tooltip("Filled bid counts:Q", format=",")])
    carte = alt.layer(vides, pleins).project(type="conicConformal", parallels=[44, 49], rotate=[-3, 0, 0])
    return carte.properties(height=520)


def _courbe(df: pd.DataFrame, colonne: str, fmt: str, couleurs: alt.Scale, legende: bool) -> alt.TopLevelMixin:
    lignes = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{colonne}:Q", title=None, axis=alt.Axis(format=fmt, tickCount=4)),
        color=alt.Color("Series:N", scale=couleurs,
                        legend=alt.Legend(orient="top", title=None) if legende else None),
        tooltip=["Series", "Year", alt.Tooltip(f"{colonne}:Q", format=fmt)],
    )
    rupture = alt.Chart(pd.DataFrame({"Year": [NOUVEAU_FORMAT]})).mark_rule(
        color=GREY, strokeDash=[4, 4]).encode(x="Year:O")
    return alt.layer(rupture, lignes).properties(title=colonne, height=230)


def onglet_tendances():
    rapport, geo = _donnees()
    st.header("Map and trends")
    st.caption(f"Built on the full dataset, by departement of the buyer and year of notification; "
               f"contracts notified up to {rapport['data']['latest_notification']}.")
    st.warning(
        "The data changed format in 2024: new sources, new procedure labels, and a bid count "
        "filled for about 80% of contracts instead of under a quarter. Shares before and after "
        "2024 do not compare; the map therefore starts in 2024."
    )

    gauche, droite = st.columns([2, 1])
    label = gauche.radio("Indicator", list(INDICATEURS), horizontal=True)
    derniere = rapport["years"][-1]
    annees = [str(a) for a in rapport["years"] if a >= NOUVEAU_FORMAT]
    annee = droite.selectbox("Year", annees, index=max(0, len(annees) - 2),
                             format_func=lambda a: f"{a} (still being published)" if int(a) == derniere else a)
    champ, fmt, part = INDICATEURS[label]
    table = tableau_departements(rapport, annee, champ, part)
    st.altair_chart(_carte(geo, table, label, fmt), width="stretch")
    st.caption(
        "Metropolitan France; overseas departements are in the table below. "
        + (f"Grey: fewer than {MIN_CONNUS} contracts with a filled bid count. " if part else "")
        + "A darker departement is a question to ask about its buyers and its markets, "
        "**never evidence of a wrongdoing**."
    )
    with st.expander("Table of all departements"):
        vue = table.drop(columns=["code", label], errors="ignore").rename(columns={"value": label})
        st.dataframe(vue, hide_index=True, width="stretch",
                     column_config={label: st.column_config.NumberColumn(
                         format="percent" if "%" in fmt else "localized")})

    st.subheader("Trends by year")
    noms = {code: f"{d['name']} ({code})" for code, d in sorted(rapport["departements"].items())}
    code = st.selectbox("Compare France with a departement", [None, *noms],
                        format_func=lambda c: "—" if c is None else noms[c])
    df = series(rapport, code)
    couleurs = alt.Scale(domain=["France"] + ([rapport["departements"][code]["name"]] if code else []),
                         range=[COLOR, "#e07b39"][: 1 + bool(code)])
    graphes = [("Contracts", "~s"), ("Median amount (€)", ",.0f"),
               ("Awarded without competition", ".1%"), ("Single-bid share", ".0%"),
               ("Bid count filled", ".0%")]
    for i in range(0, len(graphes), 2):
        colonnes = st.columns(2)
        for col, (colonne, f) in zip(colonnes, graphes[i:i + 2]):
            col.altair_chart(_courbe(df, colonne, f, couleurs, legende=bool(code)), width="stretch")
    st.caption(f"Dashed line: the 2024 change of format. {derniere} is still being published. "
               f"Single-bid shares are drawn only where the bid count is filled for at least "
               f"{MIN_COUVERTURE:.0%} of contracts and at least {MIN_CONNUS} times.")
