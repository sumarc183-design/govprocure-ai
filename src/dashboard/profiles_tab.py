"""
Dashboard tab: buyer and supplier profiles, read from reports/profiles.json
(built on the full dataset by python -m src.profiles.build).
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORT = Path(__file__).resolve().parents[2] / "reports" / "profiles.json"
COLOR = "#257de0"


@st.cache_data
def _profils() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def _euros(x) -> str:
    if x is None:
        return "—"
    for seuil, unite in ((1e9, "bn"), (1e6, "M"), (1e3, "k")):
        if round(abs(x) / seuil * 10) >= 10:
            return f"€{x / seuil:,.1f}{unite}"
    return f"€{x:,.0f}"


def _part(x: float) -> str:
    return "<1%" if 0 < x < 0.005 else f"{x:.0%}"


def onglet_profils():
    rapport = _profils()
    national = rapport["national"]
    st.header("Buyer and supplier profiles")
    st.caption("Built on the full dataset, not on the demo sample: the 500 buyers and the 500 "
               "suppliers with the most contracts, identified by a valid SIRET")

    sorte = st.radio("Profile of", ["Buyer", "Supplier"], horizontal=True)
    liste = rapport["buyers" if sorte == "Buyer" else "suppliers"]
    choix = st.selectbox(
        f"{sorte} (type to search)", range(len(liste)),
        format_func=lambda i: f"{liste[i]['name']} — {liste[i]['id']}",
    )
    p = liste[choix]
    st.subheader(p["name"])
    st.caption(f"SIRET {p['id']} · {p['region'] or 'region unknown'}")

    col1, col2, col3 = st.columns(3)
    col1.metric("Contracts", f"{p['contracts']:,}")
    col2.metric("Median amount", _euros(p["amount_median"]),
                help=f"Median of all contracts: {_euros(national['amount_median'])}")
    sb = p["single_bid"]
    col3.metric("Single bid", "—" if sb["rate"] is None else f"{sb['rate']:.0%}",
                help=f"Among its {sb['known']:,} competitive contracts with a filled bid count; "
                     f"{national['single_bid_rate']:.0%} over all such contracts")

    par_an = pd.DataFrame({"Year": list(p["per_year"]), "Contracts": list(p["per_year"].values())})
    if len(par_an):
        st.altair_chart(
            alt.Chart(par_an).mark_bar(color=COLOR, cornerRadiusEnd=4, size=26).encode(
                x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Contracts:Q", title="Contracts notified", axis=alt.Axis(tickCount=4)),
                tooltip=["Year", "Contracts"],
            ).properties(height=200),
            width="stretch",
        )
        st.caption("By year of notification; the last year is still being published.")

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("**Main purchase categories**" if sorte == "Buyer" else "**Main categories sold**")
        st.table(pd.DataFrame([{"CPV division": d["name"], "Share": _part(d["share"])}
                               for d in p["divisions"]]).set_index("CPV division"))
    with droite:
        st.markdown("**Main suppliers**" if sorte == "Buyer" else "**Main buyers**")
        if p["counterparts"]:
            st.table(pd.DataFrame([
                {"Name": c["name"], "Contracts": f"{c['contracts']:,}",
                 "Share of amount": "—" if c["share_of_amount"] is None
                 else f"{c['share_of_amount']:.1%}"}
                for c in p["counterparts"]]).set_index("Name"))
        else:
            st.caption("No counterpart with a valid SIRET.")

    notes = [
        f"Total of plausible amounts: {_euros(p['amount_total'])}"
        + (f"; {p['implausible_amounts']:,} amounts left out (negative, zero or above €1bn)"
           if p["implausible_amounts"] else ""),
        f"Contracts awarded without publicity or competition: {p['without_competition']:.1%} "
        f"(all contracts: {national['without_competition']:.1%})",
    ]
    if sorte == "Supplier":
        notes.append("A contract won with co-contractors counts in full for each of them.")
    st.markdown("\n".join(f"- {n}" for n in notes))
    st.info(
        "A profile describes what the open data says, over every year at once. A single-bid "
        "share or a main supplier above the average depends on the purchase categories and on "
        "the market: it is a question to ask, **never evidence of a wrongdoing**."
    )
