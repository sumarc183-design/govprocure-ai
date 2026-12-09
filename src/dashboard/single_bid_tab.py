"""
Dashboard tab: single-bid risk, read from reports/single_bid.json.

Aggregated figures only, so the online demo shows the study without the full
dataset or the model (python -m src.prediction.single_bid).
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORT = Path(__file__).resolve().parents[2] / "reports" / "single_bid.json"
MODEL_COLOR, RULE_COLOR = "#257de0", "#8a8984"
RULES = {"rule_buyer_history": "Buyer's earlier single-bid rate",
         "rule_procedure_cpv": "Procedure and purchase category"}


def onglet_candidat_unique():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    development, final = report["development"], report["final_test"]
    selected, results = development["selected"], final["results"]
    gain = results["gain_over_best_rule"]
    names = {selected: "Model (gradient boosting)", **RULES}
    order = [names[selected], RULES[gain["rule"]],
             *[name for key, name in RULES.items() if key != gain["rule"]]]
    test = final["test"]

    st.header("Single-bid risk")
    st.caption("Results of a study on the full dataset, aggregated: no contract or buyer is shown")
    st.markdown(
        "A competitive tender that receives **a single bid** had no real competition. From what "
        "the buyer knows before the bids arrive (procedure, purchase category, amount, duration, "
        "clauses, region, kind of buyer, and its single-bid rate in earlier years), the model "
        "ranks tenders by that risk. It was chosen on 2024, then trained on 2021-2024 and tested "
        "once on the contracts notified in 2025."
    )

    auc = results[selected]["auc"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Competitive contracts in 2025", f"{test['contracts']:,}")
    col2.metric("Single bid", f"{test['single_bid_rate']:.1%}")
    col3.metric("AUC of the model", f"{auc:.3f}", f"{gain['value']:+.3f} vs best simple rule")

    st.subheader("Which tenders should get a second look?")
    part = st.radio(
        "Share of tenders reviewed, highest risk first",
        options=[c["share_reviewed"] for c in results[selected]["capture"]],
        format_func=lambda value: f"{value:.0%}", index=1, horizontal=True,
    )
    rows = []
    for key in names:
        c = next(c for c in results[key]["capture"] if c["share_reviewed"] == part)
        rows.append({"Method": names[key], "Share found": c["single_bid_found"],
                     "Precision": c["precision"], "Is model": key == selected})
    found = pd.DataFrame(rows)
    base = alt.Chart(found).encode(
        y=alt.Y("Method:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=240, ticks=False, domain=False)),
        x=alt.X("Share found:Q", title="Single-bid tenders found",
                scale=alt.Scale(domain=[0, 0.5]), axis=alt.Axis(format="%", tickCount=5)),
        tooltip=["Method", alt.Tooltip("Share found:Q", format=".1%"),
                 alt.Tooltip("Precision:Q", format=".1%")],
    )
    bars = base.mark_bar(size=22, cornerRadiusEnd=4).encode(
        color=alt.condition("datum['Is model']", alt.value(MODEL_COLOR), alt.value(RULE_COLOR)))
    labels = base.mark_text(align="left", dx=6, fontSize=13, color=RULE_COLOR).encode(
        text=alt.Text("Share found:Q", format=".0%"))
    st.altair_chart((bars + labels).properties(height=170), width="stretch")

    model = next(c for c in results[selected]["capture"] if c["share_reviewed"] == part)
    st.info(
        f"Reviewing the top {part:.0%} means {model['contracts_reviewed']:,} tenders, of which "
        f"{model['precision']:.0%} got a single bid, against {test['single_bid_rate']:.0%} "
        "overall. A high score is a reason to widen publicity or check the specifications, "
        "**never evidence of favouritism**."
    )

    low, high = results[selected]["auc_95"]
    st.markdown(
        f"AUC is the chance that a single-bid tender is ranked above another one (0.5 = random). "
        f"On 2025: {auc:.3f}, 95% interval {low:.3f} to {high:.3f}; gain over the best simple rule "
        f"{gain['value']:+.3f} ({gain['95'][0]:+.3f} to {gain['95'][1]:+.3f}), resampling buyers. "
        f"On the 2024 selection year, with less training data: "
        f"{development['results'][selected]['auc']:.3f} against "
        f"{max(development['results'][k]['auc'] for k in RULES):.3f}."
    )

    st.subheader("Limits")
    st.markdown(
        "- Only contracts whose bid count is filled are used, about four in ten: the others may "
        "differ.\n"
        "- The awarded amount stands in for the estimated amount, which is not published.\n"
        "- Contracts awarded without publicity or competition are left out: they get one bid "
        "by design.\n"
        "- Far more contracts are published from 2024 on, so the earlier years weigh little."
    )
