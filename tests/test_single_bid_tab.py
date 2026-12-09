"""The single-bid tab shows the published report, whatever the data available."""

import json

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src.dashboard.single_bid_tab import REPORT


def _tab():
    from src.dashboard.single_bid_tab import onglet_candidat_unique
    onglet_candidat_unique()


def test_tab_shows_the_final_test_and_follows_the_share_reviewed():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    final = report["final_test"]
    model = final["results"][report["development"]["selected"]]
    at = AppTest.from_function(_tab, default_timeout=30)
    at.run()
    assert not at.exception
    assert [m.value for m in at.metric] == [
        f"{final['test']['contracts']:,}", f"{final['test']['single_bid_rate']:.1%}",
        f"{model['auc']:.3f}"]
    assert "never evidence of favouritism" in at.info[0].value

    at.radio[0].set_value(0.05).run()
    first = model["capture"][0]
    assert f"{first['contracts_reviewed']:,} tenders" in at.info[0].value
