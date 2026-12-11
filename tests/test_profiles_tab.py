"""The profiles tab shows a buyer, then a supplier, from the built file."""

import json

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from src.dashboard.profiles_tab import REPORT


def _tab():
    from src.dashboard.profiles_tab import onglet_profils
    onglet_profils()


def test_buyer_then_supplier():
    rapport = json.loads(REPORT.read_text(encoding="utf-8"))
    at = AppTest.from_function(_tab, default_timeout=30)
    at.run()
    assert not at.exception
    assert at.subheader[0].value == rapport["buyers"][0]["name"]
    assert at.metric[0].value == f"{rapport['buyers'][0]['contracts']:,}"
    assert "never evidence of a wrongdoing" in at.info[0].value

    at.radio[0].set_value("Supplier").run()
    assert not at.exception
    assert at.subheader[0].value == rapport["suppliers"][0]["name"]
    assert any("co-contractors" in m.value for m in at.markdown)
