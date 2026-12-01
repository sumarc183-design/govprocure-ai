"""
Smoke test for the Streamlit dashboard.

Does NOT test the actual rendering of the interface (needs a real Streamlit
context + browser, beyond pytest's scope) — only checks that the module
imports without error, which already catches most syntax errors, broken
imports or missing dependencies.

Manual testing of the interface itself (rendering, interactions, search tab
with the real embedding model) is documented as a step to validate locally,
see docs/limitations.md.
"""

import importlib


def test_dashboard_app_imports_without_error():
    """If this test fails, the app will crash when `streamlit run` starts."""
    import src.dashboard.app  # noqa: F401
    importlib.reload(src.dashboard.app)
