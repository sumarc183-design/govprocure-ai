"""Smoke test for the benchmark module — only checks the import; the
benchmark itself is a manual measurement script (see docs/limitations.md for
the results), not a function to unit-test.
"""


def test_benchmark_importe_sans_erreur():
    import src.search.benchmark  # noqa: F401
