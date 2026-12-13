"""
Browser test of the online demo path: the dashboard on the versioned demo
sample, from the first screen to the CSV export.

Runs only when GOVPROCURE_DEMO_BROWSER_TEST=1 (CI job `demo-browser`, which
installs the demo manifest src/dashboard/requirements.txt, or locally). The
dashboard is forced into demo mode with GOVPROCURE_DEMO=1, so the test does
not depend on the full dataset.
"""

import csv
import io
import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("GOVPROCURE_DEMO_BROWSER_TEST") != "1",
    reason="set GOVPROCURE_DEMO_BROWSER_TEST=1 to run the demo browser test",
)

FORMULE = ("=", "+", "-", "@", "\t", "\r")


def _port_libre() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def url_demo():
    port = _port_libre()
    env = {**os.environ, "GOVPROCURE_DEMO": "1"}
    processus = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py",
         "--server.port", str(port), "--server.headless", "true"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://localhost:{port}"
    for _ in range(180):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except Exception:
            time.sleep(1)
    else:
        processus.kill()
        pytest.fail("The Streamlit server did not start in time.")
    yield url
    processus.kill()


def test_parcours_demo_qualite_anomalies_recherche_export(url_demo, tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        navigateur = p.chromium.launch()
        page = navigateur.new_page(accept_downloads=True, viewport={"width": 1400, "height": 1000})
        try:
            page.goto(url_demo, timeout=180_000)
            page.get_by_text("Online demo on a").wait_for(timeout=180_000)
            page.get_by_text("rows analysed").wait_for(timeout=180_000)

            page.get_by_role("tab", name="Anomaly detection").click()
            page.get_by_role("button", name="Run the detection").click()
            page.get_by_text("Top 10 anomalies (Isolation Forest)").wait_for(timeout=180_000)
            page.get_by_text("LOF alerts depend on its settings").wait_for(timeout=10_000)
            page.get_by_text("Main reason: the feature that").wait_for(timeout=10_000)

            page.get_by_role("tab", name="Search").click()
            champ = page.get_by_label("Natural-language query (in French)")
            champ.fill("marchés de restauration scolaire et cantine")
            champ.press("Enter")
            page.locator("[data-testid=stBaseButton-secondary]", has_text="Search").click()
            page.get_by_text("Results (").wait_for(timeout=300_000)

            with page.expect_download(timeout=60_000) as telechargement:
                page.get_by_role("button", name="Export as CSV").click()
            chemin = tmp_path / "export.csv"
            telechargement.value.save_as(chemin)
            lignes = list(csv.reader(io.StringIO(chemin.read_text(encoding="utf-8"))))
            assert lignes[0][0] == "objet" and len(lignes) > 1
            textes = [i for i, nom in enumerate(lignes[0]) if nom in {"objet", "acheteur_region_nom"}]
            assert not any(ligne[i].startswith(FORMULE) for ligne in lignes[1:] for i in textes)

            champ.fill("recette de la tarte aux pommes")
            champ.press("Enter")
            page.locator("[data-testid=stBaseButton-secondary]", has_text="Search").click()
            page.get_by_text("Weak match").wait_for(timeout=300_000)

            page.get_by_role("tab", name="Single-bid risk").click()
            page.get_by_text("never evidence of favouritism").wait_for(timeout=30_000)

            page.get_by_role("tab", name="Profiles").click()
            page.get_by_text("never evidence of a wrongdoing").wait_for(timeout=30_000)

            page.get_by_role("tab", name="Map and trends").click()
            page.get_by_text("Trends by year").wait_for(timeout=30_000)
        except Exception:
            page.screenshot(path=str(tmp_path / "echec_demo.png"), full_page=True)
            raise
        finally:
            navigateur.close()
