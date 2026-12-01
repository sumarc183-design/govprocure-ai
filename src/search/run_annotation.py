"""
Generates the CSV file to annotate manually (see src/search/annotation.py).

Run: python -m src.search.run_annotation

Produces annotation_a_remplir.csv at the project root, with the first 20
results of the full pipeline for each of the 4 "easy" test queries (80 rows
in total).

Extension beyond the initial annotation (32 rows, TOP_K=8) — see
docs/limitations.md, "Not done, to go further": TOP_K raised to 20 to cover
more depth per theme (down to rank 20 rather than only 8), with the same
already validated methodology (reading each `objet`, proposed judgement then
reviewed). Deliberately stays on the 4 "easy" queries (not the difficult
ones) to keep a reasonable manual reading volume — see docs/limitations.md
for the discussion of this scope trade-off.

Once the file is filled (`pertinent` column = 0 or 1 for every row), rerun
with --comparer to see the agreement rate with the keyword-based ground
truth:

    python -m src.search.run_annotation --comparer annotation_a_remplir.csv

Without a path, --comparer reads the completed, versioned annotations
(docs/annotations/annotations_pertinence_top20.csv, 80 rows). Generation
never writes to that file: it produces a draft annotation_a_remplir.csv,
ignored by Git, and refuses to overwrite an existing draft.

Sample size differentiated per theme (see
`src.search.evaluation.TAILLE_ECHANTILLON_PAR_THEME`): this script initially
drew a single sample of 50,000 for the 4 queries, which reproduced the same
slowness problem already met and fixed in run_evaluation.py (only
"cybersécurité" has a filter that reduces the volume; the other 3 themes
force the whole sample to be encoded). Fixed by reusing the same centralised
function as run_evaluation.py, rather than copying the logic once more.
"""

import sys
from pathlib import Path

from src.quality.loader import load_current_only
from src.search.annotation import (
    charger_annotations,
    comparer_annotation_vs_motscles,
    generer_fichier_annotation,
)
from src.search.engine import search
from src.search.evaluation import REQUETES_TEST, taille_echantillon_pour

CHEMIN_FICHIER = "annotation_a_remplir.csv"  # draft to fill, ignored by Git
CHEMIN_ANNOTATIONS = Path("docs/annotations/annotations_pertinence_top20.csv")  # completed annotations
TOP_K = 20


def generer():
    if Path(CHEMIN_FICHIER).exists():
        print(f"{CHEMIN_FICHIER} already exists: delete or rename it before regenerating "
              "(protection against overwriting annotations in progress).")
        return
    df = load_current_only(
        "data/raw/decp.parquet",
        columns=["uid", "objet", "montant", "acheteur_region_nom"],
    )
    df = df.dropna(subset=["objet"])

    resultats_par_requete = {}
    for rt in REQUETES_TEST:
        sample = df.sample(n=min(taille_echantillon_pour(rt.nom), len(df)), random_state=42)
        result, _ = search(sample, rt.requete, top_k=TOP_K)
        resultats_par_requete[rt.nom] = result
        print(f"  {rt.nom}: {len(result)} results")

    generer_fichier_annotation(resultats_par_requete, CHEMIN_FICHIER, top_k=TOP_K)
    print(f"\nGenerated file: {CHEMIN_FICHIER}")
    print("Open it (Excel, LibreOffice or a text editor) and fill the")
    print("'pertinent' column with 0 or 1 for each row, after reading the objet.")
    print(f"Then run: python -m src.search.run_annotation --comparer {CHEMIN_FICHIER}")


def comparer(chemin: Path = CHEMIN_ANNOTATIONS):
    try:
        df_annote = charger_annotations(str(chemin))
    except ValueError as e:
        print(f"Error: {e}")
        return
    except FileNotFoundError:
        print(f"File {chemin} not found.")
        return

    resultats = comparer_annotation_vs_motscles(df_annote, REQUETES_TEST)
    print(resultats.to_string(index=False))


if __name__ == "__main__":
    if "--comparer" in sys.argv:
        position = sys.argv.index("--comparer")
        chemin = sys.argv[position + 1] if len(sys.argv) > position + 1 else CHEMIN_ANNOTATIONS
        comparer(Path(chemin))
    else:
        generer()
