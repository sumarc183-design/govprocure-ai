"""
Builds the versioned demo dataset used by the online demo.

Run (after downloading data/raw/decp.parquet, see the README):

    python -m src.dashboard.build_demo_data

Produces, in data/demo/:
- decp_demo.parquet: a fixed random sample (seed 42) of N_DEMO contracts
  (uids) in their current version, with all their supplier rows and the
  CORE_COLUMNS columns;
- embeddings_demo.npz: MiniLM embeddings of their subject (cache format 2,
  keyed by text fingerprint), precomputed and stored as float16, so that the
  demo only encodes the query. The dashboard opens it read-only.

The DECP data is published under the Licence Ouverte / Open Licence 2.0
(Etalab): reuse is free, provided the source is credited (data.gouv.fr,
Données essentielles de la commande publique).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.contracts import dedupliquer_par_marche
from src.quality.loader import CORE_COLUMNS, load_current_only
from src.search.embeddings_search import (
    EmbeddingIndex,
    charger_cache_embeddings,
    sauver_cache_embeddings,
)

RAW_PATH = Path("data/raw/decp.parquet")
DEMO_DIR = Path("data/demo")
DEMO_DATA_PATH = DEMO_DIR / "decp_demo.parquet"
DEMO_EMBEDDINGS_PATH = DEMO_DIR / "embeddings_demo.npz"
N_DEMO = 20_000
SEED = 42


def echantillonner_marches(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draws `n` contracts (uids) and keeps all their rows.

    Sampling at contract level, not row level: the demo announces a number of
    contracts, and a co-contracted contract keeps all its supplier rows, as in
    the full file. The uids are sorted before drawing, so the sample does not
    depend on the row order of the source file.
    """
    uids = pd.Series(sorted(df["uid"].dropna().astype(str).unique()))
    tires = set(uids.sample(n=min(n, len(uids)), random_state=seed))
    demo = df[df["uid"].astype(str).isin(tires)]
    return demo.sort_values(["uid", "titulaire_id"], kind="mergesort").reset_index(drop=True)


def main() -> None:
    df = load_current_only(RAW_PATH, columns=CORE_COLUMNS)
    demo = echantillonner_marches(df, N_DEMO, SEED)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    demo.to_parquet(DEMO_DATA_PATH, compression="zstd", index=False)
    print(
        f"{demo['uid'].nunique():,} contracts ({len(demo):,} rows) out of "
        f"{df['uid'].nunique():,} contracts -> {DEMO_DATA_PATH}"
    )

    with_text = dedupliquer_par_marche(demo).dropna(subset=["objet"])
    if DEMO_EMBEDDINGS_PATH.exists():
        DEMO_EMBEDDINGS_PATH.unlink()
    EmbeddingIndex(with_text, cache_path=DEMO_EMBEDDINGS_PATH)  # encodes and writes the cache
    cache = charger_cache_embeddings(DEMO_EMBEDDINGS_PATH)
    DEMO_EMBEDDINGS_PATH.unlink()  # rewritten as float16, without merging the float32 version
    sauver_cache_embeddings({cle: vec.astype(np.float16) for cle, vec in cache.items()}, DEMO_EMBEDDINGS_PATH)
    print(f"{len(cache):,} embeddings (float16) -> {DEMO_EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
