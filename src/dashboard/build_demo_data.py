"""
Builds the versioned demo dataset used by the online demo.

Run (after downloading data/raw/decp.parquet, see the README):

    python -m src.dashboard.build_demo_data

Produces, in data/demo/:
- decp_demo.parquet: a fixed random sample (seed 42) of N_DEMO contracts in
  their current version, with the CORE_COLUMNS columns;
- embeddings_demo.npz: MiniLM embeddings of their subject, precomputed and
  stored as float16, so that the demo only encodes the query.

The DECP data is published under the Licence Ouverte / Open Licence 2.0
(Etalab): reuse is free, provided the source is credited (data.gouv.fr,
Données essentielles de la commande publique).
"""

from pathlib import Path

import numpy as np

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


def main() -> None:
    df = load_current_only(RAW_PATH, columns=CORE_COLUMNS)
    demo = df.sample(n=min(N_DEMO, len(df)), random_state=SEED).reset_index(drop=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    demo.to_parquet(DEMO_DATA_PATH, compression="zstd", index=False)
    print(f"{len(demo):,} contracts out of {len(df):,} -> {DEMO_DATA_PATH}")

    with_text = demo.dropna(subset=["objet"])
    if DEMO_EMBEDDINGS_PATH.exists():
        DEMO_EMBEDDINGS_PATH.unlink()
    EmbeddingIndex(with_text, cache_path=DEMO_EMBEDDINGS_PATH)  # encodes and writes the cache
    cache = charger_cache_embeddings(DEMO_EMBEDDINGS_PATH)
    sauver_cache_embeddings({uid: vec.astype(np.float16) for uid, vec in cache.items()}, DEMO_EMBEDDINGS_PATH)
    print(f"{len(cache):,} embeddings (float16) -> {DEMO_EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
