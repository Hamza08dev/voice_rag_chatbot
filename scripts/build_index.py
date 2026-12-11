#!/usr/bin/env python3
"""Build the Vaani FAISS index from local documents and approved URLs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_voice_chat.config import FAISS_INDEX_PATH, RV_DOCUMENTS_DIR
from rag_voice_chat.embeddings.embedder import Embedder
from rag_voice_chat.embeddings.vector_store import VectorStore
from rag_voice_chat.ingestion.sources import (
    ingest_local_documents,
    ingest_urls,
    load_source_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true", help="Skip configured URLs")
    parser.add_argument("--no-web", action="store_true", help="Alias for --local-only")
    args = parser.parse_args()

    records = ingest_local_documents(RV_DOCUMENTS_DIR)
    if not args.local_only and not args.no_web:
        records.extend(ingest_urls(load_source_registry()))
    if not records:
        print("No supported sources were ingested; existing index was not changed.")
        return 1

    print(f"Preparing {len(records)} metadata-aware chunks...")
    embedder = Embedder()
    vector_store = VectorStore()
    vector_store.create_index(records, embedder)
    print(f"Index built at {FAISS_INDEX_PATH}")
    print(f"Documents/chunks indexed: {len(records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
