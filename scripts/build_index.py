#!/usr/bin/env python3
"""CLI script for building FAISS index from Wikipedia articles."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rag_voice_chat.config import WIKIPEDIA_ARTICLE_PATH, FAISS_INDEX_PATH
from rag_voice_chat.ingestion.chunking import chunk_text
from rag_voice_chat.embeddings.embedder import Embedder
from rag_voice_chat.embeddings.vector_store import VectorStore


def main():
    """Build FAISS index from Wikipedia article."""
    # Check if article exists
    if not WIKIPEDIA_ARTICLE_PATH.exists():
        print(f"Error: Wikipedia article not found at {WIKIPEDIA_ARTICLE_PATH}")
        print("Please run ingest_wikipedia.py first to download an article.")
        return 1
    
    # Read article text
    print(f"Reading article from {WIKIPEDIA_ARTICLE_PATH}...")
    with open(WIKIPEDIA_ARTICLE_PATH, "r", encoding="utf-8") as f:
        article_text = f.read()
    
    print(f"Article length: {len(article_text)} characters")
    
    # Chunk the text
    print("Chunking text...")
    chunks = chunk_text(article_text)
    print(f"Created {len(chunks)} chunks")
    
    # Initialize embedder
    print("Initializing embedder...")
    embedder = Embedder()
    
    # Create vector store and build index
    print("Building FAISS index...")
    vector_store = VectorStore()
    vector_store.create_index(chunks, embedder)
    
    print(f"Index built and saved to {FAISS_INDEX_PATH}")
    print(f"Total chunks indexed: {len(chunks)}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
