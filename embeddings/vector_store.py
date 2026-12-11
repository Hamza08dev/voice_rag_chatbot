"""FAISS vector store for efficient similarity search.

Handles creation, loading, and searching of FAISS indices with HNSW or Flat indexing.
"""

import json
import faiss
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from rag_voice_chat.config import (
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    FAISS_INDEX_TYPE,
    FAISS_HNSW_M,
    FAISS_HNSW_EF_CONSTRUCTION,
    FAISS_SEARCH_K
)
from rag_voice_chat.embeddings.embedder import Embedder


class VectorStore:
    """FAISS-based vector store for semantic search.
    
    Supports HNSW and Flat index types. Stores embeddings and metadata separately.
    """
    
    def __init__(self, index_path: Optional[Path] = None, metadata_path: Optional[Path] = None):
        """Initialize vector store.
        
        Args:
            index_path: Path to FAISS index file (default: FAISS_INDEX_PATH)
            metadata_path: Path to metadata JSON file (default: FAISS_METADATA_PATH)
        """
        self.index_path = index_path or FAISS_INDEX_PATH
        self.metadata_path = metadata_path or FAISS_METADATA_PATH
        self.index = None
        self.chunks: List[Dict[str, Any]] = []
        self.embedding_dim = None
    
    def create_index(
        self,
        chunks: List[Union[str, Dict[str, Any]]],
        embedder: Embedder,
        index_type: str = FAISS_INDEX_TYPE
    ) -> None:
        """Create and save FAISS index from text chunks.
        
        Args:
            chunks: List of text chunks to index
            embedder: Embedder instance to generate embeddings
            index_type: Type of FAISS index ("HNSW" or "Flat")
        """
        if not chunks:
            raise ValueError("Cannot create index from empty chunks list")
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        records = [
            item if isinstance(item, dict) else {"text": item}
            for item in chunks
        ]
        texts = [record["text"] for record in records]
        embeddings = embedder.embed_batch(texts)
        
        self.embedding_dim = embeddings.shape[1]
        num_vectors = embeddings.shape[0]
        
        # Normalize embeddings for cosine similarity (dot product)
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index
        if index_type == "HNSW":
            # HNSW index for approximate nearest neighbor search
            index = faiss.IndexHNSWFlat(
                self.embedding_dim, FAISS_HNSW_M, faiss.METRIC_INNER_PRODUCT
            )
            index.hnsw.efConstruction = FAISS_HNSW_EF_CONSTRUCTION
            index.hnsw.efSearch = 32  # Default search parameter
        elif index_type == "Flat":
            # Flat index for exact nearest neighbor search
            index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Add vectors to index
        print(f"Adding {num_vectors} vectors to {index_type} index...")
        index.add(embeddings.astype('float32'))
        
        self.index = index
        self.chunks = records
        
        # Save index and metadata
        self._save_index()
        print(f"Index created and saved to {self.index_path}")
    
    def _save_index(self) -> None:
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save")
        
        # Ensure parent directory exists
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(self.index_path))
        
        # Save metadata (chunks)
        metadata = {
            "chunks": self.chunks,
            "num_chunks": len(self.chunks),
            "embedding_dim": self.embedding_dim
        }
        
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def load_index(self) -> None:
        """Load FAISS index and metadata from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. "
                "Please create the index first."
            )
        
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found at {self.metadata_path}. "
                "Please create the index first."
            )
        
        # Load FAISS index
        self.index = faiss.read_index(str(self.index_path))
        
        # Load metadata
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        self.chunks = [
            item if isinstance(item, dict) else {"text": item}
            for item in metadata["chunks"]
        ]
        self.embedding_dim = metadata["embedding_dim"]
        
        print(f"Loaded index with {len(self.chunks)} chunks")
    
    def search(
        self,
        query: str,
        embedder: Embedder,
        k: int = FAISS_SEARCH_K
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search for similar chunks to a query.
        
        Args:
            query: Query text string
            embedder: Embedder instance to generate query embedding
            k: Number of top results to return
        
        Returns:
            List of tuples (chunk_text, similarity_score) sorted by relevance
        """
        if self.index is None:
            raise ValueError("Index not loaded. Call load_index() first.")
        
        # Generate query embedding
        query_embedding = embedder.embed(query)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Get results
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.chunks):
                # For cosine similarity, higher distance = more similar
                # (since we're using inner product on normalized vectors)
                results.append((self.chunks[idx], float(dist)))
        
        return results
    
    def is_loaded(self) -> bool:
        """Check if index is loaded.
        
        Returns:
            True if index is loaded, False otherwise
        """
        return self.index is not None
