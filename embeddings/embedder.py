"""Embedding generation module using sentence-transformers.

Wraps sentence-transformers library for generating embeddings from text.
"""

import os
import numpy as np
from typing import List
from rag_voice_chat.config import EMBEDDING_MODEL


class Embedder:
    """Wrapper for sentence-transformers embedding model.
    
    Handles model loading, caching, and batch processing of embeddings.
    """
    
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """Initialize the embedder with a sentence-transformers model.
        
        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the sentence-transformers model.
        
        Models are automatically cached by sentence-transformers library.
        """
        try:
            # Vaani uses the PyTorch backend. Prevent Transformers from probing
            # an installed TensorFlow/Keras 3 stack, which it cannot import.
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model '{self.model_name}': {str(e)}"
            )
    
    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.
        
        Args:
            text: Input text string
        
        Returns:
            Numpy array of embedding vector
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        
        if self.model is None:
            self._load_model()
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a batch of texts.
        
        Args:
            texts: List of input text strings
        
        Returns:
            Numpy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            raise ValueError("Input texts list cannot be empty")
        
        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        
        if not valid_texts:
            raise ValueError("No valid texts in input list")
        
        if self.model is None:
            self._load_model()
        
        embeddings = self.model.encode(
            valid_texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        return embeddings
    
    @property
    def embedding_dim(self) -> int:
        """Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension
        """
        if self.model is None:
            self._load_model()
        
        # Get dimension by encoding a dummy text
        dummy_embedding = self.embed("dummy")
        return dummy_embedding.shape[0]
