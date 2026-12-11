"""Centralized configuration for the RAG voice chatbot system.

All configuration values are loaded from environment variables with sensible defaults.
API keys can be set via:
1. .env file (recommended for local development)
2. Environment variables (terminal/system level)
3. Default values (if neither is set)

The .env file is loaded first, but existing environment variables take precedence.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
WIKIPEDIA_DIR = DATA_DIR / "wikipedia"
WIKIPEDIA_ARTICLE_PATH = WIKIPEDIA_DIR / "article.txt"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
FAISS_INDEX_PATH = FAISS_INDEX_DIR / "index.faiss"
FAISS_METADATA_PATH = FAISS_INDEX_DIR / "metadata.json"
RV_DOCUMENTS_DIR = PROJECT_ROOT / "rv_documents"
SOURCE_REGISTRY_PATH = PROJECT_ROOT / "sources.json"

# Ensure data directories exist
DATA_DIR.mkdir(exist_ok=True)
WIKIPEDIA_DIR.mkdir(exist_ok=True)
FAISS_INDEX_DIR.mkdir(exist_ok=True)

# Chunking configuration
CHUNK_SIZE = 256  # tokens
CHUNK_OVERLAP = 40  # tokens

# Embedding model configuration
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIM = 768  # Dimension for all-mpnet-base-v2

# FAISS index configuration
FAISS_INDEX_TYPE = "HNSW"  # Options: "HNSW", "Flat"
FAISS_HNSW_M = 32  # Number of bi-directional links for HNSW
FAISS_HNSW_EF_CONSTRUCTION = 200  # Size of dynamic candidate list for HNSW construction
FAISS_SEARCH_K = 5  # Number of chunks to retrieve

# ASR configuration
ASR_LANGUAGE = "hi"  # Hindi by default
SUPPORTED_LANGUAGES = {"en": "en-IN", "hi": "hi-IN", "kn": "kn-IN"}
ASR_MODEL_NAME = os.getenv("ASR_MODEL_NAME", "ai4bharat/indic-conformer-600m-multilingual")  # Hugging Face model
ASR_DECODER = "ctc"  # Decoding method: "ctc" or "rnnt"
ASR_API_PORT = int(os.getenv("ASR_API_PORT", "8000"))
ASR_API_URL = os.getenv("ASR_API_URL", f"http://localhost:{ASR_API_PORT}")

# Translation configuration
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "sk_0p1zfk9y_1rzWUvBbOuhYJbWxQDtsekBE")
SARVAM_API_URL = "https://api.sarvam.ai/translate"
TRANSLATION_SOURCE_LANG = "hi-IN"
TRANSLATION_TARGET_LANG = "en-IN"

# LLM configuration
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "cohere_1DSMN53ItFAxzXEAv1y9JWeUOF9agzLEyU9d6lB21pMTZz")
COHERE_MODEL = os.getenv("COHERE_MODEL", "command-a-03-2025")
COHERE_MAX_TOKENS = 500
COHERE_TEMPERATURE = 0.25

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "cohere_1DSMN53ItFAxzXEAv1y9JWeUOF9agzLEyU9d6lB21pMTZz")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_MAX_TOKENS = 500
GEMINI_TEMPERATURE = 0.7

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen3-4b:free")
OPENROUTER_MAX_TOKENS = 500
OPENROUTER_TEMPERATURE = 0.7

# RAG prompt template
RAG_PROMPT_TEMPLATE = """You are Vaani, the RV University School of Computer Science and Engineering assistant.
Answer only from the supplied official context. Do not invent dates, eligibility, fees, or policy rules.
Distinguish formal policies from announcements, and say when the context is insufficient or conflicting.
Use only the source IDs supplied in the context for citations.

Context:
{context}

Question: {question}

Answer in {language}. Include concise source citations such as [S1]."""

# Audio file configuration
AUDIO_SUPPORTED_FORMATS = [".wav", ".mp3", ".m4a", ".flac"]
AUDIO_MAX_SIZE_MB = 10
