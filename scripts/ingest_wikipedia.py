#!/usr/bin/env python3
"""CLI script for Wikipedia article ingestion."""

import sys
from pathlib import Path

# Add the repository root to the import path when run as a file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_voice_chat.ingestion.wiki_search import main

if __name__ == "__main__":
    sys.exit(main())
