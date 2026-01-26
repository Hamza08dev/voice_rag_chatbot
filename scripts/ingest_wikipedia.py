#!/usr/bin/env python3
"""CLI script for Wikipedia article ingestion."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rag_voice_chat.ingestion.wiki_search import main

if __name__ == "__main__":
    sys.exit(main())
