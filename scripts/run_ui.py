#!/usr/bin/env python3
"""CLI script for running Gradio UI."""

import sys
from pathlib import Path

# Add the repository root to the import path when run as a file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_voice_chat.ui.app import main


if __name__ == "__main__":
    main()
