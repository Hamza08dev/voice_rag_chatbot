#!/usr/bin/env python3
"""CLI script for running Gradio UI."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rag_voice_chat.ui.app import main


if __name__ == "__main__":
    main()
