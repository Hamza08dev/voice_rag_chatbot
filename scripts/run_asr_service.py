#!/usr/bin/env python3
"""CLI script for running ASR FastAPI service."""

import sys
from pathlib import Path

# Add the repository root to the import path when run as a file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_voice_chat.asr.api import run_server
from rag_voice_chat.config import ASR_API_PORT


def main():
    """Run ASR API server."""
    print(f"Starting ASR service on port {ASR_API_PORT}...")
    print(f"API endpoint: http://localhost:{ASR_API_PORT}/transcribe")
    print("Press Ctrl+C to stop the server")
    
    try:
        run_server(host="0.0.0.0", port=ASR_API_PORT)
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0
    except Exception as e:
        print(f"Error starting server: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
