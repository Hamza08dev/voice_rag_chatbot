"""Compute language-wise WER from human-verified reference/prediction JSONL."""

from collections import defaultdict
from pathlib import Path
import json


def compute(path: Path) -> dict:
    try:
        from jiwer import wer
    except ImportError as exc:
        raise RuntimeError("Install jiwer to calculate WER") from exc
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            grouped[row["language"]].append(
                wer(row["reference"], row["prediction"])
            )
    return {
        language: {
            "samples": len(values),
            "wer": sum(values) / len(values),
        }
        for language, values in grouped.items()
    }
