"""Repeatable retrieval and WER metric helpers; no results are claimed by this file."""

import json
from pathlib import Path
from typing import Dict, Iterable, List


def retrieval_metrics(rows: Iterable[Dict], k: int = 5) -> Dict[str, float]:
    rows = list(rows)
    if not rows:
        return {"recall_at_5": 0.0, "mrr": 0.0}
    hits = 0
    reciprocal_rank = 0.0
    for row in rows:
        sources = row.get("retrieved_sources", [])[:k]
        expected = row["expected_source"].lower()
        for rank, source in enumerate(sources, start=1):
            if expected in source.lower():
                hits += 1
                reciprocal_rank += 1 / rank
                break
    return {
        "recall_at_5": hits / len(rows),
        "mrr": reciprocal_rank / len(rows),
    }


def load_jsonl(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
