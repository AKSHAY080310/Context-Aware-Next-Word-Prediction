"""Loads the evaluation results shown on the Model Lab page.

The numbers live in backend/metrics.json so there is one source of truth
instead of values hard-coded in JavaScript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

METRICS_PATH = Path(__file__).resolve().parents[1] / "metrics.json"


def _with_perplexity(entry: dict) -> dict:
    entry = dict(entry)
    loss = entry.get("test_loss")

    entry["perplexity"] = (
        round(math.exp(loss), 1) if isinstance(loss, (int, float)) else None
    )

    return entry


def load_metrics() -> dict:

    with METRICS_PATH.open(encoding="utf-8") as file:
        data = json.load(file)

    data["models"] = {
        key: _with_perplexity(entry)
        for key, entry in data["models"].items()
    }

    data["lstm_experiments"] = [
        _with_perplexity(entry)
        for entry in data.get("lstm_experiments", [])
    ]

    return data
