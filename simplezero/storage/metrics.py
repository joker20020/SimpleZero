"""JSONL metric logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class MetricsWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "metrics" / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event_type: str, step: int, payload: dict) -> None:
        event = {
            "type": event_type,
            "step": step,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
