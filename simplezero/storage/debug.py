"""Debug artifact storage."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from simplezero.training.self_play import SearchSnapshot


class SearchSnapshotWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "debug" / "search_snapshots.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_many(
        self,
        iteration: int,
        game_index: int,
        snapshots: tuple[SearchSnapshot, ...],
    ) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            for snapshot in snapshots:
                payload = {
                    "iteration": iteration,
                    "game_index": game_index,
                    "move_index": snapshot.move_index,
                    "selected_action": snapshot.selected_action,
                    "root_value": snapshot.root_value,
                    "actions": [asdict(action) for action in snapshot.actions],
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_search_snapshots(run_dir: str | Path, limit: int = 200) -> list[dict]:
    path = Path(run_dir) / "debug" / "search_snapshots.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[-limit:]
