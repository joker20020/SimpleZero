"""Self-play game storage."""

from __future__ import annotations

import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from simplezero.training.self_play import SelfPlayRecord


@dataclass(frozen=True, slots=True)
class StoredGame:
    iteration: int
    game_index: int
    board_size: int
    actions: list[int]
    outcome: float
    samples: int


class GamesWriter:
    def __init__(self, run_dir: str | Path, board_size: int) -> None:
        self.path = Path(run_dir) / "games" / "self_play.jsonl"
        self.board_size = board_size
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, iteration: int, game_index: int, record: SelfPlayRecord) -> None:
        payload = StoredGame(
            iteration=iteration,
            game_index=game_index,
            board_size=self.board_size,
            actions=list(record.actions),
            outcome=record.outcome,
            samples=len(record.samples),
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(payload), ensure_ascii=False) + "\n")


def read_games(run_dir: str | Path) -> list[StoredGame]:
    path = Path(run_dir) / "games" / "self_play.jsonl"
    if not path.exists():
        return []
    return [
        _stored_game_from_json(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stored_game_from_json(payload: dict) -> StoredGame:
    if "board_size" not in payload:
        max_action = max(payload.get("actions", [0]), default=0)
        board_size = 1
        while board_size * board_size <= max_action:
            board_size += 1
        payload["board_size"] = board_size
    return StoredGame(**payload)
