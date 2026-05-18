"""Training sample storage."""

from __future__ import annotations

import json
from pathlib import Path

from simplezero.games.base import Game
from simplezero.training.self_play import SelfPlaySample


class StoredSampleState:
    def __init__(self, encoded_state) -> None:
        self.encoded_state = encoded_state


class SamplesWriter:
    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "samples" / "samples.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_many(
        self,
        game: Game,
        iteration: int,
        game_index: int,
        samples: tuple[SelfPlaySample, ...],
    ) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            for sample in samples:
                top_policy = sorted(
                    enumerate(sample.policy),
                    key=lambda item: item[1],
                    reverse=True,
                )[:12]
                payload = {
                    "iteration": iteration,
                    "game_index": game_index,
                    "move_index": sample.move_index,
                    "player": sample.player,
                    "value": sample.value,
                    "encoded_state": game.encode(sample.state),
                    "policy": list(sample.policy),
                    "top_policy": [
                        {"action": action, "probability": probability}
                        for action, probability in top_policy
                        if probability > 0.0
                    ],
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def prune(self, limit: int) -> tuple[int, int]:
        """Keep only the most recent samples on disk.

        Returns ``(removed, retained)``.
        """

        if limit < 0:
            msg = "Sample retention limit must be non-negative."
            raise ValueError(msg)
        if not self.path.exists():
            return 0, 0
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        if len(lines) <= limit:
            return 0, len(lines)
        kept = lines[-limit:] if limit else []
        text = "\n".join(kept)
        self.path.write_text(text + ("\n" if text else ""), encoding="utf-8")
        return len(lines) - len(kept), len(kept)


def read_samples(run_dir: str | Path, limit: int = 100) -> list[dict]:
    path = Path(run_dir) / "samples" / "samples.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[-limit:]


def read_replay_samples(run_dir: str | Path, limit: int | None = None) -> list[SelfPlaySample]:
    path = Path(run_dir) / "samples" / "samples.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if limit is not None:
        rows = rows[-limit:]
    samples: list[SelfPlaySample] = []
    for row in rows:
        policy = row.get("policy")
        if policy is None:
            action_size = max((item["action"] for item in row.get("top_policy", [])), default=-1) + 1
            policy = [0.0 for _ in range(action_size)]
            for item in row.get("top_policy", []):
                policy[item["action"]] = item["probability"]
        samples.append(
            SelfPlaySample(
                state=StoredSampleState(row["encoded_state"]),
                policy=tuple(float(item) for item in policy),
                value=float(row["value"]),
                player=int(row["player"]),
                move_index=int(row["move_index"]),
            )
        )
    return samples
