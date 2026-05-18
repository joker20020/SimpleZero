"""A tiny trainable policy-value model for early end-to-end validation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from simplezero.games.base import Game

StateT = TypeVar("StateT")


@dataclass(slots=True)
class TabularEntry:
    policy: list[float]
    value_sum: float = 0.0
    visits: int = 0

    @property
    def value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits


class TabularPolicyValue(Generic[StateT]):
    """Memorize policy/value targets keyed by encoded states.

    This is not meant to be strong. It gives the project a dependency-light
    AlphaZero-shaped loop before the neural network backend is introduced.
    """

    def __init__(self, game: Game[StateT]) -> None:
        self.game = game
        self.entries: dict[str, TabularEntry] = {}

    def __call__(self, state: StateT) -> tuple[tuple[float, ...], float]:
        key = self.key(state)
        entry = self.entries.get(key)
        if entry is None:
            return (0.0,) * self.game.action_size, 0.0
        logits = tuple(math.log(max(probability, 1e-8)) for probability in entry.policy)
        return logits, entry.value

    def predict_batch(self, states: list[StateT]) -> list[tuple[tuple[float, ...], float]]:
        return [self(state) for state in states]

    def update(self, state: StateT, policy: tuple[float, ...], value: float) -> None:
        key = self.key(state)
        entry = self.entries.get(key)
        if entry is None:
            entry = TabularEntry(policy=[0.0 for _ in range(self.game.action_size)])
            self.entries[key] = entry

        next_visits = entry.visits + 1
        for index, probability in enumerate(policy):
            old = entry.policy[index]
            entry.policy[index] = old + (float(probability) - old) / next_visits
        entry.value_sum += float(value)
        entry.visits = next_visits

    def key(self, state: StateT) -> str:
        if hasattr(state, "encoded_state"):
            return json.dumps(state.encoded_state, separators=(",", ":"))
        return json.dumps(self.game.encode(state), separators=(",", ":"))

    def to_dict(self) -> dict:
        return {
            "type": "tabular_policy_value",
            "game": self.game.name,
            "action_size": self.game.action_size,
            "entries": {
                key: {
                    "policy": entry.policy,
                    "value_sum": entry.value_sum,
                    "visits": entry.visits,
                }
                for key, entry in self.entries.items()
            },
        }

    @classmethod
    def from_dict(cls, game: Game[StateT], payload: dict) -> "TabularPolicyValue[StateT]":
        model = cls(game)
        for key, entry in payload.get("entries", {}).items():
            model.entries[key] = TabularEntry(
                policy=[float(item) for item in entry["policy"]],
                value_sum=float(entry["value_sum"]),
                visits=int(entry["visits"]),
            )
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, game: Game[StateT], path: str | Path) -> "TabularPolicyValue[StateT]":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(game, payload)


class AveragedMetrics:
    def __init__(self) -> None:
        self.values: dict[str, list[float]] = defaultdict(list)

    def add(self, name: str, value: float) -> None:
        self.values[name].append(float(value))

    def summary(self) -> dict[str, float]:
        return {
            name: sum(values) / len(values)
            for name, values in self.values.items()
            if values
        }
