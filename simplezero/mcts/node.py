"""Tree node data structures for MCTS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

StateT = TypeVar("StateT")


@dataclass(slots=True)
class Node(Generic[StateT]):
    prior: float
    state: StateT
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, "Node[StateT]"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expanded(self) -> bool:
        return bool(self.children)
