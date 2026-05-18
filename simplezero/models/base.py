"""Shared model protocol."""

from __future__ import annotations

from collections.abc import Protocol, Sequence
from typing import TypeVar

StateT = TypeVar("StateT")


class PolicyValueModel(Protocol[StateT]):
    def __call__(self, state: StateT) -> tuple[Sequence[float], float]:
        """Return policy logits and value for a single state."""
