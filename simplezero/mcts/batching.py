"""Policy-value batch inference adapters.

The current search loop is single-threaded, but these adapters give model
backends a common batch interface so future self-play workers can aggregate
leaf evaluations without changing model code.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

StateT = TypeVar("StateT")


class BatchPolicyValue(Generic[StateT]):
    def __init__(self, single_predict: Callable[[StateT], tuple[Sequence[float], float]]) -> None:
        self.single_predict = single_predict

    def predict_batch(self, states: list[StateT]) -> list[tuple[Sequence[float], float]]:
        return [self.single_predict(state) for state in states]
