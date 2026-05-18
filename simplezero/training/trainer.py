"""Training utilities for dependency-light policy-value models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from simplezero.models.tabular import TabularPolicyValue
from simplezero.training.self_play import SelfPlaySample

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class TrainResult:
    samples: int
    unique_states: int
    value_abs_mean: float


class TabularTrainer(Generic[StateT]):
    def __init__(self, model: TabularPolicyValue[StateT]) -> None:
        self.model = model

    def train(self, samples: list[SelfPlaySample[StateT]]) -> TrainResult:
        total_abs_value = 0.0
        for sample in samples:
            self.model.update(sample.state, sample.policy, sample.value)
            total_abs_value += abs(sample.value)
        value_abs_mean = total_abs_value / len(samples) if samples else 0.0
        return TrainResult(
            samples=len(samples),
            unique_states=len(self.model.entries),
            value_abs_mean=value_abs_mean,
        )
