"""Replay buffer for AlphaZero self-play samples."""

from __future__ import annotations

import random
from collections import deque
from typing import Generic, TypeVar

from simplezero.training.self_play import SelfPlaySample

StateT = TypeVar("StateT")


class ReplayBuffer(Generic[StateT]):
    def __init__(self, capacity: int = 100_000, rng: random.Random | None = None) -> None:
        self.samples: deque[SelfPlaySample[StateT]] = deque(maxlen=capacity)
        self.rng = rng or random.Random()

    def add_many(self, samples: tuple[SelfPlaySample[StateT], ...]) -> None:
        self.samples.extend(samples)

    def sample(self, batch_size: int) -> list[SelfPlaySample[StateT]]:
        if batch_size >= len(self.samples):
            return list(self.samples)
        return self.rng.sample(list(self.samples), batch_size)

    def __len__(self) -> int:
        return len(self.samples)
