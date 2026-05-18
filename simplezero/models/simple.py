"""Small policy-value functions useful before a neural network is trained."""

from __future__ import annotations

from typing import Generic, TypeVar

from simplezero.games.base import Game

StateT = TypeVar("StateT")


class UniformPolicyValue(Generic[StateT]):
    """Return equal logits and a neutral value for every state."""

    def __init__(self, game: Game[StateT]) -> None:
        self.game = game

    def __call__(self, state: StateT) -> tuple[tuple[float, ...], float]:
        return (0.0,) * self.game.action_size, 0.0

    def predict_batch(self, states: list[StateT]) -> list[tuple[tuple[float, ...], float]]:
        return [self(state) for state in states]


class CenterBiasPolicyValue(Generic[StateT]):
    """Simple Gomoku-friendly prior that prefers moves near board center."""

    def __init__(self, game: Game[StateT], scale: float = 0.35) -> None:
        self.game = game
        self.scale = scale

    def __call__(self, state: StateT) -> tuple[tuple[float, ...], float]:
        if len(self.game.board_shape) != 2:
            return (0.0,) * self.game.action_size, 0.0

        rows, cols = self.game.board_shape
        center_row = (rows - 1) / 2.0
        center_col = (cols - 1) / 2.0
        logits: list[float] = []
        for action in range(self.game.action_size):
            row, col = self.game.action_to_coord(action)
            distance = abs(row - center_row) + abs(col - center_col)
            logits.append(-self.scale * distance)
        return tuple(logits), 0.0

    def predict_batch(self, states: list[StateT]) -> list[tuple[tuple[float, ...], float]]:
        return [self(state) for state in states]
