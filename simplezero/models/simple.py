"""Small policy-value functions useful before a neural network is trained."""

from __future__ import annotations

import math
import random
from dataclasses import replace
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


class RandomMoveAI(Generic[StateT]):
    """Conventional baseline that samples uniformly from legal moves."""

    name = "random"

    def select_action(
        self,
        game: Game[StateT],
        state: StateT,
        rng: random.Random,
    ) -> int:
        legal_actions = game.legal_actions(state)
        if not legal_actions:
            msg = "Cannot select an action from a terminal state."
            raise ValueError(msg)
        return rng.choice(legal_actions)


class CenterMoveAI(Generic[StateT]):
    """Conventional baseline that prefers the legal move closest to center."""

    name = "center"

    def select_action(
        self,
        game: Game[StateT],
        state: StateT,
        rng: random.Random,
    ) -> int:
        legal_actions = game.legal_actions(state)
        if not legal_actions:
            msg = "Cannot select an action from a terminal state."
            raise ValueError(msg)
        rows, cols = game.board_shape
        center_row = (rows - 1) / 2.0
        center_col = (cols - 1) / 2.0
        scored = [
            (
                abs(game.action_to_coord(action)[0] - center_row)
                + abs(game.action_to_coord(action)[1] - center_col),
                rng.random(),
                action,
            )
            for action in legal_actions
        ]
        return min(scored)[2]


class GreedyHeuristicAI(Generic[StateT]):
    """Rule-based baseline: win, block, then maximize local line potential."""

    name = "heuristic"

    def select_action(
        self,
        game: Game[StateT],
        state: StateT,
        rng: random.Random,
    ) -> int:
        legal_actions = game.legal_actions(state)
        if not legal_actions:
            msg = "Cannot select an action from a terminal state."
            raise ValueError(msg)

        player = game.current_player(state)
        for action in legal_actions:
            if _move_wins(game, state, action, player):
                return action
        for action in legal_actions:
            if _move_wins_for_player(game, state, action, -player):
                return action

        scored = [
            (_line_potential_score(game, state, action, player), rng.random(), action)
            for action in legal_actions
        ]
        return max(scored)[2]


def _move_wins(game: Game[StateT], state: StateT, action: int, player: int) -> bool:
    next_state = game.next_state(state, action)
    return getattr(next_state, "winner", 0) == player


def _move_wins_for_player(game: Game[StateT], state: StateT, action: int, player: int) -> bool:
    try:
        opponent_state = replace(state, current_player=player)
    except TypeError:
        return False
    return _move_wins(game, opponent_state, action, player)


def _line_potential_score(
    game: Game[StateT],
    state: StateT,
    action: int,
    player: int,
) -> float:
    board = getattr(state, "board", ())
    if not board or len(game.board_shape) != 2:
        return 0.0

    rows, cols = game.board_shape
    row, col = game.action_to_coord(action)
    win_length = int(getattr(game, "win_length", 3 if game.action_size == 9 else 5))
    center_row = (rows - 1) / 2.0
    center_col = (cols - 1) / 2.0
    center_bonus = -0.05 * (abs(row - center_row) + abs(col - center_col))
    score = center_bonus

    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        own, open_ends = _line_span(board, rows, cols, row, col, dr, dc, player)
        threat = own + open_ends * 0.25
        score += math.pow(max(1.0, threat), 2.0)
        if own >= win_length - 1:
            score += 20.0
        elif own >= win_length - 2 and open_ends:
            score += 6.0

        enemy, enemy_open_ends = _line_span(board, rows, cols, row, col, dr, dc, -player)
        if enemy >= win_length - 2 and enemy_open_ends:
            score += 3.0

    return score


def _line_span(
    board: tuple[int, ...],
    rows: int,
    cols: int,
    row: int,
    col: int,
    dr: int,
    dc: int,
    player: int,
) -> tuple[int, int]:
    own = 1
    open_ends = 0
    for sign in (1, -1):
        r = row + dr * sign
        c = col + dc * sign
        while 0 <= r < rows and 0 <= c < cols and board[r * cols + c] == player:
            own += 1
            r += dr * sign
            c += dc * sign
        if 0 <= r < rows and 0 <= c < cols and board[r * cols + c] == 0:
            open_ends += 1
    return own, open_ends
