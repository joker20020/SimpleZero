"""Tic-tac-toe rules used to validate multi-game extensibility."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from simplezero.games.base import EncodedState, Game


@dataclass(frozen=True, slots=True)
class TicTacToeState:
    board: tuple[int, ...]
    current_player: int = 1
    last_action: int | None = None
    move_count: int = 0

    @property
    def winner(self) -> int:
        lines = (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8),
            (0, 3, 6),
            (1, 4, 7),
            (2, 5, 8),
            (0, 4, 8),
            (2, 4, 6),
        )
        for a, b, c in lines:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return 0


class TicTacToeGame(Game[TicTacToeState]):
    name = "tictactoe"
    board_shape = (3, 3)
    action_size = 9

    def initial_state(self) -> TicTacToeState:
        return TicTacToeState(board=(0,) * self.action_size)

    def current_player(self, state: TicTacToeState) -> int:
        return state.current_player

    def legal_actions(self, state: TicTacToeState) -> list[int]:
        if self.is_terminal(state):
            return []
        return [index for index, cell in enumerate(state.board) if cell == 0]

    def next_state(self, state: TicTacToeState, action: int) -> TicTacToeState:
        if action < 0 or action >= self.action_size:
            msg = f"Action {action} is outside the action space."
            raise ValueError(msg)
        if state.board[action] != 0:
            msg = f"Action {action} is occupied."
            raise ValueError(msg)
        if self.is_terminal(state):
            msg = "Cannot apply an action to a terminal state."
            raise ValueError(msg)
        board = list(state.board)
        board[action] = state.current_player
        return TicTacToeState(
            board=tuple(board),
            current_player=-state.current_player,
            last_action=action,
            move_count=state.move_count + 1,
        )

    def is_terminal(self, state: TicTacToeState) -> bool:
        return state.winner != 0 or state.move_count >= self.action_size

    def outcome(self, state: TicTacToeState) -> float:
        winner = state.winner
        if winner == 0:
            return 0.0
        return 1.0 if winner == state.current_player else -1.0

    def encode(self, state: TicTacToeState) -> EncodedState:
        current: list[tuple[float, ...]] = []
        opponent: list[tuple[float, ...]] = []
        last_move: list[tuple[float, ...]] = []
        for row in range(3):
            current_row: list[float] = []
            opponent_row: list[float] = []
            last_row: list[float] = []
            for col in range(3):
                action = self.coord_to_action((row, col))
                cell = state.board[action]
                current_row.append(1.0 if cell == state.current_player else 0.0)
                opponent_row.append(1.0 if cell == -state.current_player else 0.0)
                last_row.append(1.0 if state.last_action == action else 0.0)
            current.append(tuple(current_row))
            opponent.append(tuple(opponent_row))
            last_move.append(tuple(last_row))
        return (tuple(current), tuple(opponent), tuple(last_move))

    def action_to_coord(self, action: int) -> tuple[int, int]:
        if action < 0 or action >= self.action_size:
            msg = f"Action {action} is outside the action space."
            raise ValueError(msg)
        return divmod(action, 3)

    def coord_to_action(self, coord: tuple[int, int]) -> int:
        row, col = coord
        if not (0 <= row < 3 and 0 <= col < 3):
            msg = f"Coordinate {coord} is outside the board."
            raise ValueError(msg)
        return row * 3 + col

    def symmetries(
        self,
        encoded_state: EncodedState,
        policy: Sequence[float],
    ) -> list[tuple[EncodedState, tuple[float, ...]]]:
        if len(policy) != self.action_size:
            msg = f"Policy length must be {self.action_size}, got {len(policy)}."
            raise ValueError(msg)
        transforms = (
            lambda r, c, n: (r, c),
            lambda r, c, n: (c, n - 1 - r),
            lambda r, c, n: (n - 1 - r, n - 1 - c),
            lambda r, c, n: (n - 1 - c, r),
            lambda r, c, n: (r, n - 1 - c),
            lambda r, c, n: (n - 1 - r, c),
            lambda r, c, n: (c, r),
            lambda r, c, n: (n - 1 - c, n - 1 - r),
        )
        return [
            (
                self._transform_encoded(encoded_state, transform),
                self._transform_policy(policy, transform),
            )
            for transform in transforms
        ]

    def _transform_encoded(self, encoded_state: EncodedState, transform) -> EncodedState:
        planes: list[tuple[tuple[float, ...], ...]] = []
        for plane in encoded_state:
            next_plane = [[0.0 for _ in range(3)] for _ in range(3)]
            for row in range(3):
                for col in range(3):
                    target_row, target_col = transform(row, col, 3)
                    next_plane[target_row][target_col] = plane[row][col]
            planes.append(tuple(tuple(row) for row in next_plane))
        return tuple(planes)

    def _transform_policy(self, policy: Sequence[float], transform) -> tuple[float, ...]:
        transformed = [0.0 for _ in range(self.action_size)]
        for action, value in enumerate(policy):
            row, col = self.action_to_coord(action)
            target_row, target_col = transform(row, col, 3)
            transformed[self.coord_to_action((target_row, target_col))] = float(value)
        return tuple(transformed)
