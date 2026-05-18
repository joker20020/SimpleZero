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
    history: tuple[tuple[int, ...], ...] = ()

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

    def __init__(self, history_length: int = 8) -> None:
        self.history_length = history_length
        self.input_planes = 2 * history_length + 1

    def initial_state(self) -> TicTacToeState:
        board = (0,) * self.action_size
        return TicTacToeState(board=board, history=(board,))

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
        next_board = tuple(board)
        return TicTacToeState(
            board=next_board,
            current_player=-state.current_player,
            last_action=action,
            move_count=state.move_count + 1,
            history=(next_board, *self._history_boards(state))[: self.history_length],
        )

    def is_terminal(self, state: TicTacToeState) -> bool:
        return state.winner != 0 or state.move_count >= self.action_size

    def outcome(self, state: TicTacToeState) -> float:
        winner = state.winner
        if winner == 0:
            return 0.0
        return 1.0 if winner == state.current_player else -1.0

    def encode(self, state: TicTacToeState) -> EncodedState:
        planes: list[tuple[tuple[float, ...], ...]] = []
        zero_board = (0,) * self.action_size
        history = self._history_boards(state)
        for index in range(self.history_length):
            board = history[index] if index < len(history) else zero_board
            planes.append(self._player_plane(board, state.current_player))
            planes.append(self._player_plane(board, -state.current_player))
        color_value = 1.0 if state.current_player == 1 else 0.0
        planes.append(tuple(tuple(color_value for _ in range(3)) for _ in range(3)))
        return tuple(planes)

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

    def _player_plane(
        self,
        board: tuple[int, ...],
        player: int,
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(1.0 if board[row * 3 + col] == player else 0.0 for col in range(3))
            for row in range(3)
        )

    def _history_boards(self, state: TicTacToeState) -> tuple[tuple[int, ...], ...]:
        return state.history or (state.board,)
