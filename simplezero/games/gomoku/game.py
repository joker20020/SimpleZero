"""Gomoku rules and state encoding."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from simplezero.games.base import EncodedState, Game


@dataclass(frozen=True, slots=True)
class GomokuState:
    """Immutable Gomoku state.

    Board cells use 0 for empty, 1 for black, and -1 for white. The
    ``current_player`` is the player to move in this state.
    """

    board: tuple[int, ...]
    board_size: int
    current_player: int = 1
    last_action: int | None = None
    move_count: int = 0
    history: tuple[tuple[int, ...], ...] = ()

    @property
    def winner(self) -> int:
        if self.last_action is None:
            return 0

        row, col = divmod(self.last_action, self.board_size)
        player = self.board[self.last_action]
        if player == 0:
            return 0

        directions = ((1, 0), (0, 1), (1, 1), (1, -1))
        for dr, dc in directions:
            count = 1
            count += self._count_direction(row, col, dr, dc, player)
            count += self._count_direction(row, col, -dr, -dc, player)
            if count >= 5:
                return player
        return 0

    def _count_direction(self, row: int, col: int, dr: int, dc: int, player: int) -> int:
        count = 0
        row += dr
        col += dc
        while 0 <= row < self.board_size and 0 <= col < self.board_size:
            if self.board[row * self.board_size + col] != player:
                break
            count += 1
            row += dr
            col += dc
        return count


class GomokuGame(Game[GomokuState]):
    """Standard Gomoku on a square board."""

    name = "gomoku"

    def __init__(
        self,
        board_size: int = 15,
        win_length: int = 5,
        allow_overline: bool = True,
        history_length: int = 8,
    ) -> None:
        if board_size < win_length:
            msg = "board_size must be greater than or equal to win_length"
            raise ValueError(msg)
        if win_length != 5:
            msg = "Only five-in-a-row Gomoku is currently implemented."
            raise ValueError(msg)

        self.board_size = board_size
        self.win_length = win_length
        self.allow_overline = allow_overline
        self.history_length = history_length
        self.board_shape = (board_size, board_size)
        self.action_size = board_size * board_size
        self.input_planes = 2 * history_length + 1

    def initial_state(self) -> GomokuState:
        board = (0,) * self.action_size
        return GomokuState(
            board=board,
            board_size=self.board_size,
            current_player=1,
            history=(board,),
        )

    def current_player(self, state: GomokuState) -> int:
        return state.current_player

    def legal_actions(self, state: GomokuState) -> list[int]:
        if self.is_terminal(state):
            return []
        return [index for index, cell in enumerate(state.board) if cell == 0]

    def next_state(self, state: GomokuState, action: int) -> GomokuState:
        self._validate_state(state)
        if action < 0 or action >= self.action_size:
            msg = f"Action {action} is outside the action space."
            raise ValueError(msg)
        if state.board[action] != 0:
            msg = f"Action {action} is not legal because the cell is occupied."
            raise ValueError(msg)
        if self.is_terminal(state):
            msg = "Cannot apply an action to a terminal state."
            raise ValueError(msg)

        board = list(state.board)
        board[action] = state.current_player
        next_board = tuple(board)
        return GomokuState(
            board=next_board,
            board_size=self.board_size,
            current_player=-state.current_player,
            last_action=action,
            move_count=state.move_count + 1,
            history=(next_board, *self._history_boards(state))[: self.history_length],
        )

    def is_terminal(self, state: GomokuState) -> bool:
        self._validate_state(state)
        return state.winner != 0 or state.move_count >= self.action_size

    def outcome(self, state: GomokuState) -> float:
        self._validate_state(state)
        winner = state.winner
        if winner == 0:
            return 0.0
        return 1.0 if winner == state.current_player else -1.0

    def encode(self, state: GomokuState) -> EncodedState:
        self._validate_state(state)
        planes: list[tuple[tuple[float, ...], ...]] = []
        zero_board = (0,) * self.action_size
        history = self._history_boards(state)
        for index in range(self.history_length):
            board = history[index] if index < len(history) else zero_board
            planes.append(self._player_plane(board, state.current_player))
            planes.append(self._player_plane(board, -state.current_player))
        color_value = 1.0 if state.current_player == 1 else 0.0
        planes.append(
            tuple(
                tuple(color_value for _ in range(self.board_size))
                for _ in range(self.board_size)
            )
        )
        return tuple(planes)

    def action_to_coord(self, action: int) -> tuple[int, int]:
        if action < 0 or action >= self.action_size:
            msg = f"Action {action} is outside the action space."
            raise ValueError(msg)
        return divmod(action, self.board_size)

    def coord_to_action(self, coord: tuple[int, int]) -> int:
        row, col = coord
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            msg = f"Coordinate {coord} is outside the board."
            raise ValueError(msg)
        return row * self.board_size + col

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
            next_plane = [[0.0 for _ in range(self.board_size)] for _ in range(self.board_size)]
            for row in range(self.board_size):
                for col in range(self.board_size):
                    target_row, target_col = transform(row, col, self.board_size)
                    next_plane[target_row][target_col] = plane[row][col]
            planes.append(tuple(tuple(row) for row in next_plane))
        return tuple(planes)

    def _transform_policy(self, policy: Sequence[float], transform) -> tuple[float, ...]:
        transformed = [0.0 for _ in range(self.action_size)]
        for action, value in enumerate(policy):
            row, col = self.action_to_coord(action)
            target_row, target_col = transform(row, col, self.board_size)
            transformed[self.coord_to_action((target_row, target_col))] = float(value)
        return tuple(transformed)

    def _player_plane(
        self,
        board: tuple[int, ...],
        player: int,
    ) -> tuple[tuple[float, ...], ...]:
        rows: list[tuple[float, ...]] = []
        for row in range(self.board_size):
            rows.append(
                tuple(
                    1.0 if board[row * self.board_size + col] == player else 0.0
                    for col in range(self.board_size)
                )
            )
        return tuple(rows)

    def _history_boards(self, state: GomokuState) -> tuple[tuple[int, ...], ...]:
        return state.history or (state.board,)

    def _validate_state(self, state: GomokuState) -> None:
        if state.board_size != self.board_size:
            msg = "State board size does not match this game instance."
            raise ValueError(msg)
        if len(state.board) != self.action_size:
            msg = "State board length does not match this game instance."
            raise ValueError(msg)
        for board in state.history:
            if len(board) != self.action_size:
                msg = "State history board length does not match this game instance."
                raise ValueError(msg)
