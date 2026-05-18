"""Game factory."""

from __future__ import annotations

from simplezero.games.gomoku import GomokuGame
from simplezero.games.tictactoe import TicTacToeGame


def create_game(name: str, board_size: int | None = None):
    normalized = name.lower().replace("-", "").replace("_", "")
    if normalized == "gomoku":
        return GomokuGame(board_size=board_size or 15)
    if normalized in {"tictactoe", "ttt"}:
        return TicTacToeGame()
    msg = f"Unknown game: {name}"
    raise ValueError(msg)
