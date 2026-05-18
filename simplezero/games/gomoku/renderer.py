"""Gomoku renderer."""

from simplezero.games.rendering import RenderedBoard, render_square_board


def render(actions: list[int], board_size: int = 15) -> RenderedBoard:
    return render_square_board(board_size, actions)
