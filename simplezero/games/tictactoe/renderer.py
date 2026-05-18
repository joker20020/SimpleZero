"""Tic-tac-toe renderer."""

from simplezero.games.rendering import RenderedBoard, render_square_board


def render(actions: list[int]) -> RenderedBoard:
    return render_square_board(3, actions)
