"""Generic board rendering helpers for UI and API consumers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RenderedCell:
    action: int
    row: int
    col: int
    value: int
    is_last: bool


@dataclass(frozen=True, slots=True)
class RenderedBoard:
    board_size: int
    cells: list[RenderedCell]


def render_square_board(board_size: int, actions: list[int]) -> RenderedBoard:
    values = [0 for _ in range(board_size * board_size)]
    player = 1
    for action in actions:
        if 0 <= action < len(values):
            values[action] = player
        player = -player
    last = actions[-1] if actions else None
    return RenderedBoard(
        board_size=board_size,
        cells=[
            RenderedCell(
                action=action,
                row=action // board_size,
                col=action % board_size,
                value=value,
                is_last=action == last,
            )
            for action, value in enumerate(values)
        ],
    )
