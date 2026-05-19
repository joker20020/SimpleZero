"""Small policy-value functions useful before a neural network is trained."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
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
        simulations: int | None = None,
    ) -> int:
        _ = simulations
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
        simulations: int | None = None,
    ) -> int:
        _ = simulations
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
        simulations: int | None = None,
    ) -> int:
        _ = simulations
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


class GreedyMoveAI(Generic[StateT]):
    """Greedy one-ply baseline using immediate tactical and shape scores."""

    name = "greedy"

    def select_action(
        self,
        game: Game[StateT],
        state: StateT,
        rng: random.Random,
        simulations: int | None = None,
    ) -> int:
        _ = simulations
        legal_actions = game.legal_actions(state)
        if not legal_actions:
            msg = "Cannot select an action from a terminal state."
            raise ValueError(msg)

        player = game.current_player(state)
        scored = []
        for action in legal_actions:
            if _move_wins(game, state, action, player):
                return action
            blocks_win = _move_wins_for_player(game, state, action, -player)
            next_state = game.next_state(state, action)
            next_score = _position_score(game, next_state, player)
            scored.append((float(blocks_win) * 1_000.0 + next_score, rng.random(), action))
        return max(scored)[2]


class ConventionalMCTSAI(Generic[StateT]):
    """UCT Monte Carlo tree search with random rollouts and no neural prior/value."""

    name = "mcts"

    def __init__(self, exploration: float = math.sqrt(2.0)) -> None:
        self.exploration = exploration

    def select_action(
        self,
        game: Game[StateT],
        state: StateT,
        rng: random.Random,
        simulations: int | None = None,
    ) -> int:
        legal_actions = game.legal_actions(state)
        if not legal_actions:
            msg = "Cannot select an action from a terminal state."
            raise ValueError(msg)
        rollout_count = max(1, int(simulations or 64))
        root_player = game.current_player(state)
        root = _RolloutNode(state=state, untried_actions=list(legal_actions))

        for _ in range(rollout_count):
            node = root
            sim_state = state

            while (
                not game.is_terminal(sim_state)
                and not node.untried_actions
                and node.children
            ):
                node = self._select_child(node, rng)
                sim_state = node.state

            if node.untried_actions and not game.is_terminal(sim_state):
                action = rng.choice(node.untried_actions)
                node.untried_actions.remove(action)
                sim_state = game.next_state(sim_state, action)
                child = _RolloutNode(
                    state=sim_state,
                    parent=node,
                    action=action,
                    untried_actions=game.legal_actions(sim_state),
                )
                node.children[action] = child
                node = child

            value = _rollout_value(game, sim_state, root_player, rng)
            while node is not None:
                node.visits += 1
                node.value_sum += value
                node = node.parent

        return max(
            root.children.values(),
            key=lambda child: (child.visits, child.value_sum / max(1, child.visits), rng.random()),
        ).action

    def _select_child(
        self,
        node: "_RolloutNode[StateT]",
        rng: random.Random,
    ) -> "_RolloutNode[StateT]":
        log_parent = math.log(max(1, node.visits))

        def score(child: _RolloutNode[StateT]) -> float:
            if child.visits == 0:
                return float("inf")
            exploitation = child.value_sum / child.visits
            exploration = self.exploration * math.sqrt(log_parent / child.visits)
            return exploitation + exploration + rng.random() * 1e-9

        return max(node.children.values(), key=score)


@dataclass(slots=True)
class _RolloutNode(Generic[StateT]):
    state: StateT
    parent: "_RolloutNode[StateT] | None" = None
    action: int = -1
    untried_actions: list[int] = field(default_factory=list)
    children: dict[int, "_RolloutNode[StateT]"] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0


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


def _position_score(game: Game[StateT], state: StateT, player: int) -> float:
    board = getattr(state, "board", ())
    if not board:
        return 0.0
    score = 0.0
    for action, cell in enumerate(board):
        if cell == player:
            score += _line_potential_score(game, state, action, player)
        elif cell == -player:
            score -= 0.85 * _line_potential_score(game, state, action, -player)
    return score


def _rollout_value(
    game: Game[StateT],
    state: StateT,
    root_player: int,
    rng: random.Random,
) -> float:
    rollout_state = state
    limit = max(1, game.action_size)
    for _ in range(limit):
        if game.is_terminal(rollout_state):
            break
        legal_actions = game.legal_actions(rollout_state)
        if not legal_actions:
            break
        rollout_state = game.next_state(rollout_state, rng.choice(legal_actions))

    winner = _winner_from_state(game, rollout_state)
    if winner == root_player:
        return 1.0
    if winner == -root_player:
        return -1.0
    return 0.0


def _winner_from_state(game: Game[StateT], state: StateT) -> int:
    if not game.is_terminal(state):
        return 0
    value = game.outcome(state)
    if value == 0.0:
        return 0
    terminal_player = game.current_player(state)
    return terminal_player if value > 0 else -terminal_player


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
