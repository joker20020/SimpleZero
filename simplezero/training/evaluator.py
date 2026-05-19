"""Model evaluation and promotion helpers."""

from __future__ import annotations

import random
import math
from dataclasses import dataclass
from typing import Generic, TypeVar

from simplezero.games.base import Game
from simplezero.mcts import MCTSSearch, SearchConfig

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class MatchResult:
    winner: int
    moves: int
    candidate_player: int
    actions: tuple[int, ...] = ()

    @property
    def candidate_won(self) -> bool:
        return self.winner == self.candidate_player

    @property
    def draw(self) -> bool:
        return self.winner == 0


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    games: int
    candidate_wins: int
    reference_wins: int
    draws: int
    candidate_win_rate: float
    candidate_score_rate: float
    avg_moves: float
    score_ci_low: float = 0.0
    score_ci_high: float = 0.0
    elo_estimate: float = 0.0
    candidate_black_games: int = 0
    candidate_black_wins: int = 0
    candidate_white_games: int = 0
    candidate_white_wins: int = 0
    matches: tuple[MatchResult, ...] = ()

    def to_metrics(self) -> dict[str, float]:
        return {
            "evaluation_games": float(self.games),
            "candidate_wins": float(self.candidate_wins),
            "reference_wins": float(self.reference_wins),
            "draws": float(self.draws),
            "candidate_win_rate": self.candidate_win_rate,
            "candidate_score_rate": self.candidate_score_rate,
            "evaluation_avg_moves": self.avg_moves,
            "candidate_score_ci_low": self.score_ci_low,
            "candidate_score_ci_high": self.score_ci_high,
            "candidate_elo_estimate": self.elo_estimate,
            "candidate_black_games": float(self.candidate_black_games),
            "candidate_black_wins": float(self.candidate_black_wins),
            "candidate_white_games": float(self.candidate_white_games),
            "candidate_white_wins": float(self.candidate_white_wins),
        }


def play_match(
    game: Game[StateT],
    candidate_policy_value,
    reference_policy_value,
    candidate_player: int,
    simulations: int,
    rng: random.Random,
    max_moves: int | None = None,
    opening_actions: list[int] | None = None,
) -> MatchResult:
    state = game.initial_state()
    actions: list[int] = []
    for action in opening_actions or []:
        if game.is_terminal(state):
            break
        state = game.next_state(state, action)
        actions.append(action)
    move_limit = max_moves or game.action_size
    moves_played = 0

    for _ in range(move_limit):
        if game.is_terminal(state):
            break
        player = game.current_player(state)
        policy_value = candidate_policy_value if player == candidate_player else reference_policy_value
        action = _select_action(game, state, policy_value, simulations, rng)
        state = game.next_state(state, action)
        actions.append(action)
        moves_played += 1

    winner = _winner_from_terminal_value(game, state)
    return MatchResult(
        winner=winner,
        moves=moves_played,
        candidate_player=candidate_player,
        actions=tuple(actions),
    )


def _select_action(
    game: Game[StateT],
    state: StateT,
    policy_value_or_actor,
    simulations: int,
    rng: random.Random,
) -> int:
    if hasattr(policy_value_or_actor, "select_action"):
        return int(policy_value_or_actor.select_action(game, state, rng, simulations=simulations))
    search = MCTSSearch(
        game,
        policy_value_or_actor,
        config=SearchConfig(
            simulations=simulations,
            temperature=0.0,
            add_root_noise=False,
        ),
        rng=rng,
    )
    return search.run(state).action


def evaluate_models(
    game: Game[StateT],
    candidate_policy_value,
    reference_policy_value,
    games: int = 20,
    simulations: int = 64,
    seed: int = 20260518,
    opening_actions: list[int] | None = None,
) -> EvaluationResult:
    rng = random.Random(seed)
    results = [
        play_match(
            game,
            candidate_policy_value,
            reference_policy_value,
            candidate_player=1 if index % 2 == 0 else -1,
            simulations=simulations,
            rng=rng,
            opening_actions=opening_actions,
        )
        for index in range(games)
    ]
    candidate_wins = sum(1 for result in results if result.candidate_won)
    draws = sum(1 for result in results if result.draw)
    reference_wins = games - candidate_wins - draws
    candidate_score_rate = (candidate_wins + 0.5 * draws) / games if games else 0.0
    ci_low, ci_high = _wilson_interval(candidate_score_rate, games)
    black_results = [result for result in results if result.candidate_player == 1]
    white_results = [result for result in results if result.candidate_player == -1]
    return EvaluationResult(
        games=games,
        candidate_wins=candidate_wins,
        reference_wins=reference_wins,
        draws=draws,
        candidate_win_rate=candidate_wins / games if games else 0.0,
        candidate_score_rate=candidate_score_rate,
        avg_moves=sum(result.moves for result in results) / games if games else 0.0,
        score_ci_low=ci_low,
        score_ci_high=ci_high,
        elo_estimate=_elo_from_score(candidate_score_rate),
        candidate_black_games=len(black_results),
        candidate_black_wins=sum(1 for result in black_results if result.candidate_won),
        candidate_white_games=len(white_results),
        candidate_white_wins=sum(1 for result in white_results if result.candidate_won),
        matches=tuple(results),
    )


def _winner_from_terminal_value(game: Game[StateT], state: StateT) -> int:
    if not game.is_terminal(state):
        return 0
    value = game.outcome(state)
    if value == 0.0:
        return 0
    terminal_player = game.current_player(state)
    return terminal_player if value > 0 else -terminal_player


def _wilson_interval(score_rate: float, games: int, z: float = 1.96) -> tuple[float, float]:
    if games <= 0:
        return 0.0, 0.0
    denominator = 1.0 + z * z / games
    center = score_rate + z * z / (2.0 * games)
    spread = z * math.sqrt((score_rate * (1.0 - score_rate) + z * z / (4.0 * games)) / games)
    return max(0.0, (center - spread) / denominator), min(1.0, (center + spread) / denominator)


def _elo_from_score(score_rate: float) -> float:
    clamped = min(0.999, max(0.001, score_rate))
    return -400.0 * math.log10((1.0 / clamped) - 1.0)
