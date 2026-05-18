"""Self-play game generation."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from typing import Generic, TypeVar

from simplezero.games.base import Game
from simplezero.games.gomoku import GomokuGame
from simplezero.mcts import MCTSSearch, SearchConfig
from simplezero.models import CenterBiasPolicyValue

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class SelfPlaySample(Generic[StateT]):
    state: StateT
    policy: tuple[float, ...]
    value: float
    player: int
    move_index: int


@dataclass(frozen=True, slots=True)
class SearchActionSnapshot:
    action: int
    prior: float
    visits: int
    q: float
    final_prob: float


@dataclass(frozen=True, slots=True)
class SearchSnapshot:
    move_index: int
    selected_action: int
    root_value: float
    actions: tuple[SearchActionSnapshot, ...]


@dataclass(frozen=True, slots=True)
class SelfPlayRecord(Generic[StateT]):
    samples: tuple[SelfPlaySample[StateT], ...]
    actions: tuple[int, ...]
    terminal_state: StateT
    outcome: float
    search_snapshots: tuple[SearchSnapshot, ...] = ()


def play_game(
    game: Game[StateT],
    search: MCTSSearch[StateT],
    max_moves: int | None = None,
    record_search: bool = False,
    search_snapshot_limit: int | None = None,
    temperature_moves: int = 20,
) -> SelfPlayRecord[StateT]:
    """Generate one self-play game and return AlphaZero training samples."""

    state = game.initial_state()
    pending: list[tuple[StateT, tuple[float, ...], int, int]] = []
    actions: list[int] = []
    search_snapshots: list[SearchSnapshot] = []
    move_limit = max_moves or game.action_size

    for move_index in range(move_limit):
        if game.is_terminal(state):
            break

        temperature = 1.0 if move_index < temperature_moves else 0.0
        result = search.run(state, temperature=temperature)
        player = game.current_player(state)
        pending.append((state, result.policy, player, move_index))
        actions.append(result.action)
        if record_search:
            search_snapshots.append(
                SearchSnapshot(
                    move_index=move_index,
                    selected_action=result.action,
                    root_value=result.root_value,
                    actions=tuple(
                        SearchActionSnapshot(
                            action=item.action,
                            prior=item.prior,
                            visits=item.visits,
                            q=item.q_value,
                            final_prob=result.policy[item.action],
                        )
                        for item in (
                            result.root_actions
                            if search_snapshot_limit is None
                            else result.root_actions[:search_snapshot_limit]
                        )
                    ),
                )
            )
        state = game.next_state(state, result.action)

    terminal_player = game.current_player(state)
    terminal_outcome = game.outcome(state) if game.is_terminal(state) else 0.0
    samples = tuple(
        SelfPlaySample(
            state=sample_state,
            policy=policy,
            value=terminal_outcome if player == terminal_player else -terminal_outcome,
            player=player,
            move_index=move_index,
        )
        for sample_state, policy, player, move_index in pending
    )

    return SelfPlayRecord(
        samples=samples,
        actions=tuple(actions),
        terminal_state=state,
        outcome=terminal_outcome,
        search_snapshots=tuple(search_snapshots),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gomoku self-play games.")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260518)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    game = GomokuGame(board_size=args.board_size)
    policy_value = CenterBiasPolicyValue(game)
    config = SearchConfig(
        simulations=args.simulations,
        temperature=1.0,
        add_root_noise=True,
    )
    search = MCTSSearch(game, policy_value, config=config, rng=rng)

    records = [play_game(game, search) for _ in range(args.games)]
    summary = {
        "games": len(records),
        "board_size": args.board_size,
        "simulations": args.simulations,
        "samples": sum(len(record.samples) for record in records),
        "moves": [len(record.actions) for record in records],
        "outcomes": [record.outcome for record in records],
        "first_game_actions": records[0].actions if records else (),
    }
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2))


def _json_ready(value):
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return _json_ready(asdict(value))
    return value


if __name__ == "__main__":
    main()
