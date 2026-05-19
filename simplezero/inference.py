"""Inference helpers and CLI."""

from __future__ import annotations

import argparse
import json

from simplezero.games.registry import create_game
from simplezero.mcts import MCTSSearch, SearchConfig
from simplezero.models.loading import load_policy_value


def infer_move(
    run_dir: str,
    actions: list[int],
    checkpoint_id: str | None = None,
    game_name: str = "gomoku",
    board_size: int = 9,
    history_length: int = 8,
    simulations: int = 64,
    device: str = "cpu",
) -> dict:
    game = create_game(game_name, board_size=board_size, history_length=history_length)
    state = game.initial_state()
    for action in actions:
        if game.is_terminal(state):
            break
        if action not in game.legal_actions(state):
            raise ValueError(f"Illegal action: {action}")
        state = game.next_state(state, action)
    if game.is_terminal(state):
        raise ValueError("Cannot infer a move from a terminal state.")
    policy_value, metadata = load_policy_value(
        game,
        run_dir,
        checkpoint_id=checkpoint_id,
        device=device,
    )
    search = MCTSSearch(
        game,
        policy_value,
        config=SearchConfig(simulations=simulations, temperature=0.0, add_root_noise=False),
    )
    result = search.run(state)
    return {
        "checkpoint_id": metadata.checkpoint_id,
        "selected_action": result.action,
        "selected_coord": game.action_to_coord(result.action),
        "root_value": result.root_value,
        "top_actions": [
            {
                "action": item.action,
                "coord": game.action_to_coord(item.action),
                "prior": item.prior,
                "visits": item.visits,
                "q": item.q_value,
                "probability": result.policy[item.action],
            }
            for item in result.root_actions[:12]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer the next move from a checkpoint.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint-id", default=None)
    parser.add_argument("--game", dest="game_name", default="gomoku", choices=["gomoku", "tictactoe"])
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actions", default="")
    args = parser.parse_args()
    actions = [int(item) for item in args.actions.split(",") if item.strip()]
    print(
        json.dumps(
            infer_move(
                run_dir=args.run_dir,
                actions=actions,
                checkpoint_id=args.checkpoint_id,
                game_name=args.game_name,
                board_size=args.board_size,
                history_length=args.history_length,
                simulations=args.simulations,
                device=args.device,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
