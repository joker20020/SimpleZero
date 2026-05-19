"""Checkpoint arena matches."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from simplezero.games.registry import create_game
from simplezero.models.loading import load_policy_value
from simplezero.training.evaluator import evaluate_models


def run_arena(
    run_dir: str,
    candidate: str | None = None,
    reference: str | None = None,
    game_name: str = "gomoku",
    board_size: int = 9,
    history_length: int = 8,
    games: int = 20,
    simulations: int = 64,
    device: str = "cpu",
    seed: int = 20260518,
    opening_actions: list[int] | None = None,
) -> dict:
    game = create_game(game_name, board_size=board_size, history_length=history_length)
    candidate_policy, candidate_meta = load_policy_value(
        game,
        run_dir,
        checkpoint_id=candidate,
        role=None if candidate else "best",
        device=device,
    )
    reference_policy, reference_meta = load_policy_value(
        game,
        run_dir,
        checkpoint_id=reference,
        role=None if reference else "best",
        device=device,
    )
    result = evaluate_models(
        game,
        candidate_policy,
        reference_policy,
        games=games,
        simulations=simulations,
        seed=seed,
        opening_actions=opening_actions,
    )
    return {
        "candidate": asdict(candidate_meta),
        "reference": asdict(reference_meta),
        "game": game.name,
        "board_size": game.board_shape[0],
        "matches": [
            {
                "game_index": index,
                "winner": match.winner,
                "moves": match.moves,
                "candidate_player": match.candidate_player,
                "candidate_won": match.candidate_won,
                "draw": match.draw,
                "actions": list(match.actions),
            }
            for index, match in enumerate(result.matches)
        ],
        "result": asdict(result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run checkpoint arena matches.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--game", dest="game_name", default="gomoku", choices=["gomoku", "tictactoe"])
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--opening-actions", default="")
    args = parser.parse_args()
    payload = vars(args)
    payload["opening_actions"] = [
        int(item) for item in payload.pop("opening_actions").split(",") if item.strip()
    ]
    print(json.dumps(run_arena(**payload), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
