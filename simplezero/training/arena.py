"""Checkpoint arena matches."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone

from simplezero.games.registry import create_game
from simplezero.models import (
    CenterMoveAI,
    ConventionalMCTSAI,
    GreedyHeuristicAI,
    GreedyMoveAI,
    RandomMoveAI,
)
from simplezero.models.loading import load_policy_value
from simplezero.storage.checkpoints import CheckpointMetadata
from simplezero.training.evaluator import evaluate_models

ARENA_ALGORITHMS = {
    "random": RandomMoveAI,
    "center": CenterMoveAI,
    "greedy": GreedyMoveAI,
    "heuristic": GreedyHeuristicAI,
    "mcts": ConventionalMCTSAI,
}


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
    candidate_policy, candidate_meta = _load_arena_player(
        game,
        run_dir,
        candidate,
        default_role="best",
        device=device,
    )
    reference_policy, reference_meta = _load_arena_player(
        game,
        run_dir,
        reference,
        default_role="best",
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


def available_arena_algorithms() -> list[dict[str, str]]:
    return [
        {"id": f"algorithm:{name}", "name": name, "model_type": "algorithm"}
        for name in sorted(ARENA_ALGORITHMS)
    ]


def _load_arena_player(
    game,
    run_dir: str,
    spec: str | None,
    default_role: str = "best",
    device: str = "cpu",
):
    if spec and _is_algorithm_spec(spec):
        algorithm = _algorithm_name(spec)
        factory = ARENA_ALGORITHMS.get(algorithm)
        if factory is None:
            msg = f"Unknown arena algorithm: {algorithm}"
            raise ValueError(msg)
        player = factory()
        return player, _algorithm_metadata(game.name, algorithm)
    return load_policy_value(
        game,
        run_dir,
        checkpoint_id=spec,
        role=None if spec else default_role,
        device=device,
    )


def _is_algorithm_spec(spec: str) -> bool:
    return spec.startswith(("algorithm:", "algo:", "baseline:"))


def _algorithm_name(spec: str) -> str:
    return spec.split(":", 1)[1].strip().lower()


def _algorithm_metadata(game_name: str, algorithm: str) -> CheckpointMetadata:
    return CheckpointMetadata(
        checkpoint_id=f"algorithm:{algorithm}",
        game=game_name,
        iteration=0,
        role="algorithm",
        created_at=datetime.now(timezone.utc).isoformat(),
        model_path="",
        metrics={"algorithm": algorithm},
        model_type="algorithm",
    )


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
