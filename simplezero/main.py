"""Unified command-line launcher for SimpleZero."""

from __future__ import annotations

import argparse
import json

from simplezero.inference import infer_move
from simplezero.training.arena import run_arena
from simplezero.training.orchestrator import run_training, run_training_from_config
from simplezero.config import load_experiment_config
from simplezero.ui.report import generate_report


def main() -> None:
    parser = argparse.ArgumentParser(description="SimpleZero launcher.")
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="Start the FastAPI web console.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--runs-root", default="runs")

    train = subparsers.add_parser("train", help="Run training.")
    train.add_argument("--config", default=None)
    train.add_argument("--run-dir", default="runs/gomoku-smoke")
    train.add_argument("--iterations", type=int, default=2)
    train.add_argument("--games-per-iteration", type=int, default=4)
    train.add_argument("--game", default="gomoku", choices=["gomoku", "tictactoe"])
    train.add_argument("--board-size", type=int, default=9)
    train.add_argument("--history-length", type=int, default=8)
    train.add_argument("--simulations", type=int, default=64)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--replay-capacity", type=int, default=50_000)
    train.add_argument("--training-steps", type=int, default=1)
    train.add_argument("--evaluation-games", type=int, default=8)
    train.add_argument("--promotion-score-rate", type=float, default=0.55)
    train.add_argument("--backend", default="tabular", choices=["tabular", "torch"])
    train.add_argument("--device", default="cpu")
    train.add_argument("--channels", type=int, default=64)
    train.add_argument("--residual-blocks", type=int, default=4)
    train.add_argument("--value-hidden", type=int, default=128)
    train.add_argument("--train-epochs", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--no-augment-symmetries", action="store_true")
    train.add_argument("--c-puct", type=float, default=1.5)
    train.add_argument("--dirichlet-alpha", type=float, default=0.3)
    train.add_argument("--exploration-fraction", type=float, default=0.25)
    train.add_argument("--temperature-moves", type=int, default=20)
    train.add_argument("--record-search", action="store_true")
    train.add_argument("--seed", type=int, default=20260518)
    train.add_argument("--fresh", action="store_true")

    report = subparsers.add_parser("report", help="Generate a static HTML report.")
    report.add_argument("--run-dir", required=True)
    report.add_argument("--output", default=None)

    infer = subparsers.add_parser("infer", help="Infer the next move.")
    infer.add_argument("--run-dir", required=True)
    infer.add_argument("--checkpoint-id", default=None)
    infer.add_argument("--game", dest="game_name", default="gomoku", choices=["gomoku", "tictactoe"])
    infer.add_argument("--board-size", type=int, default=9)
    infer.add_argument("--history-length", type=int, default=8)
    infer.add_argument("--simulations", type=int, default=64)
    infer.add_argument("--device", default="cpu")
    infer.add_argument("--actions", default="")

    arena = subparsers.add_parser("arena", help="Run checkpoint arena matches.")
    arena.add_argument("--run-dir", required=True)
    arena.add_argument("--candidate", default=None)
    arena.add_argument("--reference", default=None)
    arena.add_argument("--game", dest="game_name", default="gomoku", choices=["gomoku", "tictactoe"])
    arena.add_argument("--board-size", type=int, default=9)
    arena.add_argument("--history-length", type=int, default=8)
    arena.add_argument("--games", type=int, default=20)
    arena.add_argument("--simulations", type=int, default=64)
    arena.add_argument("--device", default="cpu")
    arena.add_argument("--seed", type=int, default=20260518)
    arena.add_argument("--opening-actions", default="")

    demo = subparsers.add_parser("demo", help="Run a tiny debug training job and generate a report.")
    demo.add_argument("--run-dir", default="runs/demo")

    args = parser.parse_args()
    command = args.command or "serve"

    if command == "serve":
        from simplezero.api.server import run_server

        run_server(host=args.host, port=args.port, runs_root=args.runs_root)
    elif command == "train":
        if args.config:
            summary = run_training_from_config(
                load_experiment_config(args.config),
                run_dir=args.run_dir,
            )
        else:
            summary = run_training(
                run_dir=args.run_dir,
                iterations=args.iterations,
                games_per_iteration=args.games_per_iteration,
                game_name=args.game,
                board_size=args.board_size,
                history_length=args.history_length,
                simulations=args.simulations,
                c_puct=args.c_puct,
                dirichlet_alpha=args.dirichlet_alpha,
                exploration_fraction=args.exploration_fraction,
                temperature_moves=args.temperature_moves,
                batch_size=args.batch_size,
                replay_capacity=args.replay_capacity,
                training_steps=args.training_steps,
                evaluation_games=args.evaluation_games,
                promotion_score_rate=args.promotion_score_rate,
                backend=args.backend,
                device=args.device,
                channels=args.channels,
                residual_blocks=args.residual_blocks,
                value_hidden=args.value_hidden,
                train_epochs=args.train_epochs,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                augment_symmetries=not args.no_augment_symmetries,
                record_search=args.record_search,
                seed=args.seed,
                resume=not args.fresh,
            )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif command == "report":
        print(generate_report(args.run_dir, args.output))
    elif command == "infer":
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
    elif command == "arena":
        payload = vars(args)
        payload.pop("command")
        payload["opening_actions"] = [
            int(item) for item in payload["opening_actions"].split(",") if item.strip()
        ]
        print(json.dumps(run_arena(**payload), ensure_ascii=False, indent=2))
    elif command == "demo":
        summary = run_training(
            run_dir=args.run_dir,
            game_name="tictactoe",
            iterations=1,
            games_per_iteration=1,
            simulations=2,
            batch_size=8,
            evaluation_games=1,
            record_search=True,
        )
        report_path = generate_report(args.run_dir)
        print(json.dumps({"summary": summary, "report": str(report_path)}, ensure_ascii=False, indent=2))
    else:
        parser.print_help()
