"""Single-process training orchestration."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from simplezero.config import ExperimentConfig, load_experiment_config
from simplezero.games.registry import create_game
from simplezero.mcts import MCTSSearch, SearchConfig
from simplezero.models import TabularPolicyValue
from simplezero.storage.checkpoints import CheckpointStore
from simplezero.storage.debug import SearchSnapshotWriter
from simplezero.storage.experiment import write_experiment_snapshot
from simplezero.storage.games import GamesWriter
from simplezero.storage.metrics import MetricsWriter
from simplezero.storage.samples import SamplesWriter, read_replay_samples
from simplezero.training.augmentation import augment_samples
from simplezero.training.evaluator import evaluate_models
from simplezero.training.replay_buffer import ReplayBuffer
from simplezero.training.self_play import play_game
from simplezero.training.trainer import TabularTrainer


def run_training(
    run_dir: str | Path,
    iterations: int = 2,
    games_per_iteration: int = 4,
    max_moves: int | None = None,
    game_name: str = "gomoku",
    board_size: int = 9,
    history_length: int = 8,
    simulations: int = 64,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    exploration_fraction: float = 0.25,
    temperature_moves: int = 20,
    replay_capacity: int = 50_000,
    batch_size: int = 512,
    training_steps: int = 1,
    evaluation_games: int = 8,
    promotion_score_rate: float = 0.55,
    backend: str = "tabular",
    device: str = "cpu",
    channels: int = 64,
    residual_blocks: int = 4,
    value_hidden: int = 128,
    train_epochs: int = 1,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    augment_symmetries: bool = True,
    config_snapshot: dict | None = None,
    record_search: bool = False,
    search_snapshot_limit: int = 8,
    seed: int = 20260518,
    verbose: bool = True,
    resume: bool = True,
) -> dict:
    rng = random.Random(seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if config_snapshot is None:
        config_snapshot = {
            "run": {"name": run_dir.name, "seed": seed},
            "game": {
                "type": game_name,
                "board_size": board_size,
                "history_length": history_length,
            },
            "model": {
                "backend": backend,
                "input_planes": 2 * history_length + 1,
                "channels": channels,
                "residual_blocks": residual_blocks,
                "value_hidden": value_hidden,
                "device": device,
            },
            "mcts": {
                "simulations": simulations,
                "c_puct": c_puct,
                "dirichlet_alpha": dirichlet_alpha,
                "exploration_fraction": exploration_fraction,
                "temperature_moves": temperature_moves,
            },
            "self_play": {
                "games_per_iteration": games_per_iteration,
                "max_moves": max_moves,
                "record_search": record_search,
                "search_snapshot_limit": search_snapshot_limit,
            },
            "training": {
                "iterations": iterations,
                "batch_size": batch_size,
                "training_steps": training_steps,
                "epochs": train_epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "augment_symmetries": augment_symmetries,
                "replay_capacity": replay_capacity,
            },
            "evaluation": {
                "games": evaluation_games,
                "promotion_score_rate": promotion_score_rate,
            },
        }
    experiment_metadata = write_experiment_snapshot(run_dir, config_snapshot)
    _log(
        verbose,
        f"[simplezero] run={run_dir} game={game_name} board_size={board_size} "
        f"backend={backend} iterations={iterations} resume={resume}",
    )

    game = create_game(game_name, board_size=board_size, history_length=history_length)
    checkpoint_store = CheckpointStore(run_dir)
    metrics = MetricsWriter(run_dir)
    games_writer = GamesWriter(run_dir, board_size=game.board_shape[0])
    samples_writer = SamplesWriter(run_dir)
    search_snapshot_writer = SearchSnapshotWriter(run_dir)
    replay = ReplayBuffer(capacity=replay_capacity, rng=rng)
    if resume:
        restored_samples = read_replay_samples(run_dir, limit=replay_capacity)
        compatible_samples = [
            sample for sample in restored_samples if _sample_matches_game(sample, game)
        ]
        replay.add_many(tuple(compatible_samples))
        if restored_samples:
            skipped = len(restored_samples) - len(compatible_samples)
            suffix = f" skipped_incompatible={skipped}" if skipped else ""
            _log(
                verbose,
                f"[simplezero] restored replay samples={len(compatible_samples)}{suffix}",
            )

    if backend == "tabular":
        save_model = checkpoint_store.save_tabular
        best_metadata = checkpoint_store.latest(role="best", model_type="tabular") if resume else None
        if best_metadata is None:
            _log(verbose, "[simplezero] creating bootstrap best checkpoint")
            bootstrap_model = TabularPolicyValue(game)
            best_metadata = save_model(
                bootstrap_model,
                game,
                iteration=0,
                role="best",
                metrics={"bootstrap": 1.0},
            )
    elif backend == "torch":
        from simplezero.models.torch_resnet import (
            ResidualPolicyValueNet,
            TorchModelConfig,
            TorchPolicyValue,
            require_torch,
        )
        from simplezero.training.torch_trainer import TorchPolicyValueTrainer, TorchTrainConfig

        torch, _, _ = require_torch()
        torch.manual_seed(seed)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        loaded_model = checkpoint_store.load_torch(device=device) if resume else None
        if loaded_model is not None and not _torch_model_matches_game(loaded_model, game):
            msg = (
                "The latest torch checkpoint in this run directory was trained for "
                f"board_shape={loaded_model.board_shape}, action_size={loaded_model.action_size}, "
                f"input_planes={loaded_model.config.input_planes}, "
                f"but the requested game requires board_shape={game.board_shape}, "
                f"action_size={game.action_size}, input_planes={getattr(game, 'input_planes', 3)}. "
                "Use a new run directory or match the game, board size, and history length "
                "of the existing checkpoint."
            )
            raise ValueError(msg)
        bootstrap_model = loaded_model or ResidualPolicyValueNet(
            board_shape=game.board_shape,
            action_size=game.action_size,
            config=TorchModelConfig(
                input_planes=getattr(game, "input_planes", 3),
                channels=channels,
                residual_blocks=residual_blocks,
                value_hidden=value_hidden,
                device=device,
            ),
        )
        save_model = checkpoint_store.save_torch
        best_metadata = checkpoint_store.latest(role="best", model_type="torch") if resume else None
        if best_metadata is None:
            _log(verbose, "[simplezero] creating bootstrap best checkpoint")
            best_metadata = save_model(
                bootstrap_model,
                game,
                iteration=0,
                role="best",
                metrics={"bootstrap": 1.0},
            )
    else:
        msg = f"Unknown backend: {backend}"
        raise ValueError(msg)

    latest_summary = {}
    start_iteration = _next_iteration(checkpoint_store, backend) if resume else 1
    end_iteration = start_iteration + iterations - 1
    if resume and start_iteration > 1:
        _log(
            verbose,
            f"[simplezero] resuming from iteration {start_iteration} "
            f"(latest checkpoint iteration {start_iteration - 1})",
        )
    for iteration in range(start_iteration, end_iteration + 1):
        iteration_started = time.perf_counter()
        _log(verbose, f"[simplezero] iteration {iteration}/{end_iteration}: self-play starting")
        if backend == "tabular":
            reference_policy_value = checkpoint_store.load_tabular(
                game,
                checkpoint_id=best_metadata.checkpoint_id,
            )
            candidate_model = checkpoint_store.load_tabular(
                game,
                checkpoint_id=best_metadata.checkpoint_id,
            )
            active_policy_value = reference_policy_value
            trainer = TabularTrainer(candidate_model)
        else:
            from simplezero.models.torch_resnet import TorchPolicyValue
            from simplezero.training.torch_trainer import TorchPolicyValueTrainer, TorchTrainConfig

            reference_network = checkpoint_store.load_torch(
                checkpoint_id=best_metadata.checkpoint_id,
                device=device,
            )
            if reference_network is not None and not _torch_model_matches_game(reference_network, game):
                msg = (
                    "The best torch checkpoint in this run directory is incompatible "
                    "with the requested game or board size. Use a new run directory "
                    "or train with matching settings."
                )
                raise ValueError(msg)
            candidate_model = checkpoint_store.load_torch(
                checkpoint_id=best_metadata.checkpoint_id,
                device=device,
            )
            reference_policy_value = TorchPolicyValue(game, reference_network)
            active_policy_value = reference_policy_value
            trainer = TorchPolicyValueTrainer(
                game,
                candidate_model,
                config=TorchTrainConfig(
                    batch_size=batch_size,
                    epochs=train_epochs,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                ),
            )

        search = MCTSSearch(
            game,
            active_policy_value,
            config=SearchConfig(
                simulations=simulations,
                c_puct=c_puct,
                dirichlet_alpha=dirichlet_alpha,
                exploration_fraction=exploration_fraction,
                temperature=1.0,
                add_root_noise=True,
            ),
            rng=rng,
        )

        self_play_started = time.perf_counter()
        records = [
            play_game(
                game,
                search,
                max_moves=max_moves,
                record_search=record_search,
                search_snapshot_limit=None,
                temperature_moves=temperature_moves,
            )
            for _ in range(games_per_iteration)
        ]
        self_play_seconds = max(time.perf_counter() - self_play_started, 1e-9)
        _log(
            verbose,
            f"[simplezero] iteration {iteration}: self-play finished "
            f"games={len(records)} positions={sum(len(record.actions) for record in records)} "
            f"seconds={self_play_seconds:.3f}",
        )
        for game_index, record in enumerate(records):
            replay.add_many(record.samples)
            games_writer.write(iteration, game_index, record)
            samples_writer.write_many(game, iteration, game_index, record.samples)
            if record_search:
                search_snapshot_writer.write_many(iteration, game_index, record.search_snapshots)

        train_started = time.perf_counter()
        _log(verbose, f"[simplezero] iteration {iteration}: training starting samples={len(replay)}")
        raw_samples_trained = 0
        augmented_samples_trained = 0
        train_results = []
        for train_step in range(max(1, training_steps)):
            training_batch = replay.sample(batch_size)
            augmented_batch = augment_samples(game, training_batch, enabled=augment_symmetries)
            raw_samples_trained += len(training_batch)
            augmented_samples_trained += len(augmented_batch)
            if augment_symmetries:
                _log(
                    verbose,
                    f"[simplezero] iteration {iteration}: training step {train_step + 1}/{max(1, training_steps)} "
                    f"augmentation expanded {len(training_batch)} -> {len(augmented_batch)} samples",
                )
            train_results.append(trainer.train(augmented_batch))
        train_result = _aggregate_train_results(train_results)
        train_seconds = max(time.perf_counter() - train_started, 1e-9)
        samples_pruned, samples_retained = samples_writer.prune(replay_capacity)
        if samples_pruned:
            _log(
                verbose,
                f"[simplezero] iteration {iteration}: pruned replay samples "
                f"removed={samples_pruned} retained={samples_retained}",
            )
        _log(
            verbose,
            f"[simplezero] iteration {iteration}: training finished "
            f"samples={train_result.samples} seconds={train_seconds:.3f}",
        )
        game_lengths = [len(record.actions) for record in records]
        outcomes = [record.outcome for record in records]
        positions = sum(game_lengths)
        payload = {
            "backend": backend,
            "iteration": iteration,
            "games": len(records),
            "samples_total": len(replay),
            "samples_trained": train_result.samples,
            "samples_raw_trained": raw_samples_trained,
            "sample_updates": augmented_samples_trained,
            "training_steps": max(1, training_steps),
            "samples_retained": samples_retained,
            "samples_pruned": samples_pruned,
            "augment_symmetries": 1.0 if augment_symmetries else 0.0,
            "avg_game_length": sum(game_lengths) / len(game_lengths),
            "draw_rate": sum(1 for outcome in outcomes if outcome == 0.0) / len(outcomes),
            "self_play_seconds": self_play_seconds,
            "training_seconds": train_seconds,
            "iteration_seconds": time.perf_counter() - iteration_started,
            "games_per_hour": len(records) / self_play_seconds * 3600.0,
            "positions_per_second": positions / self_play_seconds,
            "samples_per_second": train_result.samples / train_seconds,
        }
        if backend == "tabular":
            payload["unique_states"] = train_result.unique_states
            payload["value_abs_mean"] = train_result.value_abs_mean
        else:
            payload["train_steps"] = train_result.steps
            payload["loss_total"] = train_result.loss_total
            payload["loss_policy"] = train_result.loss_policy
            payload["loss_value"] = train_result.loss_value

        metrics.write("training.iteration", iteration, payload)
        metadata = save_model(
            candidate_model,
            game,
            iteration=iteration,
            role="candidate",
            metrics=payload,
        )
        _log(verbose, f"[simplezero] iteration {iteration}: candidate saved {metadata.checkpoint_id}")
        _log(verbose, f"[simplezero] iteration {iteration}: evaluation starting games={evaluation_games}")
        candidate_policy_value = (
            candidate_model
            if backend == "tabular"
            else TorchPolicyValue(game, candidate_model)
        )
        evaluation = evaluate_models(
            game,
            candidate_policy_value=candidate_policy_value,
            reference_policy_value=reference_policy_value,
            games=evaluation_games,
            simulations=max(1, simulations // 2),
            seed=seed + iteration,
        )
        eval_metrics = evaluation.to_metrics()
        promoted = evaluation.candidate_score_rate >= promotion_score_rate
        eval_metrics["promoted"] = 1.0 if promoted else 0.0
        eval_metrics["promotion_score_rate"] = promotion_score_rate
        metrics.write("evaluation.iteration", iteration, eval_metrics)
        _log(
            verbose,
            f"[simplezero] iteration {iteration}: evaluation score={evaluation.candidate_score_rate:.3f} "
            f"win_rate={evaluation.candidate_win_rate:.3f} promoted={promoted}",
        )
        if promoted:
            best_metadata = save_model(
                candidate_model,
                game,
                iteration=iteration,
                role="best",
                metrics=eval_metrics,
            )
            _log(verbose, f"[simplezero] iteration {iteration}: promoted to best {best_metadata.checkpoint_id}")
        else:
            _log(
                verbose,
                f"[simplezero] iteration {iteration}: candidate rejected; "
                f"next self-play will reload best {best_metadata.checkpoint_id}",
            )

        latest_summary = {
            "checkpoint": asdict(metadata),
            "experiment": asdict(experiment_metadata),
            "metrics": payload,
            "evaluation": eval_metrics,
            "best_checkpoint": asdict(best_metadata),
        }

    return latest_summary


def _torch_model_matches_game(model, game) -> bool:
    return (
        tuple(model.board_shape) == tuple(game.board_shape)
        and model.action_size == game.action_size
        and model.config.input_planes == getattr(game, "input_planes", model.config.input_planes)
    )


@dataclass(frozen=True, slots=True)
class _TrainAggregate:
    samples: int
    unique_states: int = 0
    value_abs_mean: float = 0.0
    steps: int = 0
    loss_total: float = 0.0
    loss_policy: float = 0.0
    loss_value: float = 0.0


def _aggregate_train_results(results) -> _TrainAggregate:
    if not results:
        return _TrainAggregate(samples=0)
    samples = sum(result.samples for result in results)
    steps = sum(getattr(result, "steps", 0) for result in results)
    weighted_value = sum(
        getattr(result, "value_abs_mean", 0.0) * result.samples
        for result in results
    )
    return _TrainAggregate(
        samples=samples,
        unique_states=getattr(results[-1], "unique_states", 0),
        value_abs_mean=weighted_value / samples if samples else 0.0,
        steps=steps,
        loss_total=_weighted_metric(results, "loss_total"),
        loss_policy=_weighted_metric(results, "loss_policy"),
        loss_value=_weighted_metric(results, "loss_value"),
    )


def _weighted_metric(results, name: str) -> float:
    total = 0.0
    weight_sum = 0
    for result in results:
        if not hasattr(result, name):
            continue
        weight = getattr(result, "steps", 0) or 1
        total += getattr(result, name) * weight
        weight_sum += weight
    if weight_sum == 0:
        return 0.0
    return total / weight_sum


def _sample_matches_game(sample, game) -> bool:
    if len(sample.policy) != game.action_size:
        return False
    encoded_state = getattr(sample.state, "encoded_state", None)
    if encoded_state is None:
        try:
            encoded_state = game.encode(sample.state)
        except (AttributeError, TypeError, ValueError):
            return False
    return _encoded_state_matches_game(encoded_state, game)


def _encoded_state_matches_game(encoded_state, game) -> bool:
    if len(encoded_state) != getattr(game, "input_planes", len(encoded_state)):
        return False
    for plane in encoded_state:
        if _nested_shape(plane) != tuple(game.board_shape):
            return False
    return True


def _nested_shape(value) -> tuple[int, ...] | None:
    if not isinstance(value, (list, tuple)):
        return ()
    if not value:
        return (0,)
    first_shape = _nested_shape(value[0])
    if first_shape is None:
        return None
    for item in value[1:]:
        if _nested_shape(item) != first_shape:
            return None
    return (len(value), *first_shape)


def _next_iteration(checkpoint_store: CheckpointStore, backend: str) -> int:
    latest = checkpoint_store.latest(model_type=backend)
    if latest is None:
        return 1
    return latest.iteration + 1


def _log(enabled: bool, message: str) -> None:
    if enabled:
        print(message, flush=True)


def run_training_from_config(
    config: ExperimentConfig,
    run_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    target_run_dir = Path(run_dir) if run_dir else Path("runs") / config.run.name
    return run_training(
        run_dir=target_run_dir,
        iterations=config.training.iterations,
        games_per_iteration=config.self_play.games_per_iteration,
        max_moves=config.self_play.max_moves,
        game_name=config.game.type,
        board_size=config.game.board_size,
        history_length=config.game.history_length,
        simulations=config.mcts.simulations,
        c_puct=config.mcts.c_puct,
        dirichlet_alpha=config.mcts.dirichlet_alpha,
        exploration_fraction=config.mcts.exploration_fraction,
        temperature_moves=config.mcts.temperature_moves,
        replay_capacity=config.training.replay_capacity,
        batch_size=config.training.batch_size,
        training_steps=config.training.training_steps,
        evaluation_games=config.evaluation.games,
        promotion_score_rate=config.evaluation.promotion_score_rate,
        backend=config.model.backend,
        device=config.model.device,
        channels=config.model.channels,
        residual_blocks=config.model.residual_blocks,
        value_hidden=config.model.value_hidden,
        train_epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        augment_symmetries=config.training.augment_symmetries,
        config_snapshot=config.to_dict(),
        record_search=config.self_play.record_search,
        search_snapshot_limit=config.self_play.search_snapshot_limit,
        seed=config.run.seed,
        verbose=verbose,
        resume=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SimpleZero training loop.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-dir", default="runs/gomoku-smoke")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--games-per-iteration", type=int, default=4)
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument("--game", default="gomoku", choices=["gomoku", "tictactoe"])
    parser.add_argument("--board-size", type=int, default=9)
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--exploration-fraction", type=float, default=0.25)
    parser.add_argument("--temperature-moves", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--training-steps", type=int, default=1)
    parser.add_argument("--evaluation-games", type=int, default=8)
    parser.add_argument("--promotion-score-rate", type=float, default=0.55)
    parser.add_argument("--backend", default="tabular", choices=["tabular", "torch"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--residual-blocks", type=int, default=4)
    parser.add_argument("--value-hidden", type=int, default=128)
    parser.add_argument("--train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-augment-symmetries", action="store_true")
    parser.add_argument("--record-search", action="store_true")
    parser.add_argument("--search-snapshot-limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if args.config:
        summary = run_training_from_config(load_experiment_config(args.config), run_dir=args.run_dir)
    else:
        summary = run_training(
            run_dir=args.run_dir,
            iterations=args.iterations,
            games_per_iteration=args.games_per_iteration,
            max_moves=args.max_moves,
            game_name=args.game,
            board_size=args.board_size,
            history_length=args.history_length,
            simulations=args.simulations,
            c_puct=args.c_puct,
            dirichlet_alpha=args.dirichlet_alpha,
            exploration_fraction=args.exploration_fraction,
            temperature_moves=args.temperature_moves,
            batch_size=args.batch_size,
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
            search_snapshot_limit=args.search_snapshot_limit,
            seed=args.seed,
            resume=not args.fresh,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
