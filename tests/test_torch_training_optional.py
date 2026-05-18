from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simplezero.games.tictactoe import TicTacToeGame
from simplezero.mcts import MCTSSearch, SearchConfig
from simplezero.models.torch_resnet import (
    ResidualPolicyValueNet,
    TorchModelConfig,
    TorchPolicyValue,
    require_torch,
)
from simplezero.storage.checkpoints import CheckpointStore
from simplezero.training.orchestrator import run_training
from simplezero.training.self_play import play_game
from simplezero.training.torch_trainer import TorchPolicyValueTrainer, TorchTrainConfig


class TorchTrainingOptionalTest(unittest.TestCase):
    def test_torch_backend_can_train_one_tiny_batch_when_available(self) -> None:
        try:
            require_torch()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

        game = TicTacToeGame()
        network = ResidualPolicyValueNet(
            board_shape=game.board_shape,
            action_size=game.action_size,
            config=TorchModelConfig(
                input_planes=game.input_planes,
                channels=8,
                residual_blocks=1,
            ),
        )
        policy_value = TorchPolicyValue(game, network)
        search = MCTSSearch(
            game,
            policy_value,
            config=SearchConfig(simulations=2, add_root_noise=False),
        )
        record = play_game(game, search, max_moves=3)
        trainer = TorchPolicyValueTrainer(
            game,
            network,
            config=TorchTrainConfig(batch_size=4, epochs=1),
        )

        result = trainer.train(list(record.samples))

        self.assertGreater(result.samples, 0)
        self.assertGreater(result.steps, 0)

    def test_torch_checkpoint_round_trip_when_available(self) -> None:
        try:
            require_torch()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

        game = TicTacToeGame()
        network = ResidualPolicyValueNet(
            board_shape=game.board_shape,
            action_size=game.action_size,
            config=TorchModelConfig(
                input_planes=game.input_planes,
                channels=8,
                residual_blocks=1,
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            store = CheckpointStore(directory)
            metadata = store.save_torch(
                network,
                game,
                iteration=1,
                role="best",
                metrics={"loss_total": 1.0},
            )
            loaded = store.load_torch(device="cpu")

        self.assertEqual(metadata.model_type, "torch")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.action_size, game.action_size)

    def test_torch_training_rejects_incompatible_run_directory(self) -> None:
        try:
            require_torch()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "torch-mismatch"
            run_training(
                run_dir=run_dir,
                backend="torch",
                game_name="tictactoe",
                board_size=3,
                iterations=1,
                games_per_iteration=1,
                simulations=2,
                batch_size=4,
                evaluation_games=1,
                channels=8,
                residual_blocks=1,
                verbose=False,
            )

            with self.assertRaisesRegex(ValueError, "Use a new run directory"):
                run_training(
                    run_dir=run_dir,
                    backend="torch",
                    game_name="gomoku",
                    board_size=5,
                    iterations=1,
                    games_per_iteration=1,
                    simulations=2,
                    batch_size=4,
                    evaluation_games=1,
                    channels=8,
                    residual_blocks=1,
                    verbose=False,
                )

    def test_torch_training_resumes_with_stored_replay_samples(self) -> None:
        try:
            require_torch()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "torch-resume"
            common = {
                "run_dir": run_dir,
                "backend": "torch",
                "game_name": "tictactoe",
                "board_size": 3,
                "iterations": 1,
                "games_per_iteration": 1,
                "simulations": 2,
                "batch_size": 4,
                "evaluation_games": 1,
                "channels": 8,
                "residual_blocks": 1,
                "verbose": False,
            }
            run_training(**common)
            summary = run_training(**common)

            self.assertEqual(summary["checkpoint"]["iteration"], 2)


if __name__ == "__main__":
    unittest.main()
