from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simplezero.config import load_experiment_config
from simplezero.games.tictactoe import TicTacToeGame
from simplezero.inference import infer_move
from simplezero.storage.debug import read_search_snapshots
from simplezero.storage.samples import SamplesWriter, read_samples
from simplezero.training.arena import run_arena
from simplezero.training.orchestrator import run_training, run_training_from_config
from simplezero.training.self_play import SelfPlaySample


class ConfigArtifactsInferenceTest(unittest.TestCase):
    def test_config_driven_run_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(_tiny_tictactoe_config(), encoding="utf-8")
            config = load_experiment_config(config_path)
            summary = run_training_from_config(
                config,
                run_dir=Path(directory) / "cfg-run",
                verbose=False,
            )
            run_dir = Path(directory) / "cfg-run"

            self.assertTrue((run_dir / "config.yaml").exists())
            self.assertTrue((run_dir / "experiment.json").exists())
            self.assertTrue((run_dir / "samples" / "samples.jsonl").exists())
            self.assertEqual(summary["experiment"]["run_id"], "cfg-run")

    def test_search_snapshots_samples_inference_and_arena(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(_tiny_tictactoe_config(), encoding="utf-8")
            run_dir = Path(directory) / "debug-run"
            run_training_from_config(
                load_experiment_config(config_path),
                run_dir=run_dir,
                verbose=False,
            )
            run_training(
                run_dir=run_dir,
                game_name="tictactoe",
                iterations=1,
                games_per_iteration=1,
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                record_search=True,
                seed=33,
                verbose=False,
            )

            self.assertGreater(len(read_samples(run_dir)), 0)
            self.assertGreater(len(read_search_snapshots(run_dir)), 0)
            first_snapshot = read_search_snapshots(run_dir)[0]
            self.assertEqual(len(first_snapshot["actions"]), 9)
            move = infer_move(
                run_dir=str(run_dir),
                actions=[],
                game_name="tictactoe",
                simulations=2,
            )
            self.assertIn("selected_action", move)

            arena = run_arena(
                run_dir=str(run_dir),
                game_name="tictactoe",
                games=1,
                simulations=2,
                reference="algorithm:mcts",
            )
            self.assertIn("result", arena)
            self.assertIn("matches", arena)
            self.assertGreaterEqual(len(arena["matches"][0]["actions"]), 1)
            self.assertEqual(arena["reference"]["model_type"], "algorithm")
            self.assertEqual(arena["reference"]["checkpoint_id"], "algorithm:mcts")

    def test_samples_writer_prunes_old_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            game = TicTacToeGame()
            writer = SamplesWriter(directory)
            samples = tuple(
                SelfPlaySample(
                    state=game.initial_state(),
                    policy=(1.0 / game.action_size,) * game.action_size,
                    value=0.0,
                    player=1,
                    move_index=index,
                )
                for index in range(5)
            )
            writer.write_many(game, iteration=1, game_index=0, samples=samples)

            removed, retained = writer.prune(3)

            self.assertEqual((removed, retained), (2, 3))
            self.assertEqual([row["move_index"] for row in read_samples(directory, limit=10)], [2, 3, 4])

    def test_training_prunes_disk_samples_to_replay_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_training(
                run_dir=directory,
                game_name="tictactoe",
                iterations=3,
                games_per_iteration=1,
                simulations=2,
                batch_size=4,
                evaluation_games=1,
                replay_capacity=5,
                seed=44,
                verbose=False,
            )

            self.assertLessEqual(len(read_samples(directory, limit=100)), 5)
            self.assertLessEqual(summary["metrics"]["samples_retained"], 5)
            self.assertGreater(summary["metrics"]["samples_pruned"], 0)


if __name__ == "__main__":
    unittest.main()


def _tiny_tictactoe_config() -> str:
    return """run:
  name: tiny_ttt
  seed: 123
game:
  type: tictactoe
model:
  backend: tabular
mcts:
  simulations: 2
self_play:
  games_per_iteration: 1
training:
  iterations: 1
  batch_size: 8
  augment_symmetries: false
evaluation:
  games: 1
  promotion_score_rate: 0.55
"""
