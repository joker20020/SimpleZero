from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simplezero.config import load_experiment_config
from simplezero.inference import infer_move
from simplezero.storage.debug import read_search_snapshots
from simplezero.storage.samples import read_samples
from simplezero.training.arena import run_arena
from simplezero.training.orchestrator import run_training_from_config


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
            # Re-run a tiny explicit debug pass because the bundled tictactoe config
            # keeps debug snapshots off by default.
            from simplezero.training.orchestrator import run_training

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
            )
            self.assertIn("result", arena)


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
