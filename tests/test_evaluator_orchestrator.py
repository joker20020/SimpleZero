from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simplezero.games.gomoku import GomokuGame
from simplezero.models import CenterBiasPolicyValue, UniformPolicyValue
from simplezero.training.evaluator import evaluate_models
from simplezero.training.orchestrator import run_training


class EvaluatorOrchestratorTest(unittest.TestCase):
    def test_evaluator_reports_consistent_totals(self) -> None:
        game = GomokuGame(board_size=5)
        result = evaluate_models(
            game,
            candidate_policy_value=CenterBiasPolicyValue(game),
            reference_policy_value=UniformPolicyValue(game),
            games=2,
            simulations=2,
            seed=3,
        )

        self.assertEqual(result.games, 2)
        self.assertEqual(result.candidate_wins + result.reference_wins + result.draws, 2)

    def test_orchestrator_writes_checkpoints_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                board_size=5,
                simulations=2,
                batch_size=16,
                evaluation_games=1,
                seed=5,
                verbose=False,
            )

            run_dir = Path(directory)
            self.assertTrue((run_dir / "checkpoints" / "manifest.json").exists())
            self.assertTrue((run_dir / "metrics" / "metrics.jsonl").exists())
            self.assertIn("evaluation", summary)

    def test_orchestrator_resumes_from_latest_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                seed=9,
                verbose=False,
            )
            summary = run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                seed=9,
                verbose=False,
            )

            self.assertEqual(summary["checkpoint"]["iteration"], 2)
            self.assertEqual(summary["checkpoint"]["checkpoint_id"], "ckpt_000002_candidate")
            self.assertEqual(summary["metrics"]["samples_trained"], summary["metrics"]["samples_raw_trained"] * 8)

    def test_orchestrator_fresh_restarts_iteration_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                seed=10,
                verbose=False,
            )
            summary = run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                seed=10,
                verbose=False,
                resume=False,
            )

            self.assertEqual(summary["checkpoint"]["iteration"], 1)

    def test_orchestrator_can_disable_symmetry_augmentation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                seed=11,
                verbose=False,
                augment_symmetries=False,
            )

            self.assertEqual(
                summary["metrics"]["samples_trained"],
                summary["metrics"]["samples_raw_trained"],
            )

    def test_orchestrator_runs_multiple_training_steps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_training(
                run_dir=directory,
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=4,
                training_steps=3,
                evaluation_games=1,
                seed=12,
                verbose=False,
                augment_symmetries=False,
            )

            self.assertEqual(summary["metrics"]["training_steps"], 3)
            self.assertEqual(summary["metrics"]["samples_raw_trained"], 12)
            self.assertEqual(summary["metrics"]["sample_updates"], 12)


if __name__ == "__main__":
    unittest.main()
