from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simplezero.games.gomoku import GomokuGame
from simplezero.models import (
    CenterBiasPolicyValue,
    ConventionalMCTSAI,
    GreedyHeuristicAI,
    GreedyMoveAI,
    UniformPolicyValue,
)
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
        self.assertEqual(len(result.matches), 2)
        self.assertGreaterEqual(len(result.matches[0].actions), 1)

    def test_evaluator_can_play_against_conventional_ai(self) -> None:
        game = GomokuGame(board_size=5)
        result = evaluate_models(
            game,
            candidate_policy_value=CenterBiasPolicyValue(game),
            reference_policy_value=GreedyHeuristicAI(),
            games=2,
            simulations=2,
            seed=4,
        )

        self.assertEqual(result.games, 2)
        self.assertEqual(len(result.matches), 2)
        self.assertGreaterEqual(len(result.matches[0].actions), 1)

    def test_evaluator_can_play_against_greedy_and_mcts_ai(self) -> None:
        game = GomokuGame(board_size=5)
        for opponent in (GreedyMoveAI(), ConventionalMCTSAI()):
            result = evaluate_models(
                game,
                candidate_policy_value=CenterBiasPolicyValue(game),
                reference_policy_value=opponent,
                games=1,
                simulations=3,
                seed=14,
            )

            self.assertEqual(result.games, 1)
            self.assertEqual(len(result.matches), 1)
            self.assertGreaterEqual(len(result.matches[0].actions), 1)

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

    def test_rejected_candidate_keeps_best_for_next_self_play(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            seen_model_sizes: list[int] = []

            def forced_rejection(*args, **kwargs):
                from simplezero.training.evaluator import EvaluationResult

                return EvaluationResult(
                    games=1,
                    candidate_wins=0,
                    reference_wins=1,
                    draws=0,
                    candidate_win_rate=0.0,
                    candidate_score_rate=0.0,
                    avg_moves=1.0,
                )

            def capture_play_game(game, search, **kwargs):
                seen_model_sizes.append(len(search.policy_value_fn.entries))
                from simplezero.training.self_play import SelfPlayRecord, SelfPlaySample

                state = game.initial_state()
                return SelfPlayRecord(
                    samples=(
                        SelfPlaySample(
                            state=state,
                            policy=(1.0 / game.action_size,) * game.action_size,
                            value=0.0,
                            player=1,
                            move_index=0,
                        ),
                    ),
                    actions=(0,),
                    terminal_state=game.next_state(state, 0),
                    outcome=0.0,
                )

            with (
                patch("simplezero.training.orchestrator.evaluate_models", forced_rejection),
                patch("simplezero.training.orchestrator.play_game", capture_play_game),
            ):
                summary = run_training(
                    run_dir=directory,
                    iterations=2,
                    games_per_iteration=1,
                    game_name="tictactoe",
                    simulations=1,
                    batch_size=1,
                    evaluation_games=1,
                    promotion_score_rate=1.0,
                    seed=13,
                    verbose=False,
                    augment_symmetries=False,
                    resume=False,
                )

            self.assertEqual(seen_model_sizes, [0, 0])
            self.assertEqual(summary["best_checkpoint"]["checkpoint_id"], "ckpt_000000_best")
            self.assertEqual(summary["evaluation"]["promoted"], 0.0)


if __name__ == "__main__":
    unittest.main()
