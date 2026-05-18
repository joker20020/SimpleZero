from __future__ import annotations

import tempfile
import unittest

from simplezero.games.registry import create_game
from simplezero.games.tictactoe import TicTacToeGame
from simplezero.training.orchestrator import run_training


class TicTacToeExtensibilityTest(unittest.TestCase):
    def test_tictactoe_rules_use_game_interface(self) -> None:
        game = TicTacToeGame()
        state = game.initial_state()
        for coord in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]:
            state = game.next_state(state, game.coord_to_action(coord))

        self.assertTrue(game.is_terminal(state))
        self.assertEqual(state.winner, 1)
        self.assertEqual(game.outcome(state), -1.0)

    def test_game_factory_creates_tictactoe(self) -> None:
        game = create_game("tic-tac-toe")
        self.assertEqual(game.name, "tictactoe")
        self.assertEqual(game.action_size, 9)

    def test_training_loop_runs_for_second_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = run_training(
                run_dir=directory,
                game_name="tictactoe",
                iterations=1,
                games_per_iteration=2,
                simulations=4,
                batch_size=32,
                evaluation_games=2,
                seed=17,
                verbose=False,
            )

            self.assertEqual(summary["checkpoint"]["game"], "tictactoe")
            self.assertIn("evaluation", summary)


if __name__ == "__main__":
    unittest.main()
