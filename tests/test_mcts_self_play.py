from __future__ import annotations

import random
import unittest

from simplezero.games.gomoku import GomokuGame
from simplezero.mcts import MCTSSearch, SearchConfig
from simplezero.models import UniformPolicyValue
from simplezero.training.self_play import play_game


class MCTSSelfPlayTest(unittest.TestCase):
    def test_mcts_returns_legal_action_and_policy(self) -> None:
        rng = random.Random(7)
        game = GomokuGame(board_size=5)
        model = UniformPolicyValue(game)
        search = MCTSSearch(
            game,
            model,
            config=SearchConfig(simulations=12, add_root_noise=False),
            rng=rng,
        )

        result = search.run(game.initial_state())

        self.assertIn(result.action, game.legal_actions(game.initial_state()))
        self.assertAlmostEqual(sum(result.policy), 1.0)
        self.assertEqual(len(result.policy), game.action_size)
        self.assertGreater(len(result.root_actions), 0)

    def test_temperature_zero_returns_one_hot_policy_target(self) -> None:
        rng = random.Random(13)
        game = GomokuGame(board_size=5)
        model = UniformPolicyValue(game)
        search = MCTSSearch(
            game,
            model,
            config=SearchConfig(simulations=12, add_root_noise=False),
            rng=rng,
        )

        result = search.run(game.initial_state(), temperature=0.0)

        self.assertAlmostEqual(sum(result.policy), 1.0)
        self.assertEqual(max(result.policy), 1.0)
        self.assertEqual(sum(1 for probability in result.policy if probability > 0.0), 1)
        self.assertEqual(result.action, max(range(len(result.policy)), key=result.policy.__getitem__))

    def test_self_play_generates_aligned_samples(self) -> None:
        rng = random.Random(11)
        game = GomokuGame(board_size=5)
        model = UniformPolicyValue(game)
        search = MCTSSearch(
            game,
            model,
            config=SearchConfig(simulations=4, add_root_noise=False),
            rng=rng,
        )

        record = play_game(game, search, max_moves=6)

        self.assertEqual(len(record.samples), len(record.actions))
        self.assertLessEqual(len(record.samples), 6)
        for sample in record.samples:
            self.assertEqual(len(sample.policy), game.action_size)
            self.assertIn(sample.value, (-1.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
