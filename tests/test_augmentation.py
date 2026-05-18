from __future__ import annotations

import unittest

from simplezero.games.tictactoe import TicTacToeGame
from simplezero.training.augmentation import augment_samples
from simplezero.training.self_play import SelfPlaySample


class AugmentationTest(unittest.TestCase):
    def test_symmetry_augmentation_expands_samples_and_policy(self) -> None:
        game = TicTacToeGame()
        state = game.next_state(game.initial_state(), 0)
        policy = tuple(1.0 if action == 2 else 0.0 for action in range(game.action_size))
        sample = SelfPlaySample(
            state=state,
            policy=policy,
            value=1.0,
            player=-1,
            move_index=1,
        )

        augmented = augment_samples(game, [sample])

        self.assertEqual(len(augmented), 8)
        self.assertTrue(all(len(item.policy) == game.action_size for item in augmented))
        self.assertEqual({sum(item.policy) for item in augmented}, {1.0})
        self.assertGreater(len({item.policy for item in augmented}), 1)
        self.assertTrue(all(hasattr(item.state, "encoded_state") for item in augmented))

    def test_augmentation_can_be_disabled(self) -> None:
        game = TicTacToeGame()
        sample = SelfPlaySample(
            state=game.initial_state(),
            policy=(1.0 / game.action_size,) * game.action_size,
            value=0.0,
            player=1,
            move_index=0,
        )

        self.assertEqual(augment_samples(game, [sample], enabled=False), [sample])


if __name__ == "__main__":
    unittest.main()
