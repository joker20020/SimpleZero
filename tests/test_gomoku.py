from __future__ import annotations

import unittest

from simplezero.games.gomoku import GomokuGame


class GomokuGameTest(unittest.TestCase):
    def test_initial_state_has_all_actions_legal(self) -> None:
        game = GomokuGame(board_size=5)
        state = game.initial_state()

        self.assertEqual(game.current_player(state), 1)
        self.assertEqual(len(game.legal_actions(state)), 25)
        self.assertFalse(game.is_terminal(state))

    def test_horizontal_five_wins_from_next_player_perspective(self) -> None:
        game = GomokuGame(board_size=5)
        state = game.initial_state()
        moves = [
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
            (0, 2),
            (1, 2),
            (0, 3),
            (1, 3),
            (0, 4),
        ]

        for coord in moves:
            state = game.next_state(state, game.coord_to_action(coord))

        self.assertTrue(game.is_terminal(state))
        self.assertEqual(state.winner, 1)
        self.assertEqual(game.current_player(state), -1)
        self.assertEqual(game.outcome(state), -1.0)

    def test_action_coord_round_trip(self) -> None:
        game = GomokuGame(board_size=9)
        for action in range(game.action_size):
            self.assertEqual(game.coord_to_action(game.action_to_coord(action)), action)

    def test_symmetries_keep_policy_mass(self) -> None:
        game = GomokuGame(board_size=5)
        state = game.next_state(game.initial_state(), game.coord_to_action((1, 3)))
        encoded = game.encode(state)
        policy = [0.0 for _ in range(game.action_size)]
        policy[game.coord_to_action((1, 3))] = 1.0

        symmetries = game.symmetries(encoded, policy)

        self.assertEqual(len(symmetries), 8)
        for _, transformed_policy in symmetries:
            self.assertAlmostEqual(sum(transformed_policy), 1.0)
            self.assertEqual(max(transformed_policy), 1.0)

    def test_encode_uses_alphazero_history_planes(self) -> None:
        game = GomokuGame(board_size=5, history_length=2)
        state = game.initial_state()
        state = game.next_state(state, game.coord_to_action((0, 0)))
        state = game.next_state(state, game.coord_to_action((1, 1)))

        encoded = game.encode(state)

        self.assertEqual(game.input_planes, 5)
        self.assertEqual(len(encoded), 5)
        self.assertEqual(encoded[0][1][1], 0.0)
        self.assertEqual(encoded[1][1][1], 1.0)
        self.assertEqual(encoded[2][0][0], 1.0)
        self.assertEqual(encoded[4][0][0], 1.0)


if __name__ == "__main__":
    unittest.main()
