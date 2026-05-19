from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simplezero.training.orchestrator import run_training


class FastAPIServerTest(unittest.TestCase):
    def test_app_registers_cli_workflow_endpoints(self) -> None:
        try:
            from simplezero.api.server import create_app
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest("FastAPI is not installed. Run `uv sync --extra api`.") from exc

        paths = {
            route.path
            for route in create_app().routes
            if hasattr(route, "path")
        }

        self.assertIn("/", paths)
        self.assertIn("/api/training/run", paths)
        self.assertIn("/api/demo/run", paths)
        self.assertIn("/api/reports/generate", paths)
        self.assertIn("/api/inference/move", paths)
        self.assertIn("/api/arena/match", paths)
        self.assertIn("/api/arena/algorithms", paths)
        self.assertIn("/api/play/state", paths)

    def test_run_endpoints_when_fastapi_is_available(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from simplezero.api.server import create_app
        except (ModuleNotFoundError, RuntimeError) as exc:
            raise unittest.SkipTest("FastAPI is not installed. Run `uv sync --extra api`.") from exc

        with tempfile.TemporaryDirectory() as directory:
            runs_root = Path(directory)
            run_training(
                run_dir=runs_root / "api-smoke",
                iterations=1,
                games_per_iteration=1,
                game_name="tictactoe",
                simulations=2,
                batch_size=8,
                evaluation_games=1,
                record_search=True,
                seed=23,
                verbose=False,
            )
            client = TestClient(create_app(runs_root))

            runs_response = client.get("/api/runs")
            self.assertEqual(runs_response.status_code, 200)
            self.assertEqual(runs_response.json()[0]["run_id"], "api-smoke")

            metrics_response = client.get("/api/runs/api-smoke/metrics")
            self.assertEqual(metrics_response.status_code, 200)
            self.assertGreaterEqual(len(metrics_response.json()), 1)

            game_response = client.get("/api/games/tictactoe")
            self.assertEqual(game_response.status_code, 200)
            self.assertEqual(game_response.json()["action_size"], 9)

            algorithms_response = client.get("/api/arena/algorithms")
            self.assertEqual(algorithms_response.status_code, 200)
            algorithm_ids = {item["id"] for item in algorithms_response.json()}
            self.assertIn("algorithm:greedy", algorithm_ids)
            self.assertIn("algorithm:mcts", algorithm_ids)

            play_response = client.post(
                "/api/play/state",
                json={"game_name": "tictactoe", "board_size": 3, "actions": [0, 4]},
            )
            self.assertEqual(play_response.status_code, 200)
            self.assertEqual(play_response.json()["current_player"], 1)
            self.assertEqual(len(play_response.json()["legal_actions"]), 7)


if __name__ == "__main__":
    unittest.main()
