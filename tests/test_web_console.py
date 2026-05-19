from __future__ import annotations

import unittest

from simplezero.ui.dashboard import dashboard_html


class WebConsoleTest(unittest.TestCase):
    def test_dashboard_exposes_localized_cli_workflows(self) -> None:
        html = dashboard_html()

        self.assertIn("localeSelect", html)
        self.assertIn("/api/training/run", html)
        self.assertIn("/api/demo/run", html)
        self.assertIn("/api/reports/generate", html)
        self.assertIn("/api/inference/move", html)
        self.assertIn("/api/arena/match", html)
        self.assertIn("algorithm:heuristic", html)
        self.assertIn("algorithm:greedy", html)
        self.assertIn("algorithm:mcts", html)
        self.assertIn("algorithm:center", html)
        self.assertIn("algorithm:random", html)
        self.assertIn("/api/play/state", html)
        self.assertIn("zh-CN", html)
        self.assertIn("en-US", html)
        self.assertIn("value_hidden", html)
        self.assertIn("weight_decay", html)
        self.assertIn("augment_symmetries", html)
        self.assertIn("replay_capacity", html)
        self.assertIn("training_steps", html)
        self.assertIn("matchSummary", html)
        self.assertIn("matchReplay", html)
        self.assertIn("humanColor", html)

    def test_dashboard_contains_real_chinese_localization(self) -> None:
        html = dashboard_html()

        self.assertIn("刷新", html)
        self.assertIn("训练", html)
        self.assertIn("推理", html)
        self.assertIn("模型参数", html)
        self.assertIn("对称增强", html)
        self.assertIn("回放容量", html)
        self.assertIn("训练步数", html)
        self.assertIn("人机对战", html)


if __name__ == "__main__":
    unittest.main()
