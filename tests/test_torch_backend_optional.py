from __future__ import annotations

import unittest

from simplezero.models.torch_resnet import TorchModelConfig, require_torch


class TorchBackendOptionalTest(unittest.TestCase):
    def test_torch_config_is_dependency_free(self) -> None:
        config = TorchModelConfig(channels=16, residual_blocks=1, value_hidden=32)
        self.assertEqual(config.channels, 16)
        self.assertEqual(config.value_hidden, 32)

    def test_torch_import_error_is_actionable_when_unavailable(self) -> None:
        try:
            require_torch()
        except RuntimeError as exc:
            self.assertIn("PyTorch is not available", str(exc))


if __name__ == "__main__":
    unittest.main()
