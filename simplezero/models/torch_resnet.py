"""PyTorch residual policy-value network.

The module imports torch lazily so the rest of SimpleZero remains usable
without installing the training extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar

from simplezero.games.base import Game

if TYPE_CHECKING:
    import torch
    from torch import nn

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class TorchModelConfig:
    input_planes: int = 3
    channels: int = 64
    residual_blocks: int = 4
    value_hidden: int = 128
    device: str = "cpu"


def require_torch():
    try:
        import torch
        from torch import nn
        import torch.nn.functional as functional
    except (ModuleNotFoundError, OSError) as exc:
        msg = (
            "PyTorch is not available in this environment. Run "
            "`uv sync --extra train` before using the neural network backend. "
            "If it is already installed, verify the PyTorch DLL/runtime setup."
        )
        raise RuntimeError(msg) from exc
    return torch, nn, functional


class ResidualPolicyValueNet:
    """Factory wrapper for a small ResNet policy-value model."""

    def __init__(self, board_shape: tuple[int, int], action_size: int, config: TorchModelConfig):
        torch, nn, functional = require_torch()

        class ResidualBlock(nn.Module):
            def __init__(self, channels: int) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(channels)
                self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(channels)

            def forward(self, x):
                residual = x
                x = functional.relu(self.bn1(self.conv1(x)))
                x = self.bn2(self.conv2(x))
                return functional.relu(x + residual)

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                rows, cols = board_shape
                self.trunk = nn.Sequential(
                    nn.Conv2d(config.input_planes, config.channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(config.channels),
                    nn.ReLU(),
                    *[ResidualBlock(config.channels) for _ in range(config.residual_blocks)],
                )
                self.policy_head = nn.Sequential(
                    nn.Conv2d(config.channels, 2, kernel_size=1),
                    nn.ReLU(),
                    nn.Flatten(),
                    nn.Linear(2 * rows * cols, action_size),
                )
                self.value_head = nn.Sequential(
                    nn.Conv2d(config.channels, 1, kernel_size=1),
                    nn.ReLU(),
                    nn.Flatten(),
                    nn.Linear(rows * cols, config.value_hidden),
                    nn.ReLU(),
                    nn.Linear(config.value_hidden, 1),
                    nn.Tanh(),
                )

            def forward(self, x):
                x = self.trunk(x)
                return self.policy_head(x), self.value_head(x).squeeze(-1)

        self.torch = torch
        self.module = Net().to(config.device)
        self.config = config
        self.board_shape = board_shape
        self.action_size = action_size

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(
            {
                "state_dict": self.module.state_dict(),
                "config": asdict(self.config),
                "board_shape": self.board_shape,
                "action_size": self.action_size,
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "ResidualPolicyValueNet":
        torch, _, _ = require_torch()
        try:
            payload = torch.load(path, map_location=device or "cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=device or "cpu")
        config = TorchModelConfig(**payload["config"])
        if device is not None:
            config = TorchModelConfig(
                input_planes=config.input_planes,
                channels=config.channels,
                residual_blocks=config.residual_blocks,
                value_hidden=config.value_hidden,
                device=device,
            )
        model = cls(tuple(payload["board_shape"]), int(payload["action_size"]), config)
        model.module.load_state_dict(payload["state_dict"])
        model.module.eval()
        return model


class TorchPolicyValue(Generic[StateT]):
    """Callable adapter used by MCTS."""

    def __init__(self, game: Game[StateT], model: ResidualPolicyValueNet) -> None:
        self.game = game
        self.model = model
        self.torch = model.torch
        self.device = model.config.device

    def __call__(self, state: StateT) -> tuple[tuple[float, ...], float]:
        return self.predict_batch([state])[0]

    def predict_batch(self, states: list[StateT]) -> list[tuple[tuple[float, ...], float]]:
        tensor = self.torch.tensor(
            [self.game.encode(state) for state in states],
            dtype=self.torch.float32,
            device=self.device,
        )
        self.model.module.eval()
        with self.torch.no_grad():
            logits, value = self.model.module(tensor)
        logits_cpu = logits.detach().cpu()
        value_cpu = value.detach().cpu()
        return [
            (tuple(float(item) for item in logits_cpu[index]), float(value_cpu[index]))
            for index in range(len(states))
        ]


def build_torch_policy_value(
    game: Game[StateT],
    config: TorchModelConfig | None = None,
) -> TorchPolicyValue[StateT]:
    model_config = config or TorchModelConfig()
    model_config = TorchModelConfig(
        input_planes=getattr(game, "input_planes", model_config.input_planes),
        channels=model_config.channels,
        residual_blocks=model_config.residual_blocks,
        value_hidden=model_config.value_hidden,
        device=model_config.device,
    )
    network = ResidualPolicyValueNet(
        board_shape=game.board_shape,
        action_size=game.action_size,
        config=model_config,
    )
    return TorchPolicyValue(game, network)
