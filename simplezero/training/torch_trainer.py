"""PyTorch trainer for policy-value networks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from simplezero.games.base import Game
from simplezero.models.torch_resnet import ResidualPolicyValueNet, require_torch
from simplezero.training.self_play import SelfPlaySample

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class TorchTrainConfig:
    batch_size: int = 128
    epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4


@dataclass(frozen=True, slots=True)
class TorchTrainResult:
    samples: int
    steps: int
    loss_total: float
    loss_policy: float
    loss_value: float


class TorchPolicyValueTrainer(Generic[StateT]):
    def __init__(
        self,
        game: Game[StateT],
        model: ResidualPolicyValueNet,
        config: TorchTrainConfig | None = None,
    ) -> None:
        torch, _, functional = require_torch()
        self.torch = torch
        self.functional = functional
        self.game = game
        self.model = model
        self.config = config or TorchTrainConfig()
        self.optimizer = torch.optim.AdamW(
            self.model.module.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def train(self, samples: list[SelfPlaySample[StateT]]) -> TorchTrainResult:
        if not samples:
            return TorchTrainResult(0, 0, 0.0, 0.0, 0.0)

        self.model.module.train()
        total_loss = 0.0
        total_policy = 0.0
        total_value = 0.0
        steps = 0
        for _ in range(self.config.epochs):
            for start in range(0, len(samples), self.config.batch_size):
                batch = samples[start : start + self.config.batch_size]
                states = self.torch.tensor(
                    [self._encoded_state(sample.state) for sample in batch],
                    dtype=self.torch.float32,
                    device=self.model.config.device,
                )
                policies = self.torch.tensor(
                    [sample.policy for sample in batch],
                    dtype=self.torch.float32,
                    device=self.model.config.device,
                )
                values = self.torch.tensor(
                    [sample.value for sample in batch],
                    dtype=self.torch.float32,
                    device=self.model.config.device,
                )

                logits, value_pred = self.model.module(states)
                log_probs = self.functional.log_softmax(logits, dim=1)
                policy_loss = -(policies * log_probs).sum(dim=1).mean()
                value_loss = self.functional.mse_loss(value_pred, values)
                loss = policy_loss + value_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.detach().cpu())
                total_policy += float(policy_loss.detach().cpu())
                total_value += float(value_loss.detach().cpu())
                steps += 1

        return TorchTrainResult(
            samples=len(samples),
            steps=steps,
            loss_total=total_loss / steps,
            loss_policy=total_policy / steps,
            loss_value=total_value / steps,
        )

    def _encoded_state(self, state: StateT):
        if hasattr(state, "encoded_state"):
            return state.encoded_state
        return self.game.encode(state)
