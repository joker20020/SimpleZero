"""Model factory registry."""

from __future__ import annotations

from simplezero.config import ModelConfig
from simplezero.games.base import Game
from simplezero.models import CenterBiasPolicyValue, TabularPolicyValue, UniformPolicyValue


def create_policy_value(game: Game, config: ModelConfig):
    if config.backend == "tabular":
        return TabularPolicyValue(game)
    if config.backend == "uniform":
        return UniformPolicyValue(game)
    if config.backend == "center":
        return CenterBiasPolicyValue(game)
    if config.backend == "torch":
        from simplezero.models.torch_resnet import (
            ResidualPolicyValueNet,
            TorchModelConfig,
            TorchPolicyValue,
        )

        network = ResidualPolicyValueNet(
            board_shape=game.board_shape,
            action_size=game.action_size,
            config=TorchModelConfig(
                input_planes=getattr(game, "input_planes", config.input_planes or 3),
                channels=config.channels,
                residual_blocks=config.residual_blocks,
                value_hidden=config.value_hidden,
                device=config.device,
            ),
        )
        return TorchPolicyValue(game, network)
    msg = f"Unknown model backend: {config.backend}"
    raise ValueError(msg)
