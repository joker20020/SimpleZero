"""Training data augmentation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from simplezero.games.base import EncodedState, Game
from simplezero.training.self_play import SelfPlaySample

StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class EncodedSampleState:
    encoded_state: EncodedState


def augment_samples(
    game: Game[StateT],
    samples: list[SelfPlaySample[StateT]],
    enabled: bool = True,
) -> list[SelfPlaySample]:
    """Expand samples with game-defined board symmetries."""

    if not enabled:
        return samples

    augmented: list[SelfPlaySample] = []
    for sample in samples:
        encoded_state = _encoded_state(game, sample.state)
        for transformed_state, transformed_policy in game.symmetries(encoded_state, sample.policy):
            augmented.append(
                SelfPlaySample(
                    state=EncodedSampleState(transformed_state),
                    policy=transformed_policy,
                    value=sample.value,
                    player=sample.player,
                    move_index=sample.move_index,
                )
            )
    return augmented


def _encoded_state(game: Game[StateT], state: StateT) -> EncodedState:
    if hasattr(state, "encoded_state"):
        return state.encoded_state
    return game.encode(state)
