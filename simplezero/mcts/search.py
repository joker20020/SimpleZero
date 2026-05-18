"""Generic AlphaZero-style Monte Carlo tree search."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from simplezero.games.base import Game
from simplezero.mcts.node import Node

StateT = TypeVar("StateT")
PolicyValueFn = Callable[[StateT], tuple[Sequence[float], float]]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    simulations: int = 128
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    exploration_fraction: float = 0.25
    temperature: float = 1.0
    add_root_noise: bool = True


@dataclass(frozen=True, slots=True)
class RootActionStats:
    action: int
    prior: float
    visits: int
    q_value: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    action: int
    policy: tuple[float, ...]
    root_value: float
    root_actions: tuple[RootActionStats, ...]


class MCTSSearch(Generic[StateT]):
    """PUCT search independent of any concrete game implementation."""

    def __init__(
        self,
        game: Game[StateT],
        policy_value_fn: PolicyValueFn[StateT],
        config: SearchConfig | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.game = game
        self.policy_value_fn = policy_value_fn
        self.config = config or SearchConfig()
        self.rng = rng or random.Random()

    def run(self, state: StateT, temperature: float | None = None) -> SearchResult:
        root = Node(prior=1.0, state=state)
        self._expand(root)
        if self.config.add_root_noise:
            self._add_root_noise(root)

        for _ in range(self.config.simulations):
            node = root
            search_path = [node]

            while node.expanded() and not self.game.is_terminal(node.state):
                _, node = self._select_child(node)
                search_path.append(node)

            value = self._evaluate(node)
            self._backpropagate(search_path, value)

        active_temperature = self.config.temperature if temperature is None else temperature
        policy = self._visit_policy(root, active_temperature)
        action = self._sample_action(policy)
        root_actions = tuple(
            sorted(
                (
                    RootActionStats(
                        action=action_id,
                        prior=child.prior,
                        visits=child.visit_count,
                        q_value=child.value,
                    )
                    for action_id, child in root.children.items()
                ),
                key=lambda item: item.visits,
                reverse=True,
            )
        )
        return SearchResult(
            action=action,
            policy=policy,
            root_value=root.value,
            root_actions=root_actions,
        )

    def _evaluate(self, node: Node[StateT]) -> float:
        if self.game.is_terminal(node.state):
            return self.game.outcome(node.state)
        return self._expand(node)

    def _expand(self, node: Node[StateT]) -> float:
        legal_actions = self.game.legal_actions(node.state)
        if not legal_actions:
            return self.game.outcome(node.state)

        raw_policy, value = self.policy_value_fn(node.state)
        priors = self._masked_softmax(raw_policy, legal_actions)
        for action in legal_actions:
            child_state = self.game.next_state(node.state, action)
            node.children[action] = Node(
                prior=priors[action],
                state=child_state,
            )
        return float(value)

    def _select_child(self, node: Node[StateT]) -> tuple[int, Node[StateT]]:
        total_visits = max(1, node.visit_count)

        def score(child: Node[StateT]) -> float:
            q_value = -child.value
            exploration = (
                self.config.c_puct
                * child.prior
                * math.sqrt(total_visits)
                / (1 + child.visit_count)
            )
            return q_value + exploration

        return max(node.children.items(), key=lambda item: score(item[1]))

    def _backpropagate(self, search_path: list[Node[StateT]], value: float) -> None:
        for node in reversed(search_path):
            node.value_sum += value
            node.visit_count += 1
            value = -value

    def _visit_policy(self, root: Node[StateT], temperature: float) -> tuple[float, ...]:
        policy = [0.0 for _ in range(self.game.action_size)]
        total_visits = sum(child.visit_count for child in root.children.values())
        if total_visits == 0:
            legal_actions = self.game.legal_actions(root.state)
            if not legal_actions:
                return tuple(policy)
            probability = 1.0 / len(legal_actions)
            for action in legal_actions:
                policy[action] = probability
            return tuple(policy)

        if temperature <= 1e-8:
            action, _ = max(
                root.children.items(),
                key=lambda item: (item[1].visit_count, item[1].prior),
            )
            policy[action] = 1.0
            return tuple(policy)

        adjusted_counts = {
            action: child.visit_count ** (1.0 / temperature)
            for action, child in root.children.items()
        }
        adjusted_total = sum(adjusted_counts.values())
        if adjusted_total <= 0.0:
            probability = 1.0 / len(root.children)
            for action in root.children:
                policy[action] = probability
            return tuple(policy)

        for action, child in root.children.items():
            policy[action] = adjusted_counts[action] / adjusted_total
        return tuple(policy)

    def _sample_action(self, policy: Sequence[float]) -> int:
        total = sum(policy)
        if total <= 0.0:
            legal_actions = [index for index, probability in enumerate(policy) if probability > 0]
            if not legal_actions:
                msg = "Cannot sample an action from an empty policy."
                raise ValueError(msg)
            return self.rng.choice(legal_actions)

        threshold = self.rng.random() * total
        cumulative = 0.0
        for action, probability in enumerate(policy):
            cumulative += probability
            if cumulative >= threshold:
                return action
        return len(policy) - 1

    def _masked_softmax(
        self,
        raw_policy: Sequence[float],
        legal_actions: Sequence[int],
    ) -> list[float]:
        if len(raw_policy) != self.game.action_size:
            msg = f"Policy length must be {self.game.action_size}, got {len(raw_policy)}."
            raise ValueError(msg)

        max_logit = max(float(raw_policy[action]) for action in legal_actions)
        exp_values = {
            action: math.exp(float(raw_policy[action]) - max_logit)
            for action in legal_actions
        }
        total = sum(exp_values.values())
        if total <= 0.0:
            probability = 1.0 / len(legal_actions)
            return [
                probability if action in legal_actions else 0.0
                for action in range(self.game.action_size)
            ]
        return [
            exp_values.get(action, 0.0) / total
            for action in range(self.game.action_size)
        ]

    def _add_root_noise(self, root: Node[StateT]) -> None:
        if not root.children:
            return
        noise = self._dirichlet(len(root.children), self.config.dirichlet_alpha)
        fraction = self.config.exploration_fraction
        for child, noise_value in zip(root.children.values(), noise, strict=True):
            child.prior = child.prior * (1.0 - fraction) + noise_value * fraction

    def _dirichlet(self, size: int, alpha: float) -> list[float]:
        samples = [self.rng.gammavariate(alpha, 1.0) for _ in range(size)]
        total = sum(samples)
        if total <= 0.0:
            return [1.0 / size for _ in range(size)]
        return [sample / total for sample in samples]
