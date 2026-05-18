"""Experiment configuration loading.

The parser intentionally supports the small YAML subset used by the project
configs so SimpleZero can run without PyYAML. If users later install PyYAML,
this module can be swapped to a richer parser without touching callers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RunConfig:
    name: str = "gomoku-smoke"
    seed: int = 20260518


@dataclass(frozen=True, slots=True)
class GameConfig:
    type: str = "gomoku"
    board_size: int = 9
    win_length: int = 5
    allow_overline: bool = True
    history_length: int = 8


@dataclass(frozen=True, slots=True)
class ModelConfig:
    backend: str = "tabular"
    input_planes: int = 0
    channels: int = 64
    residual_blocks: int = 4
    value_hidden: int = 128
    device: str = "cpu"


@dataclass(frozen=True, slots=True)
class MCTSConfig:
    simulations: int = 64
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    exploration_fraction: float = 0.25
    temperature_moves: int = 20


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    games_per_iteration: int = 4
    max_moves: int | None = None
    record_search: bool = False
    search_snapshot_limit: int = 8


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    iterations: int = 2
    batch_size: int = 512
    training_steps: int = 1
    epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    augment_symmetries: bool = True
    replay_capacity: int = 50_000


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    games: int = 8
    promotion_score_rate: float = 0.55


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    run: RunConfig = field(default_factory=RunConfig)
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    payload = parse_simple_yaml(Path(path).read_text(encoding="utf-8"))
    return experiment_config_from_dict(payload)


def experiment_config_from_dict(payload: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        run=_build_dataclass(RunConfig, _section(payload, "run")),
        game=_build_dataclass(GameConfig, _section(payload, "game")),
        model=_build_dataclass(ModelConfig, _normalize_model(_section(payload, "model"))),
        mcts=_build_dataclass(MCTSConfig, _section(payload, "mcts")),
        self_play=_build_dataclass(SelfPlayConfig, _normalize_self_play(_section(payload, "self_play"))),
        training=_build_dataclass(TrainingConfig, _normalize_training(_section(payload, "training"))),
        evaluation=_build_dataclass(EvaluationConfig, _normalize_evaluation(_section(payload, "evaluation"))),
    )


def dump_simple_yaml(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    for section, values in payload.items():
        lines.append(f"{section}:")
        if isinstance(values, dict):
            for key, value in values.items():
                lines.append(f"  {key}: {_format_scalar(value)}")
        else:
            lines.append(f"  value: {_format_scalar(values)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" "):
            key = line.rstrip(":").strip()
            current = {}
            root[key] = current
            continue
        if current is None:
            msg = f"Invalid config line outside a section: {raw_line}"
            raise ValueError(msg)
        key, value = line.strip().split(":", 1)
        current[key.strip()] = _parse_scalar(value.strip())
    return root


def _section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        msg = f"Config section {name!r} must be a mapping."
        raise ValueError(msg)
    return dict(section)


def _normalize_self_play(section: dict[str, Any]) -> dict[str, Any]:
    if "games" in section and "games_per_iteration" not in section:
        section["games_per_iteration"] = section.pop("games")
    return section


def _normalize_model(section: dict[str, Any]) -> dict[str, Any]:
    if section.get("type") == "residual_policy_value" and "backend" not in section:
        section["backend"] = "torch"
    section.pop("type", None)
    return section


def _normalize_training(section: dict[str, Any]) -> dict[str, Any]:
    if "steps_per_iteration" in section and "training_steps" not in section:
        section["training_steps"] = section.pop("steps_per_iteration")
    else:
        section.pop("steps_per_iteration", None)
    section.pop("replay_window_size", None)
    return section


def _normalize_evaluation(section: dict[str, Any]) -> dict[str, Any]:
    if "promotion_win_rate" in section and "promotion_score_rate" not in section:
        section["promotion_score_rate"] = section.pop("promotion_win_rate")
    return section


def _build_dataclass(cls, payload: dict[str, Any]):
    valid = {field.name for field in fields(cls)}
    return cls(**{key: value for key, value in payload.items() if key in valid})


def _parse_scalar(value: str) -> Any:
    if value == "":
        return None
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value.strip("\"'")


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
