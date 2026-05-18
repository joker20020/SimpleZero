"""Checkpoint storage."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from simplezero.games.base import Game
from simplezero.models import TabularPolicyValue


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    checkpoint_id: str
    game: str
    iteration: int
    role: str
    created_at: str
    model_path: str
    metrics: dict[str, object]
    model_type: str = "tabular"


class CheckpointStore:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.manifest_path = self.checkpoint_dir / "manifest.json"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_tabular(
        self,
        model: TabularPolicyValue,
        game: Game,
        iteration: int,
        role: str = "candidate",
        metrics: dict[str, object] | None = None,
    ) -> CheckpointMetadata:
        checkpoint_id = f"ckpt_{iteration:06d}_{role}"
        model_path = self.checkpoint_dir / f"{checkpoint_id}.json"
        model.save(model_path)
        metadata = CheckpointMetadata(
            checkpoint_id=checkpoint_id,
            game=game.name,
            iteration=iteration,
            role=role,
            created_at=datetime.now(timezone.utc).isoformat(),
            model_path=str(model_path),
            metrics=metrics or {},
            model_type="tabular",
        )
        self._append_manifest(metadata)
        return metadata

    def save_torch(
        self,
        model,
        game: Game,
        iteration: int,
        role: str = "candidate",
        metrics: dict[str, object] | None = None,
    ) -> CheckpointMetadata:
        checkpoint_id = f"ckpt_{iteration:06d}_{role}"
        model_path = self.checkpoint_dir / f"{checkpoint_id}.pt"
        model.save(
            model_path,
            metadata={
                "checkpoint_id": checkpoint_id,
                "game": game.name,
                "iteration": iteration,
                "role": role,
                "metrics": metrics or {},
            },
        )
        metadata = CheckpointMetadata(
            checkpoint_id=checkpoint_id,
            game=game.name,
            iteration=iteration,
            role=role,
            created_at=datetime.now(timezone.utc).isoformat(),
            model_path=str(model_path),
            metrics=metrics or {},
            model_type="torch",
        )
        self._append_manifest(metadata)
        return metadata

    def latest(
        self,
        role: str | None = None,
        model_type: str | None = None,
    ) -> CheckpointMetadata | None:
        entries = self._read_manifest()
        if role is not None:
            entries = [entry for entry in entries if entry.role == role]
        if model_type is not None:
            entries = [entry for entry in entries if entry.model_type == model_type]
        if not entries:
            return None
        return max(entries, key=lambda entry: entry.iteration)

    def load_tabular(self, game: Game, checkpoint_id: str | None = None) -> TabularPolicyValue:
        if checkpoint_id is None:
            metadata = self.latest(role="best", model_type="tabular") or self.latest(
                model_type="tabular"
            )
            if metadata is None:
                return TabularPolicyValue(game)
        else:
            metadata = next(
                entry for entry in self._read_manifest() if entry.checkpoint_id == checkpoint_id
            )
        return TabularPolicyValue.load(game, metadata.model_path)

    def load_torch(self, checkpoint_id: str | None = None, device: str = "cpu"):
        from simplezero.models.torch_resnet import ResidualPolicyValueNet

        if checkpoint_id is None:
            metadata = self.latest(role="best", model_type="torch") or self.latest(
                model_type="torch"
            )
            if metadata is None:
                return None
        else:
            metadata = next(
                entry for entry in self._read_manifest() if entry.checkpoint_id == checkpoint_id
            )
        if metadata.model_type != "torch":
            return None
        return ResidualPolicyValueNet.load(metadata.model_path, device=device)

    def _append_manifest(self, metadata: CheckpointMetadata) -> None:
        entries = [asdict(entry) for entry in self._read_manifest()]
        entries.append(asdict(metadata))
        self.manifest_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_manifest(self) -> list[CheckpointMetadata]:
        if not self.manifest_path.exists():
            return []
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        for entry in payload:
            entry.setdefault("model_type", "tabular")
        return [CheckpointMetadata(**entry) for entry in payload]
