"""Experiment metadata and config snapshots."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from simplezero.config import dump_simple_yaml


@dataclass(frozen=True, slots=True)
class ExperimentMetadata:
    run_id: str
    created_at: str
    config_hash: str
    config_path: str


def write_experiment_snapshot(run_dir: str | Path, config: dict[str, Any]) -> ExperimentMetadata:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_text = dump_simple_yaml(config)
    config_path = run_dir / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    digest = hashlib.sha256(config_text.encode("utf-8")).hexdigest()[:16]
    metadata = ExperimentMetadata(
        run_id=run_dir.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        config_hash=digest,
        config_path=str(config_path),
    )
    (run_dir / "experiment.json").write_text(
        json.dumps(asdict(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata
