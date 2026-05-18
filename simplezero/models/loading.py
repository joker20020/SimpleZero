"""Load checkpoint-backed policy-value callables."""

from __future__ import annotations

from pathlib import Path

from simplezero.games.base import Game
from simplezero.storage.checkpoints import CheckpointMetadata, CheckpointStore


def resolve_checkpoint(
    store: CheckpointStore,
    checkpoint_id: str | None = None,
    role: str | None = "best",
    model_type: str | None = None,
) -> CheckpointMetadata:
    if checkpoint_id is not None:
        for metadata in store._read_manifest():
            if metadata.checkpoint_id == checkpoint_id:
                return metadata
        msg = f"Checkpoint not found: {checkpoint_id}"
        raise ValueError(msg)
    metadata = store.latest(role=role, model_type=model_type) or store.latest(model_type=model_type)
    if metadata is None:
        msg = f"No checkpoint found under {Path(store.run_dir)}"
        raise ValueError(msg)
    return metadata


def load_policy_value(
    game: Game,
    run_dir: str | Path,
    checkpoint_id: str | None = None,
    role: str | None = "best",
    device: str = "cpu",
):
    store = CheckpointStore(run_dir)
    metadata = resolve_checkpoint(store, checkpoint_id=checkpoint_id, role=role)
    if metadata.model_type == "tabular":
        return store.load_tabular(game, checkpoint_id=metadata.checkpoint_id), metadata
    if metadata.model_type == "torch":
        from simplezero.models.torch_resnet import TorchPolicyValue

        network = store.load_torch(checkpoint_id=metadata.checkpoint_id, device=device)
        return TorchPolicyValue(game, network), metadata
    msg = f"Unsupported checkpoint model type: {metadata.model_type}"
    raise ValueError(msg)
