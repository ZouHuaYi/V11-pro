from __future__ import annotations

from pathlib import Path

import torch

from core.utils import ensure_dir


def save_checkpoint(path: str | Path, model, optimizer=None, metadata: dict | None = None) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    payload = {
        "model_state": model.state_dict(),
        "dna": model.to_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, target)
    return target


def load_checkpoint(path: str | Path, model, optimizer=None):
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload
