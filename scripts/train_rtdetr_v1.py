from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))
from dense_coco_metrics import dense_coco_metrics


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_source_state(checkpoint: dict[str, object]) -> dict[str, torch.Tensor]:
    if "ema" in checkpoint:
        return checkpoint["ema"]["module"]
    return checkpoint["model"]


def transfer_summary(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source = checkpoint_source_state(checkpoint)
    target = model.state_dict()
    matched = {
        key: value
        for key, value in source.items()
        if key in target and value.shape == target[key].shape
    }
    return {
        "source_keys": len(source),
        "target_keys": len(target),
        "matched_keys": len(matched),
        "matched_parameter_fraction": sum(value.numel() for value in matched.values())
        / sum(value.numel() for value in target.values()),
    }


def move_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: move_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(item) for item in value)
    return value


def atomic_torch_save(state: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(move_to_cpu(state), temporary)
    temporary.replace(path)
