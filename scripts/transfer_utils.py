from __future__ import annotations
from pathlib import Path
import torch
from ultralytics import YOLO

def transfer_summary(model: YOLO, weights: Path) -> dict[str, object]:
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    source = checkpoint.get("ema") or checkpoint.get("model")
    if source is None or not hasattr(source, "state_dict"):
        raise ValueError(f"Unsupported Ultralytics checkpoint: {weights}")
    source_state = source.float().state_dict()
    target_state = model.model.state_dict()
    matched = {
        key: value
        for key, value in source_state.items()
        if key in target_state and value.shape == target_state[key].shape
    }
    target_numel = sum(value.numel() for value in target_state.values())
    matched_numel = sum(value.numel() for value in matched.values())
    return {
        "source_keys": len(source_state),
        "target_keys": len(target_state),
        "matched_keys": len(matched),
        "matched_parameter_fraction": round(matched_numel / target_numel, 6),
    }
