from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch


class RTDetrV1Backend:
    def __init__(
        self,
        weights: Path,
        repository: Path,
        config: Path,
        device: str,
        image_size: int,
    ) -> None:
        if str(repository) not in sys.path:
            sys.path.insert(0, str(repository))
        from src.core import YAMLConfig

        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        self.image_size = image_size
        cfg = YAMLConfig(str(config))
        checkpoint = torch.load(weights, map_location="cpu")
        state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
        cfg.model.load_state_dict(state)
        self.model = cfg.model.deploy().to(self.device).eval()
        self.postprocessor = cfg.postprocessor.deploy().to(self.device).eval()

    @torch.inference_mode()
    def predict(
        self,
        images_bgr: list[np.ndarray],
        *,
        conf: float,
        iou: float,
        max_det: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        del iou
        tensors = []
        original_sizes = []
        for image in images_bgr:
            height, width = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            tensor = (
                torch.from_numpy(resized)
                .permute(2, 0, 1)
                .contiguous()
                .to(self.device, dtype=torch.float32)
                .div_(255.0)
            )
            tensors.append(tensor)
            original_sizes.append((width, height))
        batch = torch.stack(tensors)
        sizes = torch.tensor(original_sizes, dtype=torch.float32, device=self.device)
        labels, boxes, scores = self.postprocessor(self.model(batch), sizes)
        predictions = []
        for item_labels, item_boxes, item_scores in zip(labels, boxes, scores):
            keep = (item_labels == 0) & (item_scores >= conf)
            predictions.append((item_boxes[keep][:max_det], item_scores[keep][:max_det]))
        return predictions
