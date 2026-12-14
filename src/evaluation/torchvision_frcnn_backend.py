from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from models.fasterrcnn_mobilenet import load_model


class TorchvisionFasterRCNNBackend:
    def __init__(self, weights: Path, device: str) -> None:
        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        self.model = load_model(weights, device=self.device)

    @torch.inference_mode()
    def predict(
        self,
        images_bgr: list[np.ndarray],
        *,
        conf: float,
        iou: float,
        max_det: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self.model.roi_heads.score_thresh = conf
        self.model.roi_heads.nms_thresh = iou
        self.model.roi_heads.detections_per_img = max_det
        tensors = [
            torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)
            .contiguous()
            .to(self.device, dtype=torch.float32)
            .div_(255.0)
            for image in images_bgr
        ]
        outputs = self.model(tensors)
        return [(output["boxes"], output["scores"]) for output in outputs]
