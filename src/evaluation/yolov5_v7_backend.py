from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


class YoloV5V7Backend:
    """Small adapter around the pinned official YOLOv5 v7.0 inference stack."""

    def __init__(
        self,
        weights: Path,
        repository: Path,
        device: str,
        imgsz: int,
    ) -> None:
        repository = repository.resolve()
        if not (repository / "models" / "common.py").is_file():
            raise FileNotFoundError(f"Invalid YOLOv5 repository: {repository}")

        # PyTorch 2.6+ changed torch.load's default. The project accepts legacy
        # pickle loading only for the hash-locked official or trained checkpoint.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        repository_text = str(repository)
        if repository_text not in sys.path:
            sys.path.insert(0, repository_text)

        from models.common import AutoShape, DetectMultiBackend
        from utils.torch_utils import select_device

        selected_device = select_device(device)
        detector = DetectMultiBackend(
            str(weights), device=selected_device, dnn=False, fp16=False
        )
        self.model = AutoShape(detector, verbose=False)
        self.device = selected_device
        self.imgsz = imgsz

    def predict(
        self,
        images_bgr: list[np.ndarray],
        conf: float,
        iou: float,
        max_det: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self.model.conf = conf
        self.model.iou = iou
        self.model.max_det = max_det
        # YOLOv5 AutoShape expects ndarray inputs in RGB order; OpenCV supplies BGR.
        images_rgb = [np.ascontiguousarray(image[:, :, ::-1]) for image in images_bgr]
        with torch.inference_mode():
            detections = self.model(images_rgb, size=self.imgsz)
        output: list[tuple[torch.Tensor, torch.Tensor]] = []
        for prediction in detections.pred:
            if prediction.numel() == 0:
                output.append(
                    (
                        torch.empty((0, 4), device=self.device),
                        torch.empty((0,), device=self.device),
                    )
                )
            else:
                output.append((prediction[:, :4].detach(), prediction[:, 4].detach()))
        return output
