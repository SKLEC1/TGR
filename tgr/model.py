"""Whole-photograph detection with two prediction grids and local refinement."""
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

from .refinement import LocalBoxRefiner, refine_boxes


TILE_SIZE = 1280
TILE_STRIDE = 1024
BATCH_SIZE = 8


def _starts(length):
    last = max(0, length - TILE_SIZE)
    starts = list(range(0, last + 1, TILE_STRIDE))
    if starts[-1] != last:
        starts.append(last)
    return starts


def _edge_scores(boxes, scores, tiles, width, height):
    """Downweight boxes near an internal tile edge, preserving true image edges."""
    x, y = ((boxes[:, :2] + boxes[:, 2:]) * 0.5).unbind(1)
    left, top, right, bottom = tiles.unbind(1)
    distances = torch.stack((
        torch.where(left > 0, x - left, torch.inf),
        torch.where(top > 0, y - top, torch.inf),
        torch.where(right < width, right - x, torch.inf),
        torch.where(bottom < height, bottom - y, torch.inf),
    ), dim=1)
    reliability = (distances.amin(dim=1) / 64.0).clamp(0, 1)
    return scores * (0.5 + 0.5 * reliability)


class TGR:
    """Detect cassava whiteflies in a uint8 BGR photograph."""

    def __init__(self, detector, refiner, device=None):
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.detector = YOLO(str(Path(detector)))
        self.detector.overrides["quantize"] = None
        self.detector.model.float().eval()
        state = torch.load(refiner, map_location="cpu", weights_only=True)
        self.refiner = LocalBoxRefiner()
        self.refiner.load_state_dict(state)
        self.refiner.to(self.device).eval()

    @torch.inference_mode()
    def detect(self, image):
        """Return merged XYXY boxes and their scores before local refinement."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Expected a nonempty H x W x 3 uint8 BGR image")
        height, width = image.shape[:2]
        regions = [(x, y, min(x + TILE_SIZE, width), min(y + TILE_SIZE, height))
                   for y in _starts(height) for x in _starts(width)]
        boxes, scores, tiles = [], [], []
        for start in range(0, len(regions), BATCH_SIZE):
            batch = regions[start:start + BATCH_SIZE]
            crops = [image[y:b, x:r].copy() for x, y, r, b in batch]
            predictions = self.detector.predict(
                source=crops, imgsz=640, conf=0.01, iou=0.70, max_det=700,
                device=str(self.device), verbose=False, stream=False,
            )
            for pred, region in zip(predictions, batch):
                if pred.boxes is None or len(pred.boxes) == 0:
                    continue
                xyxy = pred.boxes.xyxy
                x, y = region[:2]
                boxes.append(xyxy + xyxy.new_tensor((x, y, x, y)))
                scores.append(pred.boxes.conf)
                tiles.append(xyxy.new_tensor(region).expand(len(xyxy), 4))

        if not boxes:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32)
        boxes, scores, tiles = torch.cat(boxes), torch.cat(scores), torch.cat(tiles)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes = boxes[valid]
        scores = _edge_scores(boxes, scores[valid], tiles[valid], width, height)
        keep = nms(boxes, scores, 0.50)
        boxes = boxes[keep].cpu().numpy()
        scores = scores[keep].cpu().numpy()
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Nonfinite detection")
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        return boxes[valid], scores[valid]

    @torch.inference_mode()
    def predict(self, image, threshold=0.30):
        """Return refined [x1, y1, x2, y2, score] rows in photograph coordinates."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        boxes, scores = self.detect(image)
        boxes = refine_boxes(self.refiner, image, boxes)
        return np.column_stack((boxes, scores))[scores >= threshold]
