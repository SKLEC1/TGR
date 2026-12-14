from __future__ import annotations

import numpy as np


def dense_coco_metrics(evaluator, *, max_detections: int = 1000) -> dict[str, float]:
    """Read accumulated precision at the specified detection cap.

    COCOeval.stats[0] uses a default cap of 100 even when params.maxDets
    has been changed, so it must not select dense-scene checkpoints.
    """
    precision = evaluator.eval["precision"]
    cap = list(evaluator.params.maxDets).index(max_detections)
    areas = {name: index for index, name in enumerate(evaluator.params.areaRngLbl)}

    def average(area: str = "all", iou: float | None = None) -> float:
        values = precision[:, :, :, areas[area], cap]
        if iou is not None:
            values = values[np.isclose(evaluator.params.iouThrs, iou)]
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else -1.0

    return {
        "ap50_95": average(),
        "ap50": average(iou=0.50),
        "ap75": average(iou=0.75),
        "ap_small": average(area="small"),
    }
