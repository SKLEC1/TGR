"""Dedicated common-mode sliced inference, without changing active predictors.

Detection and merge operations follow benchmark_pareto_costs_v2, followed by
the explicitly versioned final-image projection shared with saved references.
The dedicated common-mode timer shares this pipeline; the legacy v2 timer is
preserved separately. Real GPU smoke/effective-mode checks remain required.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from protocol import PROTOCOL
from formal_execution_mode import configure_common_mode
from formal_prediction_geometry import project_arrays


def timing_sample_records(coco: dict) -> list[dict]:
    import numpy as np
    grouped = defaultdict(list)
    for record in sorted(coco['images'], key=lambda row: int(row['id'])):
        grouped[str(record['density_group'])].append(record)
    if len(grouped) != 3:
        raise ValueError('Expected three validation density strata')
    rng = np.random.default_rng(PROTOCOL['sample_seed'])
    strata = []
    for name in sorted(grouped):
        values = grouped[name]
        indices = rng.choice(len(values), size=PROTOCOL['images_per_density'], replace=False)
        strata.append([values[int(index)] for index in indices])
    return [record for triplet in zip(*strata) for record in triplet]


def sliced_inference(model, backend: str, image, *, predict_batch, axis_starts,
                     apply_internal_edge_penalty, nms, torch, np) -> dict:
    """The same decoded-image crop/detect/merge path for each native backend."""
    with torch.inference_mode():
        height, width = image.shape[:2]
        rectangles, crops, offsets = [], [], []
        for y0 in axis_starts(height, PROTOCOL['tile_size'], PROTOCOL['overlap']):
            for x0 in axis_starts(width, PROTOCOL['tile_size'], PROTOCOL['overlap']):
                x1, y1 = min(width, x0 + PROTOCOL['tile_size']), min(height, y0 + PROTOCOL['tile_size'])
                rectangles.append((x0, y0, x1, y1))
                crops.append(image[y0:y1, x0:x1].copy())
                offsets.append((x0, y0))
        parts_b, parts_s, parts_t = [], [], []
        for start in range(0, len(crops), PROTOCOL['batch_tiles']):
            end = min(start + PROTOCOL['batch_tiles'], len(crops))
            b, s, t = predict_batch(
                model, crops[start:end], offsets[start:end], list(range(start, end)),
                PROTOCOL['imgsz'], PROTOCOL['conf'], PROTOCOL['model_iou'],
                PROTOCOL['max_det_per_tile'], '0', backend)
            parts_b.extend(b)
            parts_s.extend(s)
            parts_t.extend(t)
        if parts_b:
            boxes, scores, tiles = torch.cat(parts_b), torch.cat(parts_s), torch.cat(parts_t)
            # Preserve legacy pre-NMS behavior. The explicit final projection
            # below is NOT a fix to per-tile clipping or a reconstruction of NMS.
            boxes[:, [0, 2]].clamp_(0, width)
            boxes[:, [1, 3]].clamp_(0, height)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, tiles = boxes[valid], scores[valid], tiles[valid]
            raw_count = len(boxes)
            scores = apply_internal_edge_penalty(
                boxes, scores, tiles, rectangles, width, height,
                PROTOCOL['edge_margin'], PROTOCOL['edge_score_floor'])
            keep = nms(boxes, scores, PROTOCOL['merge_iou'])
            boxes_cpu = boxes[keep].detach().cpu().numpy()
            scores_cpu = scores[keep].detach().cpu().numpy()
        else:
            raw_count = 0
            boxes_cpu, scores_cpu = np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
        if not np.isfinite(boxes_cpu).all() or not np.isfinite(scores_cpu).all():
            raise RuntimeError('Nonfinite detector output')
        boxes_cpu, scores_cpu = project_arrays(boxes_cpu, scores_cpu, width, height, np)
        return {'boxes': boxes_cpu, 'scores': scores_cpu, 'tile_rectangles': rectangles,
                'raw_detections': raw_count, 'merged_detections': len(scores_cpu)}


class FormalSlicedPipeline:
    def __init__(self, root: Path, model_id: str, inputs: dict, *, configure=True):
        import cv2
        import numpy as np
        import torch
        from torchvision.ops import nms
        self.cv2, self.np, self.torch = cv2, np, torch
        self.configured_mode = configure_common_mode(torch, cv2) if configure else None
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; common-mode accuracy requires the project GPU')
        sys.path.insert(0, str(root / 'src/evaluation'))
        from predict_ultralytics_original import axis_starts, apply_internal_edge_penalty, predict_batch
        self.operations = dict(predict_batch=predict_batch, axis_starts=axis_starts,
                               apply_internal_edge_penalty=apply_internal_edge_penalty,
                               nms=nms, torch=torch, np=np)
        weights = Path(inputs['weights'])
        if model_id == 'yolov5n_v7':
            from yolov5_v7_backend import YoloV5V7Backend
            self.backend = 'yolov5_v7'
            self.detector = YoloV5V7Backend(weights, root / 'third_party/yolov5', '0', PROTOCOL['imgsz'])
        elif model_id == 'fasterrcnn_mobilenet_v3_fpn':
            from torchvision_frcnn_backend import TorchvisionFasterRCNNBackend
            self.backend = 'torchvision_frcnn'
            self.detector = TorchvisionFasterRCNNBackend(weights, '0')
        elif model_id == 'rtdetr_r18':
            from rtdetr_v1_backend import RTDetrV1Backend
            self.backend = 'rtdetr_v1'
            self.detector = RTDetrV1Backend(weights, root / 'third_party/rtdetr/rtdetr_pytorch',
                                          inputs['rtdetr_config'], '0', PROTOCOL['imgsz'])
        else:
            from ultralytics import YOLO
            self.backend = 'ultralytics'
            self.detector = YOLO(str(weights))
            # Explicit current API request; actual dtype is still observed.
            self.detector.overrides['quantize'] = None
        self.detector.model.float().eval()
        self.parameters_before_warmup = sum(p.numel() for p in self.detector.model.parameters())

    def infer(self, image) -> dict:
        return sliced_inference(self.detector, self.backend, image, **self.operations)
