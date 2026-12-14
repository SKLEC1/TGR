"""Versioned final-image projection, after unchanged detector/edge/merge NMS.

No native libraries are imported here. Saved COCO references and live decoded
image inference use the same bounds, order, score and degeneracy policy.
This does not reconstruct clipping before NMS or change checkpoint selection.
"""
from __future__ import annotations

import math

GEOMETRY_ID = 'final_image_projection_after_nms_v1'
GEOMETRY_POLICY = {
    'id': GEOMETRY_ID, 'stage': 'after_existing_merge_nms',
    'bounds': 'closed_original_image_extent', 'discard_nonpositive_after_projection': True,
    'scores_and_surviving_order': 'unchanged', 'rerun_nms': False,
    'per_tile_clipping_changed': False,
}


def project_predictions(predictions: list[dict], images: dict[int, dict]) -> tuple[list[dict], dict]:
    projected, changed, dropped = [], 0, 0
    for row in predictions:
        identifier = row.get('image_id')
        if type(identifier) is not int or identifier not in images or row.get('category_id') != 1:
            raise ValueError('Unknown image/category in geometry projection')
        box, score = row.get('bbox'), row.get('score')
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError('Invalid input box shape')
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (*box, score)):
            raise ValueError('Nonfinite or nonnumeric prediction')
        x, y, width, height = box
        if width <= 0 or height <= 0 or not 0 <= score <= 1:
            raise ValueError('Invalid input box/score')
        image = images[identifier]
        if any(type(image[key]) is not int or image[key] <= 0 for key in ('width', 'height')):
            raise ValueError('Invalid source image dimensions')
        edges = (x, y, x + width, y + height)
        if not all(math.isfinite(value) for value in edges):
            raise ValueError('Nonfinite reconstructed box endpoint')
        clipped = (min(max(edges[0], 0.), image['width']), min(max(edges[1], 0.), image['height']),
                   min(max(edges[2], 0.), image['width']), min(max(edges[3], 0.), image['height']))
        if edges == clipped:
            projected.append(row)
            continue
        changed += 1
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            dropped += 1
            continue
        projected.append({**row, 'bbox': [clipped[0], clipped[1], clipped[2] - clipped[0], clipped[3] - clipped[1]]})
    return projected, {'predictions_before': len(predictions), 'predictions_after': len(projected),
                       'coordinate_changed_boxes': changed, 'fully_outside_boxes_dropped': dropped}


def project_arrays(boxes, scores, width: int, height: int, np):
    """Project CPU FP32 xyxy outputs; included in each controlled timed call."""
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError('Invalid source image dimensions')
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError('Invalid live projection shapes')
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise RuntimeError('Nonfinite detector output')
    if np.any((scores < 0) | (scores > 1)) or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError('Invalid pre-projection box/score')
    projected = boxes.copy()
    # Basic slice assignment really mutates the result; no advanced-index copy.
    np.clip(projected[:, 0::2], 0, width, out=projected[:, 0::2])
    np.clip(projected[:, 1::2], 0, height, out=projected[:, 1::2])
    keep = (projected[:, 2] > projected[:, 0]) & (projected[:, 3] > projected[:, 1])
    return projected[keep], scores[keep]


def metric_delta(original: dict, reference: dict) -> dict:
    """Geometry-only effect at the unchanged original operating point."""
    for key in ('images', 'coco_max_detections', 'matching_iou', 'matching_confidence_floor', 'confidence_threshold'):
        if original[key] != reference[key]:
            raise ValueError(f'Geometry reference evaluation changed {key}')
    if reference['images'] != 450 or reference['coco_max_detections'] != [100, 300, 1000]:
        raise ValueError('Geometry reference requires full450 validation and the declared COCO caps')
    ap_keys = ('ap50_95_max1000', 'ap50_max1000')
    count_keys = ('f1', 'count_mae', 'count_rmse')
    for metrics in (original, reference):
        if any(not math.isfinite(metrics['coco'][key]) or not 0 <= metrics['coco'][key] <= 1 for key in ap_keys):
            raise ValueError('Invalid geometry-reference AP')
        if any(not math.isfinite(metrics['threshold_metrics'][key]) or metrics['threshold_metrics'][key] < 0
               for key in count_keys) or metrics['threshold_metrics']['f1'] > 1:
            raise ValueError('Invalid geometry-reference counting metric')
    return {'policy_id': GEOMETRY_ID, 'fixed_original_threshold': original['confidence_threshold'],
            'ap_delta_percentage_points': {key: 100 * (reference['coco'][key] - original['coco'][key]) for key in ap_keys},
            'fixed_threshold_delta': {key: reference['threshold_metrics'][key] - original['threshold_metrics'][key]
                                      for key in count_keys},
            'interpretation': 'geometry-only saved-prediction effect, not a precision change or new model improvement'}
