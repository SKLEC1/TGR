from __future__ import annotations
import contextlib
import io
import math
from collections import defaultdict

def valid_threshold(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not .01 <= value <= .95:
        raise ValueError('Expected a finite development-selected confidence threshold')
    return float(value)


def fixed_metrics(coco, predictions, validation_threshold, expected_images):
    """Existing metric kernels, two fixed operating points; NO threshold search."""
    import numpy as np
    from evaluate_coco_predictions import (COCO, xywh_to_xyxy, greedy_match_flags,
        aggregate_at_threshold, load_detections, run_coco_eval)
    validation_threshold = valid_threshold(validation_threshold)
    records = sorted(coco['images'], key=lambda item: int(item['id']))
    ids = {int(r['id']) for r in records}
    if len(records) != expected_images or len(ids) != expected_images:
        raise ValueError('Incomplete or duplicate metric image coverage')
    ground_truth, detected = defaultdict(list), defaultdict(list)
    for ann in coco['annotations']:
        if ann['image_id'] not in ids or ann['category_id'] != 1 or ann.get('iscrowd', 0):
            raise ValueError('Unexpected annotated identity/category/crowd flag')
        ground_truth[int(ann['image_id'])].append(ann['bbox'])
    for prediction in predictions:
        if (prediction['image_id'] not in ids or prediction['category_id'] != 1
                or not math.isfinite(prediction['score']) or not 0 <= prediction['score'] <= 1
                or len(prediction['bbox']) != 4 or not all(math.isfinite(v) for v in prediction['bbox'])
                or prediction['bbox'][2] <= 0 or prediction['bbox'][3] <= 0):
            raise ValueError('Invalid final prediction')
        if prediction['score'] >= .01:
            detected[int(prediction['image_id'])].append(prediction)
    rows = []
    for record in records:
        im_id = int(record['id'])
        selected = detected[im_id]
        scores, flags, _ = greedy_match_flags(xywh_to_xyxy([p['bbox'] for p in selected]),
            np.asarray([p['score'] for p in selected], dtype=np.float64),
            xywh_to_xyxy(ground_truth[im_id]), .5)
        rows.append({'image_id': im_id, 'density_group': record['density_group'],
                     'ground_truth_count': len(ground_truth[im_id]), 'scores': scores, 'true_positive': flags})
    density_ids = {d: {r['image_id'] for r in rows if r['density_group'] == d}
                   for d in sorted({r['density_group'] for r in rows})}
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        gt = COCO()
        gt.dataset = coco
        gt.createIndex()
        dt = load_detections(gt, predictions)
        ap = run_coco_eval(gt, dt, sorted(ids))
        density_ap = {d: run_coco_eval(gt, dt, sorted(selected)) for d, selected in density_ids.items()}
    results = {'images': expected_images, 'coco_max_detections': [100, 300, 1000],
               'matching_iou': .5, 'matching_confidence_floor': .01, 'fixed_count_threshold': .3,
               'validation_locked_threshold': validation_threshold, 'threshold_selection_on_test': False,
               'coco': ap, 'count_fixed': aggregate_at_threshold(rows, .3),
               'count_validation_locked': aggregate_at_threshold(rows, validation_threshold),
               'by_density': {d: {'coco': density_ap[d],
                   'count_fixed': aggregate_at_threshold(rows, .3, selected),
                   'count_validation_locked': aggregate_at_threshold(rows, validation_threshold, selected)}
                   for d, selected in density_ids.items()}}
    per_image = []
    for row in rows:
        result = {k: row[k] for k in ('image_id', 'density_group', 'ground_truth_count')}
        for label, threshold in (('fixed', .3), ('validation_locked', validation_threshold)):
            keep = row['scores'] >= threshold
            n, tp = int(keep.sum()), int(row['true_positive'][keep].sum())
            result[label] = {'predicted_count': n, 'count_error': n - row['ground_truth_count'],
                             'true_positive': tp, 'false_positive': n - tp, 'false_negative': row['ground_truth_count'] - tp}
        per_image.append(result)
    return results, per_image, log.getvalue()
