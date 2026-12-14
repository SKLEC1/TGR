"""Shared accounting and original-image validation for the formal experiments.

Run settings are versioned records, not a prohibition on evidence-led changes.
This module deliberately does not import a detector or touch source annotations.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp')
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def check_training_view(root: Path, yaml_path: Path) -> None:
    import yaml
    cfg = yaml.safe_load(yaml_path.read_text(encoding='utf-8-sig'))
    view = Path(cfg['path']).resolve()
    private_root = (root / 'data/interim/baseline_views').resolve()
    if not view.is_relative_to(private_root):
        raise ValueError('Training requires an algorithm-private dataset view')
    for split in ('train', 'val'):
        if not (view / cfg[split]).is_dir():
            raise FileNotFoundError(view / cfg[split])
    if cfg.get('names') not in ({0: 'whitefly'}, ['whitefly']):
        raise ValueError('Unexpected class mapping')


class Plateau:
    """Keep the best actual AP, and measure patience in training epochs."""
    def __init__(self, patience: int, minimum_epochs: int, min_delta: float = 0.0001):
        self.patience = patience
        self.minimum_epochs = minimum_epochs
        self.min_delta = min_delta
        self.best_ap = -1.0
        self.best_epoch = 0
        self.reference_ap = -1.0
        self.reference_epoch = 0

    def observe(self, epoch: int, ap: float) -> tuple[bool, bool]:
        if not math.isfinite(ap) or not 0.0 <= ap <= 1.0:
            raise ValueError(f'Invalid validation AP: {ap}')
        improved = ap > self.best_ap
        if improved:
            self.best_ap, self.best_epoch = ap, epoch
        if ap > self.reference_ap + self.min_delta:
            self.reference_ap, self.reference_epoch = ap, epoch
        stop = epoch >= self.minimum_epochs and epoch - self.reference_epoch >= self.patience
        return improved, stop

    def restore(self, observations: list[dict]) -> None:
        for row in observations:
            self.observe(int(row['epoch']), float(row['ap50_95']))


def original_validation(root: Path, run: Path, checkpoint: Path, *, epoch: int,
                        backend: str, batch: int, mode: str = 'sliced',
                        image_limit: int = 0, label: str | None = None,
                        density: bool = False, backend_config: str | None = None) -> dict:
    """Evaluate validation originals, with the same merge and COCO cap for all models."""
    gt = root / 'data/processed/coco_gt_v1/instances_val.json'
    if gt.name != 'instances_val.json':
        raise ValueError('This development evaluator must not evaluate test data')
    output = run / 'original_validation' / (label or f'epoch_{epoch:04d}')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite validation artifacts: {output}')
    output.mkdir(parents=True)
    main_python = Path(sys.executable)
    predict_python = Path(sys.executable)
    command = [str(predict_python), '-X', 'utf8', str(root / 'src/evaluation/predict_ultralytics_original.py'),
               '--raw-root', os.environ.get('CASSAVA_RAW_ROOT', str(root / 'data/raw/cassava_whitefly_v3/Cassava Whitefly Dataset')),
               '--backend', backend, '--model', str(checkpoint), '--coco-gt', str(gt),
               '--output', str(output), '--mode', mode, '--imgsz', '640',
               '--tile-size', '1280', '--overlap', '0.20', '--batch', str(batch),
               '--conf', '0.01', '--iou', '0.70', '--merge-iou', '0.50',
               '--merge-method', 'nms', '--edge-margin', '64', '--edge-score-floor', '0.50',
               '--max-det', '700', '--device', '0']
    if image_limit:
        command += ['--limit', str(image_limit)]
    if backend == 'yolov5_v7':
        command += ['--yolov5-repo', str(root / 'third_party/yolov5')]
    if backend == 'rtdetr_v1':
        command += ['--rtdetr-repo', str(root / 'third_party/rtdetr/rtdetr_pytorch'),
                    '--rtdetr-config', str(root / (backend_config or 'configs/models/rtdetr_r18_cassava.yaml'))]
    started = time.perf_counter()
    creation = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    with (output / 'prediction.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, creationflags=creation)
    evaluation = [str(main_python), '-X', 'utf8', str(root / 'src/evaluation/evaluate_coco_predictions.py'),
                  '--coco-gt', str(gt), '--predictions', str(output / 'predictions.json'),
                  '--output', str(output / 'evaluation'), '--select-threshold',
                  '--matching-confidence-floor', '0.01', '--match-iou', '0.50']
    if image_limit:
        evaluation += ['--image-limit', str(image_limit)]
    if not density:
        evaluation += ['--skip-density-coco']
    with (output / 'evaluation.log').open('w', encoding='utf-8') as log:
        subprocess.run(evaluation, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, creationflags=creation)
    metrics_path = output / 'evaluation/metrics.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    expected = image_limit or 450
    if metrics['images'] != expected or metrics['coco_max_detections'] != [100, 300, 1000]:
        raise ValueError('Validation coverage or dense-scene evaluation cap mismatch')
    record = {'epoch': epoch, 'ap50_95': metrics['coco']['ap50_95_max1000'],
              'ap50': metrics['coco']['ap50_max1000'],
              'metrics_path': str(metrics_path), 'images': metrics['images'],
              'elapsed_seconds': time.perf_counter() - started, 'finished_at': now(),
              'checkpoint_sha256': sha256(checkpoint), 'mode': mode}
    atomic_json(output / 'validation-summary.json', record)
    return record
