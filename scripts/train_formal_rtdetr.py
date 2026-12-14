from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from formal_common import sha256
from formal_run import FormalRun
from formal_torch_state import restore_rng, rng_state
from train_rtdetr_v1 import atomic_torch_save, dense_coco_metrics, transfer_summary


class ProgressLoader:
    """Observe the native training loop without changing its optimization."""
    def __init__(self, loader, session, limit=0):
        self.loader = loader
        self.session = session
        self.limit = limit

    def __len__(self):
        return min(self.limit, len(self.loader)) if self.limit else len(self.loader)

    def __iter__(self):
        for index, batch in enumerate(self.loader, start=1):
            if index > len(self):
                break
            yield batch
            self.session.batch(index, len(self))


def execute(session: FormalRun):
    cfg, root, run = session.cfg, session.root, session.run
    repo = root / 'third_party/rtdetr/rtdetr_pytorch'
    model_config = root / cfg['model_config']
    weights = root / cfg['weights']
    dataset = (root / cfg['dataset_root']).resolve()
    if not dataset.is_relative_to(root / 'data/interim/baseline_views'):
        raise ValueError('Training requires an algorithm-private view')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    sys.path.insert(0, str(repo))
    from src.core import YAMLConfig
    from src.data import CocoEvaluator, get_coco_api_from_dataset
    from src.misc import dist
    from src.solver import TASKS
    from src.solver.det_engine import train_one_epoch

    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dist.set_seed(cfg['seed'])
    native = YAMLConfig(
        str(model_config), tuning=None if session.resume else str(weights),
        output_dir=str(run), epoches=cfg['epochs'], use_amp=True,
        train_dataloader={'batch_size': cfg['batch'], 'num_workers': cfg.get('workers', 4),
                          'dataset': {'img_folder': str(dataset / 'images/train'),
                                      'ann_file': str(dataset / 'annotations/instances_train.json')}},
        val_dataloader={'batch_size': cfg['batch'], 'num_workers': cfg.get('workers', 4),
                        'dataset': {'img_folder': str(dataset / 'images/val'),
                                    'ann_file': str(dataset / 'annotations/instances_val.json')}})
    initialization = transfer_summary(native.model, weights) if not session.resume else None
    if initialization and initialization['matched_parameter_fraction'] < .90:
        raise RuntimeError(f'Unexpected pretrained transfer: {initialization}')
    solver = TASKS[native.yaml_cfg['task']](native)
    solver.train()
    # Guard against accidentally inheriting the screening milestone at 1000.
    if sorted(solver.lr_scheduler.milestones.elements()) != cfg['lr_milestones']:
        raise ValueError('Resolved RT-DETR scheduler differs from the formal run settings')
    train_ann = dataset / 'annotations/instances_train.json'
    val_ann = dataset / 'annotations/instances_val.json'
    session.provenance(
        weights=str(weights), weights_sha256=sha256(weights), initialization_transfer=initialization,
        repository=str(repo), repository_commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        native_train_sha256=sha256(repo / 'src/solver/det_engine.py'),
        model_config_sha256=sha256(model_config), train_annotations_sha256=sha256(train_ann), val_annotations_sha256=sha256(val_ann),
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), queries=400,
        scheduler='AdamW with LR drops at epochs 40 and 54 of the 60-epoch finite budget',
        recovery='Full model, EMA, optimizer, scheduler, scaler and parent RNG retained; no bitwise worker-state replay claim')
    checkpoint_path = run / 'weights/resume.pth'
    first_epoch = 0
    if session.resume:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        solver.load_state_dict(checkpoint)
        first_epoch = int(checkpoint['last_epoch']) + 1
        restore_rng(checkpoint['rng'])
        del checkpoint
        stop = session.checkpoint(checkpoint_path, first_epoch)
        if stop or first_epoch >= cfg['epochs']:
            session.finish(checkpoint_suffix='.pth')
            return
    base_dataset = get_coco_api_from_dataset(solver.val_dataloader.dataset)
    train_loader = ProgressLoader(solver.train_dataloader, session, cfg.get('smoke_train_batches', 0))

    @torch.no_grad()
    def native_validation():
        module = solver.ema.module if solver.ema else solver.model
        module.eval()
        solver.criterion.eval()
        evaluator = CocoEvaluator(base_dataset, solver.postprocessor.iou_types)
        evaluator.coco_eval['bbox'].params.maxDets = [100, 300, 1000]
        image_ids = []
        for index, (samples, targets) in enumerate(solver.val_dataloader, start=1):
            if cfg.get('smoke_train_batches') and index > 6:
                break
            samples = samples.to(solver.device)
            targets = [{key: value.to(solver.device) for key, value in target.items()} for target in targets]
            output = module(samples)
            sizes = torch.stack([target['orig_size'] for target in targets])
            results = solver.postprocessor(output, sizes)
            evaluator.update({target['image_id'].item(): result for target, result in zip(targets, results)})
            image_ids.extend(target['image_id'].item() for target in targets)
            if index % 100 == 0:
                print(f'Native validation batches: {index}/{len(solver.val_dataloader)}', flush=True)
        evaluator.synchronize_between_processes()
        evaluator.coco_eval['bbox'].params.imgIds = sorted(set(image_ids))
        evaluator.accumulate()
        evaluator.summarize()
        return dense_coco_metrics(evaluator.coco_eval['bbox'])

    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first_epoch, cfg['epochs']):
        session.write(state='training', epoch=epoch + 1, batch=0, batches_per_epoch=len(train_loader))
        epoch_started = time.perf_counter()
        training = train_one_epoch(solver.model, solver.criterion, train_loader, solver.optimizer,
                                  solver.device, epoch, native.clip_max_norm,
                                  print_freq=native.log_step, ema=solver.ema, scaler=solver.scaler)
        solver.lr_scheduler.step()
        session.write(state='native_validation')
        metrics = native_validation()
        if not math.isfinite(metrics['ap50_95']) or not 0 <= metrics['ap50_95'] <= 1:
            raise RuntimeError(f'Invalid native validation metrics: {metrics}')
        record = {'epoch': epoch + 1, 'elapsed_seconds': time.perf_counter() - epoch_started,
                  **{f'train_{key}': value for key, value in training.items()}, **metrics}
        checkpoint = solver.state_dict(epoch)
        checkpoint.update(metrics=metrics, rng=rng_state())
        atomic_torch_save(checkpoint, checkpoint_path)
        with (run / 'results.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if session.checkpoint(checkpoint_path, epoch + 1):
            break
    session.finish(checkpoint_suffix='.pth', parameters=sum(p.numel() for p in solver.model.parameters()),
                   peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1048576,
                   torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    session = FormalRun(args.config, resume=args.resume, source_files=[Path(__file__),
                        Path(__file__).with_name('train_rtdetr_v1.py'), Path(__file__).with_name('formal_torch_state.py')])
    try:
        execute(session)
    except BaseException as exc:
        session.fail(exc)
        raise


if __name__ == '__main__':
    main()
