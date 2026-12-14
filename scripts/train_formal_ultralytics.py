from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from formal_common import Plateau, atomic_copy, atomic_json, check_training_view, now, original_validation, sha256
from transfer_utils import transfer_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    root = Path(cfg.get('project_root', '.')).resolve()
    run = root / cfg['run_directory']
    if not run.resolve().is_relative_to((root / 'runs').resolve()):
        raise ValueError('Run must be inside the project runs directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    data = root / cfg['data']
    check_training_view(root, data)
    if run.exists() and not args.resume:
        raise FileExistsError(f'Existing run preserved: {run}')
    if args.resume and not (run / 'weights/resume.pt').is_file():
        raise FileNotFoundError(run / 'weights/resume.pt')
    run.mkdir(parents=True, exist_ok=True)
    progress_path = run / 'progress.json'
    previous = json.loads(progress_path.read_text()) if args.resume else {}
    observations = previous.get('original_validation', [])
    plateau = Plateau(cfg['patience'], min(cfg.get('minimum_epochs', 60), cfg['epochs']), cfg.get('min_delta', 0.0001))
    plateau.restore(observations)
    previous_elapsed = previous.get('elapsed_seconds', 0.0)
    started = time.perf_counter()
    state = {**previous, 'model_id': cfg['model_id'], 'run_directory': str(run),
             'state': 'starting', 'pid': os.getpid(), 'session_started_at': now(),
             'config': cfg, 'original_validation': observations, 'epoch': previous.get('epoch', 0),
             'total_epochs': cfg['epochs'], 'stop_reason': None}
    last_progress_write = 0.0

    def write_progress(**updates):
        nonlocal last_progress_write
        state.update(updates)
        state.update(updated_at=now(), elapsed_seconds=previous_elapsed + time.perf_counter() - started)
        atomic_json(progress_path, state)
        last_progress_write = time.perf_counter()

    write_progress()
    if not args.resume:
        atomic_json(run / 'config-at-start.json', cfg)
        atomic_copy(args.config, run / 'source-config.json')
    initial_weights = root / cfg['weights']
    architecture = root / cfg['architecture'] if cfg.get('architecture') else initial_weights
    goal_trainer = None
    if cfg.get('initialization_policy') == 'semantic_prefix_0_16':
        from goal_compact_trainer import compact_trainer
        goal_trainer = compact_trainer(initial_weights)
    elif cfg.get('initialization_policy') == 'compact_reference_semantic_p5_deletion':
        from goal_p5_deleted_trainer import p5_deleted_trainer
        goal_trainer = p5_deleted_trainer(initial_weights, root / cfg['reference_architecture'])
    if args.resume:
        model = YOLO(str(run / 'weights/resume.pt'))
    else:
        model = YOLO(str(architecture))
        initialization = None
        if goal_trainer is not None:
            initialization = {'policy': cfg['initialization_policy'],
                              'actual_trainer_report': str(run / 'actual-initialization.json'),
                              'outer_YOLO_object_not_preloaded': True}
        elif cfg.get('architecture'):
            initialization = transfer_summary(model, initial_weights)
            model.load(str(initial_weights))
        atomic_json(run / 'provenance.json', {
            'created_at': now(), 'initialization': 'official COCO pretrained; not a screening checkpoint',
            'weights': str(initial_weights), 'weights_sha256': sha256(initial_weights),
            'architecture': str(architecture), 'architecture_sha256': sha256(architecture),
            'partial_transfer': initialization, 'data_yaml_sha256': sha256(data),
            'source_config_sha256': sha256(args.config), 'script_sha256': sha256(Path(__file__)),
            'helper_sha256': sha256(Path(__file__).with_name('formal_common.py')),
            'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__,
            'gpu': torch.cuda.get_device_name(0),
            'cost_boundary': 'training process wall time including native and original-image validation; excludes prior screening',
            'selection': 'original-image validation AP50:95 at maxDets=1000',
            'test_used': False})

    def on_epoch_start(trainer):
        write_progress(state='training', epoch=int(trainer.epoch) + 1, batch=0,
                       batches_per_epoch=len(trainer.train_loader))

    def on_batch_end(trainer):
        state['batch'] = state.get('batch', 0) + 1
        if time.perf_counter() - last_progress_write >= 30:
            write_progress(state='training')

    def on_save(trainer):
        epoch = int(trainer.epoch) + 1
        checkpoint = Path(trainer.last)
        # Keep a full checkpoint BEFORE Ultralytics strips its final best/last files.
        atomic_copy(checkpoint, run / 'weights/resume.pt')
        write_progress(state='checkpoint_saved', epoch=epoch, completed_epochs=epoch)
        if epoch % cfg['original_val_interval'] and epoch != cfg['epochs']:
            return
        write_progress(state='original_validation')
        record = original_validation(root, run, checkpoint, epoch=epoch, backend='ultralytics',
                                     batch=cfg.get('inference_batch', 8), mode=cfg.get('mode', 'sliced'),
                                     image_limit=cfg.get('validation_image_limit', 0))
        observations.append(record)
        improved, stop = plateau.observe(epoch, record['ap50_95'])
        if improved:
            atomic_copy(checkpoint, run / 'weights/best_original.pt')
            atomic_json(run / 'best-original.json', record)
        print(f"Original validation epoch {epoch}: AP={record['ap50_95']:.6f}; best={plateau.best_ap:.6f} at {plateau.best_epoch}", flush=True)
        if stop:
            trainer.stop = True
            state['stop_reason'] = 'validation_plateau'
        write_progress(state='epoch_complete', best_original_epoch=plateau.best_epoch,
                       best_original_ap=plateau.best_ap, original_validation=observations)

    model.add_callback('on_train_epoch_start', on_epoch_start)
    model.add_callback('on_train_batch_end', on_batch_end)
    model.add_callback('on_val_start', lambda trainer: write_progress(state='native_validation'))
    model.add_callback('on_model_save', on_save)
    torch.cuda.reset_peak_memory_stats()
    try:
        train_args = dict(data=str(data), project=str(run.parent), name=run.name,
                          imgsz=640, epochs=cfg['epochs'], batch=cfg['batch'], workers=cfg.get('workers', 4),
                          device='0', seed=cfg['seed'], deterministic=True, amp=True, cache=False,
                          patience=cfg['epochs'] + 1, close_mosaic=min(10, cfg['epochs']),
                          max_det=700, plots=False, save=True, exist_ok=True,
                          optimizer=cfg['optimizer'], lr0=cfg['lr0'], lrf=cfg['lrf'],
                          cos_lr=True, momentum=0.937, weight_decay=0.0005,
                          warmup_epochs=3.0, nbs=64, val=True, verbose=True)
        train_args['fraction'] = cfg.get('fraction', 1.0)
        if args.resume:
            model.train(resume=True, **({'trainer': goal_trainer} if goal_trainer is not None else {}))
        else:
            model.train(**train_args, **({'trainer': goal_trainer} if goal_trainer is not None else {}))
        if not (run / 'weights/best_original.pt').is_file():
            raise RuntimeError('No original-image selected checkpoint was saved')
        write_progress(state='final_original_validation')
        final_record = original_validation(root, run, run / 'weights/best_original.pt',
                            epoch=plateau.best_epoch, backend='ultralytics',
                            batch=cfg.get('inference_batch', 8), mode=cfg.get('mode', 'sliced'),
                            image_limit=cfg.get('validation_image_limit', 0), label='selected_best', density=True)
        if state['stop_reason'] is None:
            state['stop_reason'] = 'epoch_budget'
        write_progress(state='completed', finished_at=now(), final_validation=final_record)
        atomic_json(run / 'project-run-summary.json', {
            'model': cfg['model_id'], 'epochs': state['epoch'], 'maximum_epochs': cfg['epochs'],
            'seed': cfg['seed'], 'batch': cfg['batch'], 'elapsed_seconds': state['elapsed_seconds'],
            'best_epoch': plateau.best_epoch, 'best_ap50_95': final_record['ap50_95'],
            'stop_reason': state['stop_reason'], 'selection_metrics': final_record['metrics_path'],
            'peak_gpu_memory_mib': torch.cuda.max_memory_allocated() / 1048576,
            'gpu': torch.cuda.get_device_name(0), 'config': cfg,
            'original_validation_seconds': sum(r['elapsed_seconds'] for r in observations) + final_record['elapsed_seconds'],
            'test_used': False})
    except BaseException as exc:
        write_progress(state='failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
