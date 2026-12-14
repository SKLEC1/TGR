"""Bookkeeping shared by the independently wrapped non-Ultralytics baselines."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from formal_common import Plateau, atomic_copy, atomic_json, now, original_validation, sha256


class FormalRun:
    def __init__(self, config: Path, *, resume: bool, source_files: list[Path]):
        self.cfg = json.loads(config.read_text(encoding='utf-8-sig'))
        self.root = Path(self.cfg.get('project_root', '.')).resolve()
        self.run = (self.root / self.cfg['run_directory']).resolve()
        if not self.run.is_relative_to(self.root / 'runs'):
            raise ValueError('Run must be inside the project runs directory')
        if self.run.exists() and not resume:
            raise FileExistsError(f'Existing run preserved: {self.run}')
        self.resume = resume
        self.progress_path = self.run / 'progress.json'
        previous = {}
        if resume:
            saved = json.loads((self.run / 'config-at-start.json').read_text(encoding='utf-8'))
            if saved != self.cfg:
                raise ValueError('Resume settings differ from the saved run; use a new run for a changed experiment')
            previous = json.loads(self.progress_path.read_text(encoding='utf-8'))
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run / 'weights').mkdir(exist_ok=True)
        self.previous_elapsed = previous.get('elapsed_seconds', 0.0)
        self.started = time.perf_counter()
        self.last_progress_write = 0.0
        self.observations = previous.get('original_validation', [])
        self.plateau = Plateau(self.cfg['patience'], min(self.cfg['minimum_epochs'], self.cfg['epochs']),
                               self.cfg.get('min_delta', .0001))
        self.plateau.restore(self.observations)
        self.state = {**previous, 'model_id': self.cfg['model_id'], 'run_directory': str(self.run),
                      'state': 'starting', 'pid': os.getpid(), 'session_started_at': now(),
                      'config': self.cfg, 'epoch': previous.get('completed_epochs', 0),
                      'total_epochs': self.cfg['epochs'], 'original_validation': self.observations,
                      'error': None, 'stop_reason': None}
        if not resume:
            atomic_json(self.run / 'config-at-start.json', self.cfg)
            atomic_copy(config, self.run / 'source-config.json')
            sources = {}
            for source in source_files + [Path(__file__), Path(__file__).with_name('formal_common.py')]:
                source = source.resolve()
                relative = source.relative_to(self.root) if source.is_relative_to(self.root) else Path(source.name)
                atomic_copy(source, self.run / 'source_snapshot' / relative)
                sources[str(relative)] = sha256(source)
            atomic_json(self.run / 'source-hashes.json', sources)
        self.write()

    def write(self, **updates):
        self.state.update(updates)
        self.state.update(updated_at=now(), elapsed_seconds=self.previous_elapsed + time.perf_counter() - self.started)
        from formal_common import atomic_json
        atomic_json(self.progress_path, self.state)
        self.last_progress_write = time.perf_counter()

    def batch(self, index: int, total: int, **extra):
        if time.perf_counter() - self.last_progress_write >= 30:
            self.write(state='training', batch=index, batches_per_epoch=total, **extra)

    def provenance(self, **values):
        if self.resume:
            return
        atomic_json(self.run / 'provenance.json', {
            'created_at': now(), 'initialization': 'official COCO pretraining; never a screening checkpoint',
            'selection': 'original-image validation AP50:95 at maxDets=1000',
            'cost_boundary': 'training-process wall time including validation; screening and smoke are separate',
            'test_used': False, **values})

    def evaluate(self, checkpoint: Path, epoch: int, *, selected=False):
        label = 'selected_best' if selected else f'epoch_{epoch:04d}'
        output = self.run / 'original_validation' / label
        # Reuse only a completed evaluation of exactly this checkpoint. Preserve
        # interrupted output in place and use a distinct attempt folder otherwise.
        summary = output / 'validation-summary.json'
        if summary.is_file():
            record = json.loads(summary.read_text(encoding='utf-8'))
            if record['checkpoint_sha256'] == sha256(checkpoint) and Path(record['metrics_path']).is_file():
                return record
        attempt = 1
        while output.exists():
            attempt += 1
            output = self.run / 'original_validation' / f'{label}_attempt_{attempt}'
        self.write(state='final_original_validation' if selected else 'original_validation')
        return original_validation(
            self.root, self.run, checkpoint, epoch=epoch, backend=self.cfg['backend'],
            batch=self.cfg.get('inference_batch', 8), mode=self.cfg.get('mode', 'sliced'),
            image_limit=self.cfg.get('validation_image_limit', 0), label=output.name,
            density=selected, backend_config=self.cfg.get('model_config'))

    def checkpoint(self, checkpoint: Path, epoch: int) -> bool:
        self.write(state='checkpoint_saved', epoch=epoch, completed_epochs=epoch)
        if epoch % self.cfg['original_val_interval'] and epoch != self.cfg['epochs']:
            return False
        if any(row['epoch'] == epoch for row in self.observations):
            return False
        record = self.evaluate(checkpoint, epoch)
        self.observations.append(record)
        improved, stop = self.plateau.observe(epoch, record['ap50_95'])
        if improved:
            atomic_copy(checkpoint, self.run / ('weights/best_original' + checkpoint.suffix))
            atomic_json(self.run / 'best-original.json', record)
        if stop:
            self.state['stop_reason'] = 'validation_plateau'
        self.write(state='epoch_complete', best_original_epoch=self.plateau.best_epoch,
                   best_original_ap=self.plateau.best_ap)
        print(f"Original validation epoch {epoch}: AP={record['ap50_95']:.6f}; best={self.plateau.best_ap:.6f}", flush=True)
        return stop

    def finish(self, *, checkpoint_suffix: str, **details):
        checkpoint = self.run / ('weights/best_original' + checkpoint_suffix)
        if not checkpoint.is_file():
            raise RuntimeError('Missing original-image selected checkpoint')
        final = self.evaluate(checkpoint, self.plateau.best_epoch, selected=True)
        self.write(state='completed', finished_at=now(), final_validation=final,
                   stop_reason=self.state.get('stop_reason') or 'epoch_budget')
        atomic_json(self.run / 'project-run-summary.json', {
            'model': self.cfg['model_id'], 'epochs': self.state['completed_epochs'],
            'maximum_epochs': self.cfg['epochs'], 'seed': self.cfg['seed'], 'batch': self.cfg['batch'],
            'elapsed_seconds': self.state['elapsed_seconds'], 'best_epoch': self.plateau.best_epoch,
            'best_ap50_95': final['ap50_95'], 'stop_reason': self.state['stop_reason'],
            'selection_metrics': final['metrics_path'], 'config': self.cfg,
            'original_validation_seconds': sum(row['elapsed_seconds'] for row in self.observations) + final['elapsed_seconds'],
            'test_used': False, **details})

    def fail(self, exc: BaseException):
        self.write(state='failed', error=repr(exc))
