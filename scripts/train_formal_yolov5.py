from __future__ import annotations

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

import torch
import yaml

from formal_common import atomic_copy, check_training_view, sha256
from formal_run import FormalRun


class OriginalValidationStop(Exception):
    """Unwind the native loop only after a complete epoch and durable checkpoint."""


def configure_legacy_logging():
    # Pinned v7 uses this deprecated (but still functioning) API. PyTorch can
    # print it on every batch after nested warning contexts, inflating logs.
    # Leave unrelated warnings/errors visible; do not change the native loop.
    warnings.filterwarnings('ignore', category=FutureWarning, module=r'^train$',
                            message=r'`torch\.cuda\.amp\.autocast\(args\.\.\.\)` is deprecated\..*')


def execute(session: FormalRun):
    cfg, root, run = session.cfg, session.root, session.run
    repo = root / 'third_party/yolov5'
    data = root / cfg['data']
    check_training_view(root, data)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    os.environ['WANDB_DISABLED'] = 'true'
    configure_legacy_logging()
    sys.path.insert(0, str(repo))
    import train as native
    from utils.callbacks import Callbacks

    # Use the pinned v7.0 implementation and its public callback interface.
    # Framework-specific augmentation stays native and is disclosed in opt/hyp.
    weights = root / cfg['weights']
    hypothesis = yaml.safe_load((repo / 'data/hyps/hyp.scratch-low.yaml').read_text())
    hypothesis.update(lr0=cfg['lr0'], lrf=cfg['lrf'], momentum=.937,
                      weight_decay=.0005, warmup_epochs=3.)
    hyp_path = run / 'formal-hyp.yaml'
    if not session.resume:
        hyp_path.write_text(yaml.safe_dump(hypothesis), encoding='utf-8')
    session.provenance(
        weights=str(weights), weights_sha256=sha256(weights), data_yaml_sha256=sha256(data),
        repository=str(repo), repository_commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        native_train_sha256=sha256(repo / 'train.py'), torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0), optimizer='SGD, native nominal batch 64',
        recovery='Native v7 checkpoint restores model, EMA, optimizer and epoch; scheduler is reconstructed. Native v7 does not retain AMP scaler/RNG state; not bitwise-identical resume.',
        augmentations='Native v7.0 hyp.scratch-low defaults; no Ultralytics close_mosaic feature')
    previous_argv = sys.argv
    try:
        sys.argv = [str(repo / 'train.py')]
        opt = native.parse_opt(known=True)
    finally:
        sys.argv = previous_argv
    for key, value in dict(weights=str(weights), data=str(data), hyp=str(hyp_path),
                           epochs=cfg['epochs'], batch_size=cfg['batch'], imgsz=640,
                           workers=cfg.get('workers', 4), device='0', seed=cfg['seed'],
                           patience=cfg['epochs'] + 1, project=str(run.parent), name=run.name,
                           exist_ok=True, noplots=True, optimizer='SGD', cos_lr=True,
                           save_period=-1, noval=False, nosave=False).items():
        setattr(opt, key, value)
    resume_path = run / 'weights/resume.pt'
    if session.resume:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        checkpoint = torch.load(resume_path, map_location='cpu', weights_only=False)
        completed = int(checkpoint['epoch']) + 1
        del checkpoint
        stop = session.checkpoint(resume_path, completed)
        if stop or completed >= cfg['epochs']:
            session.finish(checkpoint_suffix='.pt', torch_version=str(torch.__version__))
            return
        opt.resume = str(resume_path)

    callbacks = Callbacks()
    parameter_count = None

    def epoch_start():
        session.write(state='training', epoch=session.state.get('completed_epochs', 0) + 1, batch=0)

    def batch_end(model, ni, imgs, targets, paths, losses):
        nonlocal parameter_count
        del ni, imgs, targets, paths, losses
        if parameter_count is None:
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
        session.state['batch'] = session.state.get('batch', 0) + 1
        session.batch(session.state['batch'], session.state.get('batches_per_epoch', 525))

    def epoch_end(epoch):
        session.write(state='native_validation', epoch=int(epoch) + 1,
                      batches_per_epoch=session.state.get('batch', 0))

    def saved(last, epoch, final_epoch, best_fitness, fi):
        del final_epoch, best_fitness, fi
        atomic_copy(Path(last), resume_path)
        if session.checkpoint(resume_path, int(epoch) + 1):
            raise OriginalValidationStop()

    callbacks.register_action('on_train_epoch_start', callback=epoch_start)
    callbacks.register_action('on_train_batch_end', callback=batch_end)
    callbacks.register_action('on_train_epoch_end', callback=epoch_end)
    callbacks.register_action('on_model_save', callback=saved)
    torch.cuda.reset_peak_memory_stats()
    original_cwd = Path.cwd()
    try:
        os.chdir(repo)
        try:
            native.main(opt, callbacks)
        except OriginalValidationStop:
            print('Stopped after original-image validation plateau; optimizer checkpoint retained.', flush=True)
    finally:
        os.chdir(original_cwd)
    session.finish(checkpoint_suffix='.pt', parameters=parameter_count,
                   peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1048576,
                   torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    session = FormalRun(args.config, resume=args.resume, source_files=[Path(__file__)])
    try:
        execute(session)
    except BaseException as exc:
        session.fail(exc)
        raise


if __name__ == '__main__':
    main()
