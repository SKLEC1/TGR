from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from formal_common import sha256
from formal_run import FormalRun
from formal_torch_state import restore_rng, rng_state
from train_fasterrcnn_mobilenet import CocoTileDataset, collate_fn, evaluate, seed_worker
from models.fasterrcnn_mobilenet import build_model


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def execute(session: FormalRun):
    cfg, root, run = session.cfg, session.root, session.run
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    dataset = (root / cfg['dataset_root']).resolve()
    if not dataset.is_relative_to(root / 'data/interim/baseline_views'):
        raise ValueError('Training requires an algorithm-private view')
    train_ann = dataset / 'annotations/instances_train.json'
    val_ann = dataset / 'annotations/instances_val.json'
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator().manual_seed(cfg['seed'])
    train_dataset = CocoTileDataset(dataset / 'images/train', train_ann, train=True)
    val_dataset = CocoTileDataset(dataset / 'images/val', val_ann, train=False)
    train_input = train_dataset
    val_input = val_dataset
    if cfg.get('smoke_train_images'):
        indices = np.random.default_rng(cfg['seed']).choice(len(train_dataset), cfg['smoke_train_images'], replace=False).tolist()
        train_input = Subset(train_dataset, indices)
        val_input = Subset(val_dataset, list(range(min(24, len(val_dataset)))))
    loader_options = dict(batch_size=cfg['batch'], num_workers=cfg.get('workers', 4), collate_fn=collate_fn,
                          pin_memory=True, persistent_workers=False)
    # Recreate workers each epoch so saved generator state can reproduce the
    # worker seeds at an epoch-boundary resume (not a mid-epoch exact replay).
    train_loader = DataLoader(train_input, shuffle=True, worker_init_fn=seed_worker, generator=generator, **loader_options)
    val_loader = DataLoader(val_input, shuffle=False, **loader_options)
    model_config = {'anchor_sizes': cfg.get('anchor_sizes')}
    # Also build with official pretraining on resume, before loading the full
    # checkpoint: torchvision otherwise changes the backbone freezing policy.
    model = build_model(pretrained=True, image_size=640, **model_config).to('cuda:0')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=cfg['lr0'], momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg['lr_milestones'], gamma=.1)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    official_weights = root / 'weights/pretrained/torch/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth'
    session.provenance(
        weights=str(official_weights), weights_sha256=sha256(official_weights),
        torch=str(torch.__version__), torchvision=torchvision.__version__, gpu=torch.cuda.get_device_name(0),
        model_config=model_config, train_annotations_sha256=sha256(train_ann), val_annotations_sha256=sha256(val_ann),
        initialization_note='Stock COCO MobileNetV3-FPN; replace two-class predictor and adjust anchor sizes only, with unchanged RPN tensor shapes.',
        anchor_reason='Training-only scale audit; median box ~11x11 at 640. Small anchors improve pre-regression coverage but stride-32 limitation remains.',
        native_validation='Diagnostic only; original-image validation selects checkpoints',
        recovery='Epoch-boundary model/optimizer/scheduler/scaler/RNG/loader generator saved; not a mid-epoch replay guarantee')
    checkpoint_path = run / 'weights/resume.pt'
    first_epoch = 0
    if session.resume:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        first_epoch = int(checkpoint['epoch'])
        if checkpoint['model_config'] != model_config:
            raise ValueError('Model configuration changed on resume')
        restore_rng(checkpoint['rng'], generator)
        del checkpoint
        stop = session.checkpoint(checkpoint_path, first_epoch)
        if stop or first_epoch >= cfg['epochs']:
            session.finish(checkpoint_suffix='.pt')
            return
    torch.cuda.reset_peak_memory_stats()
    device = torch.device('cuda:0')
    for epoch in range(first_epoch, cfg['epochs']):
        session.write(state='training', epoch=epoch + 1, batch=0, batches_per_epoch=len(train_loader))
        model.train()
        total_loss = 0.
        epoch_started = time.perf_counter()
        warmup_iterations = min(cfg.get('warmup_iterations', 1000), max(1, len(train_loader) - 1))
        used_lr = optimizer.param_groups[0]['lr']
        for batch_index, (images, targets) in enumerate(train_loader, start=1):
            if epoch == 0:
                warmup = min(1., .001 + .999 * (batch_index - 1) / warmup_iterations)
                for group in optimizer.param_groups:
                    group['lr'] = cfg['lr0'] * warmup
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                parts = model(images, targets)
                loss = sum(parts.values())
            scalar_loss = float(loss.detach())
            if not math.isfinite(scalar_loss):
                raise RuntimeError(f'Non-finite loss: epoch {epoch + 1}, batch {batch_index}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += scalar_loss
            session.batch(batch_index, len(train_loader), train_loss=total_loss / batch_index)
            if batch_index % 100 == 0:
                print(f'Epoch {epoch + 1}/{cfg["epochs"]}, batch {batch_index}/{len(train_loader)}, loss={total_loss / batch_index:.5f}', flush=True)
        if epoch == 0:
            for group in optimizer.param_groups:
                group['lr'] = cfg['lr0']
        scheduler.step()
        session.write(state='native_validation')
        metrics = evaluate(model, val_loader, val_dataset.coco, device)
        record = {'epoch': epoch + 1, 'train_loss': total_loss / len(train_loader),
                  'learning_rate_start': used_lr, 'learning_rate_next': optimizer.param_groups[0]['lr'],
                  'elapsed_seconds': time.perf_counter() - epoch_started, **metrics}
        atomic_checkpoint(checkpoint_path, {
            'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
            'epoch': epoch + 1, 'model_config': model_config, 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'rng': rng_state(generator), 'metrics': metrics})
        with (run / 'results.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if session.checkpoint(checkpoint_path, epoch + 1):
            break
    session.finish(checkpoint_suffix='.pt', parameters=sum(p.numel() for p in model.parameters()),
                   peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 1048576,
                   torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    session = FormalRun(args.config, resume=args.resume, source_files=[Path(__file__),
                        Path(__file__).with_name('train_fasterrcnn_mobilenet.py'),
                        Path(__file__).with_name('formal_torch_state.py'),
                        source / 'src/models/fasterrcnn_mobilenet.py'])
    try:
        execute(session)
    except BaseException as exc:
        session.fail(exc)
        raise


if __name__ == '__main__':
    main()
