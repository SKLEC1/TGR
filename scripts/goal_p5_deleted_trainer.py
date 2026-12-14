"""One P5-path structural control, initialized from an untrained compact reference.

This reproduces the existing construction/COCO transfer procedure, then maps
shared tensors exactly from that reference. Historical random initial tensors
were not archived, so historical bitwise identity is not claimed.
"""
from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer

from formal_common import atomic_json, now, sha256
from goal_compact_trainer import GoalCompactTrainer
from goal_compact_transfer import semantic_prefix_transfer

POLICY = 'compact_reference_semantic_p5_deletion'
OLD_TO_NEW = {**{i: i for i in range(7)}, **{i: i - 6 for i in range(13, 24)}}
SLICED_KEY = 'model.13.cv1.conv.weight'


def check_graph(model, reference=False):
    head = model.model[-1]
    expected_count, expected_inputs = (24, [19, 22]) if reference else (18, [13, 16])
    if (len(model.model) != expected_count or list(head.f) != expected_inputs
            or head.nc != 1 or head.stride.tolist() != [4., 8.]
            or not head.end2end or head.nl != 2 or head.reg_max != 1
            or any(getattr(head, name, None) is None
                   for name in ('cv2', 'cv3', 'one2one_cv2', 'one2one_cv3'))):
        raise ValueError('Unexpected compact dual-branch graph')
    if not reference:
        for index, inputs in ((7, -1), (9, [-1, 4]), (12, [-1, 2]), (15, [-1, 10])):
            if model.model[index].f != inputs:
                raise ValueError(f'Incorrect reconnected input at node {index}')


def map_shared_reference(reference, target, pretrained_keys):
    check_graph(reference, reference=True)
    check_graph(target)
    # Original concat is [upsampled P5, P4 skip]; keep the SECOND channel block.
    concat = reference.model[12]
    if concat.f != [-1, 6] or concat.d != 1 or reference.model[11].f != -1:
        raise ValueError('Unexpected original P5/P4 concat provenance/order')
    p5_channels = reference.model[10].cv2.conv.out_channels
    p4_channels = reference.model[6].cv2.conv.out_channels
    original_projection = reference.model[13].cv1.conv
    new_projection = target.model[7].cv1.conv
    if (original_projection.in_channels != p5_channels + p4_channels
            or new_projection.in_channels != p4_channels):
        raise ValueError('Input projection is inconsistent with retained P4 channels')
    source, destination = reference.state_dict(), target.state_dict()
    mapped, cocokeys, randomkeys, sliced = {}, [], [], []
    for old_key, value in source.items():
        parts = old_key.split('.')
        if len(parts) < 3 or parts[0] != 'model' or not parts[1].isdigit():
            raise ValueError(f'Unexpected reference state key {old_key}')
        old_index = int(parts[1])
        if old_index not in OLD_TO_NEW:
            continue
        new_key = '.'.join(['model', str(OLD_TO_NEW[old_index]), *parts[2:]])
        if new_key not in destination:
            raise ValueError(f'No same-role target tensor for {old_key}')
        if old_key == SLICED_KEY:
            value = value[:, p5_channels:p5_channels + p4_channels].contiguous()
            sliced.append({'source': old_key, 'target': new_key,
                           'retained_input_columns_start': p5_channels,
                           'retained_input_columns_end_exclusive': p5_channels + p4_channels})
        if value.shape != destination[new_key].shape:
            raise ValueError(f'Unexpected shape change {old_key} -> {new_key}')
        mapped[new_key] = value
        (cocokeys if old_key in pretrained_keys else randomkeys).append(new_key)
    if set(mapped) != set(destination) or len(sliced) != 1:
        raise ValueError('Every target state tensor must have one verified semantic source')
    target.load_state_dict(mapped, strict=True)
    after = target.state_dict()
    if any(not torch.equal(after[k], value) for k, value in mapped.items()):
        raise ValueError('Shared reference transfer did not take effect exactly')
    trainable = dict(target.named_parameters())
    return {
        'module_mapping_old_to_new': OLD_TO_NEW,
        'removed_original_nodes': list(range(7, 13)),
        'sliced_projection': sliced[0],
        'all_target_tensor_entries': len(mapped),
        'coco_derived_target_tensor_entries': len(cocokeys),
        'random_reference_target_tensor_entries': len(randomkeys),
        'coco_derived_trainable_elements': sum(trainable[k].numel() for k in cocokeys if k in trainable),
        'random_reference_trainable_elements': sum(trainable[k].numel() for k in randomkeys if k in trainable),
        'training_parameters': sum(p.numel() for p in target.parameters()),
        'reference_training_parameters': sum(p.numel() for p in reference.parameters()),
        'all_shared_tensors_exactly_match_current_reference': True,
        'retains_p4_context': True,
    }


def initialize_from_reference(reference_factory, target_factory, source_path):
    if torch.initial_seed() != 42:
        raise ValueError('Reference construction requires the agreed seed42')
    reference = reference_factory()
    check_graph(reference, reference=True)
    source_path = Path(source_path)
    pretrained = YOLO(str(source_path)).model.float().state_dict()
    transferred = semantic_prefix_transfer(pretrained, reference.state_dict())
    reference.load_state_dict(transferred, strict=False)
    # Creating the extra target must not consume random draws of the training path.
    rng_before_target = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        target = target_factory()
    if not torch.equal(rng_before_target, torch.get_rng_state()):
        raise ValueError('Target construction changed the reference RNG continuation')
    report = map_shared_reference(reference, target, set(transferred))
    report.update(
        state='verified', created_at=now(), policy=POLICY,
        configured_seed=42, torch_initial_seed=torch.initial_seed(),
        source_weights=str(source_path), source_sha256=sha256(source_path),
        reference_coco_transferred_original_modules=list(range(17)),
        target_construction_rng_restored=True,
        historical_initial_state_bitwise_verified=False,
        historical_initial_state_note='Reproduced construction/transfer procedure; historical random initial tensors were not archived.',
        actual_model_nc=1, actual_strides=[4., 8.], dual_training_branches=True,
        cassava_parent_checkpoint_used=False, training_from_deployment_fused_object=False,
        trainer_source_sha256=sha256(Path(__file__)),
        reference_trainer_source_sha256=sha256(Path(__file__).with_name('goal_compact_trainer.py')),
        transfer_source_sha256=sha256(Path(__file__).with_name('goal_compact_transfer.py')))
    return target, reference, report


class GoalP5DeletedTrainer(GoalCompactTrainer):
    reference_architecture = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.args.resume:
            return DetectionTrainer.get_model(self, cfg=cfg, weights=weights, verbose=verbose)
        if weights is not None or self.args.seed != 42:
            raise ValueError('Fresh P5-deletion control requires official COCO initialization and seed42')
        build = lambda architecture: DetectionTrainer.get_model(
            self, cfg=architecture, weights=None, verbose=verbose)
        model, reference, report = initialize_from_reference(
            lambda: build(str(self.reference_architecture)), lambda: build(cfg), self.initial_weights)
        report.update(reference_architecture=str(self.reference_architecture),
                      reference_architecture_sha256=sha256(Path(self.reference_architecture)))
        atomic_json(self.save_dir / 'actual-initialization.json', report)
        del reference
        print(f"P5 deletion initialization verified: {report['training_parameters']} parameters; P4 retained", flush=True)
        return model


def p5_deleted_trainer(initial_weights, reference_architecture):
    GoalP5DeletedTrainer.initial_weights = Path(initial_weights)
    GoalP5DeletedTrainer.reference_architecture = Path(reference_architecture)
    return GoalP5DeletedTrainer
