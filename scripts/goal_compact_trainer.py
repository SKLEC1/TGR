"""Goal-only trainer: semantic0-16 initialization in the final nc=1 model.

The inherited detector loss, assignment, dual heads and optimizer are unchanged.
No previous cassava-trained checkpoint is used for initialization.
"""
from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

from formal_common import atomic_json, now, sha256
from goal_compact_transfer import semantic_prefix_transfer


class GoalCompactTrainer(DetectionTrainer):
    initial_weights = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.args.resume:
            # A genuine interrupted run resumes its optimizer/weights normally.
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if weights is not None:
            raise ValueError('Fresh compact training must not inherit a trained or blind-loaded detector')
        model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
        head = model.model[-1]
        if (len(model.model) != 24 or list(head.f) != [19, 22] or head.nc != 1
                or head.stride.tolist() != [4., 8.] or not head.end2end or head.nl != 2
                or any(getattr(head, name, None) is None for name in ('cv2', 'cv3', 'one2one_cv2', 'one2one_cv3'))):
            raise ValueError('Expected unfused nc=1 compact P2/P3 dual-branch training graph')
        if self.args.seed != 42 or torch.initial_seed() != 42:
            raise ValueError('This local single-seed run requires final model construction underseed42')
        source_path = Path(self.initial_weights)
        source_model = YOLO(str(source_path)).model.float()
        source, target = source_model.state_dict(), model.state_dict()
        transfer = semantic_prefix_transfer(source, target)
        untouched = {key: value.clone() for key, value in target.items() if key not in transfer}
        loaded = model.load_state_dict(transfer, strict=False)
        after = model.state_dict()
        if loaded.unexpected_keys or any(not torch.equal(after[key], value) for key, value in transfer.items()):
            raise ValueError('Actual shared-prefix transfer did not take effect')
        if any(not torch.equal(after[key], value) for key, value in untouched.items()):
            raise ValueError('New path/head tensors changed during restricted transfer')
        report = {'state': 'verified', 'created_at': now(), 'configured_seed': self.args.seed,
                  'torch_initial_seed': torch.initial_seed(), 'actual_model_nc': head.nc,
                  'actual_strides': head.stride.tolist(), 'policy': 'semantic_prefix_0_16',
                  'source_weights': str(source_path), 'source_sha256': sha256(source_path),
                  'transferred_module_indices': list(range(17)), 'new_module_indices': list(range(17, 24)),
                  'transferred_tensor_entries': len(transfer),
                  'transferred_tensor_elements_including_buffers': sum(v.numel() for v in transfer.values()),
                  'total_tensor_elements_including_buffers': sum(v.numel() for v in after.values()),
                  'training_parameters': sum(p.numel() for p in model.parameters()),
                  'detect_state_entries_transferred': sum(key.startswith('model.23.') for key in transfer),
                  'new_path_and_head_unchanged_by_transfer': True,
                  'dual_training_branches': True, 'cassava_parent_checkpoint_used': False,
                  'training_from_deployment_fused_object': False,
                  'trainer_source_sha256': sha256(Path(__file__)),
                  'transfer_source_sha256': sha256(Path(__file__).with_name('goal_compact_transfer.py'))}
        atomic_json(self.save_dir / 'actual-initialization.json', report)
        print(f"Goal compact initialization verified:0-16 only,{len(transfer)}tensors; new Detect untouched", flush=True)
        return model

    def optimizer_step(self):
        if not getattr(self, '_goal_gradient_verified', False):
            model = unwrap_model(self.model)
            head = model.model[-1]
            probes = {'backbone': model.model[0].conv.weight,
                      'one2many_box': head.cv2[0][0].conv.weight,
                      'one2one_box': head.one2one_cv2[0][0].conv.weight}
            rows = {}
            for role, parameter in probes.items():
                gradient = parameter.grad
                finite = gradient is not None and bool(torch.isfinite(gradient).all())
                rows[role] = {'present': gradient is not None, 'finite': finite,
                              'scaled_gradient_norm': float(gradient.float().norm()) if finite else None}
            finite_loss = bool(torch.isfinite(self.loss).all())
            passed = finite_loss and all(row['finite'] and row['scaled_gradient_norm'] > 0 for row in rows.values())
            self._goal_gradient_attempts = getattr(self, '_goal_gradient_attempts', 0) + 1
            if passed or self._goal_gradient_attempts in (1, 16):
                atomic_json(self.save_dir / 'initial-gradient-path.json', {
                    'state': 'verified' if passed else 'not_yet_confirmed', 'created_at': now(),
                    'optimizer_step_observation': self._goal_gradient_attempts, 'epoch': int(self.epoch) + 1,
                    'loss_finite': finite_loss, 'observed_scaled_gradients': rows,
                    'optimizer_and_scaler_unchanged': True,
                    'note': 'Normal training-start observation, not a separate smoke-training experiment.'})
            self._goal_gradient_verified = passed
        super().optimizer_step()


def compact_trainer(initial_weights):
    GoalCompactTrainer.initial_weights = Path(initial_weights)
    return GoalCompactTrainer
