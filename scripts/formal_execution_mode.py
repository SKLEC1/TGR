"""Explicit inference policy and observed probes; importing this is CPU-only.

Probes observe Conv2d/Linear input and weight dtypes during real forwards.
They are deliberately scoped outside latency measurements, not a claim of an
operator-complete trace or bitwise reproducibility across native backends.
"""
from __future__ import annotations

import os
from collections import Counter


POLICY_ID = 'formal-fp32-no-tf32-cudnn-benchmark-v1'
POLICY = {
    'default_dtype': 'torch.float32', 'float32_matmul_precision': 'highest',
    'matmul_tf32': False, 'cudnn_tf32': False, 'cudnn_benchmark': True,
    'cudnn_deterministic': False, 'deterministic_algorithms': False,
    'cuda_autocast': False, 'torch_threads': 4, 'torch_interop_threads': 1,
    'opencv_threads': 1,
}


def runtime_snapshot(torch, cv2) -> dict:
    return {
        'policy_id': POLICY_ID,
        'default_dtype': str(torch.get_default_dtype()),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
        'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
        'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
        'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
        'deterministic_algorithms': bool(torch.are_deterministic_algorithms_enabled()),
        # The no-argument API queries CUDA autocast in both pinned Torch versions.
        'cuda_autocast': bool(torch.is_autocast_enabled()),
        'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'opencv_threads': cv2.getNumThreads(),
        'cuda_initialized': torch.cuda.is_initialized(),
        'environment_overrides': {
            name: os.environ.get(name) for name in
            ('NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')},
    }


def require_common_flags(snapshot: dict) -> None:
    if snapshot.get('policy_id') != POLICY_ID:
        raise ValueError('Unknown effective execution policy')
    for key, expected in POLICY.items():
        if snapshot.get(key) != expected:
            raise ValueError(f'Effective execution mismatch: {key}={snapshot.get(key)!r}, expected {expected!r}')
    for name, value in snapshot['environment_overrides'].items():
        if value not in (None, '0'):
            raise ValueError(f'Conflicting or unreviewed TF32 environment override: {name}={value!r}')


def configure_common_mode(torch, cv2) -> dict:
    """Call once, in a fresh dedicated process before detector construction."""
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(POLICY['torch_threads'])
    torch.set_num_interop_threads(POLICY['torch_interop_threads'])
    cv2.setNumThreads(POLICY['opencv_threads'])
    observed = runtime_snapshot(torch, cv2)
    require_common_flags(observed)
    return observed


def require_probe_record(record: dict, *, expected_device: str = 'cuda') -> None:
    """CPU fixture tests opt into cpu; all production callers require CUDA."""
    require_common_flags(record['effective'])
    if expected_device == 'cuda' and record['effective'].get('cuda_initialized') is not True:
        raise ValueError('CUDA device evidence was recorded without initialized CUDA')
    if record['model_training']:
        raise ValueError('Deployed detector is still in training mode')
    if record['floating_parameter_dtypes'] != ['torch.float32']:
        raise ValueError('Deployed floating parameters are not exclusively FP32')
    if not record['parameter_devices'] or any(
            device.split(':')[0] != expected_device for device in record['parameter_devices']):
        raise ValueError('Unexpected deployed parameter device')
    traces = record['forward_observations']
    if not traces or sum(row['calls'] for row in traces if row['module'] == 'Conv2d') <= 0:
        raise ValueError('No actual convolution input was observed')
    for row in traces:
        if row['calls'] <= 0 or row['input_dtype'] != 'torch.float32' or row['weight_dtype'] != 'torch.float32':
            raise ValueError('Observed forward input/weight is not FP32')
        if row['cuda_autocast'] or any(row[key].split(':')[0] != expected_device
                                      for key in ('input_device', 'weight_device')):
            raise ValueError('Observed forward autocast/device mismatch')


class ForwardPrecisionProbe:
    """Observe actual native forwards despite fusion replacing model children."""
    def __init__(self, torch, cv2):
        self.torch, self.cv2 = torch, cv2
        self.observations = Counter()
        self.handle = None

    def _observe(self, module, inputs):
        torch = self.torch
        if not isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            return
        if not inputs or not torch.is_tensor(inputs[0]):
            return
        tensor, weight = inputs[0], module.weight
        self.observations[(type(module).__name__, str(tensor.dtype), str(tensor.device),
                           str(weight.dtype), str(weight.device),
                           bool(torch.is_autocast_enabled()))] += 1

    def __enter__(self):
        if self.handle is not None:
            raise RuntimeError('Precision probe is already active')
        self.observations.clear()
        self.handle = self.torch.nn.modules.module.register_module_forward_pre_hook(self._observe)
        return self

    def __exit__(self, *exception):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def capture(self, detector, phase: str) -> dict:
        if self.handle is not None:
            raise RuntimeError('Close probe hooks before recording its completed evidence')
        native = detector.model
        parameters = list(native.parameters())
        record = {
            'phase': phase, 'effective': runtime_snapshot(self.torch, self.cv2),
            'model_training': bool(native.training),
            'parameters': sum(p.numel() for p in parameters),
            'floating_parameter_dtypes': sorted({str(p.dtype) for p in parameters if p.is_floating_point()}),
            'parameter_devices': sorted({str(p.device) for p in parameters}),
            'floating_buffer_dtypes': sorted({str(b.dtype) for b in native.buffers() if b.is_floating_point()}),
            'forward_observations': [
                dict(zip(('module', 'input_dtype', 'input_device', 'weight_dtype',
                          'weight_device', 'cuda_autocast'), key), calls=count)
                for key, count in sorted(self.observations.items())],
            'scope': 'observed Conv2d/Linear forwards, deployed parameters and effective switches; not an operator-complete trace',
        }
        return record
