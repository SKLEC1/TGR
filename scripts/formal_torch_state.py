"""Safe serializable RNG state for our own epoch-boundary checkpoints."""
from __future__ import annotations

import random

import numpy as np
import torch


def rng_state(generator=None):
    numpy_state = np.random.get_state()
    result = {'python': random.getstate(), 'numpy_name': numpy_state[0],
              'numpy_keys': numpy_state[1].astype(np.int64).tolist(),
              'numpy_position': numpy_state[2], 'numpy_has_gauss': numpy_state[3],
              'numpy_cached_gaussian': numpy_state[4], 'torch': torch.get_rng_state(),
              'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    if generator is not None:
        result['loader_generator'] = generator.get_state()
    return result


def restore_rng(state, generator=None):
    random.setstate(state['python'])
    np.random.set_state((state['numpy_name'], np.asarray(state['numpy_keys'], dtype=np.uint32),
                         state['numpy_position'], state['numpy_has_gauss'], state['numpy_cached_gaussian']))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
    if generator is not None and 'loader_generator' in state:
        generator.set_state(state['loader_generator'].cpu())
