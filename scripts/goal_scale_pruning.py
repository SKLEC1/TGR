"""Inference-only physical prefix pruning of a trained YOLO26n-P2 graph.

This is a diagnostic of existing weights, not a new training architecture or
novelty claim. The source checkpoint is never modified or re-saved.
"""
from __future__ import annotations


def graph_record(model):
    return {
        'modules': [{'index': m.i, 'from': m.f, 'type': type(m).__name__,
                     'parameters': sum(p.numel() for p in m.parameters())}
                    for m in model.model],
        'save': list(model.save),
        'strides': model.stride.tolist(),
        'parameters': sum(p.numel() for p in model.parameters()),
    }


def prune_p2_prefix(model, torch, keep_levels=1):
    """Remove unused PAN/head modules before joint decode/top-k, in memory only."""
    if keep_levels not in (1, 2, 3):
        raise ValueError('Select one, two or three outputs from the Full P2 model')
    layers = list(model.model)
    head = layers[-1]
    if (len(layers) != 30 or head.i != 29 or list(head.f) != [19, 22, 25, 28]
            or head.nl != 4 or head.nc != 1 or not head.end2end
            or head.stride.tolist() != [4., 8., 16., 32.]):
        raise ValueError('Not the expected trained single-class YOLO26-P2 graph')
    cut = head.f[keep_levels - 1]
    return _prune_checked_prefix(model, torch, keep_levels, cut)


def prune_n_p3(model, torch):
    """Single nearest control: trained YOLO26n, deepest context kept, P3 only."""
    layers = list(model.model)
    head = layers[-1]
    if (len(layers) != 24 or head.i != 23 or list(head.f) != [16, 19, 22]
            or head.nl != 3 or head.nc != 1 or not head.end2end
            or head.stride.tolist() != [8., 16., 32.]):
        raise ValueError('Not the expected trained single-class YOLO26 graph')
    return _prune_checked_prefix(model, torch, 1, 16)


def _prune_checked_prefix(model, torch, keep_levels, cut):
    layers = list(model.model)
    head = layers[-1]
    original_head_index = head.i
    before = graph_record(model)
    # Existing modules are retained verbatim. There are no random new weights,
    # zeroed context features, or output-size-based feature-level guesses.
    for name in ('cv2', 'cv3', 'one2one_cv2', 'one2one_cv3'):
        branches = getattr(head, name)
        if branches is not None:
            setattr(head, name, torch.nn.ModuleList(list(branches)[:keep_levels]))
    head.nl = keep_levels
    head.f = list(head.f[:keep_levels])
    head.i = cut + 1
    head.stride = head.stride[:keep_levels].clone()
    head.shape = None
    head.anchors = torch.empty(0, device=head.stride.device)
    head.strides = torch.empty(0, device=head.stride.device)
    model.model = torch.nn.Sequential(*(layers[:cut + 1] + [head]))
    model.save = sorted({i for i in model.save if i <= cut} | set(head.f))
    model.stride = head.stride
    # model.yaml remains the parent provenance, NOT a claim that it describes
    # a newly trainable graph. This diagnosis serializes the actual graph below.
    model.eval()
    return {'parent': before, 'pruned': graph_record(model),
            'retained_source_layers': list(range(cut + 1)) + [original_head_index],
            'retained_prediction_strides': head.stride.tolist(),
            'removed_source_layers': list(range(cut + 1, original_head_index)),
            'inference_only': True, 'source_weights_modified': False,
            'additional_training_seconds': 0,
            'parent_training_cost_must_be_included': True}
