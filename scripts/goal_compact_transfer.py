"""Whitelist same-role pretrained layers; never load by coincidental head index."""
from __future__ import annotations


def semantic_prefix_transfer(source, target):
    def approved(key):
        parts = key.split('.')
        return len(parts) > 2 and parts[0] == 'model' and parts[1].isdigit() and 0 <= int(parts[1]) <= 16
    expected = {key for key in target if approved(key)}
    selected = {key: source[key] for key in expected if key in source and source[key].shape == target[key].shape}
    if not expected or set(selected) != expected:
        raise ValueError('Every tensor in the semantically shared0-16 prefix must match')
    return selected
