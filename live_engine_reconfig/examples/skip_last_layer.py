# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`apply()`-style patch that drops the last decoder layer; must fail correctness."""

import torch


def _decoder_layers(model: torch.nn.Module):
    # The language model's decoder stack: the largest ModuleList named "layers"
    # whose parent has vLLM's start_layer/end_layer bookkeeping.
    best = None
    for _, mod in model.named_modules():
        layers = getattr(mod, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or not hasattr(mod, "end_layer"):
            continue
        if best is None or len(layers) > len(best[1]):
            best = (mod, layers)
    assert best is not None, "no decoder layer stack found"
    return best


def apply(model):
    parent, layers = _decoder_layers(model)
    layer = layers[parent.end_layer - 1]

    def passthrough(*args, hidden_states=None, residual=None, **kwargs):
        if hidden_states is None:
            hidden_states, residual = args[-2], args[-1]
        return hidden_states, residual

    layer.forward = passthrough

    def undo():
        layer.__dict__.pop("forward", None)

    return undo
