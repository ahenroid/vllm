# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replaces vLLM's fused RMSNorm kernels with unfused PyTorch ops.

Numerically close to stock but launches several extra kernels per norm, so it
should pass the gate and score below 1.00x.
"""

import torch

from vllm.model_executor.layers.layernorm import RMSNorm


def _unfused(self, x, residual=None):
    if residual is not None:
        x = x + residual
        residual = x
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    out = (xf * torch.rsqrt(var + self.variance_epsilon)).to(x.dtype) * self.weight
    return out if residual is None else (out, residual)


def apply(model):
    patched = [m for m in model.modules() if isinstance(m, RMSNorm)]
    for m in patched:
        m.forward = _unfused.__get__(m)

    def undo():
        for m in patched:
            m.__dict__.pop("forward", None)

    return undo
