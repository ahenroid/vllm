# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-bounds Triton store, which causes an illegal memory access.

This kills the CUDA context; the supervisor must restart the engine and report
the job as crashed.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _oob_store(ptr):
    tl.store(ptr + (1 << 40), 1.0)


def forward(self, *args, **kwargs):
    out = type(self).forward(self, *args, **kwargs)
    target = out if isinstance(out, torch.Tensor) else next(iter(out.tensors.values()))
    _oob_store[(1,)](target)
    return out
