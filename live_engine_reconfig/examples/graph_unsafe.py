# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host sync inside forward, which breaks CUDA graph capture.

The engine must restore the stock forward and keep serving.
"""

import torch


def forward(self, *args, **kwargs):
    positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
    if isinstance(positions, torch.Tensor) and positions.max().item() < 0:
        raise AssertionError
    return type(self).forward(self, *args, **kwargs)
