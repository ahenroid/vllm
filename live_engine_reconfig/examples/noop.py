# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calls the model class's own forward; should score ~1.00x on any model."""


def forward(self, *args, **kwargs):
    return type(self).forward(self, *args, **kwargs)
