from __future__ import annotations

import torch
import torch.nn as nn


class Model(nn.Module):
    """Lightweight backbone for ConcatRetrievalRA chain smoke tests."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len = int(getattr(configs, "pred_len"))

    def forward(self, x, *args, **kwargs):
        # x: (B, L_concat, C) -> return (B, pred_len, C)
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input, got {x.shape}")
        return x[:, -self.pred_len :, :]
