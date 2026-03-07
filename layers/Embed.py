import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Patch embedding used by PatchTST.

    Input:  x with shape (B, C, L)
    Output: (B*C, patch_num, d_model), n_vars
    """

    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int, dropout: float = 0.0):
        super().__init__()
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.padding_patch_layer = nn.ReplicationPad1d((0, int(padding)))
        self.value_embedding = nn.Linear(self.patch_len, int(d_model), bias=False)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x):
        # x: (B, C, L)
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: (B, C, patch_num, patch_len)
        batch_size, n_vars, patch_num, _ = x.shape
        x = x.reshape(batch_size * n_vars, patch_num, self.patch_len)
        x = self.value_embedding(x)
        x = self.dropout(x)
        return x, n_vars
