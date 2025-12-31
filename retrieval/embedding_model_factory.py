"""Factory utilities for retrieval embedding models with explicit hidden dims."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import torch


class _BaseEmbedding(torch.nn.Module):
    """Base class that exposes a hidden_dim attribute."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)


class FullSequenceEmbedding(_BaseEmbedding):
    """Return the input sequence unchanged."""

    def __init__(self, seq_len: int) -> None:
        super().__init__(hidden_dim=seq_len)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float32)


class TailFocusEmbedding(_BaseEmbedding):
    """Preserve only the last ``keep_steps`` timesteps and zero the rest."""

    def __init__(self, seq_len: int, keep_steps: int) -> None:
        if keep_steps <= 0:
            raise ValueError("keep_steps must be positive for TailFocusEmbedding")
        super().__init__(hidden_dim=seq_len)
        self.keep_steps = int(keep_steps)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        keep = min(self.keep_steps, x.shape[-1])
        zeros = torch.zeros_like(x)
        zeros[:, :, -keep:] = x[:, :, -keep:]
        return zeros.to(torch.float32)


class StepSubsetEmbedding(_BaseEmbedding):
    """Select specific timestep indices along the sequence dimension."""

    def __init__(self, seq_len: int, indices: Sequence[int]) -> None:
        if not indices:
            raise ValueError("indices must be a non-empty sequence for StepSubsetEmbedding")
        clean_indices = [int(idx) for idx in indices]
        if any(idx < 0 or idx >= seq_len for idx in clean_indices):
            raise IndexError(f"indices must fall within [0, {seq_len - 1}]")
        super().__init__(hidden_dim=len(clean_indices))
        self.register_buffer('indices', torch.as_tensor(clean_indices, dtype=torch.long))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        gathered = torch.index_select(x, dim=2, index=self.indices)
        return gathered.to(torch.float32)


def build_embedding_model(config: Dict[str, Any], seq_len: int) -> torch.nn.Module:
    """Instantiate an embedding model based on ``config`` and base sequence length."""

    model_type = str(config.get('type', 'full_sequence')).lower()
    if model_type == 'full_sequence':
        return FullSequenceEmbedding(seq_len=seq_len)

    if model_type == 'tail_focus':
        keep_steps = int(config.get('keep_steps', 32))
        return TailFocusEmbedding(seq_len=seq_len, keep_steps=keep_steps)

    if model_type == 'step_subset':
        indices = config.get('indices')
        if isinstance(indices, str):
            indices = [int(tok) for tok in indices.split(',') if tok.strip()]
        if not isinstance(indices, Iterable):
            raise ValueError("step_subset requires 'indices' as an iterable of ints")
        return StepSubsetEmbedding(seq_len=seq_len, indices=indices)

    raise ValueError(f"Unsupported embedding model type: {model_type}")
