"""Helpers for rebuilding dataloaders and the causal retrieval builder."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Tuple

import torch

from data_provider.data_factory import data_provider
from retrieval.causal_retrieval_builder import CausalRetrievalBuilder

__all__ = [
    'ArgsNamespace',
    'namespace_from_dict',
    'build_dataloader_from_args',
    'build_retrieval_builder',
]


class ArgsNamespace(SimpleNamespace):
    """Simple argparse-like namespace that accepts arbitrary keyword args."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)


REQUIRED_DATA_KEYS = {
    'data', 'root_path', 'data_path', 'seq_len', 'label_len', 'pred_len',
    'features', 'target', 'freq', 'batch_size', 'num_workers'
}


def namespace_from_dict(config: Dict[str, Any]) -> ArgsNamespace:
    """Convert a plain dict into ArgsNamespace ensuring required keys exist."""
    missing = sorted(REQUIRED_DATA_KEYS - config.keys())
    if missing:
        raise ValueError(f'Missing required dataset args: {missing}')
    return ArgsNamespace(**config)


def build_dataloader_from_args(args_dict: Dict[str, Any], split: str = 'test') -> Tuple[Any, Any]:
    """Rebuild dataset & dataloader using the project-wide data_provider factory."""
    args = namespace_from_dict(args_dict)
    return data_provider(args, split)


def build_retrieval_builder(
    builder_config: Dict[str, Any],
    model: torch.nn.Module,
) -> CausalRetrievalBuilder:
    """Instantiate the canonical causal retrieval builder."""
    return CausalRetrievalBuilder(builder_config, model=model)


def ensure_built(builder: CausalRetrievalBuilder, datasets: Tuple[Any, Any, Any]) -> None:
    """Ensure the builder has processed the provided train/val/test datasets."""
    train_data, val_data, test_data = datasets
    builder.build_if_needed(train_data, val_data, test_data)
