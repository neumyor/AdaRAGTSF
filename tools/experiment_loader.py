"""High-level helpers for rebuilding models from experiment folders.

This module centralizes the boilerplate for locating checkpoints inside a
logged experiment directory, recreating the CLI arguments that were stored
alongside the checkpoint, and instantiating the correct model class with
those arguments.  The functions here mirror the logic that
`Exp_Long_Term_Forecast` relies on, but they can be reused in scripts or
notebooks without having to bootstrap the full experiment stack.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from exp.exp_basic import MODEL_REGISTRY

# Mirror the registry that Exp_Basic exposes so downstream utilities share
# the exact same source of truth when picking a model implementation.
DEFAULT_MODEL_REGISTRY = MODEL_REGISTRY


@dataclass
class ExperimentLoadResult:
    """Container for everything needed after reconstructing a model."""

    exp_dir: str
    checkpoint_path: str
    args: SimpleNamespace
    model: nn.Module
    checkpoint_payload: Dict[str, Any]


def resolve_experiment_and_checkpoint(
    exp_dir_or_ckpt: str,
    ckpt_filename: str = "checkpoint.pth",
) -> tuple[str, str]:
    """Resolve the experiment directory and checkpoint path.

    Args:
        exp_dir_or_ckpt: Either the experiment directory (e.g. the folder
            inside `outputs/`) or a direct path to the checkpoint file.
        ckpt_filename: Name of the checkpoint file to look for when only the
            directory is provided.

    Returns:
        A tuple ``(experiment_dir, checkpoint_path)`` where both entries are
        absolute paths on disk.

    Raises:
        FileNotFoundError: If neither the directory nor the checkpoint file
        can be located.
    """

    candidate = os.path.abspath(os.path.expanduser(exp_dir_or_ckpt))
    if os.path.isfile(candidate):
        exp_dir = os.path.dirname(candidate)
        return exp_dir, candidate

    if not os.path.isdir(candidate):
        raise FileNotFoundError(f"Experiment directory does not exist: {candidate}")

    exp_dir = candidate
    checkpoints_dir = os.path.join(exp_dir, "checkpoints")
    candidates = [
        os.path.join(checkpoints_dir, ckpt_filename),
        os.path.join(exp_dir, ckpt_filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return exp_dir, path

    raise FileNotFoundError(
        f"Unable to locate '{ckpt_filename}' under '{exp_dir}'. Checked: {candidates}"
    )


def load_checkpoint_payload(
    ckpt_path: str,
    map_location: Optional[str | torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load the serialized checkpoint dictionary from disk.

    Args:
        ckpt_path: Absolute path to the checkpoint file.
        map_location: Torch map location used for loading.

    Returns:
        The raw object stored with ``torch.save`` (typically a dictionary
        containing ``state_dict``, ``model_name``, and ``init_args``).
    """

    return torch.load(ckpt_path, map_location=map_location)


def build_args_namespace(
    checkpoint_payload: Mapping[str, Any],
    overrides: Optional[Mapping[str, Any]] = None,
) -> SimpleNamespace:
    """Recreate the CLI arguments namespace from checkpoint metadata.

    Args:
        checkpoint_payload: Object returned by :func:`load_checkpoint_payload`.
        overrides: Optional mapping with argument overrides that should be
            applied on top of the saved values (e.g., changing ``device``).

    Returns:
        ``SimpleNamespace`` mirroring the original CLI ``args`` structure.
    """

    init_args = dict(checkpoint_payload.get("init_args", {}))
    if overrides:
        init_args.update(overrides)

    if checkpoint_payload.get("model_name"):
        init_args.setdefault("model", checkpoint_payload["model_name"])

    return SimpleNamespace(**init_args)


def get_model_class(
    model_name: str,
    registry: Optional[Mapping[str, Any]] = None,
):
    """Fetch the model module registered under ``model_name``.

    Args:
        model_name: Key referencing the desired model implementation.
        registry: Optional custom registry mapping model names to modules. If
            omitted, :data:`DEFAULT_MODEL_REGISTRY` is used.

    Returns:
        The module (not an instantiated ``nn.Module``) that exposes a
        ``Model`` class matching the saved experiment.

    Raises:
        KeyError: If the ``model_name`` is not present in the registry.
    """

    registry = registry or DEFAULT_MODEL_REGISTRY
    if model_name not in registry:
        raise KeyError(
            f"Unknown model '{model_name}'. Available options: {sorted(registry.keys())}"
        )
    return registry[model_name]


def instantiate_model(
    model_name: str,
    args: SimpleNamespace,
    registry: Optional[Mapping[str, Any]] = None,
    device: Optional[str | torch.device] = None,
    wrap_data_parallel: bool = False,
    device_ids: Optional[Sequence[int]] = None,
) -> nn.Module:
    """Instantiate a model and optionally wrap it with ``nn.DataParallel``.

    Args:
        model_name: Name of the model to instantiate.
        args: Arguments namespace reconstructed from checkpoint metadata.
        registry: Optional custom registry for resolving model implementations.
        device: Device the model should be moved to after construction.
        wrap_data_parallel: When True, wrap the model inside ``nn.DataParallel``.
        device_ids: Optional device ids passed to ``nn.DataParallel``.

    Returns:
        A ready-to-use ``nn.Module`` with parameters moved to the requested
        device.
    """

    model_module = get_model_class(model_name, registry)
    model = model_module.Model(args).float()

    if wrap_data_parallel:
        model = nn.DataParallel(model, device_ids=device_ids)

    if device is not None:
        model = model.to(device)

    return model


def load_model_from_experiment(
    exp_dir_or_ckpt: str,
    *,
    ckpt_filename: str = "checkpoint.pth",
    map_location: Optional[str | torch.device] = "cpu",
    overrides: Optional[Mapping[str, Any]] = None,
    device: Optional[str | torch.device] = None,
    wrap_data_parallel: bool = False,
    device_ids: Optional[Sequence[int]] = None,
    strict: bool = True,
    registry: Optional[Mapping[str, Any]] = None,
) -> ExperimentLoadResult:
    """High-level helper that rebuilds a model from an experiment directory.

    This combines checkpoint discovery, metadata reconstruction, model
    instantiation, and weight loading into a single call so that higher-level
    scripts only need to supply a path like
    ``outputs/.../long_term_forecast_xxx``.

    Args:
        exp_dir_or_ckpt: Experiment directory or checkpoint path.
        ckpt_filename: Filename to search for when only a directory is given.
        map_location: Torch map location used during checkpoint loading.
        overrides: Optional ``dict`` providing argument overrides.
        device: Device string or ``torch.device`` to move the model to.
        wrap_data_parallel: When True, wrap the model with ``nn.DataParallel``.
        device_ids: Optional device ids for ``nn.DataParallel``.
        strict: Passed directly to ``load_state_dict``.
        registry: Optional custom registry overriding the default mapping.

    Returns:
        :class:`ExperimentLoadResult` bundling the reconstructed model, the
        resolved arguments, and raw checkpoint payload.
    """

    exp_dir, ckpt_path = resolve_experiment_and_checkpoint(exp_dir_or_ckpt, ckpt_filename)
    checkpoint_payload = load_checkpoint_payload(ckpt_path, map_location=map_location)
    args = build_args_namespace(checkpoint_payload, overrides)
    model_name = checkpoint_payload.get("model_name") or getattr(args, "model", None)
    if not model_name:
        raise KeyError("Checkpoint does not include 'model_name' and args namespace is missing 'model'.")

    model = instantiate_model(
        model_name=model_name,
        args=args,
        registry=registry,
        device=device,
        wrap_data_parallel=wrap_data_parallel,
        device_ids=device_ids,
    )

    state_dict = (
        checkpoint_payload.get("state_dict")
        if isinstance(checkpoint_payload, Mapping)
        else None
    )
    if state_dict is None:
        state_dict = checkpoint_payload

    model.load_state_dict(state_dict, strict=strict)

    return ExperimentLoadResult(
        exp_dir=exp_dir,
        checkpoint_path=ckpt_path,
        args=args,
        model=model,
        checkpoint_payload=checkpoint_payload,
    )
