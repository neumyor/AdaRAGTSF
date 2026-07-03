"""
YAML-driven entry point for the hard-sample retrieval-augmentation study.

The central comparison in this repository is a plain forecasting backbone versus
RetrievalAugmentedForecaster under the same dataset/window/channel/difficulty protocol.
This file owns configuration loading, device setup, and experiment dispatch; the
scientific logic lives in models/, retrieval_aug/, retrieval/, exp/, and tools/.
"""

import argparse
from argparse import BooleanOptionalAction
import os
import torch
import yaml
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np
from datetime import datetime


def _auto_pick_gpu(default: int = 0) -> int:
    """Heuristically pick the least loaded GPU using nvidia-smi; fallback to default."""
    try:
        import subprocess

        query = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .split("\n")
        )
        stats = []
        for line in query:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx, mem_used, mem_total, util = (
                int(parts[0]),
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
            )
            load = 0.7 * (mem_used / max(mem_total, 1.0)) + 0.3 * (util / 100.0)
            stats.append((load, idx))
        if not stats:
            return default
        stats.sort(key=lambda x: x[0])
        return stats[0][1]
    except Exception:
        return default


def _configure_device(args):
    """Resolve torch device based on CLI flags/environment and update args in-place."""
    if args.use_gpu and torch.cuda.is_available():
        if args.gpu is None:
            if getattr(args, "gpu_auto", False):
                args.gpu = _auto_pick_gpu(0)
            else:
                env_gpu = os.environ.get("GPU_ID")
                if env_gpu is not None and env_gpu.strip() != "":
                    try:
                        args.gpu = int(env_gpu)
                    except Exception:
                        raise SystemExit(f"Invalid GPU_ID env var: {env_gpu}")
                else:
                    raise SystemExit(
                        "--no-gpu_auto provided but no --gpu given (and GPU_ID env not set)"
                    )

        if getattr(args, "use_multi_gpu", False):
            primary = str(args.devices).split(",")[0]
            args.device = f"cuda:{primary}"
        else:
            args.device = f"cuda:{args.gpu}"
        print(f"CUDA available: True, selected device: {args.device}")
    else:
        args.device = "cpu"
        print("CUDA available: False or disabled, selected device: cpu")

    if args.use_gpu and getattr(args, "use_multi_gpu", False):
        args.devices = args.devices.replace(" ", "")
        device_ids = args.devices.split(",")
        args.device_ids = [int(id_) for id_ in device_ids]
        if args.gpu is None:
            args.gpu = args.device_ids[0]

    return args.device


def _set_global_seed(seed: int):
    """Seed python, numpy, and torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_setting(args, run_idx: int) -> str:
    """Build a compact experiment setting string from active core arguments."""
    return (
        f"{args.task_name}_{args.model_id}_{args.model}_{args.data}_{args.des}"
        f"_ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_{run_idx}"
    )


def _collect_parser_defaults(parser: argparse.ArgumentParser) -> dict:
    """Collect parser defaults keyed by argument destination."""
    defaults = {}
    for action in parser._actions:
        if not action.dest or action.dest == "help":
            continue
        defaults[action.dest] = action.default
    return defaults


def _collect_choice_constraints(parser: argparse.ArgumentParser) -> dict:
    """Collect argument choice constraints keyed by destination."""
    constraints = {}
    for action in parser._actions:
        if not action.dest or action.dest == "help":
            continue
        if action.choices is not None:
            constraints[action.dest] = set(action.choices)
    return constraints


def _flatten_yaml_config(raw_cfg: dict) -> dict:
    """Flatten hierarchical YAML config into run.py argument namespace fields."""
    if not isinstance(raw_cfg, dict):
        raise SystemExit("YAML root must be a mapping (dictionary).")

    flat_cfg = {}

    known_sections = [
        "experiment",
        "logging",
        "checkpoint",
        "data",
        "window",
        "training",
        "device",
        "retrieval",
        "augmentation",
    ]
    for sec in known_sections:
        sec_val = raw_cfg.get(sec)
        if sec_val is None:
            continue
        if not isinstance(sec_val, dict):
            raise SystemExit(f"Section '{sec}' must be a mapping.")
        flat_cfg.update(sec_val)

    model_cfg = raw_cfg.get("model")
    if model_cfg is not None:
        if isinstance(model_cfg, str):
            flat_cfg["model"] = model_cfg
        elif isinstance(model_cfg, dict):
            model_name = model_cfg.get("name")
            if model_name is not None:
                flat_cfg["model"] = model_name

            backbone_cfg = model_cfg.get("backbone")
            if backbone_cfg is not None:
                if not isinstance(backbone_cfg, dict):
                    raise SystemExit("Section 'model.backbone' must be a mapping.")
                backbone_name = (
                    backbone_cfg.get("model_class")
                    or backbone_cfg.get("name")
                    or backbone_cfg.get("class")
                )
                if backbone_name is not None:
                    flat_cfg["backbone_model_class"] = backbone_name
                backbone_params = backbone_cfg.get("params", {})
                if backbone_params is not None:
                    if not isinstance(backbone_params, dict):
                        raise SystemExit("Section 'model.backbone.params' must be a mapping.")
                    flat_cfg["backbone_init_params"] = backbone_params

            model_params = model_cfg.get("params", {})
            if model_params is not None:
                if not isinstance(model_params, dict):
                    raise SystemExit("Section 'model.params' must be a mapping.")
                flat_cfg.update(model_params)

            for nested_name in ("retrieval_aug", "fusion", "gate"):
                nested_cfg = model_cfg.get(nested_name)
                if nested_cfg is None:
                    continue
                if not isinstance(nested_cfg, dict):
                    raise SystemExit(f"Section 'model.{nested_name}' must be a mapping.")
                flat_cfg.update(nested_cfg)
        else:
            raise SystemExit("Section 'model' must be either a string or a mapping.")

    args_cfg = raw_cfg.get("args")
    if args_cfg is not None:
        if not isinstance(args_cfg, dict):
            raise SystemExit("Section 'args' must be a mapping.")
        flat_cfg.update(args_cfg)

    return flat_cfg


def _validate_yaml_fields(flat_cfg: dict, parser: argparse.ArgumentParser):
    """Validate YAML keys and constrained values against parser schema."""
    defaults = _collect_parser_defaults(parser)
    valid_keys = set(defaults.keys())
    unknown_keys = sorted(k for k in flat_cfg.keys() if k not in valid_keys)
    if unknown_keys:
        raise SystemExit(
            "Unknown config keys in YAML: "
            + ", ".join(unknown_keys)
            + "\nHint: use run.py argument destinations (e.g., 'seq_len', 'fusion_layout')."
        )

    choice_constraints = _collect_choice_constraints(parser)
    for key, choices in choice_constraints.items():
        if key in flat_cfg and flat_cfg[key] not in choices:
            raise SystemExit(
                f"Invalid value for '{key}': {flat_cfg[key]}. Allowed: {sorted(choices)}"
            )


def _load_args_from_yaml(config_path: str) -> argparse.Namespace:
    """Load experiment args from YAML and merge with parser defaults."""
    abs_config_path = os.path.abspath(os.path.expanduser(config_path))
    if not os.path.isfile(abs_config_path):
        raise SystemExit(f"Config file not found: {abs_config_path}")

    with open(abs_config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    parser_schema = build_arg_parser(add_help=False)
    defaults = _collect_parser_defaults(parser_schema)
    flat_cfg = _flatten_yaml_config(raw_cfg)
    _validate_yaml_fields(flat_cfg, parser_schema)

    merged = dict(defaults)
    merged.update(flat_cfg)

    if not merged.get("data"):
        raise SystemExit("Missing required config value: 'data' (e.g., in data.data)")

    args = argparse.Namespace(**merged)
    setattr(args, "config_path", abs_config_path)
    return args


# --- Model-specific option registration -------------------------------------------------------
def _add_model_specific_arguments(parser):
    """Attach model-specific CLI args and consistent prefixed aliases."""

    def register_group(title, prefix, specs):
        group = parser.add_argument_group(f"{title} options")
        for spec in specs:
            option_strings = [f"--{spec['name']}"]
            if prefix and not spec.get("skip_prefix", False):
                prefixed = f"{prefix}_{spec['name']}"
                if not spec["name"].startswith(f"{prefix}_"):
                    option_strings.append(f"--{prefixed}")
            kwargs = dict(spec["kwargs"])
            dest = spec.get("dest", spec["name"])
            if "dest" not in kwargs:
                kwargs["dest"] = dest
            group.add_argument(*option_strings, **kwargs)

    register_group(
        "RetrievalAugmentedForecaster",
        "retrievalaugmented",
        [
            dict(
                name="backbone_model_class",
                kwargs=dict(
                    type=str,
                    default="PhaseFormer",
                    choices=["PhaseFormer", "PatchTST", "SegRNN", "TSMixer"],
                    help="Backbone model class used by RetrievalAugmentedForecaster (e.g., PhaseFormer, PatchTST, SegRNN, TSMixer)",
                ),
            ),
            dict(
                name="backbone_init_params",
                kwargs=dict(
                    default=None,
                    help="Backbone-specific init params dict (set from YAML model.backbone.params)",
                ),
            ),
            dict(
                name="retrieval_aug_method",
                kwargs=dict(
                    type=str,
                    default="context_concat",
                    choices=["context_concat"],
                    help="Retrieval augmentation method.",
                ),
            ),
            dict(
                name="fusion_layout",
                kwargs=dict(
                    type=str,
                    default="in_context",
                    help="Context-concat fusion layout: ['in_context', 'standard_rag', 'history_align', 'no_future']",
                ),
            ),
            dict(
                name="concat_scheme",
                kwargs=dict(
                    type=str,
                    default=None,
                    help="Deprecated alias for fusion_layout.",
                ),
            ),
            dict(
                name="concat_norm_mode",
                kwargs=dict(
                    type=str,
                    default="none",
                    help="Normalization on concatenated inputs for RetrievalAugmentedForecaster: ['none', 'local_revin', 'global_revin']",
                ),
            ),
            dict(
                name="hidden_dim",
                kwargs=dict(
                    type=int,
                    default=128,
                    help="Hidden dimension for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="normalize_eps",
                kwargs=dict(
                    type=float,
                    default=1e-6,
                    help="Epsilon for normalization in RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="embedding_model",
                kwargs=dict(
                    default=None,
                    help="Embedding model config dict forwarded to CausalRetrievalBuilder/embedding_model_factory",
                ),
            ),
            dict(
                name="retrieval_backend",
                kwargs=dict(
                    type=str,
                    default="faiss",
                    help="Vector retrieval backend used by the causal retrieval builder",
                ),
            ),
            dict(
                name="retrieval_backend_params",
                kwargs=dict(
                    default=None,
                    help="Backend-specific vector index params dict; causal timestamp filtering is enabled by default for faiss",
                ),
            ),
            dict(
                name="use_nearby_emphasis",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    help="Use NearbyEmphasisModel for retrieval encoding; --no-use_nearby_emphasis switches to IdentityModel",
                ),
            ),
            dict(
                name="nearby_last_values",
                kwargs=dict(
                    type=int,
                    default=32,
                    help="Tail length emphasized by NearbyEmphasisModel when enabled",
                ),
            ),
            dict(
                name="difficulty_mode",
                kwargs=dict(
                    type=str,
                    default="original",
                    choices=["original", "difficulty-hard-gate", "difficulty-soft-gate"],
                    help="Difficulty gating mode for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="difficulty_results_dir",
                kwargs=dict(
                    type=str,
                    default=None,
                    help="Directory for difficulty results in RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="default_difficulty_value",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Default difficulty value for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="hard_gate_threshold",
                kwargs=dict(
                    type=float,
                    default=0.7,
                    help="Hard gate threshold for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="hard_gate_low_scale",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Hard gate low scale for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="hard_gate_high_scale",
                kwargs=dict(
                    type=float,
                    default=1.0,
                    help="Hard gate high scale for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="soft_gate_hidden_dim",
                kwargs=dict(
                    type=int,
                    default=16,
                    help="Soft gate hidden dimension for RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="difficulty_file_suffix",
                kwargs=dict(
                    type=str,
                    default="difficulty_normalized",
                    help="File suffix for difficulty results in RetrievalAugmentedForecaster",
                ),
            ),
            dict(
                name="difficulty_dataset_label",
                kwargs=dict(
                    type=str,
                    default=None,
                    help="Optional dataset label to disambiguate difficulty result filenames",
                ),
            ),
        ],
    )

    register_group(
        "PatchTST",
        "patchtst",
        [
            dict(
                name="patch_len",
                kwargs=dict(
                    type=int,
                    default=16,
                    help="Patch length used by PatchTST patch embedding",
                ),
            ),
            dict(
                name="stride",
                kwargs=dict(
                    type=int,
                    default=8,
                    help="Patch stride used by PatchTST patch embedding",
                ),
            ),
            dict(
                name="n_heads",
                kwargs=dict(
                    type=int,
                    default=8,
                    help="Attention heads used by PatchTST encoder",
                ),
            ),
            dict(
                name="d_ff",
                kwargs=dict(
                    type=int,
                    default=256,
                    help="Feed-forward hidden size used by PatchTST encoder",
                ),
            ),
            dict(
                name="factor",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Attention factor used by PatchTST FullAttention",
                ),
            ),
            dict(
                name="activation",
                kwargs=dict(
                    type=str,
                    default="gelu",
                    choices=["relu", "gelu"],
                    help="Activation used by PatchTST encoder FFN",
                ),
            ),
        ],
    )

    register_group(
        "SegRNN",
        "segrnn",
        [
            dict(
                name="d_model",
                kwargs=dict(
                    type=int,
                    default=64,
                    help="Hidden dimension used by SegRNN backbone",
                ),
            ),
            dict(
                name="dropout",
                kwargs=dict(
                    type=float,
                    default=0.1,
                    help="Dropout used by SegRNN backbone",
                ),
            ),
            dict(
                name="seg_len",
                kwargs=dict(
                    type=int,
                    default=24,
                    help="Segment length used by SegRNN backbone",
                ),
            ),
        ],
    )

    register_group(
        "TSMixer",
        "tsmixer",
        [
            dict(
                name="tsmixer_d_model",
                dest="d_model",
                skip_prefix=True,
                kwargs=dict(
                    type=int,
                    default=64,
                    help="Hidden dimension used by TSMixer backbone",
                ),
            ),
            dict(
                name="tsmixer_dropout",
                dest="dropout",
                skip_prefix=True,
                kwargs=dict(
                    type=float,
                    default=0.1,
                    help="Dropout used by TSMixer backbone",
                ),
            ),
            dict(
                name="tsmixer_e_layers",
                dest="e_layers",
                skip_prefix=True,
                kwargs=dict(
                    type=int,
                    default=2,
                    help="Number of mixer blocks (layers) used by TSMixer backbone",
                ),
            ),
        ],
    )

    register_group(
        "PhaseFormer",
        "phaseformer",
        [
            dict(
                name="latent_dim",
                kwargs=dict(
                    type=int, default=128, help="PhaseFormer latent dimension D"
                ),
            ),
            dict(
                name="phase_layers",
                kwargs=dict(
                    type=int, default=1, help="Number of cross-phase routing layers"
                ),
            ),
            dict(
                name="phase_encoder_hidden",
                kwargs=dict(
                    type=int, default=16, help="Hidden size of phase encoder MLP"
                ),
            ),
            dict(
                name="predictor_hidden",
                kwargs=dict(
                    type=int, default=32, help="Hidden size of phase predictor MLP"
                ),
            ),
            dict(
                name="phase_num_routers",
                kwargs=dict(
                    type=int,
                    default=4,
                    help="Number of routers used in routing attention",
                ),
            ),
            dict(
                name="phase_attn_heads",
                kwargs=dict(
                    type=int,
                    default=4,
                    help="Number of attention heads in routing attention",
                ),
            ),
            dict(
                name="period_len",
                kwargs=dict(
                    type=int,
                    default=24,
                    help="Base period length (hours) for PhaseFormer",
                ),
            ),
            dict(
                name="phase_attn_dropout",
                kwargs=dict(
                    type=float,
                    default=0.1,
                    help="Dropout for phase routing attention",
                ),
            ),
            dict(
                name="phase_attn_use_relpos",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Use relative positional encoding in phase attention",
                ),
            ),
            dict(
                name="phase_attn_window",
                kwargs=dict(
                    type=int,
                    default=None,
                    help="Window size for phase attention (None = global)",
                ),
            ),
            dict(
                name="phase_attention_dim",
                kwargs=dict(
                    type=int,
                    default=None,
                    help="Internal attention dimensionality for phase attention (optional)",
                ),
            ),
            dict(
                name="phase_use_pos_embed",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Enable learnable positional embeddings for phases",
                ),
            ),
            dict(
                name="phase_pos_dropout",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Dropout applied to phase positional embeddings",
                ),
            ),
            dict(
                name="phase_encoder_use_mlp",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Use MLP projection in PhaseEmbedding",
                ),
            ),
            dict(
                name="phase_encoder_dropout",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Dropout inside PhaseEmbedding when using MLP",
                ),
            ),
            dict(
                name="predictor_use_mlp",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Use MLP decoder in PhasePredictor",
                ),
            ),
            dict(
                name="predictor_dropout",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Dropout inside PhasePredictor when using MLP",
                ),
            ),
            dict(
                name="use_revin",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Use RevIN normalization in PhaseFormer",
                ),
            ),
            dict(
                name="revin_affine",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable affine terms for RevIN",
                ),
            ),
            dict(
                name="revin_eps",
                kwargs=dict(
                    type=float,
                    default=1e-5,
                    help="RevIN epsilon for numerical stability",
                ),
            ),
        ],
    )

    return parser


def build_arg_parser(add_help=True):
    """Construct the canonical CLI parser so other scripts can reuse it."""
    parser = argparse.ArgumentParser(
        description="Retrieval-Augmented Forecasting of Time-series",
        add_help=add_help,
    )

    # --- Runtime / experiment loop ---
    parser.add_argument(
        "--task_name",
        type=str,
        default="long_term_forecast",
        choices=["long_term_forecast"],
        help="task name",
    )
    parser.add_argument("--is_training", type=int, default=1, help="status")
    parser.add_argument(
        "--model_id",
        type=str,
        default=datetime.now().strftime("%H-%M-%S"),
        help="model id (default to current h-m-s)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="PhaseFormer",
        choices=[
            "PhaseFormer",
            "PatchTST",
            "SegRNN",
            "TSMixer",
            "RetrievalAugmentedForecaster",
        ],
        help="model name",
    )
    parser.add_argument(
        "--use_dtw", type=bool, default=False, help="Use DTW for test set evaluation"
    )

    # --- Data provider required ---
    parser.add_argument(
        "--data", type=str, required=True, default="ETTh1", help="dataset type"
    )
    parser.add_argument(
        "--root_path",
        type=str,
        default="./data/ETT/",
        help="root path of the data file",
    )
    parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate",
    )
    parser.add_argument(
        "--target", type=str, default="OT", help="target feature in S or MS task"
    )
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="freq for time features encoding",
    )
    parser.add_argument(
        "--embed",
        type=str,
        default="timeF",
        help="time encoding mode consumed by data_provider",
    )
    parser.add_argument("--channel_limit", type=int, default=-1, help="limit loaded channels; -1 means all")
    parser.add_argument(
        "--log_root",
        type=str,
        default="./outputs/runs",
        help="root directory for experiment logs and checkpoints",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="",
        help="explicit experiment directory under which log.txt and checkpoints/ reside",
    )

    # --- Forecasting window ---
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="start token length")
    parser.add_argument(
        "--pred_len", type=int, default=96, help="prediction sequence length"
    )
    parser.add_argument(
        "--inverse", action="store_true", help="inverse output data", default=False
    )

    # --- Shared model IO dimensions ---
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")

    # --- Retrieval shared knobs used by RetrievalAugmentedForecaster ---
    parser.add_argument(
        "--normalize_embeddings",
        type=bool,
        default=False,
        help="whether retrieval on normalized vectors",
    )
    parser.add_argument(
        "--kb_stride",
        type=int,
        default=4,
        help="Stride for downsampling train corpus used for retrieval",
    )
    parser.add_argument(
        "--max_encode_batch",
        type=int,
        default=2048,
        help="Max batch size per encode pass to limit peak memory",
    )
    parser.add_argument(
        "--retrieval_query_batch_size",
        type=int,
        default=32,
        help="Batch size for retrieval neighbor precomputation queries",
    )
    parser.add_argument(
        "--precompute_engine",
        type=str,
        default="auto",
        choices=["auto", "backend", "tensor_exact"],
        help="Retrieval precompute engine. auto uses tensor_exact for flat L2 multi-channel retrieval.",
    )
    parser.add_argument(
        "--tensor_exact_channel_batch_size",
        type=int,
        default=16,
        help="Channel chunk size for tensor_exact retrieval precomputation",
    )
    parser.add_argument(
        "--retrieval_cache_dir",
        type=str,
        default="./cache/retrieval",
        help="directory to store retrieval caches and indices",
    )
    parser.add_argument(
        "--retrieval_cache_payload",
        type=str,
        default="minimal",
        choices=["minimal", "analysis"],
        help="Retrieval cache payload: minimal for training, analysis for neighbor inspection/full split tensors",
    )

    # --- Optimization / training loop ---
    parser.add_argument(
        "--num_workers", type=int, default=10, help="data loader num workers"
    )
    parser.add_argument("--itr", type=int, default=1, help="experiments times")
    parser.add_argument("--train_epochs", type=int, default=10, help="train epochs")
    parser.add_argument(
        "--batch_size", type=int, default=32, help="batch size of train input data"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.001, help="optimizer learning rate"
    )
    parser.add_argument("--des", type=str, default="test", help="exp description")
    parser.add_argument("--loss", type=str, default="MSE", help="loss function")
    parser.add_argument(
        "--loss_weighting_mode",
        type=str,
        default="none",
        choices=["none", "linear", "threshold"],
        help="Difficulty-aware training loss weighting mode",
    )
    parser.add_argument(
        "--loss_weight_alpha",
        type=float,
        default=0.0,
        help="Alpha for linear weighting: weight = 1 + alpha * difficulty",
    )
    parser.add_argument(
        "--loss_weight_threshold",
        type=float,
        default=0.5,
        help="Difficulty threshold for threshold weighting",
    )
    parser.add_argument(
        "--loss_weight_high",
        type=float,
        default=1.5,
        help="High weight when difficulty >= threshold (threshold mode)",
    )
    parser.add_argument(
        "--loss_weight_low",
        type=float,
        default=1.0,
        help="Low weight when difficulty < threshold (threshold mode)",
    )
    parser.add_argument(
        "--loss_weight_warmup_epochs",
        type=int,
        default=0,
        help="Disable difficulty-aware loss weighting for first N epochs (0 to disable)",
    )
    parser.add_argument(
        "--lradj", type=str, default="none", help="adjust learning rate"
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="use automatic mixed precision training",
        default=False,
    )
    parser.add_argument(
        "--eval_checkpoint",
        type=str,
        default="",
        help="Path to checkpoint for evaluation-only runs (requires --is_training 0)",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default="",
        help="Checkpoint path used to initialize model weights before training/evaluation",
    )

    # --- GPU / device selection ---
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="gpu id to use; overrides auto if provided",
    )
    parser.add_argument(
        "--gpu_auto",
        action=BooleanOptionalAction,
        default=True,
        help="auto-pick least busy GPU; use --no-gpu_auto to disable",
    )
    parser.add_argument(
        "--use_multi_gpu", action="store_true", help="use multiple gpus", default=False
    )
    parser.add_argument(
        "--devices", type=str, default="0,1,2,3", help="device ids of multile gpus"
    )

    # --- Data augmentation (used by data_provider via utils.augmentation) ---
    parser.add_argument(
        "--augmentation_ratio", type=int, default=0, help="How many times to augment"
    )
    parser.add_argument("--seed", type=int, default=0, help="Randomization seed")
    parser.add_argument(
        "--jitter",
        default=False,
        action="store_true",
        help="Jitter preset augmentation",
    )
    parser.add_argument(
        "--scaling",
        default=False,
        action="store_true",
        help="Scaling preset augmentation",
    )
    parser.add_argument(
        "--permutation",
        default=False,
        action="store_true",
        help="Equal Length Permutation preset augmentation",
    )
    parser.add_argument(
        "--randompermutation",
        default=False,
        action="store_true",
        help="Random Length Permutation preset augmentation",
    )
    parser.add_argument(
        "--magwarp",
        default=False,
        action="store_true",
        help="Magnitude warp preset augmentation",
    )
    parser.add_argument(
        "--timewarp",
        default=False,
        action="store_true",
        help="Time warp preset augmentation",
    )
    parser.add_argument(
        "--windowslice",
        default=False,
        action="store_true",
        help="Window slice preset augmentation",
    )
    parser.add_argument(
        "--windowwarp",
        default=False,
        action="store_true",
        help="Window warp preset augmentation",
    )
    parser.add_argument(
        "--rotation",
        default=False,
        action="store_true",
        help="Rotation preset augmentation",
    )
    parser.add_argument(
        "--spawner",
        default=False,
        action="store_true",
        help="SPAWNER preset augmentation",
    )
    parser.add_argument(
        "--dtwwarp",
        default=False,
        action="store_true",
        help="DTW warp preset augmentation",
    )
    parser.add_argument(
        "--shapedtwwarp",
        default=False,
        action="store_true",
        help="Shape DTW warp preset augmentation",
    )
    parser.add_argument(
        "--wdba",
        default=False,
        action="store_true",
        help="Weighted DBA preset augmentation",
    )
    parser.add_argument(
        "--discdtw",
        default=False,
        action="store_true",
        help="Discrimitive DTW warp preset augmentation",
    )
    parser.add_argument(
        "--discsdtw",
        default=False,
        action="store_true",
        help="Discrimitive shapeDTW warp preset augmentation",
    )
    parser.add_argument("--extra_tag", type=str, default="", help="Anything extra")

    # --- Model-specific options ---
    _add_model_specific_arguments(parser)

    return parser


if __name__ == "__main__":
    # --- YAML config bootstrap ---
    bootstrap = argparse.ArgumentParser(
        description="Run forecasting experiment from YAML config"
    )
    bootstrap.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    bootstrap_args = bootstrap.parse_args()
    args = _load_args_from_yaml(bootstrap_args.config)

    # --- Seed all RNGs for reproducibility ---
    _set_global_seed(args.seed)

    _configure_device(args)

    print("Args in experiment:")
    print_args(args)

    if args.task_name == "long_term_forecast":
        Exp = Exp_Long_Term_Forecast
    else:
        # --- Only long-term forecasting is supported ---
        assert 0

    if args.is_training:
        for ii in range(args.itr):
            # --- Configure experiment run ---
            exp = Exp(args)
            setting = _build_setting(args, ii)

            print(
                ">>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>".format(setting)
            )
            exp.train(setting)

            print(
                ">>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(setting)
            )
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ckpt_path = getattr(args, "eval_checkpoint", "").strip()
        if not ckpt_path:
            raise SystemExit(
                "--is_training 0 requires --eval_checkpoint pointing to a checkpoint file"
            )
        ckpt_path = os.path.abspath(os.path.expanduser(ckpt_path))
        if not os.path.isfile(ckpt_path):
            raise SystemExit(f"Checkpoint file not found: {ckpt_path}")

        # --- Derive log_dir from checkpoint location when omitted ---
        if not args.log_dir:
            candidate_dir = os.path.dirname(ckpt_path)
            if os.path.basename(candidate_dir) == "checkpoints":
                candidate_dir = os.path.dirname(candidate_dir)
            args.log_dir = candidate_dir

        args.eval_checkpoint = ckpt_path

        ii = 0
        setting = _build_setting(args, ii)
        exp = Exp(args)

        print(">>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(setting))
        exp.test(setting, test=0)
        torch.cuda.empty_cache()
