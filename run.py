"""
该脚本提供了检索增强模型的完整训练和测试流程
"""

import argparse
from argparse import BooleanOptionalAction
import os
import torch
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
        "ConcatRetrievalRA",
        "concatretrievalra",
        [
            dict(
                name="concat_scheme",
                kwargs=dict(
                    type=str,
                    default="in_context",
                    help="Concatenation scheme for ConcatRetrievalRA: ['in_context', 'standard_rag', 'history_align', 'no_future']",
                ),
            ),
            dict(
                name="concat_norm_mode",
                kwargs=dict(
                    type=str,
                    default="none",
                    help="Normalization on concatenated inputs for ConcatRetrievalRA: ['none', 'local_revin', 'global_revin']",
                ),
            ),
            dict(
                name="hidden_dim",
                kwargs=dict(
                    type=int,
                    default=128,
                    help="Hidden dimension for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="normalize_eps",
                kwargs=dict(
                    type=float,
                    default=1e-6,
                    help="Epsilon for normalization in ConcatRetrievalRA",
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
                    help="Difficulty gating mode for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="difficulty_results_dir",
                kwargs=dict(
                    type=str,
                    default=None,
                    help="Directory for difficulty results in ConcatRetrievalRA",
                ),
            ),
            dict(
                name="default_difficulty_value",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Default difficulty value for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="hard_gate_threshold",
                kwargs=dict(
                    type=float,
                    default=0.7,
                    help="Hard gate threshold for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="hard_gate_low_scale",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Hard gate low scale for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="hard_gate_high_scale",
                kwargs=dict(
                    type=float,
                    default=1.0,
                    help="Hard gate high scale for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="soft_gate_hidden_dim",
                kwargs=dict(
                    type=int,
                    default=16,
                    help="Soft gate hidden dimension for ConcatRetrievalRA",
                ),
            ),
            dict(
                name="difficulty_file_suffix",
                kwargs=dict(
                    type=str,
                    default="difficulty_normalized",
                    help="File suffix for difficulty results in ConcatRetrievalRA",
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

    # ConcatRA参数组
    register_group(
        "ConcatRA",
        "concatra",
        [
            dict(
                name="local_stat_tail_steps",
                kwargs=dict(
                    type=int,
                    default=0,
                    help="If >0, use only the last N steps of input for local mean/std calculation in ConcatRA; 0 means use all steps.",
                ),
            ),
        ],
    )

    register_group(
        "ConcatGateRA",
        "concatgatera",
        [
            dict(
                name="random_gate_prob",
                kwargs=dict(
                    type=float,
                    default=0.5,
                    help="Probability of injecting retrieved neighbors during training for ConcatGateRA",
                ),
            ),
        ],
    )

    register_group(
        "PosEmbRA",
        "posembra",
        [
            dict(
                name="norm_strategy",
                kwargs=dict(
                    type=str,
                    default="hist_norm_align",
                    choices=[
                        "hist_norm_align",
                        "hist_norm_concat",
                        "hist_raw_fut_match_hist",
                    ],
                    help="Normalization strategy for concatenated neighbor/history in PosEmbRA",
                ),
            ),
            dict(
                name="use_topk_mean",
                kwargs=dict(
                    type=int,
                    default=None,
                    help="Number of top neighbors averaged after retrieval (defaults to --topk when omitted)",
                ),
            ),
            dict(
                name="seg_embed_type",
                kwargs=dict(
                    type=str,
                    default="fixed",
                    choices=["fixed", "learnable", "none"],
                    help="Segment embedding type for PosEmbRA (fixed vs learnable)",
                ),
            ),
            dict(
                name="no_reference_ratio",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Probability of zeroing retrieved neighbor futures during training",
                ),
            ),
            dict(
                name="retrieval_type",
                kwargs=dict(
                    type=str,
                    default="full_sequence",
                    choices=["full_sequence", "tail_focus", "pacf"],
                    help="Retrieval embedding type for PosEmbRA",
                ),
            ),
            dict(
                name="retrieval_tail_length",
                kwargs=dict(
                    type=int,
                    default=32,
                    help="Tail length for 'tail_focus' retrieval embedding in PosEmbRA",
                ),
            )
        ],
    )

    register_group(
        "PatchMLP",
        "patchmlp",
        [
            dict(
                name="patch_len",
                kwargs=dict(
                    type=int,
                    nargs="+",
                    default=[48, 24, 12, 6],
                    help="Patch lengths list for hierarchical embedding (PatchMLP)",
                ),
            ),
            dict(
                name="decomp_kernel",
                kwargs=dict(
                    type=int,
                    default=13,
                    help="Kernel size for moving average decomposition (PatchMLP)",
                ),
            ),
            dict(
                name="use_revin",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Use RevIN normalization (models supporting it); --no-use_revin to disable",
                ),
            ),
            dict(
                name="revin_affine",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="RevIN affine scaling (if supported)",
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

    register_group(
        "CycleNet",
        "cyclenet",
        [
            dict(
                name="cycle",
                kwargs=dict(
                    type=int, default=168, help="Cycle length (period) for CycleNet"
                ),
            ),
            dict(
                name="model_type",
                kwargs=dict(
                    type=str,
                    default="mlp",
                    help="CycleNet internal regressor type: [linear|mlp]",
                ),
            ),
        ],
    )

    register_group(
        "BaselineNR",
        "baselinenr",
        [
            dict(
                name="norm_eps",
                kwargs=dict(
                    type=float, default=1e-6, help="Epsilon for normalization std clamp"
                ),
            ),
            dict(
                name="norm_per_channel",
                kwargs=dict(
                    type=int, default=1, help="1: per-channel zscore, 0: overall"
                ),
            ),
        ],
    )

    register_group(
        "PhaseFormerRA",
        "phaseformerra",
        [
            dict(
                name="phaseformer_ckpt",
                kwargs=dict(
                    type=str,
                    default="/home/niuyiming/RAFT/checkpoints/long_term_forecast_temp_PhaseFormer_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoint.pth",
                    help="Path to trained PhaseFormer checkpoint",
                ),
            ),
            dict(
                name="freeze_phaseformer",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Freeze PhaseFormer weights in PhaseFormerRA",
                ),
            ),
        ],
    )

    register_group(
        "SimpleRA compatibility",
        "simplera",
        [
            dict(
                name="simplelinear_ckpt",
                kwargs=dict(
                    type=str,
                    default="",
                    help="Path to a trained SimpleLinear checkpoint to initialize SimpleRA encoder/decoder",
                ),
            ),
        ],
    )

    register_group(
        "TimeRAF",
        "timeraf",
        [
            dict(
                name="grad_to_reranker",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="1: main loss updates reranker via alpha; 0: block",
                ),
            ),
            dict(
                name="rho",
                kwargs=dict(
                    type=float,
                    default=0.2,
                    help="Candidate augmentation probability for TimeRAF (0.0 disables)",
                ),
            ),
            dict(
                name="tau_m",
                kwargs=dict(
                    type=float,
                    default=1.0,
                    help="Teacher softmax temperature for TimeRAF rerank KL",
                ),
            ),
            dict(
                name="tau_s",
                kwargs=dict(
                    type=float,
                    default=1.0,
                    help="Reranker softmax temperature for TimeRAF scores",
                ),
            ),
            dict(
                name="lambda_rerank",
                kwargs=dict(
                    type=float,
                    default=0.5,
                    help="Weight of rerank KL auxiliary loss in TimeRAF",
                ),
            ),
            dict(
                name="share_towers",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Share twin-tower MLP weights in TimeRAF reranker (default: True)",
                ),
            ),
            dict(
                name="tower_dropout",
                kwargs=dict(
                    type=float,
                    default=0.0,
                    help="Dropout rate for TimeRAF reranker towers",
                ),
            ),
            dict(
                name="fusion_hidden",
                kwargs=dict(
                    type=int,
                    default=1024,
                    help="Hidden size of TimeRAF fusion MLP (set explicitly to avoid None)",
                ),
            ),
            dict(
                name="fusion_dropout",
                kwargs=dict(
                    type=float, default=0.0, help="Dropout rate for TimeRAF fusion MLP"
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

            # Additional PhaseFormer options required by models/PhaseFormer.py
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

            # New scheme flags (PCCB/LCAR/CC-FFN)
            dict(
                name="use_pccb",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable Parallel Cyclic-Conv Branch (PCCB) in routing layers",
                ),
            ),
            dict(
                name="use_lcar",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable Local-Context Aware Routing (LCAR)",
                ),
            ),
            dict(
                name="use_cc_ffn",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable Cyclic-Conv Feed-Forward Network (CC-FFN)",
                ),
            ),

            # Phase encoder / predictor options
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

            


        ],
    )

    register_group(
        "FutureFusionRA",
        "futurefusionra",
        [
            dict(
                name="alpha",
                kwargs=dict(
                    type=float,
                    default=0.5,
                    help="Fusion weight: neighbors vs backbone prediction",
                ),
            ),
            dict(
                name="gate_tau",
                kwargs=dict(
                    type=float,
                    default=1.0,
                    help="Temperature for gate supervision softmax over K",
                ),
            ),
            dict(
                name="gate_loss_weight",
                kwargs=dict(
                    type=float,
                    default=0.5,
                    help="Weight for gate supervision auxiliary loss",
                ),
            ),
            dict(
                name="gate_hidden_dim",
                kwargs=dict(type=int, default=128, help="Hidden size of gate MLP"),
            )
        ],
    )

    register_group(
        "Titans",
        "titans",
        [
            dict(
                name="titans_depth",
                kwargs=dict(
                    type=int,
                    default=3,
                    help="Number of stacked Titans blocks in the backbone",
                ),
            ),
            dict(
                name="titans_mem_chunk",
                kwargs=dict(
                    type=int,
                    default=16,
                    help="Chunk size used when NeuralMemory stores updates (smaller -> more chunks, more memory)",
                ),
            ),
            dict(
                name="titans_mem_heads",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Number of heads inside NeuralMemory (controls per-head weight copies)",
                ),
            ),
            dict(
                name="titans_mem_max_lr",
                kwargs=dict(
                    type=float,
                    default=1e-2,
                    help="Maximum adaptive learning rate for NeuralMemory updates",
                ),
            ),
            dict(
                name="titans_mem_per_param_lr",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable per-parameter LR modulation inside NeuralMemory; use --no-titans_mem_per_param_lr to disable",
                ),
            ),
            dict(
                name="titans_mem_use_momentum",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Enable momentum accumulator in NeuralMemory; use --no-titans_mem_use_momentum to disable",
                ),
            ),
            dict(
                name="titans_mem_momentum_order",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Momentum order used by NeuralMemory (1 = first-order)",
                ),
            ),
            dict(
                name="titans_mem_num_kv",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="How many key/value updates each token emits when writing to memory",
                ),
            ),
            dict(
                name="titans_mem_qkv_diff_views",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Allow NeuralMemory Q/K/V projections to receive different residual streams",
                ),
            ),
            dict(
                name="titans_mem_weight_residual",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Let memory weights inherit residuals from previous layers",
                ),
            ),
            dict(
                name="titans_mem_mlp_depth",
                kwargs=dict(
                    type=int,
                    default=2,
                    help="Depth of the internal NeuralMemory MLP",
                ),
            ),
            dict(
                name="titans_mem_mlp_expansion",
                kwargs=dict(
                    type=float,
                    default=4.0,
                    help="Expansion factor for the NeuralMemory MLP hidden dimension",
                ),
            ),
        ],
    )

    register_group(
        "Timba",
        "timba",
        [
            dict(
                name="timba_depth",
                kwargs=dict(
                    type=int,
                    default=4,
                    help="Number of stacked Timba blocks in the backbone",
                ),
            ),
            dict(
                name="timba_mem_chunk",
                kwargs=dict(
                    type=int,
                    default=16,
                    help="Chunk size used when NeuralMemory stores updates (smaller -> more chunks, more memory)",
                ),
            ),
            dict(
                name="timba_mem_heads",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Number of heads inside NeuralMemory (controls per-head weight copies)",
                ),
            ),
            dict(
                name="timba_mem_max_lr",
                kwargs=dict(
                    type=float,
                    default=1e-2,
                    help="Maximum adaptive learning rate for NeuralMemory updates",
                ),
            ),
            dict(
                name="timba_mem_per_param_lr",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Enable per-parameter LR modulation inside NeuralMemory; use --no-timba_mem_per_param_lr to disable",
                ),
            ),
            dict(
                name="timba_mem_use_momentum",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Enable momentum accumulator in NeuralMemory; use --no-timba_mem_use_momentum to disable",
                ),
            ),
            dict(
                name="timba_mem_momentum_order",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Momentum order used by NeuralMemory (1 = first-order)",
                ),
            ),
            dict(
                name="timba_mem_num_kv",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="How many key/value updates each token emits when writing to memory",
                ),
            ),
            dict(
                name="timba_mem_qkv_diff_views",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Allow NeuralMemory Q/K/V projections to receive different residual streams",
                ),
            ),
            dict(
                name="timba_mem_weight_residual",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=False,
                    help="Let memory weights inherit residuals from previous layers",
                ),
            ),
            dict(
                name="timba_mem_mlp_depth",
                kwargs=dict(
                    type=int,
                    default=2,
                    help="Depth of the internal NeuralMemory MLP",
                ),
            ),
            dict(
                name="timba_mem_mlp_expansion",
                kwargs=dict(
                    type=float,
                    default=4.0,
                    help="Expansion factor for the NeuralMemory MLP hidden dimension",
                ),
            ),
        ],
    )

    register_group(
        "xLSTMMixer hyperparameters",
        "xlstmmixer",
        [
            dict(
                name="xlstm_embedding_dim",
                kwargs=dict(
                    type=int,
                    default=256,
                    help="Embedding dimension for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="num_mem_tokens",
                kwargs=dict(
                    type=int,
                    default=0,
                    help="Number of memory tokens for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="num_tokens_per_variate",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Number of tokens per variate for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_dropout",
                kwargs=dict(
                    type=float,
                    default=0.1,
                    help="Dropout rate for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_conv1d_kernel_size",
                kwargs=dict(
                    type=int,
                    default=4,
                    help="Conv1D kernel size for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_num_heads",
                kwargs=dict(
                    type=int,
                    default=8,
                    help="Number of heads for xLSTM in xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_num_blocks",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Number of xLSTM blocks in xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_backcast",
                kwargs=dict(
                    action=BooleanOptionalAction,
                    default=True,
                    help="Use backcast in xLSTMMixer; --no-backcast to disable",
                ),
            ),
            dict(
                name="xlstm_packing",
                kwargs=dict(
                    type=int,
                    default=1,
                    help="Packing factor for xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_backbone",
                kwargs=dict(
                    type=str,
                    default="nlinear",
                    help="Backbone model for xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_decomposition_kernel",
                kwargs=dict(
                    type=int,
                    default=25,
                    help="Decomposition kernel size for xLSTMMixer",
                ),
            ),
            dict(
                name="xlstm_ablation_mode",
                kwargs=dict(
                    type=str,
                    default="full",
                    help="Ablation mode for xLSTMMixer",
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

    # --- Basic experiment config ---
    parser.add_argument(
        "--task_name",
        type=str,
        default="long_term_forecast",
        help="task name, we currently support only long_term_forecast, options:[long_term_forecast]",
    )
    parser.add_argument("--is_training", type=int, default=1, help="status")
    parser.add_argument(
        "--model_id",
        type=str,
        default=datetime.now().strftime("%H-%M-%S"),
        help="model id (default to current h-m-s)",
    )
    parser.add_argument("--model", type=str, default="RAFT", help="model name")
    parser.add_argument(
        "--use_dtw", type=bool, default=False, help="Use DTW for test set evaluation"
    )

    # --- Data paths and dataset config ---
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
        help="freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h",
    )
    parser.add_argument(
        "--log_root",
        type=str,
        default="./logs",
        help="root directory for experiment logs and checkpoints",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="",
        help="explicit experiment directory under which log.txt and checkpoints/ reside",
    )

    # --- Forecasting window config ---
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="start token length")
    parser.add_argument(
        "--pred_len", type=int, default=96, help="prediction sequence length"
    )
    parser.add_argument(
        "--seasonal_patterns", type=str, default="Monthly", help="subset for M4"
    )
    parser.add_argument(
        "--inverse", action="store_true", help="inverse output data", default=False
    )

    # --- Task-specific (imputation / anomaly) ---
    parser.add_argument("--mask_rate", type=float, default=0.25, help="mask ratio")
    parser.add_argument(
        "--anomaly_ratio", type=float, default=0.25, help="prior anomaly ratio (%)"
    )

    # --- Model architecture (not all models use all) ---
    parser.add_argument(
        "--expand", type=int, default=2, help="expansion factor for Mamba"
    )
    parser.add_argument(
        "--d_conv", type=int, default=4, help="conv kernel size for Mamba"
    )
    parser.add_argument("--num_kernels", type=int, default=6, help="for Inception")
    parser.add_argument("--channel_limit", type=int, default=-1, help="limit the number of channels to load, -1 for all")
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
    parser.add_argument("--dec_in", type=int, default=7, help="decoder input size")
    parser.add_argument("--c_out", type=int, default=7, help="output size")
    parser.add_argument("--d_model", type=int, default=16, help="dimension of model")
    parser.add_argument("--n_heads", type=int, default=2, help="num of heads")
    parser.add_argument("--e_layers", type=int, default=2, help="num of encoder layers")
    parser.add_argument("--d_layers", type=int, default=1, help="num of decoder layers")
    parser.add_argument("--d_ff", type=int, default=32, help="dimension of fcn")
    parser.add_argument("--factor", type=int, default=1, help="attn factor")
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
    parser.add_argument(
        "--embed",
        type=str,
        default="timeF",
        help="time features encoding, options:[timeF, fixed, learned]",
    )
    parser.add_argument("--activation", type=str, default="gelu", help="activation")
    parser.add_argument(
        "--use_norm",
        type=int,
        default=1,
        help="whether to use normalize; True 1 False 0",
    )
    parser.add_argument(
        "--output_attention",
        action="store_true",
        help="whether to output attention in ecoder",
    )
    parser.add_argument("--n_period", type=int, default=3, help="Number of Periods")

    # --- Retrieval backend options (shared by RAFT/PhaseFormerRA/TimeRAF etc.) ---
    parser.add_argument(
        "--topk", type=int, default=5, help="number of retrieved neighbors (K)"
    )
    parser.add_argument(
        "--retrieval_backend",
        type=str,
        default="default",
        help="retrieval backend: [default|faiss|mse|cosine|torch]",
    )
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
        "--faiss_index",
        type=str,
        default="ivf_flat",
        help="faiss index type: [flat|ivf_flat|ivf_pq]",
    )
    parser.add_argument(
        "--faiss_metric",
        type=str,
        default="l2",
        help="faiss metric: [l2|ip] (ip with normalized vectors equals cosine)",
    )
    parser.add_argument("--faiss_nlist", type=int, default=4096, help="faiss IVF nlist")
    parser.add_argument(
        "--faiss_nprobe", type=int, default=16, help="faiss IVF nprobe at query time"
    )
    parser.add_argument(
        "--faiss_pq_m", type=int, default=64, help="faiss PQ m (subquantizers)"
    )
    parser.add_argument(
        "--faiss_pq_bits", type=int, default=8, help="faiss PQ bits per code"
    )
    parser.add_argument(
        "--retrieval_cache_dir",
        type=str,
        default="./cache/retrieval",
        help="directory to store retrieval caches and indices",
    )

    # --- Candidate weighting options ---
    parser.add_argument(
        "--candidate_weight_tau",
        type=float,
        default=0.1,
        help="Temperature τ for candidate softmax weighting at model-level (e.g., RAFT)",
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
        "--patience", type=int, default=10, help="early stopping patience"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.001, help="optimizer learning rate"
    )
    parser.add_argument("--des", type=str, default="test", help="exp description")
    parser.add_argument("--loss", type=str, default="MSE", help="loss function")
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
        "--strict_physical_device",
        action=BooleanOptionalAction,
        default=False,
        help="verify selected physical GPU ordinal is valid; use --no-strict_physical_device to disable",
    )
    parser.add_argument(
        "--use_multi_gpu", action="store_true", help="use multiple gpus", default=False
    )
    parser.add_argument(
        "--devices", type=str, default="0,1,2,3", help="device ids of multile gpus"
    )

    # --- Data augmentation ---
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
    # --- CLI parser bootstrap ---
    parser = build_arg_parser()
    args = parser.parse_args()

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
            setting = "{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_{}".format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.des,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                ii,
            )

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
        setting = "{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_{}".format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.des,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            ii,
        )
        exp = Exp(args)

        print(">>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(setting))
        exp.test(setting, test=0)
        torch.cuda.empty_cache()
