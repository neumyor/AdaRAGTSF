"""
RetrievalAugmentedForecaster composes a forecasting backbone with a retrieval
context and a fusion strategy.

The current production method is context concatenation:

- retrieve neighbor history/future windows from the training corpus
- construct a longer input sequence from neighbor/current segments
- pass the sequence into a configurable backbone

Normalization modes:
    - none:     disable extra normalization (legacy behavior)
    - local_revin: RevIN per sample/per channel for all concatenated segments
    - global_revin: neighbor segments use corpus-level stats, current segment uses sample stats; outputs revert via sample stats

Fusion layouts (select via configs.fusion_layout):
    - in_context / icl:        [H_neigh, F_neigh, H_curr] (default Few-shot style)
    - standard_rag / rag:      [H_curr, H_neigh, F_neigh]
    - history_align:           [H_neigh, H_curr, F_neigh]
    - no_future / ablated:     [H_neigh, H_curr]
"""

from __future__ import annotations

import os
import importlib
from typing import Any, Dict, List, Optional, Tuple, Union
from easydict import EasyDict

import numpy as np
import torch
import torch.nn as nn
import logging

from retrieval.causal_retrieval_builder import CausalRetrievalBuilder

logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())


class Model(nn.Module):
    _SCHEME_SEGMENTS = {
        "in_context": ("nbr_hist", "nbr_fut", "cur_hist"),
        "standard_rag": ("cur_hist", "nbr_hist", "nbr_fut"),
        "history_align": ("nbr_hist", "cur_hist", "nbr_fut"),
        "no_future": ("nbr_hist", "cur_hist"),
    }

    _SCHEME_ALIASES = {
        "icl": "in_context",
        "scheme_a": "in_context",
        "in-context": "in_context",
        "rag": "standard_rag",
        "scheme_b": "standard_rag",
        "history_alignment": "history_align",
        "scheme_c": "history_align",
        "ablated": "no_future",
        "no_future": "no_future",
        "scheme_d": "no_future",
    }

    _BACKBONE_REGISTRY = {
        "PhaseFormer": ("models.PhaseFormer", "Model"),
        "PatchTST": ("models.PatchTST", "Model"),
        "SegRNN": ("models.SegRNN", "Model"),
        "TSMixer": ("models.TSMixer", "Model"),
    }

    @classmethod
    def _resolve_backbone_model_class(cls, model_name: str):
        """Resolve backbone model class by name with a small registry + dynamic fallback."""
        if not model_name or not str(model_name).strip():
            raise ValueError("backbone_model_class must be a non-empty string")

        canonical_name = str(model_name).strip()
        if canonical_name in cls._BACKBONE_REGISTRY:
            module_name, symbol_name = cls._BACKBONE_REGISTRY[canonical_name]
        else:
            module_name, symbol_name = f"models.{canonical_name}", "Model"

        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            known = ", ".join(sorted(cls._BACKBONE_REGISTRY.keys()))
            raise ImportError(
                f"Failed to import backbone module '{module_name}' for backbone_model_class={canonical_name}. "
                f"Known registered backbones: [{known}]"
            ) from exc

        if not hasattr(module, symbol_name):
            raise AttributeError(
                f"Backbone module '{module_name}' does not expose symbol '{symbol_name}'"
            )

        return getattr(module, symbol_name)

    def _validate_backbone_init_params(self, merged_cfg: EasyDict) -> None:
        """Validate essential backbone params after merge for clearer early errors."""
        if self.backbone_model_class == "PatchTST":
            required = [
                "d_model",
                "dropout",
                "factor",
                "n_heads",
                "d_ff",
                "activation",
                "e_layers",
                "enc_in",
                "pred_len",
                "task_name",
            ]
            missing = [k for k in required if not hasattr(merged_cfg, k)]
            if missing:
                raise ValueError(
                    "PatchTST backbone requires params in model.backbone.params (or global args): "
                    + ", ".join(missing)
                )
        elif self.backbone_model_class == "SegRNN":
            required = [
                "d_model",
                "dropout",
                "seg_len",
                "enc_in",
                "pred_len",
                "task_name",
            ]
            missing = [k for k in required if not hasattr(merged_cfg, k)]
            if missing:
                raise ValueError(
                    "SegRNN backbone requires params in model.backbone.params (or global args): "
                    + ", ".join(missing)
                )
        elif self.backbone_model_class == "TSMixer":
            required = [
                "e_layers",
                "d_model",
                "dropout",
                "enc_in",
                "pred_len",
                "task_name",
            ]
            missing = [k for k in required if not hasattr(merged_cfg, k)]
            if missing:
                raise ValueError(
                    "TSMixer backbone requires params in model.backbone.params (or global args): "
                    + ", ".join(missing)
                )

    def _init_core_settings(self, configs) -> None:
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = int(getattr(configs, "seq_len"))
        self.pred_len = int(getattr(configs, "pred_len"))
        self.channels = int(getattr(configs, "enc_in"))
        self.hidden_dim = int(getattr(configs, "hidden_dim", 128))
        self.topk = 1
        self.kb_stride = int(getattr(configs, "kb_stride", 4))
        self.max_encode_batch = int(getattr(configs, "max_encode_batch", 2048))
        self.retrieval_cache_payload = str(getattr(configs, "retrieval_cache_payload", "minimal") or "minimal").lower()
        if self.retrieval_cache_payload not in {"minimal", "analysis"}:
            raise ValueError("retrieval_cache_payload must be one of ['minimal', 'analysis']")

    def _init_fusion_settings(self, configs) -> None:
        self.retrieval_aug_method = str(
            getattr(configs, "retrieval_aug_method", "context_concat") or "context_concat"
        ).lower()
        if self.retrieval_aug_method not in {"context_concat"}:
            raise ValueError(
                f"Unsupported retrieval_aug_method={self.retrieval_aug_method}; "
                "currently supported: ['context_concat']"
            )

        self.concat_norm_mode = str(getattr(configs, "concat_norm_mode", "none") or "none").lower()
        if self.concat_norm_mode not in {"none", "local_revin", "global_revin"}:
            raise ValueError(
                f"Unsupported concat_norm_mode={self.concat_norm_mode};"
                " expected one of ['none', 'local_revin', 'global_revin']"
            )

        scheme_raw = str(
            getattr(
                configs,
                "fusion_layout",
                getattr(configs, "concat_scheme", "in_context"),
            )
            or "in_context"
        ).lower()
        scheme_canonical = self._SCHEME_ALIASES.get(scheme_raw, scheme_raw)
        if scheme_canonical not in self._SCHEME_SEGMENTS:
            raise ValueError(f"Unsupported fusion_layout={scheme_raw}; expected one of {sorted(self._SCHEME_SEGMENTS)}")
        self.fusion_layout = scheme_canonical
        self.concat_scheme = scheme_canonical  # Deprecated internal alias for older helpers.
        self.concat_total_len = self._compute_concat_len()

    def _init_backbone_settings(self, configs) -> None:
        self.backbone_model_class = str(
            getattr(configs, "backbone_model_class", "PhaseFormer") or "PhaseFormer"
        )

        raw_backbone_params = getattr(configs, "backbone_init_params", None)
        if raw_backbone_params is None:
            self.backbone_init_params = {}
        elif isinstance(raw_backbone_params, dict):
            self.backbone_init_params = dict(raw_backbone_params)
        else:
            raise ValueError("backbone_init_params must be a mapping/dict when provided")

    def _init_retrieval_encoder_settings(self, configs) -> None:
        raw_embedding_cfg = getattr(configs, "embedding_model", None)
        if raw_embedding_cfg is None:
            # Backward-compatible fallback for legacy configs.
            use_nearby = bool(getattr(configs, "use_nearby_emphasis", True))
            nearby_last_values = int(getattr(configs, "nearby_last_values", 32))
            if nearby_last_values <= 0:
                raise ValueError("nearby_last_values must be positive")
            if use_nearby:
                raw_embedding_cfg = {
                    "type": "tail_focus",
                    "keep_steps": min(self.seq_len, nearby_last_values),
                }
            else:
                raw_embedding_cfg = {"type": "full_sequence"}

        if not isinstance(raw_embedding_cfg, dict):
            raise ValueError("embedding_model must be a mapping/dict when provided")

        embedding_cfg: Dict[str, Any] = dict(raw_embedding_cfg)
        model_type = str(embedding_cfg.get("type", "full_sequence") or "full_sequence").lower()

        if model_type == "nearby_emphasis":
            keep_steps = int(embedding_cfg.get("last_values", embedding_cfg.get("keep_steps", 32)))
            model_type = "tail_focus"
            embedding_cfg["type"] = "tail_focus"
            embedding_cfg["keep_steps"] = min(self.seq_len, keep_steps)
            embedding_cfg.pop("last_values", None)
        elif model_type == "tail_focus":
            keep_steps = int(embedding_cfg.get("keep_steps", 32))
            if keep_steps <= 0:
                raise ValueError("embedding_model.keep_steps must be positive for tail_focus")
            embedding_cfg["type"] = "tail_focus"
            embedding_cfg["keep_steps"] = min(self.seq_len, keep_steps)
        else:
            embedding_cfg["type"] = model_type

        self.embedding_model_config = embedding_cfg
        self._retrieval_encoder_tag = self._embedding_model_tag(self.embedding_model_config)
        self.retrieval_backend = str(getattr(configs, "retrieval_backend", "faiss") or "faiss").lower()
        default_query_batch = 1024 if self.retrieval_backend == "lancedb" else 32
        self.retrieval_query_batch_size = max(
            1,
            int(getattr(configs, "retrieval_query_batch_size", default_query_batch)),
        )
        self.precompute_engine = str(getattr(configs, "precompute_engine", "auto") or "auto").lower()
        self.tensor_exact_channel_batch_size = max(1, int(getattr(configs, "tensor_exact_channel_batch_size", 16)))
        raw_backend_params = getattr(configs, "retrieval_backend_params", None)
        if raw_backend_params is None:
            self.retrieval_backend_params: Dict[str, Any] = {}
        elif isinstance(raw_backend_params, dict):
            self.retrieval_backend_params = dict(raw_backend_params)
        else:
            raise ValueError("retrieval_backend_params must be a mapping/dict when provided")

    @staticmethod
    def _embedding_model_tag(embedding_cfg: Dict[str, Any]) -> str:
        model_type = str(embedding_cfg.get("type", "full_sequence"))
        if model_type == "tail_focus":
            return f"tail_focus_{int(embedding_cfg.get('keep_steps', 0))}"
        if model_type == "pacf":
            return f"pacf_k{int(embedding_cfg.get('keep_steps', 0))}"
        if model_type == "weighted":
            metric = str(embedding_cfg.get("metric", "acf")).lower()
            return f"weighted_{metric}"
        return model_type

    def _build_retrieval_signature(self) -> str:
        return (
            f"raf_context_concat_causal_builder_"
            f"sl{self.seq_len}_pl{self.pred_len}_c{self.channels}_"
            f"kb{self.kb_stride}_topk{self.topk}_"
            f"norm{self.concat_norm_mode}_"
            f"enc{self._retrieval_encoder_tag}_"
            f"backend{self.retrieval_backend}"
        )

    def _build_embedding_model_config(self) -> Dict[str, Any]:
        cfg = dict(self.embedding_model_config)
        logger.info(f"[RetrievalAugmentedForecaster] Retrieval encoder via factory: {cfg}")
        return cfg

    def _init_embedding_norm_settings(self, configs) -> None:
        self.normalize_embeddings = bool(getattr(configs, "normalize_embeddings", False))
        self.normalize_eps = float(getattr(configs, "normalize_eps", 1e-6))

    def _init_difficulty_settings(self, configs) -> None:
        self.difficulty_mode = str(getattr(configs, "difficulty_mode", "original") or "original").lower()
        if self.difficulty_mode not in {
            "original",
            "difficulty-hard-gate",
            "difficulty-soft-gate",
        }:
            raise ValueError(
                f"Unsupported difficulty_mode={self.difficulty_mode}; "
                "expected one of ['original', 'difficulty-hard-gate', 'difficulty-soft-gate']"
            )

        self.difficulty_results_dir = getattr(configs, "difficulty_results_dir", None)
        self.default_difficulty_value = float(getattr(configs, "default_difficulty_value", 0.0))
        self.hard_gate_threshold = float(getattr(configs, "hard_gate_threshold", 0.7))
        self.hard_gate_low_scale = float(getattr(configs, "hard_gate_low_scale", 0.0))
        self.hard_gate_high_scale = float(getattr(configs, "hard_gate_high_scale", 1.0))

        soft_gate_hidden = int(getattr(configs, "soft_gate_hidden_dim", 16))
        if self.difficulty_mode == "difficulty-soft-gate":
            self.soft_gate_mlp = nn.Sequential(
                nn.Linear(1, soft_gate_hidden),
                nn.ReLU(),
                nn.Linear(soft_gate_hidden, 1),
            )
        else:
            self.soft_gate_mlp = None

        self.sample_difficulty: Dict[str, Optional[torch.Tensor]] = {
            "train": None,
            "valid": None,
            "test": None,
        }
        self.difficulty_file_suffix = str(getattr(configs, "difficulty_file_suffix", "difficulty_normalized"))
        self.difficulty_dataset_label = getattr(configs, "difficulty_dataset_label", None)

    def _build_backbone_model(self, configs) -> None:
        configs_concat = EasyDict(vars(configs))
        configs_concat.update(self.backbone_init_params)
        configs_concat["seq_len"] = self.concat_total_len

        if self.backbone_model_class == "PhaseFormer" and "use_revin" not in self.backbone_init_params:
            configs_concat["use_revin"] = False

        self._validate_backbone_init_params(configs_concat)
        backbone_cls = self._resolve_backbone_model_class(self.backbone_model_class)
        self.model = backbone_cls(configs_concat)
        logger.info(f"[RetrievalAugmentedForecaster] Backbone model: {self.backbone_model_class}")

    def _init_cache_and_runtime_state(self, configs) -> None:
        self.kb_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        self.retrieval_dict: Dict[str, Dict[str, np.ndarray]] = {}
        self._split_time_pairs: Dict[str, List[Tuple[Tuple, Tuple]]] = {}

        cache_dir_override = str(getattr(configs, "retrieval_cache_dir", "") or "").strip()
        if cache_dir_override:
            self._cache_dir = cache_dir_override
        else:
            self._cache_dir = os.path.join("./cache", f"retrieval_augmented_forecaster_{self._retrieval_encoder_tag}")
        os.makedirs(self._cache_dir, exist_ok=True)

        self.global_mean: Optional[torch.Tensor] = None
        self.global_std: Optional[torch.Tensor] = None
        self._runtime_tensor_cache: Dict[str, Any] = {}
        self._prepared = False

    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        self._init_core_settings(configs)
        self._init_fusion_settings(configs)
        self._init_backbone_settings(configs)
        self._init_retrieval_encoder_settings(configs)
        self._init_embedding_norm_settings(configs)
        self._init_difficulty_settings(configs)
        self._build_backbone_model(configs)
        self._init_cache_and_runtime_state(configs)

    def _forward_backbone(self, x_concat: torch.Tensor) -> torch.Tensor:
        """Run backbone forward with a signature compatible call for different models."""
        try:
            return self.model.forward(x_concat, None, None, None)
        except TypeError:
            return self.model.forward(x_concat)

    # -----------------------------
    # Utilities
    # -----------------------------
    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

    def _zscore_np(self, x: np.ndarray, axis: int) -> np.ndarray:
        """
        Z-score normalize numpy array x along given axis with epsilon clamp.
        Returns float32 array.
        """
        eps = float(self.normalize_eps)
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    def _compute_concat_len(self) -> int:
        """Return total temporal length implied by the current concat scheme."""
        total = 0
        for segment_name in self._SCHEME_SEGMENTS[self.fusion_layout]:
            if segment_name in {"nbr_hist", "cur_hist"}:
                total += self.seq_len
            elif segment_name == "nbr_fut":
                total += self.pred_len
            else:
                raise ValueError(f"Unknown segment name {segment_name}")
        return total

    # -----------------------------
    # Difficulty helpers
    # -----------------------------
    def _build_difficulty_vector(
        self,
        indices: Optional[np.ndarray],
        difficulty_values: np.ndarray,
        target_size: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        if difficulty_values is None:
            return None
        diff = difficulty_values.astype(np.float32, copy=False)
        if indices is None:
            if target_size is None:
                return diff
            vector = np.full(target_size, self.default_difficulty_value, dtype=np.float32)
            limit = min(target_size, diff.shape[0])
            vector[:limit] = diff[:limit]
            return vector

        idx = indices.astype(np.int64)
        if idx.size == 0:
            if target_size is None:
                return diff
            return np.full(target_size, self.default_difficulty_value, dtype=np.float32)

        max_idx = int(idx.max())
        base_size = max_idx + 1
        if target_size is not None:
            size = max(base_size, int(target_size))
        else:
            size = base_size
        vector = np.full(size, self.default_difficulty_value, dtype=np.float32)
        valid = (idx >= 0) & (idx < size)
        vector[idx[valid]] = diff[valid]
        return vector

    def _load_difficulty_metadata(self, train_data, valid_data, test_data) -> None:
        logger.info("[RetrievalAugmentedForecaster] Starting difficulty metadata loading...")
        if self.difficulty_mode == "original":
            logger.info("[RetrievalAugmentedForecaster] Difficulty mode is 'original'; skipping metadata loading.")
            return
        if not self.difficulty_results_dir:
            logger.warning(
                "[RetrievalAugmentedForecaster] difficulty_results_dir is not provided; disabling difficulty gating"
            )
            return

        logger.info(
            f"[RetrievalAugmentedForecaster] Using difficulty results directory: {self.difficulty_results_dir}"
        )
        prefix_map = {"train": "train", "valid": "val", "test": "test"}
        datasets = {"train": train_data, "valid": valid_data, "test": test_data}
        split_lengths = {
            split: (len(ds) if ds is not None and hasattr(ds, "__len__") else None)
            for split, ds in datasets.items()
        }
        logger.info(f"[RetrievalAugmentedForecaster] Split lengths: {split_lengths}")

        suffix = self.difficulty_file_suffix or "difficulty_normalized"
        dataset_label = (self.difficulty_dataset_label or "").strip()

        def _resolve_diff_path(prefix: str) -> Optional[str]:
            name_candidates: List[str] = []
            if dataset_label:
                name_candidates.append(f"{dataset_label}_{prefix}_{suffix}.npy")
            name_candidates.append(f"{prefix}_{suffix}.npy")
            if dataset_label:
                name_candidates.append(f"{prefix}_{dataset_label}_{suffix}.npy")

            seen = set()
            for filename in name_candidates:
                if not filename or filename in seen:
                    continue
                seen.add(filename)
                candidate = os.path.join(self.difficulty_results_dir, filename)
                if os.path.exists(candidate):
                    return candidate
            return None

        loaded: List[str] = []
        for split, prefix in prefix_map.items():
            diff_path = _resolve_diff_path(prefix)
            if not diff_path:
                logger.warning(
                    f"[RetrievalAugmentedForecaster] Missing normalized difficulty file for split {split}"
                )
                continue

            diff_arr = np.load(diff_path, allow_pickle=False)
            if diff_arr.ndim != 2 or diff_arr.shape[1] < 2:
                logger.warning(
                    f"[RetrievalAugmentedForecaster] Difficulty file for split {split} must have at least two columns (index + value)."
                )
                continue

            idx_arr = diff_arr[:, 0].astype(np.int64, copy=False)
            values = diff_arr[:, 1].astype(np.float32, copy=False)
            if np.any(values < -self.normalize_eps) or np.any(values > 1.0 + self.normalize_eps):
                logger.warning(
                    f"[RetrievalAugmentedForecaster] Difficulty values for split {split} fall outside [0, 1]; they will be clipped."
                )
            values = np.clip(values, 0.0, 1.0)

            vector = self._build_difficulty_vector(
                idx_arr,
                values,
                target_size=split_lengths.get(split),
            )
            if vector is None or vector.size == 0:
                logger.warning(
                    f"[RetrievalAugmentedForecaster] Failed to build difficulty vector for split {split}"
                )
                continue

            self.sample_difficulty[split] = torch.from_numpy(vector)
            loaded.append(split)
            logger.info(
                f"[RetrievalAugmentedForecaster] Loaded normalized difficulty for split {split}: size {vector.shape} from {diff_path}"
            )

        if not loaded:
            logger.warning(
                "[RetrievalAugmentedForecaster] No normalized difficulty files were loaded; gating will behave like original mode"
            )

    def _fetch_batch_difficulty(
        self, index: torch.Tensor, mode: str, device: torch.device
    ) -> Optional[torch.Tensor]:
        if self.difficulty_mode == "original":
            return None
        lookup = self.sample_difficulty.get(mode)
        if lookup is None or lookup.numel() == 0:
            return None
        max_idx = lookup.numel() - 1
        idx_cpu = index.detach().cpu().clamp(min=0, max=max_idx).long()
        difficulty = lookup[idx_cpu]
        return difficulty.to(device=device)

    def _compute_difficulty_gate(
        self, difficulty_values: Optional[torch.Tensor], batch_size: int, device: torch.device
    ) -> torch.Tensor:
        if (
            self.difficulty_mode == "original"
            or difficulty_values is None
            or difficulty_values.numel() == 0
        ):
            return torch.ones(batch_size, 1, 1, device=device)

        values = difficulty_values.view(batch_size, 1, 1)
        if self.difficulty_mode == "difficulty-hard-gate":
            mask = (values >= self.hard_gate_threshold).float()
            gate = mask * self.hard_gate_high_scale + (1.0 - mask) * self.hard_gate_low_scale
            return gate

        if self.soft_gate_mlp is None:
            raise RuntimeError("difficulty-soft-gate requires soft_gate_mlp to be initialized")
        logits = self.soft_gate_mlp(values.view(batch_size, 1))

        return torch.sigmoid(logits).view(batch_size, 1, 1)

    def _select_retrieval_builder_class(self):
        return CausalRetrievalBuilder

    # -----------------------------
    # Dataset preparation
    # -----------------------------
    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data) -> None:
        """
        Build kb_dict and retrieval_dict with FAISS-L2 per-variable indices.

        Constraints (as requested):
        - FAISS metric is L2 only.
        - retrieval_dict stores only time indices (into TRAIN split), shape (C, N_split, K).
        - Exclude overlapping train windows via (earliest_time, latest_time) logic.
        - Build FAISS over encoder-encoded train series per variable; queries are encoded similarly.
        """
        # Delegate dataset preparation and index building to CausalRetrievalBuilder.
        if self._prepared:
            return

        # Build config for CausalRetrievalBuilder from current model settings.
        rb_config = {
            "seq_len": int(self.seq_len),
            "pred_len": int(self.pred_len),
            "channels": int(self.channels),
            "signature": self._build_retrieval_signature(),
            "topk": int(self.topk),
            "kb_stride": int(self.kb_stride),
            "retrieval_backend": self.retrieval_backend,
            "retrieval_backend_params": {
                "index": "flat",
                "strict_history_only": False,
                "strict_timestamp_filter": True,
                **self.retrieval_backend_params,
            },
            "normalize_embeddings": bool(self.normalize_embeddings),
            "normalize_eps": float(self.normalize_eps),
            "max_encode_batch": int(self.max_encode_batch),
            "retrieval_query_batch_size": int(self.retrieval_query_batch_size),
            "precompute_engine": self.precompute_engine,
            "tensor_exact_channel_batch_size": int(self.tensor_exact_channel_batch_size),
            "cache_dir": self._cache_dir,
            "cache_payload": str(getattr(self, "retrieval_cache_payload", "minimal")),
            "embedding_model": self._build_embedding_model_config(),
        }

        logger.info(
            "[RetrievalAugmentedForecaster] Using CausalRetrievalBuilder to prepare dataset and build indices..."
        )
        rb_cls = self._select_retrieval_builder_class()
        rb = rb_cls(rb_config, model=None)
        rb.build_if_needed(train_data, valid_data, test_data)

        # Adopt built artifacts
        self.kb_dict = rb.kb_dict or {}
        self.retrieval_dict = rb.retrieval_dict or {}
        self._split_time_pairs = rb._split_time_pairs or {}

        if self.concat_norm_mode == "global_revin":
            train_vals = self.kb_dict.get("train", {}).get("values")
            train_fut = self.kb_dict.get("train", {}).get("futures")
            if train_vals is None or train_fut is None:
                raise RuntimeError(
                    "RetrievalAugmentedForecaster(global_revin): missing train corpus tensors"
                )
            # Flatten temporal dimension to derive corpus-level per-channel statistics
            vals_flat = train_vals.reshape(-1, self.channels)
            fut_flat = train_fut.reshape(-1, self.channels)
            stats_tensor = torch.cat([vals_flat, fut_flat], dim=0)
            self.global_mean = stats_tensor.mean(dim=0)
            self.global_std = stats_tensor.std(dim=0).clamp_min(self.normalize_eps)
        else:
            self.global_mean = None
            self.global_std = None

        logger.info(
            f"[RetrievalAugmentedForecaster] Train Set Sampling Stride: {self.kb_dict['train'].get('stride', 'unknown')}"
        )
        logger.info(
            f"[RetrievalAugmentedForecaster] Train Corpus values: {self.kb_dict['train']['values'].shape}"
        )

        self._load_difficulty_metadata(train_data, valid_data, test_data)

        self._prepared = True

    # -----------------------------
    # Forward / forecast
    # -----------------------------
    def _resolve_forecast_stats(
        self,
        x_in: torch.Tensor,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        local_mean: Optional[torch.Tensor] = None
        local_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            local_mean = x_in.mean(dim=1)
            local_std = x_in.std(dim=1).clamp_min(self.normalize_eps)

        global_mean: Optional[torch.Tensor] = None
        global_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode == "global_revin":
            if self.global_mean is None or self.global_std is None:
                raise RuntimeError("RetrievalAugmentedForecaster(global_revin): global statistics not prepared")
            global_mean = self.global_mean.to(device)
            global_std = self.global_std.to(device)

        return local_mean, local_std, global_mean, global_std

    def _gather_neighbor_indices(
        self,
        nn_store: np.ndarray,
        index: torch.Tensor,
        channels: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        idx_np = index.detach().cpu().numpy().astype(np.int64)
        nn_idx_all = nn_store[:, idx_np, :]
        valid_mask = nn_idx_all >= 0
        safe_idx = np.where(valid_mask, nn_idx_all, 0)
        return (
            torch.from_numpy(safe_idx.astype(np.int64)).permute(1, 0, 2).contiguous(),
            torch.from_numpy(valid_mask).permute(1, 0, 2).contiguous(),
        )

    def _runtime_train_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.device]:
        key = f"train_tensors:{device}"
        cached = self._runtime_tensor_cache.get(key)
        if cached is not None:
            return cached

        train_vals: torch.Tensor = self.kb_dict["train"]["values"]
        train_fut: torch.Tensor = self.kb_dict["train"]["futures"]
        target_device = device
        try:
            vals = train_vals.to(device=target_device, dtype=torch.float32, non_blocking=True)
            futs = train_fut.to(device=target_device, dtype=torch.float32, non_blocking=True)
            cached = (vals, futs, target_device)
        except RuntimeError as exc:
            if target_device.type != "cuda" or "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            vals = train_vals.to(dtype=torch.float32)
            futs = train_fut.to(dtype=torch.float32)
            cached = (vals, futs, torch.device("cpu"))
        self._runtime_tensor_cache[key] = cached
        return cached

    def _runtime_nn_indices(self, mode: str, device: torch.device) -> torch.Tensor:
        key = f"nn:{mode}:{device}"
        cached = self._runtime_tensor_cache.get(key)
        if cached is not None:
            return cached
        nn_store = self.retrieval_dict.get(mode, {}).get("nn_time_idx", None)
        if nn_store is None:
            raise RuntimeError(
                f"RetrievalAugmentedForecaster: retrieval_dict for split {mode} is missing"
            )
        tensor = torch.as_tensor(nn_store, dtype=torch.long, device=device)
        self._runtime_tensor_cache[key] = tensor
        return tensor

    def _normalize_concat_segments(
        self,
        nbr_hist: torch.Tensor,
        nbr_fut: torch.Tensor,
        cur_hist: torch.Tensor,
        c: int,
        local_mean: Optional[torch.Tensor],
        local_std: Optional[torch.Tensor],
        global_mean: Optional[torch.Tensor],
        global_std: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.concat_norm_mode == "local_revin":
            assert local_mean is not None and local_std is not None
            mean_c = local_mean[:, c].unsqueeze(1)
            std_c = local_std[:, c].unsqueeze(1)
            nbr_hist = (nbr_hist - mean_c) / std_c
            nbr_fut = (nbr_fut - mean_c) / std_c
            cur_hist = (cur_hist - mean_c) / std_c
        elif self.concat_norm_mode == "global_revin":
            assert local_mean is not None and local_std is not None
            assert global_mean is not None and global_std is not None
            mean_c = local_mean[:, c].unsqueeze(1)
            std_c = local_std[:, c].unsqueeze(1)
            g_mean = global_mean[c]
            g_std = global_std[c]
            nbr_hist = (nbr_hist - g_mean) / g_std
            nbr_fut = (nbr_fut - g_mean) / g_std
            cur_hist = (cur_hist - mean_c) / std_c
        return nbr_hist, nbr_fut, cur_hist

    def _build_concat_seq(
        self,
        nbr_hist: torch.Tensor,
        nbr_fut: torch.Tensor,
        cur_hist: torch.Tensor,
    ) -> torch.Tensor:
        concat_segments = []
        for segment_name in self._SCHEME_SEGMENTS[self.fusion_layout]:
            if segment_name == "nbr_hist":
                concat_segments.append(nbr_hist)
            elif segment_name == "nbr_fut":
                concat_segments.append(nbr_fut)
            else:
                concat_segments.append(cur_hist)
        return torch.cat(concat_segments, dim=1)

    def forecast(
        self,
        x: torch.Tensor,
        index: torch.Tensor,
        mode: str,
        y_true: Optional[torch.Tensor] = None,
        return_neighbors: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Main entry to produce predictions. For each sample and variable, retrieve top-1 neighbor,
        concatenate neighbor's history, future, and current history, then feed to backbone.
        x: (B, seq_len, C)
        index: (B,) long tensor of sample indices within the current split
        mode: 'train' | 'valid' | 'test'
        return_neighbors: when True, also return the raw neighbor history and future tensors.
        returns: y_hat (B, pred_len, C) or (y_hat, nbr_hist_raw, nbr_fut_raw)
        """
        assert mode in ("train", "valid", "test")
        if not self._prepared:
            raise RuntimeError(
                "RetrievalAugmentedForecaster: prepare_dataset() must be called before forecast"
            )

        x_in = x.float()
        B, seq_len, C = x_in.shape
        device = x_in.device

        local_mean, local_std, global_mean, global_std = self._resolve_forecast_stats(x_in, device)

        batch_difficulty = self._fetch_batch_difficulty(index, mode, device)
        gate = self._compute_difficulty_gate(batch_difficulty, B, device)

        K = int(self.topk)  # 1
        pred_len = int(self.pred_len)
        if K != 1:
            raise NotImplementedError("Vectorized RetrievalAugmentedForecaster forecast currently expects topk=1")

        nn_tensor = self._runtime_nn_indices(mode, device)
        batch_idx = index.to(device=device, dtype=torch.long)
        nn_idx = nn_tensor[:, batch_idx, 0].transpose(0, 1).contiguous()  # (B, C)
        valid = nn_idx >= 0
        safe_idx = torch.where(valid, nn_idx, torch.zeros_like(nn_idx))

        train_vals, train_fut, train_device = self._runtime_train_tensors(device)
        gather_idx = safe_idx.to(train_device)
        channel_idx = torch.arange(C, device=train_device, dtype=torch.long).view(1, C).expand(B, C)

        nbr_hist = train_vals[gather_idx, :, channel_idx].permute(0, 2, 1).contiguous()
        nbr_fut = train_fut[gather_idx, :, channel_idx].permute(0, 2, 1).contiguous()
        if train_device != device:
            nbr_hist = nbr_hist.to(device=device, non_blocking=True)
            nbr_fut = nbr_fut.to(device=device, non_blocking=True)

        valid_broadcast = valid.to(device=device).unsqueeze(1)
        nbr_hist = torch.where(valid_broadcast, nbr_hist, x_in)
        nbr_fut = torch.where(valid_broadcast, nbr_fut, torch.zeros_like(nbr_fut))

        raw_hist = nbr_hist.clone() if return_neighbors else None
        raw_fut = nbr_fut.clone() if return_neighbors else None

        if self.concat_norm_mode == "local_revin":
            assert local_mean is not None and local_std is not None
            mean = local_mean.unsqueeze(1)
            std = local_std.unsqueeze(1)
            nbr_hist = (nbr_hist - mean) / std
            nbr_fut = (nbr_fut - mean) / std
            cur_hist = (x_in - mean) / std
        elif self.concat_norm_mode == "global_revin":
            assert local_mean is not None and local_std is not None
            assert global_mean is not None and global_std is not None
            nbr_hist = (nbr_hist - global_mean.view(1, 1, C)) / global_std.view(1, 1, C)
            nbr_fut = (nbr_fut - global_mean.view(1, 1, C)) / global_std.view(1, 1, C)
            cur_hist = (x_in - local_mean.unsqueeze(1)) / local_std.unsqueeze(1)
        else:
            cur_hist = x_in

        nbr_hist = nbr_hist * gate
        nbr_fut = nbr_fut * gate
        x_concat = self._build_concat_seq(nbr_hist, nbr_fut, cur_hist)

        y_hat = self._forward_backbone(x_concat)

        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            assert local_mean is not None and local_std is not None
            y_hat = y_hat * local_std.unsqueeze(1) + local_mean.unsqueeze(1)

        if return_neighbors:
            assert raw_hist is not None and raw_fut is not None
            return y_hat, raw_hist, raw_fut

        return y_hat

    def forward(
        self,
        x_enc,
        index,
        mode="train",
        y_true: Optional[torch.Tensor] = None,
        return_neighbors: bool = False,
    ):
        assert self.task_name in ["long_term_forecast", "short_term_forecast"]
        return self.forecast(
            x_enc,
            index,
            mode,
            y_true=y_true,
            return_neighbors=return_neighbors,
        )
