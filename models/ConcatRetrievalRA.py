"""
ConcatRetrievalRA: Retrieval-augmented forecasting by concatenating neighbor's history, future, and current history as input to backbone.

Normalization modes:
    - none:     disable extra normalization (legacy behavior)
    - local_revin: RevIN per sample/per channel for all concatenated segments
    - global_revin: neighbor segments use corpus-level stats, current segment uses sample stats; outputs revert via sample stats

Concatenation schemes (select via configs.concat_scheme):
    - in_context / icl:        [H_neigh, F_neigh, H_curr] (default Few-shot style)
    - standard_rag / rag:      [H_curr, H_neigh, F_neigh]
    - history_align:           [H_neigh, H_curr, F_neigh]
    - no_future / ablated:     [H_neigh, H_curr]
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Union
from tqdm import tqdm
from easydict import EasyDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from retrieval.process import FaissRetrieval
from retrieval.retrieval_builder import RetrievalBuilder
from utils.tools import load_model_from_checkpoint
from models.contract import EncoderDecoderModule
from models.PhaseFormer import Model as BackboneModel

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())
logger.addHandler(logging.FileHandler("ConcatRetrievalRA.log"))


class IdentityModel(nn.Module):
    """
    Identity model for raw sequence retrieval.
    The encode method directly returns the input as embeddings.
    Assumes input shape (B, C, L) and outputs (B, C, L) as embeddings.
    """

    def __init__(self, channels: int, seq_len: int):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        # For identity, return x directly as (B, C, L)
        return x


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

    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        # --- Core settings ---
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len: int = int(getattr(configs, "seq_len"))
        self.pred_len: int = int(getattr(configs, "pred_len"))
        self.channels: int = int(getattr(configs, "enc_in"))
        self.hidden_dim: int = int(getattr(configs, "hidden_dim", 128))
        self.topk: int = 1  # Fixed to 1 for this model
        self.kb_stride: int = int(getattr(configs, "kb_stride", 4))
        # Max batch processed per encoder pass to reduce peak memory
        self.max_encode_batch: int = int(getattr(configs, "max_encode_batch", 2048))
        self.concat_norm_mode: str = str(
            getattr(configs, "concat_norm_mode", "none") or "none"
        ).lower()
        if self.concat_norm_mode not in {"none", "local_revin", "global_revin"}:
            raise ValueError(
                f"Unsupported concat_norm_mode={self.concat_norm_mode};"
                " expected one of ['none', 'local_revin', 'global_revin']"
            )

        scheme_raw = str(getattr(configs, "concat_scheme", "in_context") or "in_context").lower()
        scheme_canonical = self._SCHEME_ALIASES.get(scheme_raw, scheme_raw)
        if scheme_canonical not in self._SCHEME_SEGMENTS:
            raise ValueError(
                f"Unsupported concat_scheme={scheme_raw}; expected one of {sorted(self._SCHEME_SEGMENTS)}"
            )
        self.concat_scheme: str = scheme_canonical
        self.concat_total_len: int = self._compute_concat_len()

        # --- The main forecaster for all variables ---
        self.model: nn.Module

        # --- Embedding normalization (z-score along H) ---
        self.normalize_embeddings: bool = bool(
            getattr(configs, "normalize_embeddings", False)
        )
        self.normalize_eps: float = float(getattr(configs, "normalize_eps", 1e-6))

        
        # Initialize new forecaster BackboneModel
        # Set seq_len to concatenated length for proper initialization
        configs_concat = EasyDict(vars(configs))
        configs_concat["seq_len"] = self.concat_total_len
        configs_concat["use_revin"] = False  # Disable RevIN for the backbone forecaster
        self.model = BackboneModel(configs_concat)

        # --- KB and retrieval caches ---
        # kb_dict[split]['values']: torch.FloatTensor (N_split, seq_len, C) on CPU
        # retrieval_dict[split]['nn_time_idx']: np.ndarray (C, N_split, topk)
        self.kb_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        self.retrieval_dict: Dict[str, Dict[str, np.ndarray]] = {}

        # Split-wise time pairs for convenience
        self._split_time_pairs: Dict[str, List[Tuple[Tuple, Tuple]]] = {}

        # Cache control: allow override via configs
        self._cache_dir = str(
            getattr(configs, "retrieval_cache_dir", "")
            or os.path.join("./cache", "retrieval")
        )
        os.makedirs(self._cache_dir, exist_ok=True)

        # Normalization statistics placeholders
        self.global_mean: Optional[torch.Tensor] = None
        self.global_std: Optional[torch.Tensor] = None

        self._prepared: bool = False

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
        for segment_name in self._SCHEME_SEGMENTS[self.concat_scheme]:
            if segment_name in {"nbr_hist", "cur_hist"}:
                total += self.seq_len
            elif segment_name == "nbr_fut":
                total += self.pred_len
            else:
                raise ValueError(f"Unknown segment name {segment_name}")
        return total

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
        # Delegate dataset preparation and index building to RetrievalBuilder.
        if self._prepared:
            return

        # Build config for the RetrievalBuilder from current model settings
        rb_config = {
            "seq_len": int(self.seq_len),
            "pred_len": int(self.pred_len),
            "channels": int(self.channels),
            "hidden_dim": int(self.seq_len),  # Use seq_len as hidden_dim for IdentityModel
            "topk": int(self.topk),
            "kb_stride": int(self.kb_stride),
            "retriever_index_params": {"index": "flat"},
            "normalize_embeddings": bool(self.normalize_embeddings),
            "normalize_eps": float(self.normalize_eps),
            "max_encode_batch": int(self.max_encode_batch),
            "device": getattr(self.model, "device", None),
            "cache_dir": self._cache_dir,
        }

        logger.info(
            "[ConcatRetrievalRA] Using RetrievalBuilder to prepare dataset and build indices..."
        )
        rb = RetrievalBuilder(
            rb_config,
            model=IdentityModel(
                channels=rb_config["channels"], seq_len=rb_config["seq_len"]
            ),
        )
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
                    "ConcatRetrievalRA(global_revin): missing train corpus tensors"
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
            f"[ConcatRetrievalRA] Train Set Sampling Stride: {self.kb_dict['train'].get('stride', 'unknown')}"
        )
        logger.info(
            f"[ConcatRetrievalRA] Train Corpus values: {self.kb_dict['train']['values'].shape}"
        )

        self._prepared = True

    # -----------------------------
    # Forward / forecast
    # -----------------------------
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
                "ConcatRetrievalRA: prepare_dataset() must be called before forecast"
            )

        x_in = x.float()
        B, seq_len, C = x_in.shape
        device = x_in.device

        local_mean: Optional[torch.Tensor] = None
        local_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            local_mean = x_in.mean(dim=1)  # (B, C)
            local_std = x_in.std(dim=1).clamp_min(self.normalize_eps)

        global_mean: Optional[torch.Tensor] = None
        global_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode == "global_revin":
            if self.global_mean is None or self.global_std is None:
                raise RuntimeError(
                    "ConcatRetrievalRA(global_revin): global statistics not prepared"
                )
            global_mean = self.global_mean.to(device)
            global_std = self.global_std.to(device)

        nn_store = self.retrieval_dict.get(mode, {}).get("nn_time_idx", None)
        if nn_store is None:
            raise RuntimeError(
                f"ConcatRetrievalRA: retrieval_dict for split {mode} is missing"
            )

        # Access training corpus tensors (CPU tensors)
        train_vals: torch.Tensor = self.kb_dict["train"][
            "values"
        ]  # (N_corpus, seq_len, C)
        train_fut: torch.Tensor = self.kb_dict["train"][
            "futures"
        ]  # (N_corpus, pred_len, C)

        # Convert sample indices to numpy for slicing nn_store (np.ndarray)
        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        K = int(self.topk)  # 1
        pred_len = int(self.pred_len)

        # Build neighbor index tensor for all channels: (C, B, K)
        nn_idx_list = [
            nn_store[c, idx_b_np, :] for c in range(C)
        ]  # list of (B,K) np arrays
        nn_idx_all = np.stack(nn_idx_list, axis=0)  # (C,B,K)
        nn_idx_t = torch.from_numpy(nn_idx_all.astype(np.int64))  # CPU (C,B,K)
        nn_idx_clamped = nn_idx_t.clamp(min=0)  # (C,B,K)

        # For each channel, concatenate segments per requested scheme
        x_concat = torch.zeros((B, self.concat_total_len, C), dtype=torch.float32, device=device)
        neighbor_hist_raw: Optional[torch.Tensor] = None
        neighbor_fut_raw: Optional[torch.Tensor] = None
        if return_neighbors:
            neighbor_hist_raw = torch.zeros(
                (B, seq_len, C), dtype=torch.float32, device=device
            )
            neighbor_fut_raw = torch.zeros(
                (B, pred_len, C), dtype=torch.float32, device=device
            )

        for c in range(C):
            # Neighbor indices for channel c: (B, K)
            nn_idx_c = nn_idx_clamped[c]  # (B, K)

            # Extract neighbor history: (B, K, seq_len, C) -> select channel c -> (B, K, seq_len)
            nbr_hist_full = train_vals[nn_idx_c.view(-1), :, c].view(
                B, K, seq_len
            )  # (B, K, seq_len)
            nbr_hist = nbr_hist_full[:, 0, :].to(device)  # (B, seq_len) since K=1

            # Extract neighbor future: (B, K, pred_len, C) -> select channel c -> (B, K, pred_len)
            nbr_fut_full = train_fut[nn_idx_c.view(-1), :, c].view(
                B, K, pred_len
            )  # (B, K, pred_len)
            nbr_fut = nbr_fut_full[:, 0, :].to(device)  # (B, pred_len) since K=1

            if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
                raw_hist = nbr_hist.clone()
                raw_fut = nbr_fut.clone()

            # Current history: (B, seq_len)
            cur_hist = x_in[:, :, c]  # (B, seq_len)

            if self.concat_norm_mode == "local_revin":
                mean_c = local_mean[:, c].unsqueeze(1)
                std_c = local_std[:, c].unsqueeze(1)
                nbr_hist = (nbr_hist - mean_c) / std_c
                nbr_fut = (nbr_fut - mean_c) / std_c
                cur_hist = (cur_hist - mean_c) / std_c
            elif self.concat_norm_mode == "global_revin":
                mean_c = local_mean[:, c].unsqueeze(1)
                std_c = local_std[:, c].unsqueeze(1)
                g_mean = global_mean[c]
                g_std = global_std[c]
                nbr_hist = (nbr_hist - g_mean) / g_std
                nbr_fut = (nbr_fut - g_mean) / g_std
                cur_hist = (cur_hist - mean_c) / std_c

            concat_segments = []
            for segment_name in self._SCHEME_SEGMENTS[self.concat_scheme]:
                if segment_name == "nbr_hist":
                    concat_segments.append(nbr_hist)
                elif segment_name == "nbr_fut":
                    concat_segments.append(nbr_fut)
                else:  # cur_hist
                    concat_segments.append(cur_hist)
            concat_seq = torch.cat(concat_segments, dim=1)

            # Assign to x_concat
            x_concat[:, :, c] = concat_seq

            if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
                neighbor_hist_raw[:, :, c] = raw_hist
                neighbor_fut_raw[:, :, c] = raw_fut

        y_hat = self.model.forward(x_concat)

        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            assert local_mean is not None and local_std is not None
            y_hat = y_hat * local_std.unsqueeze(1) + local_mean.unsqueeze(1)

        if return_neighbors:
            assert neighbor_hist_raw is not None and neighbor_fut_raw is not None
            return y_hat, neighbor_hist_raw, neighbor_fut_raw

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
