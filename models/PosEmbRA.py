from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Union
from easydict import EasyDict

import numpy as np
import torch
import torch.nn as nn

from retrieval.retrieval_builder_v2 import RetrievalBuilder
from retrieval.embedding_model_factory import build_embedding_model
from utils.tools import pretty_print_configs
from models.PatchTST import Model as BackboneModel


class IdentityModel(nn.Module):
    """Identity encoder used for raw sequence retrieval."""

    def __init__(self, channels: int, seq_len: int):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x

class NearbyEmphasisModel(nn.Module):
    """Emphasizes the tail of the sequence to bias retrieval toward nearby timesteps."""

    def __init__(self, channels: int, seq_len: int, last_values: int = 32):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len
        self.last_values = last_values

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(x)
        zeros[:, :, -self.last_values:] = x[:, :, -self.last_values:]
        return zeros


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = int(getattr(configs, "seq_len"))
        self.pred_len = int(getattr(configs, "pred_len"))
        self.channels = int(getattr(configs, "enc_in"))
        self.hidden_dim = int(getattr(configs, "hidden_dim"))
        self.topk = int(getattr(configs, "topk", 5))
        topk_mean_cfg = getattr(configs, "use_topk_mean", None)
        if topk_mean_cfg is None:
            self.topk_mean = self.topk
        else:
            self.topk_mean = int(topk_mean_cfg)
        self.topk_mean = max(1, min(self.topk, self.topk_mean))
        self.kb_stride = int(getattr(configs, "kb_stride"))
        self.max_encode_batch = int(getattr(configs, "max_encode_batch", 2048))
        self.normalize_embeddings = bool(getattr(configs, "normalize_embeddings", False))
        self.normalize_eps = float(getattr(configs, "normalize_eps", 1e-6))
        self.future_drop_prob = float(getattr(configs, "future_drop_prob", 0))
        if not 0.0 <= self.future_drop_prob <= 1.0:
            raise ValueError("future_drop_prob must be between 0 and 1")
        self.no_reference_ratio = float(getattr(configs, "no_reference_ratio", 0.0))
        if not 0.0 <= self.no_reference_ratio <= 1.0:
            raise ValueError("no_reference_ratio must be between 0 and 1")

        # Feature Concatenation Configuration
        self.concat_total_len = self.seq_len + self.pred_len
        
        # Normalization Configuration
        self.use_revin = False
        self.norm_strategy = str(getattr(configs, "norm_strategy", "hist_norm_align"))
        valid_norm = {"hist_norm_align", "hist_norm_concat", "hist_raw_fut_match_hist"}
        if self.norm_strategy not in valid_norm:
            raise ValueError(f"norm_strategy must be one of {sorted(valid_norm)}")

        configs_concat = EasyDict(vars(configs))
        configs_concat["seq_len"] = self.concat_total_len
        configs_concat["use_revin"] = False
        self.model: nn.Module = BackboneModel(configs_concat)

        # Retrieval Configuration
        _tail_length = None
        if configs.retrieval_type == "full_sequence":
            rb_model = build_embedding_model(
                config=EasyDict(type='full_sequence'),
                seq_len=self.seq_len
            )
        elif configs.retrieval_type == "tail_focus":
            _tail_length = getattr(configs, "retrieval_tail_length", 32)
            rb_model = build_embedding_model(
                config=EasyDict(type='tail_focus', keep_steps=_tail_length),
                seq_len=self.seq_len
            )
        elif configs.retrieval_type == "pacf":
            _tail_length = getattr(configs, "retrieval_tail_length", 32)
            rb_model = build_embedding_model(
                config=EasyDict(type='pacf', keep_steps=_tail_length, data_config=vars(configs)),
                seq_len=self.seq_len
            )
        else:
            raise ValueError(f"Unsupported retrieval_type: {configs.retrieval_type}")
        self.rb_model = rb_model
        
        fields = [
            configs.data_path.replace("/", "_").replace("\\", "_").replace(".csv", ""),
            configs.retrieval_type,
            _tail_length,
            "seq" + str(self.seq_len),
            "pred" + str(self.pred_len),
            "c" + str(self.channels),
            "topk" + str(self.topk),
            "stride" + str(self.kb_stride),
        ]

        self.retrieval_signature = "_".join(
            str(f) for f in fields if f not in [None, ""]
        )

        self.rb_config = {
            "seq_len": int(self.seq_len),
            "pred_len": int(self.pred_len),
            "channels": int(self.channels),
            "hidden_dim": int(self.seq_len),
            "topk": int(self.topk),
            "kb_stride": int(self.kb_stride),
            "retriever_index_params": {"index": "flat"},
            "normalize_embeddings": bool(self.normalize_embeddings),
            "normalize_eps": float(self.normalize_eps),
            "max_encode_batch": int(self.max_encode_batch),
            "device": getattr(self.model, "device", None),
            "signature": self.retrieval_signature,
        }

        self.kb_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        self.retrieval_dict: Dict[str, Dict[str, np.ndarray]] = {}
        self._split_time_pairs: Dict[str, List[Tuple[Tuple, Tuple]]] = {}
        self._prepared = False

        # Position Segment Embedding
        self.seg_embed_type = str(getattr(configs, "seg_embed_type", "fixed"))
        self.segment_embedding = nn.Embedding(2, self.channels)
        if self.seg_embed_type == "fixed":
            self.segment_embedding.weight.requires_grad = False
            nn.init.normal_(self.segment_embedding.weight, mean=0, std=1)
        elif self.seg_embed_type == "learnable":
            self.segment_embedding.weight.requires_grad = True
            nn.init.normal_(self.segment_embedding.weight, mean=0, std=1)
        elif self.seg_embed_type == "none":
            # 禁用模式：权重设为 0 且不进行梯度更新
            self.segment_embedding.weight.requires_grad = False
            nn.init.zeros_(self.segment_embedding.weight)
        else:
            raise ValueError("seg_embed_type must be 'fixed' or 'learnable'")

        pretty_print_configs(configs, title="PosEmbRA Model Configurations")

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data) -> None:
        if self._prepared:
            return
        
        rb = RetrievalBuilder(self.rb_config, self.rb_model)
        rb.build_if_needed(train_data, valid_data, test_data)

        kb_dict = rb.kb_dict or {}
        self.train_vals: torch.Tensor = kb_dict["train"]["values"].permute(2, 0, 1).contiguous()
        self.train_fut: torch.Tensor = kb_dict["train"]["futures"].permute(2, 0, 1).contiguous()
        self.retrieval_dict = rb.retrieval_dict or {}
        self._split_time_pairs = rb._split_time_pairs or {}
        self._prepared = True

    def forecast(
        self,
        x: torch.Tensor,
        index: torch.Tensor,
        mode: str,
        y_true: Optional[torch.Tensor] = None,
        return_neighbors: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        assert mode in ("train", "valid", "test")
        if not self._prepared:
            raise RuntimeError("ConcatRA: prepare_dataset() must be called before forecast")

        x_in = x.float()
        batch_size, seq_len, channels = x_in.shape
        device = x_in.device

        nn_store = self.retrieval_dict.get(mode, {}).get("nn_time_idx")
        if nn_store is None:
            raise RuntimeError(f"ConcatRA: retrieval_dict for split {mode} is missing")

        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        nn_idx_all = nn_store[:, idx_b_np, :]
        nn_idx_clamped = torch.from_numpy(nn_idx_all.astype(np.int64)).clamp(min=0)

        neighbor_hist_raw: Optional[torch.Tensor] = None
        neighbor_fut_raw: Optional[torch.Tensor] = None

        if return_neighbors:
            neighbor_hist_raw = torch.zeros((batch_size, seq_len, channels), dtype=torch.float32, device=device)
            neighbor_fut_raw = torch.zeros((batch_size, self.pred_len, channels), dtype=torch.float32, device=device)
        
        # Align cached KB tensors to (channels, samples, length) so a single gather covers all channels/batch.
        train_hist = self.train_vals
        train_fut_perm = self.train_fut

        idx_hist = nn_idx_clamped.reshape(channels, -1)
        hist_idx_exp = idx_hist.unsqueeze(-1).expand(-1, -1, seq_len)
        nbr_hist = torch.gather(train_hist, 1, hist_idx_exp).view(channels, batch_size, self.topk, seq_len)

        idx_fut = nn_idx_clamped.reshape(channels, -1)
        fut_idx_exp = idx_fut.unsqueeze(-1).expand(-1, -1, self.pred_len)
        nbr_fut = torch.gather(train_fut_perm, 1, fut_idx_exp).view(channels, batch_size, self.topk, self.pred_len)

        # Optionally only average the first top-k neighbors.
        nbr_hist = nbr_hist[:, :, : self.topk_mean, :]
        nbr_fut = nbr_fut[:, :, : self.topk_mean, :]

        # Normalize each neighbor future by its own stats, then average over top-k.
        mu_fut = nbr_fut.mean(dim=-1, keepdim=True)
        var_fut = nbr_fut.var(dim=-1, keepdim=True, unbiased=False)
        sigma_fut = (var_fut + self.normalize_eps).sqrt()
        nbr_fut_norm = (nbr_fut - mu_fut) / sigma_fut

        nbr_hist_mean = nbr_hist.mean(dim=2).to(device).permute(1, 0, 2).contiguous()
        nbr_fut_mean = nbr_fut_norm.mean(dim=2).to(device).permute(1, 0, 2).contiguous()

        if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
            neighbor_hist_raw.copy_(nbr_hist_mean.permute(0, 2, 1))
            neighbor_fut_raw.copy_(nbr_fut_mean.permute(0, 2, 1))

        # Layout: [neighbor future (pred_len), current history (seq_len)].
        neighbor_fut_time_major = nbr_fut_mean.permute(0, 2, 1)

        eps = self.normalize_eps
        mu_hist = x_in.mean(dim=1, keepdim=True)
        var_hist = x_in.var(dim=1, keepdim=True, unbiased=False)
        sigma_hist = (var_hist + eps).sqrt()

        if self.norm_strategy == "hist_norm_align":
            x_hist_proc = (x_in - mu_hist) / sigma_hist
            delta_align = x_hist_proc[:, -1:, :] - neighbor_fut_time_major[:, :1, :]
            neighbor_fut_proc = neighbor_fut_time_major + delta_align
        elif self.norm_strategy == "hist_norm_concat":
            x_hist_proc = (x_in - mu_hist) / sigma_hist
            neighbor_fut_proc = neighbor_fut_time_major
        elif self.norm_strategy == "hist_raw_fut_match_hist":
            x_hist_proc = x_in
            neighbor_fut_proc = neighbor_fut_time_major * sigma_hist + mu_hist
        else:
            raise RuntimeError(f"Unhandled norm_strategy {self.norm_strategy}")

        if self.training and self.no_reference_ratio > 0.0:
            drop_mask = (torch.rand(batch_size, device=device) < self.no_reference_ratio).view(-1, 1, 1)
            neighbor_fut_proc = neighbor_fut_proc.masked_fill(drop_mask, 0.0)

        x_concat = torch.cat([neighbor_fut_proc, x_hist_proc], dim=1)

        # Add segment embedding
        seg_indices = torch.cat([
            torch.zeros(self.pred_len, dtype=torch.long, device=device),
            torch.ones(self.seq_len, dtype=torch.long, device=device)
        ], dim=0)
        seg_emb = self.segment_embedding(seg_indices)  # (total_len, channels)
        x_concat = x_concat + seg_emb.unsqueeze(0)      # 利用广播机制加到 (B, L, C)

        y_hat = self.model.forward(x_concat)

        if self.norm_strategy in ("hist_norm_align", "hist_norm_concat"):
            y_hat = y_hat * sigma_hist + mu_hist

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
