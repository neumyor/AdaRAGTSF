"""
ConcatRA: Simplified retrieval-augmented forecasting via in-context concatenation.

This variant streamlines ConcatRetrievalRA by:
    - Always using the in-context concatenation scheme [neighbor history, neighbor future, current history].
    - Applying only local RevIN-style normalization (per-sample, per-channel) before concatenation and
      reverting it on the backbone outputs.
    - Removing difficulty-aware gating and related mechanisms.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Union
from easydict import EasyDict

import numpy as np
import torch
import torch.nn as nn

from retrieval.retrieval_builder import RetrievalBuilder
from models.PhaseFormer import Model as BackboneModel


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
    def __init__(self, configs, individual: bool = False):
        super().__init__()

        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = int(getattr(configs, "seq_len"))
        self.pred_len = int(getattr(configs, "pred_len"))
        self.channels = int(getattr(configs, "enc_in"))
        self.hidden_dim = int(getattr(configs, "hidden_dim"))
        self.topk = 1
        self.kb_stride = int(getattr(configs, "kb_stride"))
        self.max_encode_batch = int(getattr(configs, "max_encode_batch", 2048))
        self.normalize_embeddings = bool(getattr(configs, "normalize_embeddings", False))
        self.normalize_eps = float(getattr(configs, "normalize_eps", 1e-6))
        self.future_drop_prob = float(getattr(configs, "future_drop_prob", 0))
        if not 0.0 <= self.future_drop_prob <= 1.0:
            raise ValueError("future_drop_prob must be between 0 and 1")

        # 新增：local mean/std 计算时的末尾步长参数
        self.local_stat_tail_steps = int(getattr(configs, "local_stat_tail_steps", 0))  # 0表示用全序列
        if self.local_stat_tail_steps < 0:
            raise ValueError("local_stat_tail_steps must be >= 0")

        # Concatenate neighbor-derived context (future) with the current history along the time axis.
        # self.concat_total_len = self.seq_len + self.pred_len
        self.concat_total_len = 336

        self.use_nearby_emphasis = bool(getattr(configs, "use_nearby_emphasis", True))
        nearby_last_values = int(getattr(configs, "nearby_last_values", 32))
        if nearby_last_values <= 0:
            raise ValueError("nearby_last_values must be positive")
        self.nearby_last_values = min(self.seq_len, nearby_last_values)
        self._retrieval_encoder_tag = (
            f"nearby_emphasis_{self.nearby_last_values}|" if self.use_nearby_emphasis else "identity"
        )

        configs_concat = EasyDict(vars(configs))
        configs_concat["seq_len"] = self.concat_total_len
        configs_concat["use_revin"] = False
        self.model: nn.Module = BackboneModel(configs_concat)

        cache_dir_override = str(getattr(configs, "retrieval_cache_dir", "") or "").strip()
        self._cache_dir = os.path.join(
            "./cache", f"concat_ra_{self._retrieval_encoder_tag}"
        )
        os.makedirs(self._cache_dir, exist_ok=True)

        self.kb_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        self.retrieval_dict: Dict[str, Dict[str, np.ndarray]] = {}
        self._split_time_pairs: Dict[str, List[Tuple[Tuple, Tuple]]] = {}

        self._prepared = False


    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data) -> None:
        if self._prepared:
            return

        rb_config = {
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
            "cache_dir": self._cache_dir,
        }

        if self.use_nearby_emphasis:
            encoder_model = NearbyEmphasisModel(
                channels=rb_config["channels"],
                seq_len=rb_config["seq_len"],
                last_values=self.nearby_last_values,
            )
        else:
            encoder_model = IdentityModel(
                channels=rb_config["channels"],
                seq_len=rb_config["seq_len"],
            )

        # rb = RetrievalBuilder(rb_config, model=encoder_model)
        # rb.build_if_needed(train_data, valid_data, test_data)

        # self.kb_dict = rb.kb_dict or {}
        # self.retrieval_dict = rb.retrieval_dict or {}
        # self._split_time_pairs = rb._split_time_pairs or {}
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

        # 新增：决定local mean/std的计算范围
        if self.local_stat_tail_steps > 0 and self.local_stat_tail_steps < seq_len:
            x_stat = x_in[:, -self.local_stat_tail_steps:, :]
        else:
            x_stat = x_in

        # nn_store = self.retrieval_dict.get(mode, {}).get("nn_time_idx")
        # if nn_store is None:
        #     raise RuntimeError(f"ConcatRA: retrieval_dict for split {mode} is missing")

        # train_vals: torch.Tensor = self.kb_dict["train"]["values"]
        # train_fut: torch.Tensor = self.kb_dict["train"]["futures"]

        # idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        # nn_idx_all = np.stack([nn_store[c, idx_b_np, :] for c in range(channels)], axis=0)
        # nn_idx_clamped = torch.from_numpy(nn_idx_all.astype(np.int64)).clamp(min=0)

        x_concat = torch.zeros((batch_size, self.concat_total_len, channels), dtype=torch.float32, device=device)
        # neighbor_hist_raw: Optional[torch.Tensor] = None
        # neighbor_fut_raw: Optional[torch.Tensor] = None

        # if return_neighbors:
        #     neighbor_hist_raw = torch.zeros((batch_size, seq_len, channels), dtype=torch.float32, device=device)
        #     neighbor_fut_raw = torch.zeros((batch_size, self.pred_len, channels), dtype=torch.float32, device=device)
        # Align cached KB tensors to (channels, samples, length) so a single gather covers all channels/batch.
        # train_hist = train_vals.permute(2, 0, 1).contiguous()
        # train_fut_perm = train_fut.permute(2, 0, 1).contiguous()

        # idx_hist = nn_idx_clamped.view(channels, -1)
        # hist_idx_exp = idx_hist.unsqueeze(-1).expand(-1, -1, seq_len)
        # nbr_hist = torch.gather(train_hist, 1, hist_idx_exp).view(channels, batch_size, self.topk, seq_len)

        # idx_fut = nn_idx_clamped.view(channels, -1)
        # fut_idx_exp = idx_fut.unsqueeze(-1).expand(-1, -1, self.pred_len)
        # nbr_fut = torch.gather(train_fut_perm, 1, fut_idx_exp).view(channels, batch_size, self.topk, self.pred_len)

        # Bring gathered neighbor tensors to (batch, channels, length) to mirror local statistics.
        # nbr_hist_first = nbr_hist[:, :, 0, :].to(device).permute(1, 0, 2).contiguous()
        # nbr_fut_first = nbr_fut[:, :, 0, :].to(device).permute(1, 0, 2).contiguous()

        # Per-sample/channel statistics shared across all timesteps in the future window.
        local_mean = x_stat.mean(dim=1)
        local_std = x_stat.std(dim=1).clamp_min(self.normalize_eps)
        # hist_mean = nbr_hist_first.mean(dim=-1)
        # hist_std = nbr_hist_first.std(dim=-1).clamp_min(self.normalize_eps)
        # fut_mean = nbr_fut_first.mean(dim=-1)
        # fut_std = nbr_fut_first.std(dim=-1).clamp_min(self.normalize_eps)

        mean_shift = local_mean
        std_shift = local_std

        # Normalize tensors so concatenation feeds comparable distributions into the backbone.
        cur_hist = x_in.permute(0, 2, 1)
        normalized_cur = (cur_hist - local_mean.unsqueeze(-1)) / local_std.unsqueeze(-1)
        normalized_cur_time_major = normalized_cur.permute(0, 2, 1)

        # normalized_neighbor_fut = (nbr_fut_first - fut_mean.unsqueeze(-1)) / fut_std.unsqueeze(-1)
        # normalized_neighbor_fut_time_major = normalized_neighbor_fut.permute(0, 2, 1)

        # Layout: [neighbor future (pred_len), current history (seq_len)].
        # x_concat[:, : self.pred_len, :].copy_(normalized_neighbor_fut_time_major)
        x_concat = normalized_cur_time_major

        # if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
        #     neighbor_hist_raw.copy_(nbr_hist_first.permute(0, 2, 1))
        #     neighbor_fut_raw.copy_(nbr_fut_first.permute(0, 2, 1))

        y_hat = self.model.forward(x_concat[:, -336:, :])
        y_hat = y_hat * std_shift.unsqueeze(1) + mean_shift.unsqueeze(1)

        # if return_neighbors:
        #     assert neighbor_hist_raw is not None and neighbor_fut_raw is not None
        #     return y_hat, neighbor_hist_raw, neighbor_fut_raw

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
