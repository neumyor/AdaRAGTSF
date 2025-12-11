import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from titans_pytorch.neural_memory import NeuralMemory, NeuralMemState



class TitansBlock(nn.Module):
    """Single Titans block combining NeuralMemory, MHA, and FFN."""

    def __init__(self, dim: int, num_heads: int, dropout: float, mem_kwargs: Dict):
        super().__init__()
        self.memory_norm = nn.LayerNorm(dim)
        self.memory = NeuralMemory(dim=dim, **mem_kwargs)
        self.memory_dropout = nn.Dropout(dropout)

        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mem_state: Optional[NeuralMemState] = None,
        detach_mem_state: bool = False,
    ) -> Tuple[torch.Tensor, NeuralMemState]:
        """
        Args:
            x: [B, N, D]
            mem_state: 上一次该层的 NeuralMemState（可以为 None）
            detach_mem_state: 若为 True，则在内部对返回的 state 做 detach，
                              避免跨很多 step 的计算图累积（适合长序列推理）
        """
        # long-term memory 分支
        mem_in = self.memory_norm(x)
        mem_out, mem_state = self.memory(
            mem_in,
            state=mem_state,
            detach_mem_state=detach_mem_state,
        )
        x = x + self.memory_dropout(mem_out)

        # 短期记忆（MHA）
        attn_in = self.attn_norm(x)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        x = x + self.attn_dropout(attn_out)

        # FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x, mem_state


class Model(nn.Module):
    """Titans-based forecaster adapted for RAFLib's interface."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(getattr(configs, 'seq_len'))
        self.label_len = int(getattr(configs, 'label_len', 0))
        self.pred_len = int(getattr(configs, 'pred_len'))
        self.enc_in = int(getattr(configs, 'enc_in'))
        self.c_out = int(getattr(configs, 'c_out', self.enc_in))

        self.hidden_dim = int(getattr(configs, 'd_model', 256))
        self.depth = int(getattr(configs, 'titans_depth', 3))
        self.num_heads = int(getattr(configs, 'n_heads', getattr(configs, 'heads', 8)))
        self.dropout = float(getattr(configs, 'dropout', 0.1))

        self.mem_kwargs = self._build_memory_kwargs(configs)

        self.input_proj = nn.Linear(self.enc_in, self.hidden_dim)
        max_tokens = self.seq_len + self.label_len + self.pred_len
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, self.hidden_dim) * 0.01)

        self.layers = nn.ModuleList([
            TitansBlock(self.hidden_dim, self.num_heads, self.dropout, self.mem_kwargs)
            for _ in range(self.depth)
        ])

        self.final_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.c_out)

    def _build_memory_kwargs(self, configs) -> dict:
        chunk_size = int(getattr(configs, 'titans_mem_chunk', 16))
        mem_heads = int(getattr(configs, 'titans_mem_heads', 1))
        return {
            'chunk_size': chunk_size,
            'dim_head': max(16, self.hidden_dim // max(1, mem_heads)),
            'heads': mem_heads,
            'default_step_transform_max_lr': float(getattr(configs, 'titans_mem_max_lr', 1e-2)),
            'per_parameter_lr_modulation': bool(getattr(configs, 'titans_mem_per_param_lr', False)),
            'momentum': bool(getattr(configs, 'titans_mem_use_momentum', True)),
            'momentum_order': int(getattr(configs, 'titans_mem_momentum_order', 1)),
            'num_kv_per_token': int(getattr(configs, 'titans_mem_num_kv', 1)),
            'qkv_receives_diff_views': bool(getattr(configs, 'titans_mem_qkv_diff_views', False)),
            'accept_weight_residual': bool(getattr(configs, 'titans_mem_weight_residual', False)),
            'default_model_kwargs': {
                'depth': int(getattr(configs, 'titans_mem_mlp_depth', 2)),
                'expansion_factor': float(getattr(configs, 'titans_mem_mlp_expansion', 4.0)),
            },
        }

    @staticmethod
    def _normalize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True).detach()
        var = torch.var(x, dim=1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + 1e-5).detach()
        return (x - mean) / std, mean, std

    @staticmethod
    def _denormalize(pred: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        shared = min(pred.size(-1), mean.size(-1))
        if shared > 0:
            pred[..., :shared] = pred[..., :shared] * std[..., :shared]
            pred[..., :shared] = pred[..., :shared] + mean[..., :shared]
        return pred

    def _concat_inputs(self, x_enc: torch.Tensor, x_dec: torch.Tensor | None) -> torch.Tensor:
        if x_dec is None:
            pad = self.label_len + self.pred_len
            zeros = torch.zeros(
                x_enc.size(0),
                pad,
                x_enc.size(-1),
                device=x_enc.device,
                dtype=x_enc.dtype,
            )
            x_dec = zeros
        return torch.cat([x_enc, x_dec], dim=1)

    def _positional_encoding(self, seq_len: int) -> torch.Tensor:
        if seq_len <= self.pos_emb.size(1):
            return self.pos_emb[:, :seq_len, :]
        # Linear interpolate when we need longer contexts than trained length
        pos = self.pos_emb.transpose(1, 2)
        pos = nn.functional.interpolate(pos, size=seq_len, mode='linear', align_corners=False)
        return pos.transpose(1, 2)

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: torch.Tensor | None = None,
        x_dec: torch.Tensor | None = None,
        x_mark_dec: torch.Tensor | None = None,
        mem_cache: Optional[List[Optional[NeuralMemState]]] = None,
        return_mem_cache: bool = False,
        detach_mem_state: bool = False,
    ):
        """
        Args:
            x_enc: [B, seq_len, C]
            x_dec: [B, label_len + pred_len, C] or None
            mem_cache:
                - None: 不使用历史记忆（每层 mem_state= None）
                - List[NeuralMemState | None]: 按层提供上一轮的记忆状态，
                  长度应为 self.depth
            return_mem_cache:
                - True: 返回 (pred, next_mem_cache)
                - False: 只返回 pred
            detach_mem_state:
                - True: 在传递 mem_state 跨多次 forward 时切断计算图（适合长序列推理）
                - False: 完整保留计算图（适合单次长序列训练）

        与 MAC 实现类似，这里的 mem_cache 就是“neural_mem_caches”的精简版本：
        只存各层的 NeuralMemState，不考虑 KVCache 和 seq_index。
        """
        # 拼 encoder + decoder
        x_combined = self._concat_inputs(x_enc, x_dec)
        norm_enc, mean, std = self._normalize(x_enc)

        dec_tokens = x_combined[:, self.seq_len :, :]
        if dec_tokens.numel() > 0:
            norm_dec = (dec_tokens - mean) / std
            norm_seq = torch.cat([norm_enc, norm_dec], dim=1)
        else:
            norm_seq = norm_enc

        tokens = self.input_proj(norm_seq)
        tokens = tokens + self._positional_encoding(tokens.size(1))

        # 处理 mem_cache：如果没给，则全部为 None
        if mem_cache is None:
            mem_cache = [None] * len(self.layers)
        # 容错：长度不对就截断 / 补 None
        if len(mem_cache) < len(self.layers):
            mem_cache = list(mem_cache) + [None] * (len(self.layers) - len(mem_cache))
        elif len(mem_cache) > len(self.layers):
            mem_cache = mem_cache[:len(self.layers)]

        prev_states_iter = iter(mem_cache)
        next_mem_cache: List[NeuralMemState] = []

        # 逐层传递 mem_state
        for layer in self.layers:
            prev_state = next(prev_states_iter, None)
            tokens, new_state = layer(
                tokens,
                mem_state=prev_state,
                detach_mem_state=detach_mem_state,
            )
            next_mem_cache.append(new_state)

        tokens = self.final_norm(tokens)
        pred_norm = self.out_proj(tokens[:, -self.pred_len :, :])

        pred = self._denormalize(pred_norm, mean, std)

        if return_mem_cache:
            return pred, next_mem_cache

        return pred