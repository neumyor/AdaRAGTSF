from typing import Optional, Tuple

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from zeta.nn import MambaBlock


class EinFFTText(nn.Module):
    """Frequency-domain mixer used inside Simba blocks."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.act = nn.SiLU()
        scale = 0.02
        self.freq_weight = nn.Parameter(
            scale * torch.randn(dim, dim, dtype=torch.complex64)
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        ffted = torch.fft.fft(x, dim=1)
        weight = self.freq_weight.to(ffted.dtype)
        freq = torch.einsum("bsd,df->bsf", ffted, weight)
        freq = torch.complex(self.act(freq.real), self.act(freq.imag))
        time = torch.fft.ifft(freq, dim=1).real
        return self.out_proj(time)


class SimbaBlock(nn.Module):
    """Two-stage block: Mamba mixer + EinFFT spectral refinement."""

    def __init__(
        self,
        dim: int,
        dropout: float,
        d_state: int,
        d_conv: int,
    ):
        super().__init__()
        self.norm_mamba = nn.LayerNorm(dim)
        self.norm_fft = nn.LayerNorm(dim)
        self.mamba = MambaBlock(
            dim=dim,
            depth=1,
            d_state=d_state,
            d_conv=d_conv,
        )
        self.einfft = EinFFTText(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm_mamba(x)
        x = self.mamba(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm_fft(x)
        x = self.einfft(x)
        x = self.dropout(x)
        return x + residual


class Model(nn.Module):
    """Simba forecaster adapted to RAFLib's time-series API."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(getattr(configs, "seq_len"))
        self.label_len = int(getattr(configs, "label_len", 0))
        self.pred_len = int(getattr(configs, "pred_len"))
        self.enc_in = int(getattr(configs, "enc_in"))
        self.c_out = int(getattr(configs, "c_out", self.enc_in))

        self.hidden_dim = int(getattr(configs, "d_model", 256))
        depth_cfg = int(getattr(configs, "simba_depth", getattr(configs, "depth", 4)))
        self.depth = max(1, depth_cfg)
        self.d_state = int(getattr(configs, "simba_d_state", getattr(configs, "d_state", 64)))
        self.d_conv = int(getattr(configs, "simba_d_conv", getattr(configs, "d_conv", 64)))
        self.dropout = float(getattr(configs, "dropout", 0.1))
        self.use_pos_emb = bool(getattr(configs, "use_pos_emb", True))
        self.context_len = self.seq_len + self.label_len + self.pred_len

        self.input_proj = nn.Linear(self.enc_in, self.hidden_dim)
        if self.use_pos_emb:
            ctx = max(1, self.context_len)
            self.pos_emb = nn.Parameter(
                torch.randn(1, ctx, self.hidden_dim) * 0.01
            )
        else:
            self.register_parameter("pos_emb", None)

        self.blocks = nn.ModuleList(
            [
                SimbaBlock(
                    dim=self.hidden_dim,
                    dropout=self.dropout,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                )
                for _ in range(self.depth)
            ]
        )

        self.final_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.c_out)

    @staticmethod
    def _normalize(x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        var = torch.var(x, dim=1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + 1e-5)
        return (x - mean) / std, mean, std

    @staticmethod
    def _denormalize(pred: Tensor, mean: Tensor, std: Tensor) -> Tensor:
        size = min(pred.size(-1), mean.size(-1))
        if size > 0:
            pred[..., :size] = pred[..., :size] * std[..., :size] + mean[..., :size]
        return pred

    def _concat_inputs(self, x_enc: Tensor, x_dec: Optional[Tensor]) -> Tensor:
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

    def _positional_encoding(self, seq_len: int) -> Optional[Tensor]:
        if not self.use_pos_emb or self.pos_emb is None:
            return None
        if seq_len <= self.pos_emb.size(1):
            return self.pos_emb[:, :seq_len, :]
        pos = self.pos_emb.transpose(1, 2)
        pos = F.interpolate(pos, size=seq_len, mode="linear", align_corners=False)
        return pos.transpose(1, 2)

    def forward(
        self,
        x_enc: Tensor,
        x_mark_enc: Optional[Tensor] = None,
        x_dec: Optional[Tensor] = None,
        x_mark_dec: Optional[Tensor] = None,
    ) -> Tensor:
        x_combined = self._concat_inputs(x_enc, x_dec)
        norm_enc, mean, std = self._normalize(x_enc)

        dec_tokens = x_combined[:, self.seq_len :, :]
        if dec_tokens.numel() > 0:
            norm_dec = (dec_tokens - mean) / std
            norm_seq = torch.cat([norm_enc, norm_dec], dim=1)
        else:
            norm_seq = norm_enc

        tokens = self.input_proj(norm_seq)
        if self.use_pos_emb and self.pos_emb is not None:
            pos = self._positional_encoding(tokens.size(1))
            if pos is not None:
                tokens = tokens + pos.to(tokens.dtype)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.final_norm(tokens)
        pred_norm = self.out_proj(tokens[:, -self.pred_len :, :])
        pred = self._denormalize(pred_norm, mean, std)
        return pred