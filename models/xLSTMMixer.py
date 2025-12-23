import enum
from typing import Optional, Tuple

import torch
import torch.nn as nn
from einops import pack, repeat, unpack, rearrange
from einops.layers.torch import Rearrange

try:
    from xlstm import (
        mLSTMBlockConfig,
        sLSTMBlockConfig,
        sLSTMLayerConfig,
        xLSTMBlockStack,
        xLSTMBlockStackConfig,
    )
except ImportError as exc:  # pragma: no cover - optional dependency guard
    xLSTMBlockStack = None  # type: ignore
    xLSTMBlockStackConfig = None  # type: ignore
    sLSTMBlockConfig = None  # type: ignore
    sLSTMLayerConfig = None  # type: ignore
    mLSTMBlockConfig = None  # type: ignore
    XLSTM_IMPORT_ERROR = exc
else:
    XLSTM_IMPORT_ERROR = None


__all__ = ["xLSTMMixer"]


class AblationMode(enum.Enum):
    FULL = "full"
    NLINEAR_ONLY = "nlinear-only"
    SLSTM_ONLY = "sLSTM-only"
    SLSTM_BACKCASTING = "sLSTM+Back"
    SLSTM_MEMORY = "sLSTM+Mem"
    SLSTM_MEMORY_BACK = "sLSTM+Mem+Back"
    FULL_MEM1 = "full-mem1"
    FULL_MEM2 = "full-mem2"
    FULL_MEM3 = "full-mem3"
    FULL_MEM4 = "full-mem4"
    FULL_NO_MEMORY = "full-no-memory"
    FULL_NO_BACKCAST = "full-no-backcast"
    FULL_TIME = "full-time"
    FULL_NO_MEMORY_BACKCAST = "full-no-memory-backcast"
    FULL_TIME_NO_MEMORY = "full-time-no-memory"
    FULL_TIME_NO_BACKCAST = "full-time-no-backcast"
    FULL_TIME_NO_MEMORY_BACKCAST = "full-time-no-memory-backcast"
    NLINEAR_MLSTM = "nLinear+mLSTM+Mem+Back"

    @property
    def no_timemixing(self) -> bool:
        return self in {
            AblationMode.SLSTM_ONLY,
            AblationMode.SLSTM_MEMORY,
            AblationMode.SLSTM_BACKCASTING,
            AblationMode.SLSTM_MEMORY_BACK,
        }

    @property
    def no_memory(self) -> bool:
        return self in {
            AblationMode.NLINEAR_ONLY,
            AblationMode.SLSTM_ONLY,
            AblationMode.SLSTM_BACKCASTING,
            AblationMode.FULL_NO_MEMORY,
            AblationMode.FULL_NO_MEMORY_BACKCAST,
            AblationMode.FULL_TIME_NO_MEMORY,
            AblationMode.FULL_TIME_NO_MEMORY_BACKCAST,
        }

    @property
    def in_time_mode(self) -> bool:
        return self in {
            AblationMode.FULL_TIME,
            AblationMode.FULL_TIME_NO_MEMORY,
            AblationMode.FULL_TIME_NO_BACKCAST,
            AblationMode.FULL_TIME_NO_MEMORY_BACKCAST,
        }

    @property
    def no_backcast(self) -> bool:
        return self in {
            AblationMode.NLINEAR_ONLY,
            AblationMode.SLSTM_ONLY,
            AblationMode.SLSTM_MEMORY,
            AblationMode.FULL_NO_BACKCAST,
            AblationMode.FULL_NO_MEMORY_BACKCAST,
            AblationMode.FULL_TIME_NO_BACKCAST,
            AblationMode.FULL_TIME_NO_MEMORY_BACKCAST,
        }


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y: torch.Tensor, stats: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mu, sigma = stats
        if self.affine:
            return (y - self.bias) / self.weight * sigma + mu
        return y * sigma + mu


class _MovingAverage(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = _MovingAverage(kernel_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return residual, moving_mean


class _xLSTMMixerCore(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        xlstm_embedding_dim: int,
        num_mem_tokens: int,
        num_tokens_per_variate: int,
        xlstm_dropout: float,
        xlstm_conv1d_kernel_size: int,
        xlstm_num_heads: int,
        xlstm_num_blocks: int,
        backcast: bool,
        packing: int,
        backbone: str,
        ablation_mode: AblationMode,
        decomposition_kernel: int,
    ) -> None:
        super().__init__()
        if xLSTMBlockStack is None:
            raise ImportError(
                "xLSTMMixer requires the `xlstm` package. Install it via `pip install xlstm` or "
                "place the upstream repository on PYTHONPATH."
            ) from XLSTM_IMPORT_ERROR

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.xlstm_embedding_dim = xlstm_embedding_dim
        self.num_mem_tokens = num_mem_tokens
        self.num_tokens_per_variate = num_tokens_per_variate
        self.xlstm_dropout = xlstm_dropout
        self.xlstm_conv1d_kernel_size = xlstm_conv1d_kernel_size
        self.xlstm_num_heads = xlstm_num_heads
        self.xlstm_num_blocks = xlstm_num_blocks
        self.backcast = backcast
        self.packing = packing
        self.backbone = backbone
        self.ablation_mode = ablation_mode

        self.mem_tokens = (
            nn.Parameter(torch.randn(num_mem_tokens, xlstm_embedding_dim) * 0.01)
            if num_mem_tokens > 0
            else None
        )

        slstm_config = sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                num_heads=xlstm_num_heads, conv1d_kernel_size=xlstm_conv1d_kernel_size
            )
        )

        if ablation_mode == AblationMode.FULL_TIME:
            embedding_dim = enc_in * num_tokens_per_variate + num_mem_tokens
            context_length = xlstm_embedding_dim * packing
        else:
            embedding_dim = xlstm_embedding_dim * packing
            context_length = enc_in * num_tokens_per_variate + num_mem_tokens

        stack_config = xLSTMBlockStackConfig(
            mlstm_block=(mLSTMBlockConfig() if ablation_mode == AblationMode.NLINEAR_MLSTM else None),
            slstm_block=slstm_config,
            num_blocks=xlstm_num_blocks,
            embedding_dim=embedding_dim,
            add_post_blocks_norm=True,
            dropout=xlstm_dropout,
            bias=True,
            slstm_at=[] if ablation_mode == AblationMode.NLINEAR_MLSTM else "all",
            context_length=context_length,
        )
        self.xlstm = xLSTMBlockStack(stack_config)

        if not ablation_mode.no_timemixing:
            self.pre_encoding = nn.Linear(pred_len, xlstm_embedding_dim)
        else:
            self.pre_encoding = nn.Linear(seq_len, xlstm_embedding_dim)

        self.mlp_in = nn.Sequential(
            nn.Linear(seq_len, pred_len * num_tokens_per_variate),
        )
        self.mlp_in_trend = nn.Sequential(
            nn.Linear(seq_len, pred_len * num_tokens_per_variate),
        )

        if backcast:
            self.fc = nn.Linear(self.xlstm_embedding_dim * 2, self.pred_len)
        else:
            self.fc = nn.Linear(self.xlstm_embedding_dim, self.pred_len)

        self.decomposition = SeriesDecomposition(decomposition_kernel)
        self.seq_var_2_var_seq = Rearrange("batch seq var -> batch var seq")
        self.var_seq_2_seq_var = Rearrange("batch var seq -> batch seq var")
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc: torch.Tensor, x_mark_enc: Optional[torch.Tensor] = None) -> torch.Tensor:
        del x_mark_enc  # not used

        if self.ablation_mode.no_timemixing:
            x_pre_forecast = self.seq_var_2_var_seq(x_enc)
        elif self.backbone == "nlinear":
            seq_last = x_enc[:, -1:, :].detach()
            x = x_enc - seq_last
            x = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)
            x_pre_forecast = x + seq_last
            x_pre_forecast = self.seq_var_2_var_seq(x_pre_forecast)

            if self.ablation_mode == AblationMode.NLINEAR_ONLY:
                x_pre_forecast = self.pre_encoding(x_pre_forecast)
                empty_view = torch.zeros_like(x_pre_forecast)
                x = torch.cat((x_pre_forecast, empty_view), dim=-1)
                x = self.fc(x)
                x = self.var_seq_2_seq_var(x)
                return x
        else:
            seasonal_init, trend_init = self.decomposition(x_enc)
            seasonal_init = self.seq_var_2_var_seq(seasonal_init)
            trend_init = self.seq_var_2_var_seq(trend_init)

            seasonal_init = self.mlp_in(seasonal_init)
            trend_init = self.mlp_in_trend(trend_init)
            x_pre_forecast = seasonal_init + trend_init

        x = self.pre_encoding(x_pre_forecast)

        if self.packing > 1:
            vars_total = x.shape[1]
            if vars_total % self.packing != 0:
                raise ValueError(
                    f"packing={self.packing} must be a divisor of variable dimension ({vars_total})"
                )
            x = rearrange(x, "b (n var) seq -> b var (seq n)", n=self.packing)

        mem_ps = None
        if self.mem_tokens is not None and not self.ablation_mode.no_memory:
            m = repeat(self.mem_tokens, "m d -> b m d", b=x.shape[0])
            x, mem_ps = pack([m, x], "b * d")

        if self.ablation_mode.in_time_mode:
            x = x.permute(0, 2, 1)

        dim = 1 if self.ablation_mode.in_time_mode else -1
        if self.backcast and not self.ablation_mode.no_backcast:
            x_reversed = torch.flip(x, [dim])
            x_bwd = self.xlstm(x_reversed)
        else:
            x_bwd = None

        x = self.xlstm(x)

        if self.backcast:
            if self.ablation_mode.no_backcast:
                x = torch.cat((x, torch.zeros_like(x)), dim=dim)
            else:
                x = torch.cat((x, x_bwd), dim=dim)

        if self.ablation_mode.in_time_mode:
            x = x.permute(0, 2, 1)

        if self.mem_tokens is not None and not self.ablation_mode.no_memory and mem_ps is not None:
            _, x = unpack(x, mem_ps, "b * d")

        if self.packing > 1:
            x = rearrange(x, "b var (seq n) -> b (var n) seq", n=self.packing)

        x = self.fc(x)
        x = self.var_seq_2_seq_var(x)
        return x


class Model(nn.Module):
    """PhaseFormer-compatible LightningModule wrapper around the xLSTM-Mixer backbone."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)

        self.xlstm_embedding_dim = int(getattr(configs, "xlstm_embedding_dim", 256))
        self.num_mem_tokens = int(getattr(configs, "num_mem_tokens", 0))
        self.num_tokens_per_variate = int(getattr(configs, "num_tokens_per_variate", 1))
        self.xlstm_dropout = float(getattr(configs, "xlstm_dropout", 0.1))
        self.xlstm_conv1d_kernel_size = int(getattr(configs, "xlstm_conv1d_kernel_size", 0))
        self.xlstm_num_heads = int(getattr(configs, "xlstm_num_heads", 8))
        self.xlstm_num_blocks = int(getattr(configs, "xlstm_num_blocks", 1))
        self.backcast = bool(getattr(configs, "backcast", True))
        self.packing = int(getattr(configs, "packing", 1))
        self.backbone = str(getattr(configs, "backbone", "nlinear")).lower()
        self.decomposition_kernel = int(getattr(configs, "decomposition_kernel", 25))

        ablation_value = getattr(configs, "ablation_mode", AblationMode.FULL.value)
        self.ablation_mode = self._parse_ablation_mode(ablation_value)

        self.use_revin = bool(getattr(configs, "use_revin", True))
        self.revin_eps = float(getattr(configs, "revin_eps", 1e-5))
        self.revin_affine = bool(getattr(configs, "revin_affine", False))
        if self.use_revin:
            self.revin = RevIN(self.enc_in, eps=self.revin_eps, affine=self.revin_affine)
        else:
            self.revin = None

        self.core = _xLSTMMixerCore(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            enc_in=self.enc_in,
            xlstm_embedding_dim=self.xlstm_embedding_dim,
            num_mem_tokens=self.num_mem_tokens,
            num_tokens_per_variate=self.num_tokens_per_variate,
            xlstm_dropout=self.xlstm_dropout,
            xlstm_conv1d_kernel_size=self.xlstm_conv1d_kernel_size,
            xlstm_num_heads=self.xlstm_num_heads,
            xlstm_num_blocks=self.xlstm_num_blocks,
            backcast=self.backcast,
            packing=self.packing,
            backbone=self.backbone,
            ablation_mode=self.ablation_mode,
            decomposition_kernel=self.decomposition_kernel,
        )

    @staticmethod
    def _parse_ablation_mode(value) -> AblationMode:
        if isinstance(value, AblationMode):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            for mode in AblationMode:
                if mode.value.lower() == normalized:
                    return mode
        raise ValueError(f"Unsupported ablation_mode value: {value}")

    def forward(
        self,
        x_enc: torch.Tensor,
        x_mark_enc: Optional[torch.Tensor] = None,
        x_dec: Optional[torch.Tensor] = None,
        x_mark_dec: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del x_dec, x_mark_dec, args, kwargs
        x = x_enc.float()
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self.revin is not None:
            x, stats = self.revin.normalize(x)

        preds = self.core(x, x_mark_enc)

        if self.revin is not None and stats is not None:
            preds = self.revin.denormalize(preds, stats)
        return preds
