import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RevIN(nn.Module):
    """Reversible Instance Normalization (与其它模型保持接口统一).
    输入 (B, L, C) 在时间维度 L 上做归一化, 保存统计以便反归一化。
    """
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):  # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):  # y: (B, L', C)
        mu, sigma = stats
        return y * sigma + mu


class EmbLayer(nn.Module):

    def __init__(self, patch_len, patch_step, seq_len, d_model):
        super().__init__()
        self.patch_len = patch_len
        self.patch_step = patch_step

        patch_num = int((seq_len - patch_len) / patch_step + 1)
        self.d_model = d_model // patch_num
        self.ff = nn.Sequential(
            nn.Linear(patch_len, self.d_model),
        )
        self.flatten = nn.Flatten(start_dim=-2)

        self.ff_1 = nn.Sequential(
            nn.Linear(self.d_model * patch_num, d_model),
        )

    def forward(self, x):
        B, V, L = x.shape
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_step)
        x = self.ff(x)
        x = self.flatten(x)

        x = self.ff_1(x)
        return x


class Emb(nn.Module):

    def __init__(self, seq_len, d_model, patch_len=[48, 24, 12, 6]):
        super().__init__()
        patch_step = patch_len
        d_model = d_model // 4
        self.EmbLayer_1 = EmbLayer(patch_len[0], patch_step[0] // 2, seq_len, d_model)
        self.EmbLayer_2 = EmbLayer(patch_len[1], patch_step[1] // 2, seq_len, d_model)
        self.EmbLayer_3 = EmbLayer(patch_len[2], patch_step[2] // 2, seq_len, d_model)
        self.EmbLayer_4 = EmbLayer(patch_len[3], patch_step[3] // 2, seq_len, d_model)

    def forward(self, x):
        s_x1 = self.EmbLayer_1(x)
        s_x2 = self.EmbLayer_2(x)
        s_x3 = self.EmbLayer_3(x)
        s_x4 = self.EmbLayer_4(x)
        s_out = torch.cat([s_x1, s_x2, s_x3, s_x4], -1)
        return s_out


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, :, 0:1].repeat(1, 1, (self.kernel_size - 1) // 2)
        end = x[:, :, -1:].repeat(1, 1, (self.kernel_size - 1) // 2)
        x = torch.cat([front, x, end], dim=-1)

        x = self.avg(x)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class PatchMLPModel(nn.Module):

    """PatchMLP 统一接口版本。
    forward(x_enc: (B, seq_len, C)) -> (B, pred_len, C_out)
    使用 RevIN 选项与其它模型一致；兼容旧配置 use_norm。"""

    def __init__(self, configs):
        super().__init__()

        # 基础形状
        self.seq_len: int = int(getattr(configs, 'seq_len'))
        self.pred_len: int = int(getattr(configs, 'pred_len'))
        self.enc_in: int = int(getattr(configs, 'enc_in'))
        self.c_out: int = int(getattr(configs, 'c_out', self.enc_in))

        # 结构参数
        self.d_model: int = int(getattr(configs, 'd_model', 256))
        self.e_layers: int = int(getattr(configs, 'e_layers', 2))
        self.patch_len_list = getattr(configs, 'patch_len', [48, 24, 12, 6])

        # 标志参数
        self.output_attention: bool = bool(getattr(configs, 'output_attention', False))
        # 兼容旧的 use_norm -> 新的 use_revin
        self.use_revin: bool = bool(getattr(configs, 'use_revin', getattr(configs, 'use_norm', True)))
        self.revin_affine: bool = bool(getattr(configs, 'revin_affine', False))
        self.revin_eps: float = float(getattr(configs, 'revin_eps', 1e-5))
        if self.use_revin:
            self.revin = RevIN(self.enc_in, eps=self.revin_eps, affine=self.revin_affine)
        else:
            self.revin = None

        # 分解组件
        self.decompsition = series_decomp(int(getattr(configs, 'decomp_kernel', 13)))

        # Embedding（内部会均分 d_model）
        self.emb = Emb(self.seq_len, self.d_model, patch_len=self.patch_len_list)

        # 两组 Encoder 层（季节与趋势）
        self.seasonal_layers = nn.ModuleList(
            [Encoder(self.d_model, self.enc_in) for _ in range(self.e_layers)]
        )
        self.trend_layers = nn.ModuleList(
            [Encoder(self.d_model, self.enc_in) for _ in range(self.e_layers)]
        )

        # 投影到预测长度
        self.projector = nn.Linear(self.d_model, self.pred_len, bias=True)

        # 任务名（统计用途）
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')

    # ------------------ 内部辅助 ------------------
    def _norm(self, x: torch.Tensor):  # x: (B, L, C)
        if self.use_revin and self.revin is not None:
            return self.revin.normalize(x)
        # 兼容关闭 RevIN：返回原值与虚拟统计
        return x.float(), None

    def _denorm(self, y: torch.Tensor, stats):  # y: (B, L', C)
        if self.use_revin and self.revin is not None and stats is not None:
            return self.revin.denormalize(y, stats)
        return y

    def forecast(self, x_enc: torch.Tensor) -> torch.Tensor:
        """核心预测路径。
        输入: x_enc (B, seq_len, C)
        输出: (B, pred_len, C_out)
        """
        assert x_enc.dim() == 3, 'x_enc 必须是 (B, L, C)'
        B, L, C = x_enc.shape
        assert L == self.seq_len, f'seq_len 不匹配: 输入 {L}, 期望 {self.seq_len}'
        assert C == self.enc_in, f'enc_in 不匹配: 输入 {C}, 期望 {self.enc_in}'

        x_in, stats = self._norm(x_enc.float())  # (B, L, C)

        # 变换为 (B, C, L) 供 Patch Embedding 使用
        x = x_in.permute(0, 2, 1).contiguous()
        x = self.emb(x)  # (B, C, d_model)

        seasonal_init, trend_init = self.decompsition(x)  # 分解 (B,C,d_model)
        for mod in self.seasonal_layers:
            seasonal_init = mod(seasonal_init)
        for mod in self.trend_layers:
            trend_init = mod(trend_init)
        x = seasonal_init + trend_init  # (B,C,d_model)

        dec_out = self.projector(x)  # (B, C, pred_len)
        dec_out = dec_out.permute(0, 2, 1).contiguous()  # (B, pred_len, C)

        dec_out = self._denorm(dec_out, stats)

        # c_out 处理
        if self.c_out != C:
            if self.c_out < C:
                dec_out = dec_out[:, :, : self.c_out]
            else:
                pad = torch.zeros((B, self.pred_len, self.c_out - C), device=dec_out.device, dtype=dec_out.dtype)
                dec_out = torch.cat([dec_out, pad], dim=2)
        return dec_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        dec_out = self.forecast(x_enc)
        # 直接输出 (B, pred_len, c_out)
        return dec_out


class Model(PatchMLPModel):
    """顶层导出类，保持与其它模型一致的名称。"""
    def __init__(self, configs):
        super().__init__(configs)


class Encoder(nn.Module):

    def __init__(self, d_model, enc_in):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(0.1)
        )

        self.ff2 = nn.Sequential(nn.Linear(enc_in, enc_in), nn.GELU(), nn.Dropout(0.1))

    def forward(self, x):

        y_0 = self.ff1(x)
        y_0 = y_0 + x
        y_0 = self.norm1(y_0)
        y_1 = y_0.permute(0, 2, 1)
        y_1 = self.ff2(y_1)
        y_1 = y_1.permute(0, 2, 1)
        y_2 = y_1 * y_0 + x
        y_2 = self.norm1(y_2)

        return y_2
