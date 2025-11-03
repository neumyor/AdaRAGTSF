import torch
import torch.nn as nn
from typing import Optional


class RevIN(nn.Module):
    """
    Reversible Instance Normalization over time (per-sample, per-variable).
    Matches the minimal interface used in PhaseFormer for normalize/denormalize.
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


class Model(nn.Module):
    """
    SimpleLinear: two-layer linear forecaster per variable, no retrieval.

    - Encoder: Linear(seq_len -> hidden_dim)
    - Decoder: Linear(hidden_dim -> pred_len)
    - Shared weights across variables; applied independently per channel
    - Forward interface mirrors PhaseFormer for plug-in compatibility:
      forward(x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None) -> y_hat
    """

    def __init__(self, configs):
        super().__init__()

        # Core shapes
        self.seq_len: int = int(getattr(configs, 'seq_len'))
        self.pred_len: int = int(getattr(configs, 'pred_len'))
        self.enc_in: int = int(getattr(configs, 'enc_in'))
        self.c_out: int = int(getattr(configs, 'c_out', self.enc_in))

        # Model dims
        self.hidden_dim: int = int(getattr(configs, 'hidden_dim', 128))
        self.max_encode_batch: int = int(getattr(configs, 'max_encode_batch', 2048))

        # RevIN (optional; follows PhaseFormer flags)
        self.use_revin: bool = bool(getattr(configs, 'use_revin', True))
        self.revin_affine: bool = bool(getattr(configs, 'revin_affine', False))
        self.revin_eps: float = float(getattr(configs, 'revin_eps', 1e-5))
        if self.use_revin:
            self.revin = RevIN(num_features=self.enc_in, eps=self.revin_eps, affine=self.revin_affine)

        # Task name for experiment routing
        self.task_name: str = getattr(configs, 'task_name', 'long_term_forecast')

        # Shared encoder/decoder across variables
        self.encoder = nn.Linear(self.seq_len, self.hidden_dim)
        self.decoder = nn.Linear(self.hidden_dim, self.pred_len)

    def _encode_batch(self, x_bl: torch.Tensor) -> torch.Tensor:
        """
        x_bl: (B*, L)
        Returns: (B*, hidden_dim)
        Chunked by max_encode_batch to reduce peak memory.
        """
        B = x_bl.shape[0]
        if B <= self.max_encode_batch:
            return self.encoder(x_bl)
        outs = []
        for s in range(0, B, self.max_encode_batch):
            e = min(B, s + self.max_encode_batch)
            outs.append(self.encoder(x_bl[s:e]))
        return torch.cat(outs, dim=0)

    def forward(self, x_enc: torch.Tensor, x_mark_enc: Optional[torch.Tensor] = None,
                x_dec: Optional[torch.Tensor] = None, x_mark_dec: Optional[torch.Tensor] = None,
                *args, **kwargs) -> torch.Tensor:
        """
        Inputs:
          - x_enc: (B, seq_len, C)
        Output:
          - y_hat: (B, pred_len, C)
        Notes:
          - Decoder inputs and time marks are ignored in this simple baseline.
        """
        assert x_enc.dim() == 3, 'x_enc must be (B, L, C)'

        # 1) Optional RevIN
        if self.use_revin:
            x_in, stats = self.revin.normalize(x_enc.float())
        else:
            x_in, stats = x_enc.float(), None

        # 2) Encode per-channel with shared weights (vectorized over B*C)
        B, L, C = x_in.shape
        x_bc = x_in.permute(0, 2, 1).contiguous().view(B * C, L)  # (B*C, L)
        h_bc = self._encode_batch(x_bc)  # (B*C, hidden_dim)

        # 3) Decode to predictions per-channel, then reshape back
        y_bc = self.decoder(h_bc)  # (B*C, pred_len)
        y_bcp = y_bc.view(B, C, self.pred_len).permute(0, 2, 1).contiguous()  # (B, pred_len, C)

        # 4) Optional denormalization
        if self.use_revin and stats is not None:
            y_hat = self.revin.denormalize(y_bcp, stats)
        else:
            y_hat = y_bcp

        # If c_out differs, slice or project; here we assume enc_in==c_out in standard configs.
        if self.c_out != C:
            # fallback: slice or pad to match c_out
            if self.c_out < C:
                y_hat = y_hat[:, :, : self.c_out]
            else:
                pad = torch.zeros((B, self.pred_len, self.c_out - C), dtype=y_hat.dtype, device=y_hat.device)
                y_hat = torch.cat([y_hat, pad], dim=2)

        return y_hat


