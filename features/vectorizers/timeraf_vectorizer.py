from __future__ import annotations

from typing import Iterable, Tuple
import numpy as np
import torch

from contracts.vectorizer import IVectorizer
from models import PhaseFormer as PhaseFormerMod


class TimeRAFVectorizer(IVectorizer):
    """
    Vectorizer for TimeRAF that derives window embeddings from a frozen PhaseFormer backbone.

    For an input window x (S=seq_len, C channels), we compute the latent Z (B=1,C,L,D)
    before the PhaseFormer predictor, then rearrange to h with shape (n=L, d=C*D).
    The retrieval vector v is the flattened h (length L*C*D), not a pooled mean.
    """

    def __init__(self, phaseformer: PhaseFormerMod.Model, seq_len: int, channels: int) -> None:
        self.phaseformer = phaseformer.eval()
        self.seq_len = seq_len
        self.channels = channels
        # Defer device placement to caller; keep PhaseFormer on CPU and move per-call as needed
        self.device = torch.device('cpu')
        self.phaseformer.to(self.device)

        self.period_len = self.phaseformer.period_len
        self.latent_dim = self.phaseformer.latent_dim

    @property
    def dim(self) -> int:
        # retrieval vector v dimension (flattened h): L*C*D
        return self.period_len * self.channels * self.latent_dim

    @torch.no_grad()
    def _latent_Z(self, item_np: np.ndarray) -> torch.Tensor:
        # item_np: (S, C)
        pf = self.phaseformer
        # Always construct on CPU to avoid implicit GPU pinning; caller controls device for heavy compute
        x = torch.tensor(item_np, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,S,C)
        if pf.use_revin:
            x_in, _ = pf.revin.normalize(x)
        else:
            x_in = x
        x_ch_first = x_in.permute(0, 2, 1).contiguous()  # (1,C,S)
        if pf.pad_seq_len > 0:
            x_ch_first = torch.nn.functional.pad(x_ch_first, (0, pf.pad_seq_len), mode="circular")
        B, C, L_total = x_ch_first.shape
        x_periods = x_ch_first.view(B, C, pf.num_periods_input, pf.period_len)
        phase_series = pf._to_phase_series(x_periods)  # (1,C,L,P_in)
        Z = pf.embedding(phase_series)
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(pf.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(pf.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in
        return Z.squeeze(0).detach().cpu()  # (C,L,D)

    @torch.no_grad()
    def latent_h_and_v(self, item_np: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Returns:
          h: (n=L, d=C*D) torch.Tensor on CPU
          v: (L*C*D,) numpy array (flattened h)
        """
        Z = self._latent_Z(item_np)  # (C,L,D)
        C, L, D = Z.shape
        h = Z.permute(1, 0, 2).contiguous().view(L, C * D)  # (L, C*D)
        v = h.reshape(-1).numpy().astype(np.float32)
        return h, v

    def fit(self, data) -> "TimeRAFVectorizer":
        return self

    def encode(self, items: Iterable[np.ndarray]) -> np.ndarray:
        vecs = [self.encode_one(x) for x in items]
        return np.stack(vecs, axis=0) if len(vecs) > 0 else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, item: np.ndarray) -> np.ndarray:
        _, v = self.latent_h_and_v(item)
        return v


