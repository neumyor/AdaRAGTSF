from __future__ import annotations

from typing import Iterable, Tuple
import numpy as np
import torch

from contracts.vectorizer import IVectorizer
from models import PhaseFormer as PhaseFormerMod


class PhaseFormerVectorizer(IVectorizer):
    """
    Vectorizer that uses a trained PhaseFormer to produce latent Z before predictor
    and flattens Z as the retrieval vector.

    Z shape per item: (C, L, D) where L = period_len
    Encoded vector: (C*L*D,)
    """

    def __init__(self, phaseformer: PhaseFormerMod.Model, seq_len: int, channels: int) -> None:
        self.phaseformer = phaseformer.eval()
        self.seq_len = seq_len
        self.channels = channels
        # Prefer GPU for deep model inference
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.phaseformer.to(self.device)

        # derive dim from model attributes
        self.period_len = self.phaseformer.period_len
        self.latent_dim = self.phaseformer.latent_dim

    @property
    def dim(self) -> int:
        return self.channels * self.period_len * self.latent_dim

    def fit(self, data) -> "PhaseFormerVectorizer":
        return self

    @torch.no_grad()
    def _latent_from_seq(self, item_np: np.ndarray) -> torch.Tensor:
        # item_np: (S, C)
        pf = self.phaseformer
        x = torch.tensor(item_np, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,S,C)

        # Step 1: RevIN
        if pf.use_revin:
            x_in, _ = pf.revin.normalize(x)
        else:
            x_in = x

        # Step 2: no fusion across channels
        x_fused = x_in  # (1,S,C)

        # Step 3: ring padding
        x_ch_first = x_fused.permute(0, 2, 1).contiguous()  # (1,C,L)
        if pf.pad_seq_len > 0:
            x_ch_first = torch.nn.functional.pad(x_ch_first, (0, pf.pad_seq_len), mode="circular")

        # Step 4: split to periods (1,C,P_in,L)
        B, C, L_total = x_ch_first.shape
        x_periods = x_ch_first.view(B, C, pf.num_periods_input, pf.period_len)

        # Step 5: to phase view (1,C,L,P_in)
        phase_series = pf._to_phase_series(x_periods)

        # Step 6: embedding -> routing to get Z (1,C,L,D)
        Z = pf.embedding(phase_series)
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(pf.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(pf.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in

        return Z.squeeze(0).cpu()  # (C,L,D) on CPU for retrieval/indexing

    def encode(self, items: Iterable[np.ndarray]) -> np.ndarray:
        vecs = [self.encode_one(x) for x in items]
        return np.stack(vecs, axis=0) if len(vecs) > 0 else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, item: np.ndarray) -> np.ndarray:
        Z = self._latent_from_seq(item)  # (C,L,D)
        return Z.reshape(-1).numpy().astype(np.float32)

    @torch.no_grad()
    def latent_one(self, item: np.ndarray) -> torch.Tensor:
        """Return latent Z (C,L,D) as torch.Tensor on CPU."""
        return self._latent_from_seq(item)


