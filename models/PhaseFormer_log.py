import itertools
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from layers.SelfAttention_Family import AttentionLayer, FullAttention
from utils.tools import save_tensor


WILL_SAVE_TENSOR = False
_SAVE_TENSOR_COUNTER = itertools.count()
_SAVE_TENSOR_BASE_DIR = os.environ.get(
    "PHASEFORMER_SAVE_DIR", os.path.join("cache", "phaseformer_debug")
)


def _maybe_save_tensor(tag, tensor, metadata=None):
    if not WILL_SAVE_TENSOR or tensor is None:
        return None
    file_name = f"{tag}_{next(_SAVE_TENSOR_COUNTER)}.pt"
    file_path = os.path.join(_SAVE_TENSOR_BASE_DIR, file_name)
    return save_tensor(tensor, file_path, metadata=metadata or {})


class RevIN(nn.Module):
    """
    Reversible Instance Normalization over time (per-sample, per-variable).

    Normalizes inputs along the temporal axis for each sample and variable.
    Input is shaped (B, L, C). The stored statistics allow exact de-normalization
    at the output stage so predictions can be mapped back to the original scale.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):  # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)  # (B,1,C)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):  # y: (B, L', C)
        mu, sigma = stats
        return y * sigma + mu


class CrossPhaseRoutingLayer(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        num_routers: int = 8,
        num_heads: int = 4,
        dropout: float = 0.0,
        use_relpos: bool = True,
        period_len: int = 24,
        window_size: Optional[int] = None,
        attention_dim: Optional[int] = None,
        use_pos_embed: bool = False,
        pos_dropout: float = 0.0,
    ):
        super().__init__()
        # The attention_dim parameter is kept for interface compatibility; it does not
        # change the projection dimensions in this implementation.
        self.attention_dim = attention_dim or latent_dim
        assert (
            self.attention_dim % num_heads == 0
        ), "attention_dim must be divisible by num_heads"

        self.latent_dim = latent_dim
        self.num_routers = num_routers
        self.num_heads = num_heads
        self.head_dim = self.attention_dim // num_heads
        self.dropout = dropout
        self.use_pos_embed = use_pos_embed
        self.period_len = period_len

        # Learnable routers shared across batch and channels
        self.router = nn.Parameter(torch.randn(num_routers, latent_dim))
        nn.init.trunc_normal_(self.router, std=0.02)

        # Optional phase positional embeddings (length equals period_len)
        if self.use_pos_embed:
            self.pos_embedding = nn.Parameter(torch.zeros(period_len, latent_dim))
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
            self.pos_dropout = nn.Dropout(pos_dropout)

        # Two-stage attention: routers aggregate then distribute
        self.router_sender = AttentionLayer(
            FullAttention(
                False, factor=5, attention_dropout=dropout, output_attention=False
            ),
            latent_dim,
            num_heads,
        )
        self.router_receiver = AttentionLayer(
            FullAttention(
                False, factor=5, attention_dropout=dropout, output_attention=False
            ),
            latent_dim,
            num_heads,
        )

        # Post-attention residual + LayerNorm + MLP
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 4 * latent_dim),
            nn.GELU(),
            nn.Linear(4 * latent_dim, latent_dim),
        )

        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, Z):  # Z: (B, C, L, D)
        B, C, L, D = Z.shape
        x = Z.view(B * C, L, D)
        layer_meta = {"layer_id": id(self)}
        _maybe_save_tensor("cprl_x", x, {**layer_meta, "stage": "cprl.x"})

        # Optional positional embedding
        if self.use_pos_embed:
            if L == self.period_len:
                pe = self.pos_embedding.unsqueeze(0).expand(B * C, -1, -1)
            elif L < self.period_len:
                pe = self.pos_embedding[:L, :].unsqueeze(0).expand(B * C, -1, -1)
            else:
                repeat_factor = (L + self.period_len - 1) // self.period_len
                expanded_pe = self.pos_embedding.repeat(repeat_factor, 1)
                pe = expanded_pe[:L, :].unsqueeze(0).expand(B * C, -1, -1)
            x = x + pe
            x = self.pos_dropout(x)

        # Stage 1: routers aggregate token information
        batch_router = self.router.unsqueeze(0).expand(B * C, -1, -1)  # (BC, R, D)
        _maybe_save_tensor("cprl_batch_router", batch_router, {**layer_meta, "stage": "cprl.batch_router"})
        router_buffer, _ = self.router_sender(batch_router, x, x, attn_mask=None)
        _maybe_save_tensor("cprl_router_buffer", router_buffer, {**layer_meta, "stage": "cprl.router_buffer"})

        # Stage 2: routers distribute information back to tokens
        router_receive, _ = self.router_receiver(
            x, router_buffer, router_buffer, attn_mask=None
        )
        _maybe_save_tensor("cprl_router_receive", router_receive, {**layer_meta, "stage": "cprl.router_receive"})

        # Residual + LayerNorm
        out = x + self.dropout_layer(router_receive)
        out = self.norm1(out)

        # MLP block + Residual + LayerNorm
        mlp_out = self.mlp(out)
        out = out + self.dropout_layer(mlp_out)
        out = self.norm2(out)
        _maybe_save_tensor("cprl_out_tokens", out, {**layer_meta, "stage": "cprl.out_tokens"})

        # Restore shape back to (B, C, L, D)
        out = out.view(B, C, L, D)
        _maybe_save_tensor("cprl_out", out, {**layer_meta, "stage": "cprl.out"})
        return out



class PhaseEmbedding(nn.Module):
    """Projects phase-series tokens (P_in) into the latent space (D) with optional MLP.

    This layer applies a linear projection (or small MLP) across the phase dimension
    and then normalizes with LayerNorm to stabilize training.
    """
    def __init__(
        self,
        p_in: int,
        latent_dim: int,
        hidden: int = 32,
        use_mlp: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.use_mlp = use_mlp
        self.norm = nn.LayerNorm(latent_dim)
        if use_mlp:
            self.projection = nn.Sequential(
                nn.Linear(p_in, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, latent_dim),
            )
        else:
            self.projection = nn.Linear(p_in, latent_dim)

    def forward(self, phase_series):  # (B, C, L, P_in)
        return self.norm(self.projection(phase_series))




class PhasePredictor(nn.Module):
    """Maps latent features to the desired number of output phase steps (P_out).

    By default this is a single linear layer with optional dropout. An optional
    small MLP can be enabled via configuration, but the default matches the
    original implementation (use_mlp=False).
    """
    
    def __init__(self, p_out: int, latent_dim: int, hidden: int, use_mlp: bool = False, dropout: float = 0.0):
        super().__init__()
        self.p_out = p_out
        self.use_mlp = use_mlp
        
        if use_mlp:
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden, p_out)
            )
        else:
            self.decoder = nn.Linear(latent_dim, p_out)
            self.dropout_layer = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        
    def forward(self, z):
        """
        Input: z (B, C, L, latent_dim)
        Output: (B, C, L, p_out)
        """
        if self.use_mlp:
            return self.decoder(z)
        else:
            z = self.dropout_layer(z)
            return self.decoder(z)

class CrossPhaseRoutingUnit(nn.Module):
    """Routing unit with optional linear in/out projections around cross-phase routing.

    Composition to preserve the original information flow:
    - First unit: apply_in_proj=False, apply_out_proj=True (produce P_in for next layer)
    - Middle units: apply_in_proj=True, apply_out_proj=True
    - Last unit: apply_in_proj=True, apply_out_proj=False (final P_out via top-level predictor)
    """

    def __init__(
        self,
        *,
        apply_in_proj: bool,
        apply_out_proj: bool,
        num_periods_input: int,
        latent_dim: int,
        phase_encoder_hidden: int,
        predictor_hidden: int,
        phase_attn_heads: int,
        phase_attn_dropout: float,
        phase_attn_use_relpos: bool,
        period_len: int,
        phase_attn_window=None,
        phase_attention_dim=None,
        phase_num_routers: int = 8,
        phase_use_pos_embed: bool = False,
        phase_pos_dropout: float = 0.0,
        phase_encoder_use_mlp: bool = False,
        phase_encoder_dropout: float = 0.0,
        predictor_use_mlp: bool = False,
        predictor_dropout: float = 0.0,
    ):
        super().__init__()
        self.apply_in_proj = apply_in_proj
        self.apply_out_proj = apply_out_proj

        if self.apply_in_proj:
            # Linear in-projection from P_in to latent_dim; include LayerNorm to match PhaseEmbedding(use_mlp=False)
            self.in_proj = nn.Sequential(
                nn.Linear(num_periods_input, latent_dim),
                nn.LayerNorm(latent_dim),
            )
        else:
            self.in_proj = None

        self.interact = CrossPhaseRoutingLayer(
            latent_dim=latent_dim,
            num_routers=phase_num_routers,
            num_heads=phase_attn_heads,
            dropout=phase_attn_dropout,
            use_relpos=phase_attn_use_relpos,
            period_len=period_len,
            window_size=phase_attn_window,
            attention_dim=phase_attention_dim,
            use_pos_embed=phase_use_pos_embed,
            pos_dropout=phase_pos_dropout,
        )

        if self.apply_out_proj:
            # Linear out-projection back to P_in for chaining to the next layer
            self.out_proj = nn.Linear(latent_dim, num_periods_input)
        else:
            self.out_proj = None

    def forward(self, phase_series, z_prev=None):
        # Inputs:
        #   phase_series: (B, C, L, P_in)
        #   z_prev: (B, C, L, D) or None (must be provided if apply_in_proj is False)
        if self.apply_in_proj:
            z_curr = self.in_proj(phase_series)
            if z_prev is not None:
                z = z_prev + z_curr
            else:
                z = z_curr
        else:
            assert z_prev is not None, "z_prev must be provided when apply_in_proj is False"
            z = z_prev

        z = self.interact(z)

        if self.out_proj is not None:
            y_phase_steps = self.out_proj(z)  # (B, C, L, P_in)
        else:
            y_phase_steps = None

        return z, y_phase_steps


class PhaseFormerBlock(nn.Module):
    """Legacy block kept for reference and minimal disruption of imports.

    It represents a single layer of the original design: Encoder -> Interaction -> Decoder.
    The new implementation uses top-level embedding and predictor with routing units
    in between. This class is unused in the new data path but preserved to avoid
    breaking external references.
    """

    def __init__(
        self,
        num_periods_input: int,
        num_periods_output: int,
        latent_dim: int,
        phase_encoder_hidden: int,
        predictor_hidden: int,
        phase_attn_heads: int,
        phase_attn_dropout: float,
        phase_attn_use_relpos: bool,
        period_len: int,
        phase_attn_window=None,
        phase_attention_dim=None,
        phase_num_routers: int = 8,
        phase_use_pos_embed: bool = False,
        phase_pos_dropout: float = 0.0,
        phase_encoder_use_mlp: bool = False,
        phase_encoder_dropout: float = 0.0,
        predictor_use_mlp: bool = False,
        predictor_dropout: float = 0.0,
    ):
        super().__init__()

        self.encoder = PhaseEmbedding(
            p_in=num_periods_input,
            latent_dim=latent_dim,
            hidden=phase_encoder_hidden,
            use_mlp=phase_encoder_use_mlp,
            dropout=phase_encoder_dropout,
        )

        self.interact = CrossPhaseRoutingLayer(
            latent_dim=latent_dim,
            num_routers=phase_num_routers,
            num_heads=phase_attn_heads,
            dropout=phase_attn_dropout,
            use_relpos=phase_attn_use_relpos,
            period_len=period_len,
            window_size=phase_attn_window,
            attention_dim=phase_attention_dim,
            use_pos_embed=phase_use_pos_embed,
            pos_dropout=phase_pos_dropout,
        )

        self.decoder = PhasePredictor(
            p_out=num_periods_output,
            latent_dim=latent_dim,
            hidden=predictor_hidden,
            use_mlp=predictor_use_mlp,
            dropout=predictor_dropout,
        )

    def forward(self, phase_series, z_prev=None):
        # phase_series: (B, C, L, P_in)
        # z_prev: (B, C, L, D) or None
        z_curr = self.encoder(phase_series)  # (B, C, L, D)
        if z_prev is not None:
            # residual aggregation across layers
            z = z_prev + z_curr
        else:
            z = z_curr

        z = self.interact(z)
        y_phase_steps = self.decoder(z)  # (B, C, L, P_out)
        return z, y_phase_steps


class Model(nn.Module):
    """
    PhaseFormer: phase-based modeling without cross-channel fusion.

    Pipeline:
    1) RevIN over time per variable
    2) Embedding -> [CrossPhaseRouting] x N -> Predictor produce future phase steps
    3) Reassemble to forecasting sequence and de-normalize
    """

    def __init__(self, configs):
        super().__init__()

        # basic configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = getattr(configs, "period_len", 24)

        # phase dimensions
        # Prefer hidden_dim; if provided, derive latent_dim = hidden_dim // period_len.
        # Otherwise, fall back to latent_dim and set hidden_dim = latent_dim * period_len.
        self.latent_dim = int(getattr(configs, "latent_dim", 4))
        self.hidden_dim = self.latent_dim * self.period_len
        self.phase_encoder_hidden = getattr(configs, "phase_encoder_hidden", 16)
        self.predictor_hidden = getattr(configs, "predictor_hidden", 32)

        # phase attention parameters
        self.phase_attn_heads = getattr(configs, "phase_attn_heads", 1)
        self.phase_attn_dropout = getattr(configs, "phase_attn_dropout", 0.1)
        self.phase_attn_use_relpos = getattr(configs, "phase_attn_use_relpos", True)
        self.phase_attn_window = getattr(configs, "phase_attn_window", None)
        self.phase_attention_dim = getattr(configs, "phase_attention_dim", None)
        self.phase_num_routers = getattr(configs, "phase_num_routers", 8)
        self.phase_use_pos_embed = getattr(configs, "phase_use_pos_embed", True)
        self.phase_pos_dropout = getattr(configs, "phase_pos_dropout", 0.0)

        # period calculations
        self.num_periods_input = (self.seq_len + self.period_len - 1) // self.period_len
        self.num_periods_output = (self.pred_len + self.period_len - 1) // self.period_len
        self.total_len_in = self.num_periods_input * self.period_len
        self.pad_seq_len = self.total_len_in - self.seq_len

        # RevIN normalization
        self.use_revin = getattr(configs, "use_revin", True)
        self.revin_affine = getattr(configs, "revin_affine", False)
        self.revin_eps = getattr(configs, "revin_eps", 1e-5)
        if self.use_revin:
            self.revin = RevIN(num_features=self.enc_in, eps=self.revin_eps, affine=self.revin_affine)

        # task name
        self.task_name = getattr(configs, "task_name", "long_term_forecast")

        # expose: embedding -> [CrossPhaseRouting] x N -> predictor (P_out)
        self.phase_layers = getattr(configs, "phase_layers", 3)

        # Top-level embedding: projects (B, C, L, P_in) -> (B, C, L, D)
        self.embedding = PhaseEmbedding(
            p_in=self.num_periods_input,
            latent_dim=self.latent_dim,
            hidden=self.phase_encoder_hidden,
            use_mlp=getattr(configs, "phase_encoder_use_mlp", False),
            dropout=getattr(configs, "phase_encoder_dropout", 0.0),
        )

        # Routing layers: Cross-phase routing with optional linear in/out projections
        routing_units = []
        if self.phase_layers == 1:
            routing_units.append(
                CrossPhaseRoutingUnit(
                    apply_in_proj=False,
                    apply_out_proj=False,
                    num_periods_input=self.num_periods_input,
                    latent_dim=self.latent_dim,
                    phase_encoder_hidden=self.phase_encoder_hidden,
                    predictor_hidden=self.predictor_hidden,
                    phase_attn_heads=self.phase_attn_heads,
                    phase_attn_dropout=self.phase_attn_dropout,
                    phase_attn_use_relpos=self.phase_attn_use_relpos,
                    period_len=self.period_len,
                    phase_attn_window=self.phase_attn_window,
                    phase_attention_dim=self.phase_attention_dim,
                    phase_num_routers=self.phase_num_routers,
                    phase_use_pos_embed=self.phase_use_pos_embed,
                    phase_pos_dropout=self.phase_pos_dropout,
                    phase_encoder_use_mlp=getattr(configs, "phase_encoder_use_mlp", False),
                    phase_encoder_dropout=getattr(configs, "phase_encoder_dropout", 0.0),
                    predictor_use_mlp=getattr(configs, "predictor_use_mlp", False),
                    predictor_dropout=getattr(configs, "predictor_dropout", 0.0),
                )
            )
        else:
            for li in range(self.phase_layers):
                is_first = li == 0
                is_last = li == self.phase_layers - 1
                routing_units.append(
                    CrossPhaseRoutingUnit(
                        apply_in_proj=not is_first,
                        apply_out_proj=not is_last,
                        num_periods_input=self.num_periods_input,
                        latent_dim=self.latent_dim,
                        phase_encoder_hidden=self.phase_encoder_hidden,
                        predictor_hidden=self.predictor_hidden,
                        phase_attn_heads=self.phase_attn_heads,
                        phase_attn_dropout=self.phase_attn_dropout,
                        phase_attn_use_relpos=self.phase_attn_use_relpos,
                        period_len=self.period_len,
                        phase_attn_window=self.phase_attn_window,
                        phase_attention_dim=self.phase_attention_dim,
                        phase_num_routers=self.phase_num_routers,
                        phase_use_pos_embed=self.phase_use_pos_embed,
                        phase_pos_dropout=self.phase_pos_dropout,
                        phase_encoder_use_mlp=getattr(configs, "phase_encoder_use_mlp", False),
                        phase_encoder_dropout=getattr(configs, "phase_encoder_dropout", 0.0),
                        predictor_use_mlp=getattr(configs, "predictor_use_mlp", False),
                        predictor_dropout=getattr(configs, "predictor_dropout", 0.0),
                    )
                )
        self.routing_layers = nn.ModuleList(routing_units)

        # Top-level predictor to P_out: maps (B, C, L, D) -> (B, C, L, P_out)
        self.predictor = PhasePredictor(
            p_out=self.num_periods_output,
            latent_dim=self.latent_dim,
            hidden=self.predictor_hidden,
            use_mlp=getattr(configs, "predictor_use_mlp", False),
            dropout=getattr(configs, "predictor_dropout", 0.0),
        )

        # Cache for RevIN stats from the last encode call
        self._last_revin_stats = None

    # phase rearrangement helpers
    @staticmethod
    def _to_phase_series(x_periods):
        """(B, C, P_in, L) -> (B, C, L, P_in)"""
        return x_periods.permute(0, 1, 3, 2).contiguous()

    @staticmethod
    def _from_phase_steps_to_periods(y_phase_steps):
        """(B, C, L, P_out) -> (B, C, P_out, L)"""
        return y_phase_steps.permute(0, 1, 3, 2).contiguous()

    # forward pass
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        """
        Input:  x_enc (B, seq_len, C)
        Output: y_hat (B, pred_len, C)
        Implemented via encode -> decode; equivalent to the original pipeline.
        """
        # encode expects (B, C, L)
        x_bcl = x_enc.permute(0, 2, 1).contiguous()
        _maybe_save_tensor("forward_x_bcl", x_bcl, {"stage": "forward.x_bcl"})
        H = self.encode(x_bcl)
        _maybe_save_tensor("forward_h", H, {"stage": "forward.h"})
        y_hat = self.decode(H)
        _maybe_save_tensor("forward_y_hat", y_hat, {"stage": "forward.y_hat"})
        return y_hat

    # -----------------------------
    # Backbone API: encode/decode
    # -----------------------------
    def encode(self, x_bcl):  # x_bcl: (B, C, L)
        """
        Encode (B, C, L) into per-channel latent tokens Z (B, C, L, D),
        then flatten last two dims to (B, C, H) where H = L * D.
        Stores RevIN stats for decode.
        """
        assert x_bcl.dim() == 3, "encode expects input of shape (B, C, L)"
        B, C, L = x_bcl.shape
        assert C == self.enc_in, f"Channel mismatch: got {C}, expected {self.enc_in}"

        # Dynamic calculation for variable L
        num_periods_input = (L + self.period_len - 1) // self.period_len
        total_len_in = num_periods_input * self.period_len
        pad_seq_len = total_len_in - L

        # 1) RevIN normalization on (B, L, C)
        x_lc = x_bcl.permute(0, 2, 1).contiguous()  # (B, L, C)
        _maybe_save_tensor("encode_x_lc", x_lc, {"stage": "encode.x_lc"})
        if getattr(self, "use_revin", False):
            x_in, stats = self.revin.normalize(x_lc)
            self._last_revin_stats = stats
        else:
            x_in = x_lc.float()
            self._last_revin_stats = None
        _maybe_save_tensor("encode_x_in", x_in, {"stage": "encode.x_in"})

        # 2) Prepare (B, C, L_total) with circular padding to full periods
        x = x_in.permute(0, 2, 1).contiguous()  # (B, C, L)
        if pad_seq_len > 0:
            x = F.pad(x, (0, pad_seq_len), mode="circular")  # (B, C, total_len_in)
        _maybe_save_tensor("encode_x_padded", x, {"stage": "encode.x_padded"})

        # 3) Split to periods and phase view
        x_periods = x.view(B, C, num_periods_input, self.period_len)  # (B, C, P_in, L)
        _maybe_save_tensor("encode_x_periods", x_periods, {"stage": "encode.x_periods"})
        phase_series = self._to_phase_series(x_periods)  # (B, C, L, P_in)
        _maybe_save_tensor("encode_phase_series", phase_series, {"stage": "encode.phase_series"})

        # 4) Embedding
        Z = self.embedding(phase_series)
        _maybe_save_tensor("encode_z_embedded", Z, {"stage": "encode.z_embedded"})
        routing_units = self.routing_layers

        phase_series_cur = phase_series
        for layer_index, unit in enumerate(routing_units):
            _maybe_save_tensor(
                f"routing_{layer_index}_phase_in",
                phase_series_cur,
                {"stage": "encode.routing.phase_in", "layer_index": layer_index},
            )
            _maybe_save_tensor(
                f"routing_{layer_index}_z_in",
                Z,
                {"stage": "encode.routing.z_in", "layer_index": layer_index},
            )
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            _maybe_save_tensor(
                f"routing_{layer_index}_z_out",
                Z,
                {"stage": "encode.routing.z_out", "layer_index": layer_index},
            )
            if y_phase_steps_p_in is not None:
                _maybe_save_tensor(
                    f"routing_{layer_index}_phase_out",
                    y_phase_steps_p_in,
                    {"stage": "encode.routing.phase_out", "layer_index": layer_index},
                )
            if layer_index < len(routing_units) - 1:
                phase_series_cur = y_phase_steps_p_in

        # 6) Flatten tokens to (B, C, H) with H = L * D
        Bz, Cz, Lz, Dz = Z.shape
        assert Lz == self.period_len and Dz == self.latent_dim, "Z shape mismatch with period_len/latent_dim"
        h_bch = Z.reshape(Bz, Cz, Lz * Dz)
        _maybe_save_tensor("encode_h", h_bch, {"stage": "encode.h"})
        return h_bch

    def decode(self, H_in):  # H_in: (B, C, H)
        """
        Decode into (B, pred_len, C) by reshaping H_in -> Z tokens (B, C, L, D)
        and using the original predictor path.
        """
        assert H_in.dim() == 3, "decode expects input of shape (B, C, H)"
        B, C, H = H_in.shape
        _maybe_save_tensor("decode_h_in", H_in, {"stage": "decode.h_in"})
        L = self.period_len
        D = self.latent_dim
        assert H == L * D, "H must equal period_len * latent_dim to reshape back to tokens"
        Z = H_in.view(B, C, L, D)
        _maybe_save_tensor("decode_z_tokens", Z, {"stage": "decode.z_tokens"})
        # Predictor path identical to original forward
        y_phase_steps = self.predictor(Z)  # (B, C, L, P_out)
        _maybe_save_tensor("decode_y_phase_steps", y_phase_steps, {"stage": "decode.y_phase_steps"})
        y_periods = self._from_phase_steps_to_periods(y_phase_steps)  # (B, C, P_out, L)
        _maybe_save_tensor("decode_y_periods", y_periods, {"stage": "decode.y_periods"})
        y_full = y_periods.reshape(B, C, -1)[..., : self.pred_len]  # (B, C, pred_len)
        _maybe_save_tensor("decode_y_full", y_full, {"stage": "decode.y_full"})
        y_hat = y_full.permute(0, 2, 1).contiguous()  # (B, pred_len, C)
        _maybe_save_tensor("decode_y_hat_pre_denorm", y_hat, {"stage": "decode.y_hat_pre_denorm"})
        # Denormalize if RevIN was used during encode
        if getattr(self, "use_revin", False) and self._last_revin_stats is not None:
            y_hat = self.revin.denormalize(y_hat, self._last_revin_stats)
            _maybe_save_tensor("decode_y_hat_denorm", y_hat, {"stage": "decode.y_hat_denorm"})
        return y_hat



