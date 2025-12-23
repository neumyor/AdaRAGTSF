import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from layers.SelfAttention_Family import AttentionLayer, FullAttention

# ==========================================
#  New Helper Module: Cyclic Convolution
# ==========================================
class CyclicConv(nn.Module):
    """
    1D Convolution with Circular Padding to maintain phase continuity.
    Input: (Batch, Length, Dim) -> Output: (Batch, Length, Dim)
    """
    def __init__(self, d_model, kernel_size=3, groups=1):
        super().__init__()
        self.pad = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(
            d_model, 
            d_model, 
            kernel_size=kernel_size, 
            padding=0, # Manual padding used
            groups=groups # Support Depthwise convolution
        )

    def forward(self, x):
        # x: (B, L, D)
        x = x.permute(0, 2, 1)  # (B, D, L)
        # Circular padding: pad left and right
        x = F.pad(x, (self.pad, self.pad), mode='circular')
        x = self.conv(x)
        x = x.permute(0, 2, 1)  # (B, L, D)
        return x

# ==========================================
#  Modified: RevIN (Unchanged)
# ==========================================
class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):
        mu, sigma = stats
        return y * sigma + mu

# ==========================================
#  Modified: CrossPhaseRoutingLayer
# ==========================================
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
        # --- New Scheme Flags ---
        use_pccb: bool = False,   # Scheme 1: Parallel Cyclic-Conv Branch
        use_lcar: bool = False,   # Scheme 2: Local-Context Aware Routing
        use_cc_ffn: bool = False, # Scheme 3: Cyclic-Conv Feed-Forward Network
    ):
        super().__init__()
        self.attention_dim = attention_dim or latent_dim
        assert self.attention_dim % num_heads == 0, "attention_dim must be divisible by num_heads"

        self.latent_dim = latent_dim
        self.num_routers = num_routers
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_pos_embed = use_pos_embed
        self.period_len = period_len
        
        # Flags
        self.use_pccb = use_pccb
        self.use_lcar = use_lcar
        self.use_cc_ffn = use_cc_ffn

        # Routers & Pos Embed
        self.router = nn.Parameter(torch.randn(num_routers, latent_dim))
        nn.init.trunc_normal_(self.router, std=0.02)

        if self.use_pos_embed:
            self.pos_embedding = nn.Parameter(torch.zeros(period_len, latent_dim))
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
            self.pos_dropout = nn.Dropout(pos_dropout)

        # -----------------------------------------------------------
        # Scheme 2: LCAR (Local-Context Aware Routing)
        # -----------------------------------------------------------
        if self.use_lcar:
            # Pre-processing tokens before they enter attention to embed local shape
            self.lcar_conv = CyclicConv(latent_dim, kernel_size=3, groups=latent_dim)

        # Attention Mechanisms
        self.router_sender = AttentionLayer(
            FullAttention(False, factor=5, attention_dropout=dropout, output_attention=False),
            latent_dim, num_heads,
        )
        self.router_receiver = AttentionLayer(
            FullAttention(False, factor=5, attention_dropout=dropout, output_attention=False),
            latent_dim, num_heads,
        )

        # -----------------------------------------------------------
        # Scheme 1: PCCB (Parallel Cyclic-Conv Branch)
        # -----------------------------------------------------------
        if self.use_pccb:
            # Parallel branch to bypass router collapse
            self.pccb_conv = CyclicConv(latent_dim, kernel_size=3, groups=latent_dim)
            self.pccb_dropout = nn.Dropout(dropout)

        # Norms
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)

        # -----------------------------------------------------------
        # Scheme 3: CC-FFN (Cyclic-Conv Feed-Forward Network)
        # -----------------------------------------------------------
        if self.use_cc_ffn:
            # Enhanced MLP with internal smoothing
            self.mlp = nn.Sequential(
                nn.Linear(latent_dim, 4 * latent_dim),
                nn.GELU(),
                CyclicConv(4 * latent_dim, kernel_size=3, groups=4 * latent_dim), # Depthwise in expansion
                nn.GELU(), # Optional second activation
                nn.Linear(4 * latent_dim, latent_dim),
            )
        else:
            # Standard MLP
            self.mlp = nn.Sequential(
                nn.Linear(latent_dim, 4 * latent_dim),
                nn.GELU(),
                nn.Linear(4 * latent_dim, latent_dim),
            )

        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, Z):  # Z: (B, C, L, D)
        B, C, L, D = Z.shape
        x = Z.view(B * C, L, D)

        # Positional Embedding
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

        # Prepare tokens for Routing
        # If LCAR is enabled, tokens carry local context into the attention mechanism
        if self.use_lcar:
            x_for_attn = self.lcar_conv(x)
        else:
            x_for_attn = x

        # Stage 1: Routers aggregate token information
        batch_router = self.router.unsqueeze(0).expand(B * C, -1, -1)
        # x_for_attn acts as Keys/Values here. If LCAR is on, K/V are distinct even if x is flat.
        router_buffer, _ = self.router_sender(batch_router, x_for_attn, x_for_attn, attn_mask=None)

        # Stage 2: Routers distribute information back
        # x_for_attn acts as Queries here. 
        router_receive, _ = self.router_receiver(x_for_attn, router_buffer, router_buffer, attn_mask=None)

        # Residual + LayerNorm (incorporating Scheme 1 PCCB)
        # Note: We add residual to original 'x', not 'x_for_attn'
        res_path = x + self.dropout_layer(router_receive)
        
        if self.use_pccb:
            # Parallel branch adds local gradient directly to the output
            # Helping to "fill in the gaps" if router_receive is flat
            pccb_out = self.pccb_conv(x)
            res_path = res_path + self.pccb_dropout(pccb_out)
            
        out = self.norm1(res_path)

        # MLP Block (Scheme 3 CC-FFN handled in __init__)
        mlp_out = self.mlp(out)
        out = out + self.dropout_layer(mlp_out)
        out = self.norm2(out)

        out = out.view(B, C, L, D)
        return out


# ==========================================
#  Modified: CrossPhaseRoutingUnit
# ==========================================
class CrossPhaseRoutingUnit(nn.Module):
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
        # --- Pass-through flags ---
        use_pccb: bool = False,
        use_lcar: bool = False,
        use_cc_ffn: bool = False,
    ):
        super().__init__()
        self.apply_in_proj = apply_in_proj
        self.apply_out_proj = apply_out_proj

        if self.apply_in_proj:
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
            # Pass flags
            use_pccb=use_pccb,
            use_lcar=use_lcar,
            use_cc_ffn=use_cc_ffn,
        )

        if self.apply_out_proj:
            self.out_proj = nn.Linear(latent_dim, num_periods_input)
        else:
            self.out_proj = None

    def forward(self, phase_series, z_prev=None):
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
            y_phase_steps = self.out_proj(z)
        else:
            y_phase_steps = None

        return z, y_phase_steps


# ==========================================
#  PhaseEmbedding & PhasePredictor (Unchanged)
# ==========================================
class PhaseEmbedding(nn.Module):
    def __init__(self, p_in: int, latent_dim: int, hidden: int = 32, use_mlp: bool = False, dropout: float = 0.0):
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

    def forward(self, phase_series):
        return self.norm(self.projection(phase_series))

class PhasePredictor(nn.Module):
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
        if self.use_mlp:
            return self.decoder(z)
        else:
            z = self.dropout_layer(z)
            return self.decoder(z)


# ==========================================
#  Modified: Model
# ==========================================
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()

        # basic configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = getattr(configs, "period_len", 24)

        # phase dimensions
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

        # New Improvement Scheme Flags (Default to False)
        self.use_pccb = getattr(configs, "use_pccb", False)
        self.use_lcar = getattr(configs, "use_lcar", False)
        self.use_cc_ffn = getattr(configs, "use_cc_ffn", False)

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

        self.phase_layers = getattr(configs, "phase_layers", 3)

        self.embedding = PhaseEmbedding(
            p_in=self.num_periods_input,
            latent_dim=self.latent_dim,
            hidden=self.phase_encoder_hidden,
            use_mlp=getattr(configs, "phase_encoder_use_mlp", False),
            dropout=getattr(configs, "phase_encoder_dropout", 0.0),
        )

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
                    # Pass new flags
                    use_pccb=self.use_pccb,
                    use_lcar=self.use_lcar,
                    use_cc_ffn=self.use_cc_ffn,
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
                        # Pass new flags
                        use_pccb=self.use_pccb,
                        use_lcar=self.use_lcar,
                        use_cc_ffn=self.use_cc_ffn,
                    )
                )
        self.routing_layers = nn.ModuleList(routing_units)

        self.predictor = PhasePredictor(
            p_out=self.num_periods_output,
            latent_dim=self.latent_dim,
            hidden=self.predictor_hidden,
            use_mlp=getattr(configs, "predictor_use_mlp", False),
            dropout=getattr(configs, "predictor_dropout", 0.0),
        )

        self._last_revin_stats = None

    @staticmethod
    def _to_phase_series(x_periods):
        return x_periods.permute(0, 1, 3, 2).contiguous()

    @staticmethod
    def _from_phase_steps_to_periods(y_phase_steps):
        return y_phase_steps.permute(0, 1, 3, 2).contiguous()

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, *args, **kwargs):
        x_bcl = x_enc.permute(0, 2, 1).contiguous()
        H = self.encode(x_bcl)
        y_hat = self.decode(H)
        return y_hat

    def encode(self, x_bcl):
        assert x_bcl.dim() == 3, "encode expects input of shape (B, C, L)"
        B, C, L = x_bcl.shape
        
        num_periods_input = (L + self.period_len - 1) // self.period_len
        total_len_in = num_periods_input * self.period_len
        pad_seq_len = total_len_in - L

        x_lc = x_bcl.permute(0, 2, 1).contiguous()
        if getattr(self, "use_revin", False):
            x_in, stats = self.revin.normalize(x_lc)
            self._last_revin_stats = stats
        else:
            x_in = x_lc.float()
            self._last_revin_stats = None

        x = x_in.permute(0, 2, 1).contiguous()
        if pad_seq_len > 0:
            x = F.pad(x, (0, pad_seq_len), mode="circular")

        x_periods = x.view(B, C, num_periods_input, self.period_len)
        phase_series = self._to_phase_series(x_periods)

        Z = self.embedding(phase_series)
        routing_units = self.routing_layers
       
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(routing_units):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(routing_units) - 1:
                phase_series_cur = y_phase_steps_p_in

        Bz, Cz, Lz, Dz = Z.shape
        h_bch = Z.reshape(Bz, Cz, Lz * Dz)
        return h_bch

    def decode(self, H_in):
        B, C, H = H_in.shape
        L = self.period_len
        D = self.latent_dim
        Z = H_in.view(B, C, L, D)
        y_phase_steps = self.predictor(Z)
        y_periods = self._from_phase_steps_to_periods(y_phase_steps)
        y_full = y_periods.reshape(B, C, -1)[..., : self.pred_len]
        y_hat = y_full.permute(0, 2, 1).contiguous()
        if getattr(self, "use_revin", False) and self._last_revin_stats is not None:
            y_hat = self.revin.denormalize(y_hat, self._last_revin_stats)
        return y_hat