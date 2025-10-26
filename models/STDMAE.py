"""
STDMAE: Spatio-Temporal-Decoupled Masked AutoEncoder wrapper for RAFT codebase.

This model adapts the STD-MAE implementation (TMAE + SMAE encoders with a GraphWaveNet
backend) to the RAFT project's model interface:

- prepare_dataset(train/valid/test): no-op (STD-MAE does not require retrieval/indexing)
- forward(x_enc, index, mode): returns (B, pred_len, C)

Key design notes:
- We map RAFT tensors (B, S, C) to STD-MAE's expected shapes by treating variables as graph nodes:
  history_data:      (B, S, N=C, 1)
  long_history_data: (B, L_long, N=C, 1)  (with optional front zero-padding if needed)
- The backend GraphWaveNet is configured with num_nodes=C and in_dim=1, out_dim=pred_len.
- TMAE/SMAE checkpoints are loaded and kept frozen; GraphWaveNet remains trainable.
"""

import os
import sys
from typing import Optional

import torch
import torch.nn as nn


# Ensure STD-MAE package is importable: add <repo_root>/STD-MAE to sys.path
_this_dir = os.path.dirname(__file__)
_stdmae_root = os.path.abspath(os.path.join(_this_dir, '..', 'STD-MAE'))
if _stdmae_root not in sys.path:
    sys.path.append(_stdmae_root)

try:
    # STD-MAE core module (TMAE+SMAE + GraphWaveNet backend)
    from stdmae.stdmae_arch.stdmae import STDMAE as _STDMAECore
except Exception as e:
    raise ImportError(
        "Failed to import STD-MAE core. Ensure STD-MAE is located at './STD-MAE' and is intact."
    ) from e


class Model(nn.Module):
    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        # Basic configuration
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = int(getattr(configs, 'seq_len', 96))
        self.pred_len = int(getattr(configs, 'pred_len', 24)) if self.task_name not in ['classification', 'anomaly_detection', 'imputation'] else int(getattr(configs, 'seq_len', 96))
        self.channels = int(getattr(configs, 'enc_in', 1))

        # Long history length used for masked encoder context (defaults to seq_len)
        self.long_seq_len = int(getattr(configs, 'stdmae_long_seq_len', self.seq_len))

        # Pretrained TMAE/SMAE checkpoint paths; if missing, try to resolve from STD-MAE/mask_save
        self.tmae_ckpt: Optional[str] = getattr(configs, 'stdmae_tmae_ckpt', None)
        self.smae_ckpt: Optional[str] = getattr(configs, 'stdmae_smae_ckpt', None)
        self._resolve_mask_checkpoints(dataset_name=getattr(configs, 'dataset', getattr(configs, 'dataset_name', '')))

        # Mask encoder settings (mirroring STD-MAE defaults, overridable via configs)
        self.mask_args = dict(
            patch_size=int(getattr(configs, 'stdmae_patch_size', 12)),
            in_channel=1,
            embed_dim=int(getattr(configs, 'stdmae_embed_dim', 96)),
            num_heads=int(getattr(configs, 'stdmae_num_heads', 4)),
            mlp_ratio=float(getattr(configs, 'stdmae_mlp_ratio', 4.0)),
            dropout=float(getattr(configs, 'stdmae_dropout', 0.1)),
            mask_ratio=float(getattr(configs, 'stdmae_mask_ratio', 0.25)),
            encoder_depth=int(getattr(configs, 'stdmae_encoder_depth', 4)),
            decoder_depth=int(getattr(configs, 'stdmae_decoder_depth', 1)),
            spatial=bool(getattr(configs, 'stdmae_spatial', False)),
            mode='forecasting',
        )

        # GraphWaveNet backend settings adapted to generic TS (variables as nodes)
        self.backend_args = dict(
            num_nodes=self.channels,
            supports=None,              # adaptive adjacency will be used if addaptadj=True
            dropout=float(getattr(configs, 'stdmae_gwn_dropout', 0.3)),
            gcn_bool=bool(getattr(configs, 'stdmae_gwn_gcn', True)),
            addaptadj=bool(getattr(configs, 'stdmae_gwn_addaptadj', True)),
            aptinit=None,
            in_dim=1,                   # single feature per node: the raw variable value
            out_dim=self.pred_len,      # predict pred_len time steps
            residual_channels=int(getattr(configs, 'stdmae_gwn_residual_channels', 32)),
            dilation_channels=int(getattr(configs, 'stdmae_gwn_dilation_channels', 32)),
            skip_channels=int(getattr(configs, 'stdmae_gwn_skip_channels', 256)),
            end_channels=int(getattr(configs, 'stdmae_gwn_end_channels', 512)),
            kernel_size=int(getattr(configs, 'stdmae_gwn_kernel_size', 2)),
            blocks=int(getattr(configs, 'stdmae_gwn_blocks', 4)),
            layers=int(getattr(configs, 'stdmae_gwn_layers', 2)),
        )

        dataset_name = getattr(configs, 'dataset', getattr(configs, 'dataset_name', 'RAFT'))

        # Build STD-MAE core model on CPU; move to GPU lazily when used
        self.core = _STDMAECore(
            dataset_name=dataset_name,
            pre_trained_tmae_path=self.tmae_ckpt,
            pre_trained_smae_path=self.smae_ckpt,
            mask_args=self.mask_args,
            backend_args=self.backend_args,
        ).to(torch.device('cpu'))
        self._runtime_device = torch.device('cpu')

        # Optional fine-tuning controls
        unfreeze_mask = bool(getattr(configs, 'stdmae_unfreeze_mask', False))
        if unfreeze_mask:
            for p in self.core.tmae.parameters():
                p.requires_grad = True
            for p in self.core.smae.parameters():
                p.requires_grad = True

        freeze_backend = bool(getattr(configs, 'stdmae_freeze_backend', False))
        if freeze_backend:
            for p in self.core.backend.parameters():
                p.requires_grad = False

        # Training intent flag: GraphWaveNet backend remains trainable
        self.should_train = any(p.requires_grad for p in self.parameters())

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        # STD-MAE does not require retrieval/indexing; nothing to precompute.
        return

    def _resolve_mask_checkpoints(self, dataset_name: str):
        """
        Resolve TMAE/SMAE checkpoint paths. If not explicitly provided via configs or
        paths do not exist, search './STD-MAE/mask_save' for the first matching files.
        Optionally filter by dataset name substring if available.
        """
        # If both provided and exist, nothing to do
        if self.tmae_ckpt and os.path.exists(self.tmae_ckpt) and self.smae_ckpt and os.path.exists(self.smae_ckpt):
            return

        mask_dir = os.path.join(_stdmae_root, 'mask_save')
        if not os.path.isdir(mask_dir):
            raise FileNotFoundError(
                f"STD-MAE mask directory not found: {mask_dir}. Set stdmae_tmae_ckpt/stdmae_smae_ckpt in configs."
            )

        def pick_first(prefix: str) -> Optional[str]:
            try:
                files = sorted([f for f in os.listdir(mask_dir) if f.startswith(prefix) and f.endswith('.pt')])
                if dataset_name:
                    # prefer files containing dataset name (case-insensitive)
                    cand = [f for f in files if dataset_name.lower() in f.lower()]
                    if len(cand) > 0:
                        return os.path.join(mask_dir, cand[0])
                return os.path.join(mask_dir, files[0]) if len(files) > 0 else None
            except Exception:
                return None

        # Resolve missing or invalid paths
        if not self.tmae_ckpt or not os.path.exists(self.tmae_ckpt):
            guess_t = pick_first('TMAE_')
            if guess_t is None:
                raise FileNotFoundError(
                    "Cannot find TMAE checkpoint. Provide configs.stdmae_tmae_ckpt or place a TMAE_*.pt in STD-MAE/mask_save."
                )
            self.tmae_ckpt = guess_t

        if not self.smae_ckpt or not os.path.exists(self.smae_ckpt):
            guess_s = pick_first('SMAE_')
            if guess_s is None:
                raise FileNotFoundError(
                    "Cannot find SMAE checkpoint. Provide configs.stdmae_smae_ckpt or place a SMAE_*.pt in STD-MAE/mask_save."
                )
            self.smae_ckpt = guess_s

    @staticmethod
    def _to_core_inputs(x: torch.Tensor, long_seq_len: int):
        """
        Build (history_data, long_history_data) for STD-MAE core from RAFT input x.

        x: (B, S, C) ->
        history_data:      (B, S, N=C, 1)
        long_history_data: (B, L_long, N=C, 1) with front zero-padding if L_long > S
        """
        x = x.float()
        B, S, C = x.shape
        # history_data uses the available window directly
        history = x.view(B, S, C, 1)
        # long history: pad at front with zeros if requested longer than available
        L_long = int(max(1, long_seq_len))
        if L_long <= S:
            long_hist = x[:, S - L_long:S, :].view(B, L_long, C, 1)
        else:
            pad_len = L_long - S
            pad = torch.zeros((B, pad_len, C), dtype=x.dtype, device=x.device)
            long_hist = torch.cat([pad, x], dim=1).view(B, L_long, C, 1)
        return history, long_hist

    def forecast(self, x_enc: torch.Tensor, index: torch.Tensor, mode: str):
        # Ensure core runs on the same device as inputs to avoid frequent transfers
        target_device = x_enc.device
        if self._runtime_device != target_device:
            self.core.to(target_device)
            self._runtime_device = target_device

        # Build inputs for STD-MAE core
        history_data, long_history_data = self._to_core_inputs(x_enc, self.long_seq_len)

        # Core forward: returns (B, L_pred, N, 1)
        y_hat = self.core(
            history_data=history_data,
            long_history_data=long_history_data,
            future_data=None,
            batch_seen=0,
            epoch=0,
        )

        # Squeeze feature dim and map back to (B, pred_len, C)
        y_hat = y_hat.squeeze(-1)  # (B, L_pred, N)
        return y_hat  # Trainer expects (B, pred_len, C)

    # For RAFT tasks, alias other heads to forecasting behavior
    def imputation(self, x_enc, index, mode):
        return self.forecast(x_enc, index, mode)

    def anomaly_detection(self, x_enc, index, mode):
        return self.forecast(x_enc, index, mode)

    def classification(self, x_enc, index, mode):
        # Flatten forecasting output as classification embedding
        enc_out = self.forecast(x_enc, index, mode)
        return enc_out.reshape(enc_out.shape[0], -1)

    def forward(self, x_enc, index, mode='train'):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast', 'imputation', 'anomaly_detection', 'classification']
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast(x_enc, index, mode)
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            return self.imputation(x_enc, index, mode)
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc, index, mode)
        if self.task_name == 'classification':
            return self.classification(x_enc, index, mode)
        return None


