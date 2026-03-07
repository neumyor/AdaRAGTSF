"""Factory utilities for retrieval embedding models with explicit hidden dims."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import pacf as sm_pacf
from tqdm import tqdm


from data_provider.data_factory import data_provider


class _BaseEmbedding(torch.nn.Module):
    """Base class that exposes a hidden_dim attribute."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)


class FullSequenceEmbedding(_BaseEmbedding):
    """Return the input sequence unchanged."""

    def __init__(self, seq_len: int) -> None:
        super().__init__(hidden_dim=seq_len)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float32)


class TailFocusEmbedding(_BaseEmbedding):
    """Preserve only the last ``keep_steps`` timesteps and zero the rest."""

    def __init__(self, seq_len: int, keep_steps: int) -> None:
        if keep_steps <= 0:
            raise ValueError("keep_steps must be positive for TailFocusEmbedding")
        super().__init__(hidden_dim=keep_steps)
        assert keep_steps <= seq_len, "keep_steps cannot exceed seq_len"
        self.keep_steps = int(keep_steps)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        keep = min(self.keep_steps, x.shape[-1])
        return x[:, :, -keep:]


class StepSubsetEmbedding(_BaseEmbedding):
    """Select specific timestep indices along the sequence dimension."""

    def __init__(self, seq_len: int, indices: Sequence[int]) -> None:
        if not indices:
            raise ValueError("indices must be a non-empty sequence for StepSubsetEmbedding")
        clean_indices = [int(idx) for idx in indices]
        if any(idx < 0 or idx >= seq_len for idx in clean_indices):
            raise IndexError(f"indices must fall within [0, {seq_len - 1}]")
        super().__init__(hidden_dim=len(clean_indices))
        self.register_buffer('indices', torch.as_tensor(clean_indices, dtype=torch.long))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        gathered = torch.index_select(x, dim=2, index=self.indices)
        return gathered.to(torch.float32)


class PACFEmbedding(_BaseEmbedding):
    """Per-channel ACF top-K selector with optional magnitude weighting."""

    def __init__(
        self,
        seq_len: int,
        data_config: Dict[str, Any],
        top_k: int = 8,
        use_weights: bool = True,
        max_lag: Optional[int] = None,
    ) -> None:
        super().__init__(hidden_dim=seq_len)
        if not isinstance(data_config, dict) or not data_config:
            raise ValueError("PACFEmbedding requires a non-empty data_config dictionary")
        self.seq_len = int(seq_len)
        self.top_k = max(1, int(top_k))
        self.use_weights = bool(use_weights)
        self.max_lag = max_lag
        args_ns = self._build_data_args(data_config)
        dataset, _ = data_provider(args_ns, flag=data_config.get('split', 'train'))
        series_matrix = np.asarray(dataset.data_x, dtype=np.float64)
        if series_matrix.ndim != 2:
            raise ValueError("Expected dataset.data_x to be 2D (time, channel)")
        self.num_channels = series_matrix.shape[1]
        mask = np.zeros((self.num_channels, self.seq_len), dtype=np.float32)
        channel_indices = []
        channel_weights = []
        for channel_idx in range(self.num_channels):
            channel_series = series_matrix[:, channel_idx]
            detect_lag = self._resolve_max_lag(channel_series.shape[0])
            acf_vals = self._safe_acf(channel_series, detect_lag)
            positions, weights = self._select_positions(acf_vals)
            actual_len = positions.size
            if actual_len:
                mask[channel_idx, positions] = 1.0
            if actual_len < self.top_k:
                pad_len = self.top_k - actual_len
                pad_pos = np.full(pad_len, self.seq_len - 1, dtype=np.int64)
                pad_w = np.zeros(pad_len, dtype=np.float64)
                positions = np.concatenate([positions, pad_pos], axis=0)
                weights = np.concatenate([weights, pad_w], axis=0)
            elif actual_len > self.top_k:
                positions = positions[: self.top_k]
                weights = weights[: self.top_k]
            channel_indices.append(positions)
            weight_base = weights if self.use_weights else np.ones_like(weights)
            channel_weights.append(weight_base)
        indices_arr = np.stack(channel_indices, axis=0)
        weights_arr = np.stack(channel_weights, axis=0)
        self.register_buffer('active_mask', torch.from_numpy(mask))
        self.register_buffer('indices', torch.from_numpy(indices_arr).long())
        self.register_buffer('weights', torch.from_numpy(weights_arr).float())

    @staticmethod
    def _build_data_args(data_config: Dict[str, Any]) -> SimpleNamespace:
        required = {'data', 'root_path', 'data_path'}
        missing = sorted(required - data_config.keys())
        if missing:
            raise KeyError(f"data_config missing required keys: {missing}")
        args_dict = dict(data_config)
        seq_len_override = args_dict.pop('seq_len_override', None)
        seq_len_value = args_dict.get('seq_len', seq_len_override)
        if seq_len_value is None:
            raise ValueError('seq_len must be provided in data_config or via seq_len_override')
        args_dict['seq_len'] = int(seq_len_value)
        defaults = {
            'label_len': args_dict.get('label_len', 0),
            'pred_len': args_dict.get('pred_len', 1),
            'features': args_dict.get('features', 'MS'),
            'target': args_dict.get('target', 'OT'),
            'freq': args_dict.get('freq', 'h'),
            'embed': args_dict.get('embed', 'timeF'),
            'batch_size': args_dict.get('batch_size', 1),
            'num_workers': args_dict.get('num_workers', 0),
            'augmentation_ratio': args_dict.get('augmentation_ratio', 0.0),
            'channel_limit': args_dict.get('channel_limit', -1),
        }
        for key, value in defaults.items():
            args_dict.setdefault(key, value)
        return SimpleNamespace(**args_dict)

    def _resolve_max_lag(self, series_length: int) -> int:
        upper = self.seq_len - 1
        if upper <= 0:
            raise ValueError('seq_len must be at least 2 for PACFEmbedding')
        if self.max_lag is None:
            max_lag = upper
        else:
            max_lag = min(int(self.max_lag), upper)
        return max(1, min(max_lag, series_length - 1))

    def _safe_acf(self, series: np.ndarray, nlags: int) -> np.ndarray:
        try:
            values = sm_acf(series, nlags=nlags, fft=True, missing='raise')
        except Exception:
            values = np.zeros(nlags + 1, dtype=np.float64)
            values[0] = 1.0
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    def _select_positions(self, acf_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if acf_vals.size <= 1:
            candidate_lags = np.array([1], dtype=np.int64)
            weights = np.array([1.0], dtype=np.float64)
        else:
            lags = np.arange(1, acf_vals.shape[0], dtype=np.int64)
            scores = np.abs(acf_vals[1:])
            order = np.argsort(-scores)
            candidate_lags = lags[order][: self.top_k]
            weights = scores[order][: self.top_k]
        positions = self.seq_len - candidate_lags
        valid = (positions >= 0) & (positions < self.seq_len)
        positions = positions[valid]
        weights = weights[valid]
        if positions.size == 0:
            positions = np.array([self.seq_len - 1], dtype=np.int64)
            weights = np.array([1.0], dtype=np.float64)
        order = np.argsort(positions)
        return positions[order], weights[order]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected input tensor of shape (batch, channels, seq_len)")
        if x.shape[-1] != self.seq_len:
            raise ValueError(f"Input seq_len {x.shape[-1]} does not match configured {self.seq_len}")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Input channel dimension {x.shape[1]} does not match dataset channels {self.num_channels}"
            )
        device = x.device
        x = x.to(torch.float32)
        gather_idx = self.indices.to(device)
        weights = self.weights.to(device)
        batch_size = x.shape[0]
        gather_idx = gather_idx.unsqueeze(0).expand(batch_size, -1, -1)
        weights = weights.unsqueeze(0)
        subset = torch.gather(x, dim=2, index=gather_idx)
        weighted_subset = subset * weights
        out = torch.zeros_like(x)
        out.scatter_(2, gather_idx, weighted_subset)
        return out


class WeightedEmbedding(_BaseEmbedding):
    """Assign per-timestep weights derived from statistics computed on each channel."""

    _SUPPORTED_METRICS = {"ACF", "PACF", "MI"}

    def __init__(self, seq_len: int, data_config: Dict[str, Any], metric: str = "ACF") -> None:
        if not isinstance(data_config, dict) or not data_config:
            raise ValueError("WeightedEmbedding requires a non-empty data_config dictionary")
        super().__init__(hidden_dim=seq_len)
        self.seq_len = int(seq_len)
        self.metric = str(metric).upper()
        if self.metric not in self._SUPPORTED_METRICS:
            raise ValueError(f"Unsupported metric '{metric}'. Choose from {sorted(self._SUPPORTED_METRICS)}")

        args_ns = PACFEmbedding._build_data_args({**data_config, 'seq_len_override': seq_len})
        dataset, _ = data_provider(args_ns, flag=data_config.get('split', 'train'))
        series_matrix = np.asarray(dataset.data_x, dtype=np.float64)
        if series_matrix.ndim != 2:
            raise ValueError("Expected dataset.data_x to be 2D (time, channel)")
        self.num_channels = series_matrix.shape[1]
        weights = np.zeros((self.num_channels, self.seq_len), dtype=np.float32)
        for channel_idx in tqdm(range(self.num_channels), desc=f"Computing channel weights by {self.metric}"):
            channel_series = series_matrix[:, channel_idx]
            weights[channel_idx] = self._build_weight_vector(channel_series)
        self.register_buffer('weights', torch.from_numpy(weights))

    def _build_weight_vector(self, series: np.ndarray) -> np.ndarray:
        metric_values = self._compute_metric(series)
        trimmed = np.abs(metric_values[: self.seq_len])
        if np.allclose(trimmed.sum(), 0.0):
            trimmed = np.ones_like(trimmed)
        weights = trimmed[::-1]
        max_val = weights.max()
        if max_val <= 0.0:
            return np.ones_like(weights, dtype=np.float32)
        normalized = weights / max_val
        return normalized.astype(np.float32)

    def _compute_metric(self, series: np.ndarray) -> np.ndarray:
        max_lag = max(1, min(self.seq_len - 1, len(series) - 1))
        if self.metric == "ACF":
            return self._safe_acf(series, max_lag)
        if self.metric == "PACF":
            return self._safe_pacf(series, max_lag)
        if self.metric == "MI":
            return self._mutual_information(series, max_lag)
        raise RuntimeError(f"Unexpected metric '{self.metric}' encountered.")

    def _safe_pacf(self, series: np.ndarray, nlags: int) -> np.ndarray:
        try:
            values = sm_pacf(series, nlags=nlags, fft=True, missing='raise')
        except Exception:
            values = np.zeros(nlags + 1, dtype=np.float64)
            values[0] = 1.0
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    def _mutual_information(self, series: np.ndarray, nlags: int) -> np.ndarray:
        values = np.zeros(nlags + 1, dtype=np.float64)
        values[0] = 1.0
        for lag in range(1, nlags + 1):
            x = series[lag:]
            y = series[:-lag]
            if x.size == 0 or y.size == 0:
                break
            values[lag] = self._estimate_mi(x, y)
        return values

    @staticmethod
    def _safe_acf(series: np.ndarray, nlags: int) -> np.ndarray:
        try:
            values = sm_acf(series, nlags=nlags, fft=True, missing='raise')
        except Exception:
            values = np.zeros(nlags + 1, dtype=np.float64)
            values[0] = 1.0
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _estimate_mi(x: np.ndarray, y: np.ndarray) -> float:
        bins = min(64, max(4, int(np.sqrt(x.size))))
        hist2d, _, _ = np.histogram2d(x, y, bins=bins)
        if hist2d.sum() == 0:
            return 0.0
        pxy = hist2d / hist2d.sum()
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        denom = px * py
        valid = (pxy > 0) & (denom > 0)
        if not np.any(valid):
            return 0.0
        mi = np.sum(pxy[valid] * np.log(pxy[valid] / denom[valid]))
        return float(max(mi, 0.0))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected input tensor of shape (batch, channels, seq_len)")
        if x.shape[-1] != self.seq_len:
            raise ValueError(f"Input seq_len {x.shape[-1]} does not match configured {self.seq_len}")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Input channel dimension {x.shape[1]} does not match dataset channels {self.num_channels}"
            )
        weights = self.weights.to(x.device).unsqueeze(0)
        return x.to(torch.float32) * weights


def build_embedding_model(config: Dict[str, Any], seq_len: int) -> torch.nn.Module:
    """Instantiate an embedding model based on ``config`` and base sequence length."""

    model_type = str(config.get('type', 'full_sequence')).lower()
    if model_type == 'full_sequence':
        return FullSequenceEmbedding(seq_len=seq_len)

    if model_type == 'tail_focus':
        keep_steps = int(config.get('keep_steps', 32))
        return TailFocusEmbedding(seq_len=seq_len, keep_steps=keep_steps)

    if model_type == 'nearby_emphasis':
        keep_steps = int(config.get('last_values', config.get('keep_steps', 32)))
        return TailFocusEmbedding(seq_len=seq_len, keep_steps=keep_steps)

    if model_type == 'pacf':
        data_config = config.get('data_config')
        if not isinstance(data_config, dict):
            raise ValueError("pacf embedding requires a 'data_config' dictionary")
        return PACFEmbedding(
            seq_len=seq_len,
            data_config={**data_config, 'seq_len_override': seq_len},
            top_k=int(config.get('keep_steps', 32)),
            use_weights=bool(config.get('use_weights', True)),
            max_lag=config.get('max_lag'),
        )

    if model_type == 'weighted':
        data_config = config.get('data_config')
        if not isinstance(data_config, dict):
            raise ValueError("weighted embedding requires a 'data_config' dictionary")
        metric = config.get('metric', 'ACF')
        return WeightedEmbedding(seq_len=seq_len, data_config=data_config, metric=metric)

    raise ValueError(f"Unsupported embedding model type: {model_type}")
