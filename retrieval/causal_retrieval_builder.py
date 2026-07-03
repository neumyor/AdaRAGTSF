"""
Causal retrieval builder.

Design goals:
 - Timestamp-first causal filtering: builder only passes absolute timestamps.
 - Retrieval logic is delegated to a pluggable vector backend.
 - Cache layout is owned here so model code does not depend on backend details.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from retrieval.embedding_model_factory import build_embedding_model
from retrieval.process import FaissRetrieval, LanceDBRetrieval

_VECTOR_BACKENDS = {
    "faiss": FaissRetrieval,
    "lancedb": LanceDBRetrieval,
}


def register_vector_backend(name: str, backend_cls: Any) -> None:
    """Register a vector retrieval backend for CausalRetrievalBuilder."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Backend name must be non-empty")
    _VECTOR_BACKENDS[key] = backend_cls


def available_vector_backends() -> List[str]:
    return sorted(_VECTOR_BACKENDS)


class _DatasetCollector:
    def __init__(self, seq_len: int, pred_len: int, channels: int, channels_list: Optional[List[int]]) -> None:
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.channels_list = [int(c) for c in channels_list] if channels_list is not None else None

    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

    def collect(
        self,
        ds,
        absolute_ts_offset: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[Tuple, Tuple]], List[int]]:
        n = len(ds)
        vals = torch.zeros((n, self.seq_len, self.channels), dtype=torch.float32)
        futs = torch.zeros((n, self.pred_len, self.channels), dtype=torch.float32)
        tf_list: List[np.ndarray] = []
        tps: List[Tuple[Tuple, Tuple]] = []
        timestamps: List[int] = []

        for i in range(n):
            _, seq_x, seq_y, seq_x_mark, seq_y_mark = ds[i]
            seq_x_np = np.asarray(seq_x, dtype=np.float32)
            seq_y_np = np.asarray(seq_y, dtype=np.float32)

            if self.channels_list is not None:
                max_channel = seq_x_np.shape[-1] - 1
                if any(c > max_channel for c in self.channels_list):
                    raise ValueError(
                        f"Channel index {max(c for c in self.channels_list if c > max_channel)} exceeds available channels {max_channel}"
                    )
                seq_x_selected = seq_x_np[:, self.channels_list]
                seq_y_selected = seq_y_np[:, self.channels_list]
            else:
                actual_channels = seq_x_np.shape[-1]
                if self.channels < actual_channels:
                    seq_x_selected = seq_x_np[:, : self.channels]
                    seq_y_selected = seq_y_np[:, : self.channels]
                else:
                    seq_x_selected = seq_x_np
                    seq_y_selected = seq_y_np

            vals[i, ...] = torch.as_tensor(seq_x_selected)
            futs[i, ...] = torch.as_tensor(seq_y_selected[-self.pred_len :, :])
            tf_first = np.asarray(seq_x_mark[0], dtype=np.float32)
            tf_list.append(tf_first)
            tps.append((self._timefeature_to_tuple(seq_x_mark[0]), self._timefeature_to_tuple(seq_y_mark[-1])))
            timestamps.append(int(absolute_ts_offset + i))

        tfs = torch.as_tensor(np.stack(tf_list, axis=0), dtype=torch.float32)
        return vals, futs, tfs, tps, timestamps


class _QueryPrecomputer:
    def __init__(
        self,
        channels: int,
        hidden_dim: int,
        topk: int,
        model: Any,
        retrievers: List[Any],
        normalize_embeddings: bool,
        normalize_eps: float,
        device: torch.device,
    ) -> None:
        self.channels = int(channels)
        self.hidden_dim = int(hidden_dim)
        self.topk = int(topk)
        self.model = model
        self.retrievers = retrievers
        self.normalize_embeddings = bool(normalize_embeddings)
        self.normalize_eps = float(normalize_eps)
        self.device = device

    @staticmethod
    def _zscore_np(x: np.ndarray, axis: int, eps: float) -> np.ndarray:
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        return ((x - mu) / sd).astype(np.float32, copy=False)

    @staticmethod
    def _build_filters_for_batch(
        query_timestamps: List[int],
        s: int,
        e: int,
        retrieval_target: str,
    ) -> List[Optional[Dict[str, Any]]]:
        if retrieval_target != "values":
            return [None] * (e - s)
        out: List[Optional[Dict[str, Any]]] = []
        for i in range(s, e):
            out.append(
                {
                    "retrieval_target": retrieval_target,
                    "query_timestamp": int(query_timestamps[i]),
                }
            )
        return out

    def precompute(
        self,
        split: str,
        query_tensor: torch.Tensor,
        query_timestamps: List[int],
        retrieval_target: str,
        batch_queries: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        c = int(self.channels)
        k = int(self.topk)
        n = int(query_tensor.shape[0])
        nn_idx = np.zeros((c, n, k), dtype=np.int32)

        bq = int(batch_queries) if batch_queries is not None else min(16, max(1, n))

        for s in tqdm(range(0, n, bq), desc=f"CausalRetrievalBuilder: precomputing Top-K neighbors in {split}, batch_queries={bq}"):
            e = min(n, s + bq)
            x_chunk = query_tensor[s:e, :, :]
            x_chunk = x_chunk.to(getattr(self.model, "device", self.device), non_blocking=True)
            x_q = x_chunk.permute(0, 2, 1).contiguous()
            q_out = self.model.encode(x_q)
            if isinstance(q_out, torch.Tensor):
                q = q_out.detach().cpu().numpy().astype(np.float32)
            else:
                q = np.asarray(q_out, dtype=np.float32)

            if q.ndim != 3:
                raise RuntimeError(f"model.encode (queries) must return 3D (B, C, H), got ndim={q.ndim}")
            if q.shape[1] != c:
                raise RuntimeError(f"model.encode (queries) channel mismatch: expected {c}, got {q.shape[1]}")
            if q.shape[2] != self.hidden_dim:
                raise RuntimeError(f"model.encode (queries) hidden dim mismatch: expected {self.hidden_dim}, got {q.shape[2]}")

            if self.normalize_embeddings:
                q = self._zscore_np(q, axis=2, eps=self.normalize_eps)

            filters_list = self._build_filters_for_batch(query_timestamps, s, e, retrieval_target)

            for ch in range(c):
                q_c = q[:, ch, :]
                results = self.retrievers[ch].retrieve_batch(q_c, top_k=k, filters_list=filters_list)
                for bi in range(e - s):
                    cands = results[bi]
                    if not cands:
                        nn_idx[ch, s + bi, :] = -1
                    else:
                        take = [int(d.get("idx", -1)) for d in cands[:k]]
                        if len(take) < k:
                            take.extend([-1] * (k - len(take)))
                        nn_idx[ch, s + bi, :] = np.asarray(take, dtype=np.int32)

        return {"nn_time_idx": nn_idx}


class _TensorExactPrecomputer:
    def __init__(
        self,
        channels: int,
        hidden_dim: int,
        topk: int,
        model: Any,
        corpus_embeddings: torch.Tensor,
        corpus_timestamps: List[int],
        normalize_embeddings: bool,
        normalize_eps: float,
        device: torch.device,
        channel_batch_size: int,
    ) -> None:
        self.channels = int(channels)
        self.hidden_dim = int(hidden_dim)
        self.topk = int(topk)
        self.model = model
        self.normalize_embeddings = bool(normalize_embeddings)
        self.normalize_eps = float(normalize_eps)
        self.device = device
        self.channel_batch_size = max(1, int(channel_batch_size))
        self.corpus_embeddings = corpus_embeddings.to(device=device, dtype=torch.float32, non_blocking=True)
        self.corpus_timestamps = torch.as_tensor(corpus_timestamps, dtype=torch.long, device=device)
        self.corpus_norm2 = torch.sum(self.corpus_embeddings * self.corpus_embeddings, dim=-1)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True).clamp_min(self.normalize_eps)
        return (x - mu) / sd

    def _encode(self, query_tensor: torch.Tensor) -> torch.Tensor:
        x_q = query_tensor.to(self.device, non_blocking=True).permute(0, 2, 1).contiguous()
        q_out = self.model.encode(x_q)
        if not isinstance(q_out, torch.Tensor):
            q_out = torch.as_tensor(q_out, dtype=torch.float32, device=self.device)
        q = q_out.to(device=self.device, dtype=torch.float32)
        if q.ndim != 3:
            raise RuntimeError(f"model.encode (queries) must return 3D (B, C, H), got ndim={q.ndim}")
        if q.shape[1] != self.channels:
            raise RuntimeError(f"model.encode (queries) channel mismatch: expected {self.channels}, got {q.shape[1]}")
        if q.shape[2] != self.hidden_dim:
            raise RuntimeError(f"model.encode (queries) hidden dim mismatch: expected {self.hidden_dim}, got {q.shape[2]}")
        if self.normalize_embeddings:
            q = self._normalize(q)
        return q

    def _eligible_mask(
        self,
        query_timestamps: List[int],
        s: int,
        e: int,
        retrieval_target: str,
    ) -> torch.Tensor:
        if retrieval_target != "values":
            return torch.ones((e - s, self.corpus_embeddings.shape[0]), dtype=torch.bool, device=self.device)
        q_ts = torch.as_tensor(query_timestamps[s:e], dtype=torch.long, device=self.device)
        return self.corpus_timestamps.unsqueeze(0) < q_ts.unsqueeze(1)

    @torch.no_grad()
    def precompute(
        self,
        split: str,
        query_tensor: torch.Tensor,
        query_timestamps: List[int],
        retrieval_target: str,
        batch_queries: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        c = int(self.channels)
        k = int(self.topk)
        n = int(query_tensor.shape[0])
        nn_idx = np.full((c, n, k), -1, dtype=np.int32)
        bq = int(batch_queries) if batch_queries is not None else min(256, max(1, n))
        corpus_count = int(self.corpus_embeddings.shape[0])
        if corpus_count == 0:
            return {"nn_time_idx": nn_idx}

        for s in tqdm(range(0, n, bq), desc=f"CausalRetrievalBuilder: tensor exact Top-K in {split}, batch_queries={bq}"):
            e = min(n, s + bq)
            q = self._encode(query_tensor[s:e, :, :])
            eligible = self._eligible_mask(query_timestamps, s, e, retrieval_target)
            if not bool(torch.any(eligible).item()):
                continue

            for cs in range(0, c, self.channel_batch_size):
                ce = min(c, cs + self.channel_batch_size)
                q_sub = q[:, cs:ce, :]
                corpus_sub = self.corpus_embeddings[:, cs:ce, :]
                q_norm2 = torch.sum(q_sub * q_sub, dim=-1).permute(1, 0).unsqueeze(-1)
                c_norm2 = self.corpus_norm2[:, cs:ce].permute(1, 0).unsqueeze(1)
                dot = torch.einsum("bch,nch->cbn", q_sub, corpus_sub)
                dist = (q_norm2 + c_norm2 - 2.0 * dot).clamp_min_(0.0)
                dist = dist.masked_fill(~eligible.unsqueeze(0), float("inf"))
                take_k = min(k, corpus_count)
                vals, idx = torch.topk(dist, k=take_k, dim=-1, largest=False)
                valid = torch.isfinite(vals)
                idx = torch.where(valid, idx, torch.full_like(idx, -1))
                if take_k < k:
                    pad = torch.full((ce - cs, e - s, k - take_k), -1, dtype=idx.dtype, device=idx.device)
                    idx = torch.cat([idx, pad], dim=-1)
                nn_idx[cs:ce, s:e, :] = idx.detach().cpu().numpy().astype(np.int32, copy=False)

        return {"nn_time_idx": nn_idx}


class _NeighborInspector:
    def __init__(self) -> None:
        self._raw_split_data: Dict[str, Dict[str, Any]] = {}

    def record_split(
        self,
        split: str,
        values: torch.Tensor,
        futures: torch.Tensor,
        time_summaries: Optional[torch.Tensor],
        time_pairs: List[Tuple[Tuple, Tuple]],
        timestamps: List[int],
    ) -> None:
        self._raw_split_data[split] = {
            "values": values,
            "futures": futures,
            "time_summaries": time_summaries,
            "time_pairs": time_pairs,
            "timestamps": timestamps,
        }

    def hydrate_from_kb(self, kb_dict: Dict[str, Dict[str, Any]]) -> None:
        hydrated: Dict[str, Dict[str, Any]] = {}
        required = (
            "full_values",
            "full_futures",
            "full_time_summaries",
            "full_time_pairs",
            "full_timestamps",
        )
        for split, split_dict in kb_dict.items():
            missing = [key for key in required if key not in split_dict]
            if missing:
                raise RuntimeError(
                    f"Cache for split '{split}' is missing {missing}; rebuild caches with cache_payload='analysis'."
                )
            hydrated[split] = {
                "values": split_dict["full_values"],
                "futures": split_dict["full_futures"],
                "time_summaries": split_dict["full_time_summaries"],
                "time_pairs": split_dict["full_time_pairs"],
                "timestamps": split_dict["full_timestamps"],
            }
        self._raw_split_data = hydrated

    @staticmethod
    def _to_cpu(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        return t.detach().cpu()

    def get_sample_with_neighbors(
        self,
        signature: str,
        split: str,
        sample_idx: int,
        channel_idx: int,
        topk: Optional[int],
        retrieval_dict: Dict[str, Dict[str, np.ndarray]],
        kb_dict: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        split_key = split.lower()
        if split_key not in self._raw_split_data:
            raise ValueError(f"Unknown split '{split}'. Available: {list(self._raw_split_data.keys())}")
        if retrieval_dict is None or split_key not in retrieval_dict:
            raise RuntimeError(f"Retrieval results for split '{split_key}' are unavailable")

        split_raw = self._raw_split_data[split_key]
        values: torch.Tensor = split_raw["values"]
        futures: torch.Tensor = split_raw["futures"]
        time_summaries: Optional[torch.Tensor] = split_raw.get("time_summaries")
        time_pairs: List[Tuple[Tuple, Tuple]] = split_raw.get("time_pairs", [])
        timestamps: List[int] = split_raw.get("timestamps", [])

        if sample_idx < 0 or sample_idx >= values.shape[0]:
            raise IndexError(f"sample_idx {sample_idx} out of range for split '{split_key}'")
        if channel_idx < 0 or channel_idx >= values.shape[2]:
            raise IndexError(f"channel_idx {channel_idx} out of range (channels={values.shape[2]})")

        sample_history = self._to_cpu(values[sample_idx])
        sample_future = self._to_cpu(futures[sample_idx])
        sample_summary = self._to_cpu(time_summaries[sample_idx]) if time_summaries is not None else None
        sample_pair = time_pairs[sample_idx] if sample_idx < len(time_pairs) else None
        sample_timestamp = int(timestamps[sample_idx]) if sample_idx < len(timestamps) else None

        nn_time_idx = retrieval_dict[split_key]["nn_time_idx"]
        if sample_idx >= nn_time_idx.shape[1]:
            raise IndexError(
                f"sample_idx {sample_idx} exceeds retrieval cache for split '{split_key}' (N={nn_time_idx.shape[1]})"
            )
        if channel_idx >= nn_time_idx.shape[0]:
            raise IndexError(f"channel_idx {channel_idx} exceeds retrieval cache (C={nn_time_idx.shape[0]})")

        max_k = nn_time_idx.shape[-1]
        k = max_k if topk is None else min(int(topk), max_k)
        k = max(1, k)
        neighbor_indices = nn_time_idx[channel_idx, sample_idx, :k]

        train_kb = kb_dict["train"]
        corpus_values: torch.Tensor = train_kb["values"]
        corpus_futures: torch.Tensor = train_kb["futures"]
        corpus_time_pairs: List[Tuple[Tuple, Tuple]] = train_kb.get("time_pairs", [])
        corpus_time_summaries: Optional[torch.Tensor] = train_kb.get("corpus_time_summaries")
        corpus_timestamps: List[int] = train_kb.get("timestamps", [])
        corpus_indices = train_kb["corpus_indices"]

        neighbors: List[Dict[str, Any]] = []
        for idx in neighbor_indices:
            corpus_idx = int(idx)
            if corpus_idx < 0 or corpus_idx >= corpus_values.shape[0]:
                continue
            neighbor_history = self._to_cpu(corpus_values[corpus_idx])
            neighbor_future = self._to_cpu(corpus_futures[corpus_idx])
            neighbor_pair = corpus_time_pairs[corpus_idx] if corpus_idx < len(corpus_time_pairs) else None
            neighbor_summary = (
                self._to_cpu(corpus_time_summaries[corpus_idx]) if corpus_time_summaries is not None else None
            )
            neighbor_timestamp = int(corpus_timestamps[corpus_idx]) if corpus_idx < len(corpus_timestamps) else None
            dataset_idx = int(corpus_indices[corpus_idx]) if corpus_indices is not None else corpus_idx
            neighbors.append(
                {
                    "rank": len(neighbors) + 1,
                    "corpus_index": corpus_idx,
                    "dataset_index": dataset_idx,
                    "timestamp": neighbor_timestamp,
                    "history": neighbor_history,
                    "future": neighbor_future,
                    "history_channel": neighbor_history[:, channel_idx],
                    "future_channel": neighbor_future[:, channel_idx],
                    "time_pair": neighbor_pair,
                    "time_summary": neighbor_summary,
                }
            )

        return {
            "signature": signature,
            "split": split_key,
            "sample_idx": sample_idx,
            "channel_idx": channel_idx,
            "sample": {
                "timestamp": sample_timestamp,
                "history": sample_history,
                "future": sample_future,
                "history_channel": sample_history[:, channel_idx],
                "future_channel": sample_future[:, channel_idx],
                "time_pair": sample_pair,
                "time_summary": sample_summary,
            },
            "neighbors": neighbors,
        }


class CausalRetrievalBuilder:
    def __init__(self, builder_config: Dict[str, Any], model: Any = None) -> None:
        self.config = dict(builder_config or {})
        self.model = model

        try:
            self.seq_len = int(self.config["seq_len"])
            self.pred_len = int(self.config["pred_len"])
            channels_config = self.config["channels"]
            if isinstance(channels_config, list):
                self.channels_list = [int(c) for c in channels_config]
                self.channels = len(self.channels_list)
            elif isinstance(channels_config, int):
                self.channels_list = None
                self.channels = int(channels_config)
            else:
                raise ValueError("channels must be an int or a list of ints")
        except KeyError as exc:
            raise ValueError(f"Missing required builder_config key: {exc}")

        embedding_cfg = self.config.get("embedding_model")
        if self.model is None:
            if embedding_cfg is None:
                raise ValueError("CausalRetrievalBuilder requires either a model instance or embedding_model config")
            self.model = build_embedding_model(dict(embedding_cfg), seq_len=self.seq_len)

        signature = self.config.get("signature")
        if signature is None or not str(signature).strip():
            raise ValueError("builder_config must include a non-empty 'signature'")

        self.signature = str(signature).strip()
        self.cache_payload = str(self.config.get("cache_payload", "minimal") or "minimal").lower()
        if self.cache_payload not in {"minimal", "analysis"}:
            raise ValueError("cache_payload must be one of ['minimal', 'analysis']")
        self._cache_signature = f"{self.signature}_payload{self.cache_payload}"
        self.hidden_dim = int(self.model.hidden_dim)
        self.topk = int(self.config.get("topk", 5))
        self.kb_stride = int(self.config.get("kb_stride", 1))

        self.retrieval_backend = str(self.config.get("retrieval_backend", "faiss") or "faiss").lower()
        if self.retrieval_backend not in _VECTOR_BACKENDS:
            raise ValueError(
                f"Unsupported retrieval_backend={self.retrieval_backend}. "
                f"Available backends: {sorted(_VECTOR_BACKENDS)}"
            )

        self.retrieval_backend_params = {
            "index": "flat",
            "strict_history_only": False,
            "strict_timestamp_filter": True,
        }
        self.retrieval_backend_params.update(dict(self.config.get("retrieval_backend_params", {}) or {}))
        self.normalize_embeddings = bool(self.config.get("normalize_embeddings", False))
        self.normalize_eps = float(self.config.get("normalize_eps", 1e-6))
        self.retrieval_target = str(self.config.get("retrieval_target", "values"))
        self.max_encode_batch = int(self.config.get("max_encode_batch", 2048))
        default_query_batch = 1024 if self.retrieval_backend == "lancedb" else 32
        self.retrieval_query_batch_size = max(
            1,
            int(self.config.get("retrieval_query_batch_size", default_query_batch)),
        )
        self.precompute_engine = str(self.config.get("precompute_engine", "auto") or "auto").lower()
        if self.precompute_engine not in {"auto", "backend", "tensor_exact"}:
            raise ValueError("precompute_engine must be one of ['auto', 'backend', 'tensor_exact']")
        self.tensor_exact_channel_batch_size = max(1, int(self.config.get("tensor_exact_channel_batch_size", 16)))
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        self.cache_dir = str(self.config.get("cache_dir", "./cache/retrieval"))
        os.makedirs(self.cache_dir, exist_ok=True)

        self.kb_dict: Optional[Dict[str, Dict[str, Any]]] = None
        self.retrieval_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._split_time_pairs: Optional[Dict[str, List[Tuple[Tuple, Tuple]]]] = None
        self._split_timestamps: Optional[Dict[str, List[int]]] = None
        self.retrievers: Optional[List[Any]] = None
        self._inspector: Optional[_NeighborInspector] = None
        self._prepared = False

    def _cache_paths(self) -> Dict[str, Dict[str, str]]:
        kb_paths = {
            "train": os.path.join(self.cache_dir, f"{self._cache_signature}_kb_train.pt"),
            "valid": os.path.join(self.cache_dir, f"{self._cache_signature}_kb_valid.pt"),
            "test": os.path.join(self.cache_dir, f"{self._cache_signature}_kb_test.pt"),
        }
        retrieval_paths = {
            "train": os.path.join(self.cache_dir, f"{self._cache_signature}_retr_train.pt"),
            "valid": os.path.join(self.cache_dir, f"{self._cache_signature}_retr_valid.pt"),
            "test": os.path.join(self.cache_dir, f"{self._cache_signature}_retr_test.pt"),
        }
        return {"kb": kb_paths, "retrieval": retrieval_paths}

    def _load_cache(self) -> bool:
        paths = self._cache_paths()
        all_paths = list(paths["kb"].values()) + list(paths["retrieval"].values())
        if not all(os.path.exists(p) for p in all_paths):
            return False

        self.kb_dict = {split: torch.load(path, map_location="cpu", weights_only=False) for split, path in paths["kb"].items()}
        self.retrieval_dict = {
            split: torch.load(path, map_location="cpu", weights_only=False)
            for split, path in paths["retrieval"].items()
        }
        self._split_time_pairs = {split: self.kb_dict[split].get("time_pairs", []) for split in self.kb_dict}
        self._split_timestamps = {split: self.kb_dict[split].get("timestamps", []) for split in self.kb_dict}
        self._inspector = None
        if self.cache_payload == "analysis":
            inspector = _NeighborInspector()
            inspector.hydrate_from_kb(self.kb_dict)
            self._inspector = inspector
        self._prepared = True
        return True

    def _cache_kb_payload(self, split: str, split_dict: Dict[str, Any]) -> Dict[str, Any]:
        if self.cache_payload == "analysis":
            return split_dict

        if split == "train":
            keep = {
                "values",
                "futures",
                "timestamps",
                "corpus_indices",
                "stride",
            }
        else:
            keep = {
                "timestamps",
            }
        return {key: split_dict[key] for key in keep if key in split_dict}

    def _save_cache(self) -> None:
        if self.kb_dict is None or self.retrieval_dict is None:
            return
        paths = self._cache_paths()
        for split, path in paths["kb"].items():
            torch.save(self._cache_kb_payload(split, self.kb_dict[split]), path)
        for split, path in paths["retrieval"].items():
            torch.save(self.retrieval_dict[split], path)

    @staticmethod
    def _zscore_np(x: np.ndarray, axis: int, eps: float) -> np.ndarray:
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        return ((x - mu) / sd).astype(np.float32, copy=False)

    def build_if_needed(self, train_data, valid_data, test_data) -> None:
        if self._prepared:
            return
        if self._load_cache():
            return

        collector = _DatasetCollector(self.seq_len, self.pred_len, self.channels, self.channels_list)
        inspector = _NeighborInspector()

        tr_vals, tr_futs, tr_tfs, tr_pairs, tr_ts = collector.collect(train_data, absolute_ts_offset=0)
        va_vals, va_futs, va_tfs, va_pairs, va_ts = collector.collect(valid_data, absolute_ts_offset=len(train_data))
        te_vals, te_futs, te_tfs, te_pairs, te_ts = collector.collect(
            test_data, absolute_ts_offset=len(train_data) + len(valid_data)
        )

        stride = max(1, int(self.kb_stride))
        corpus_indices_np = np.arange(len(tr_vals))[::stride]
        corpus_indices = torch.as_tensor(corpus_indices_np, dtype=torch.long)

        tr_corpus_vals = tr_vals.index_select(0, corpus_indices)
        tr_corpus_futs = tr_futs.index_select(0, corpus_indices)
        tr_corpus_tfs = tr_tfs.index_select(0, corpus_indices)
        tr_corpus_pairs = [tr_pairs[i] for i in corpus_indices_np.tolist()]
        tr_corpus_ts = [int(tr_ts[i]) for i in corpus_indices_np.tolist()]

        self.kb_dict = {
            "train": {
                "values": tr_corpus_vals,
                "futures": tr_corpus_futs,
                "corpus_time_summaries": tr_corpus_tfs,
                "time_summaries": tr_tfs,
                "time_pairs": tr_corpus_pairs,
                "timestamps": tr_corpus_ts,
                "corpus_indices": corpus_indices_np,
                "stride": stride,
                "full_values": tr_vals,
                "full_futures": tr_futs,
                "full_time_summaries": tr_tfs,
                "full_time_pairs": tr_pairs,
                "full_timestamps": tr_ts,
            },
            "valid": {
                "values": va_vals,
                "futures": va_futs,
                "time_summaries": va_tfs,
                "time_pairs": va_pairs,
                "timestamps": va_ts,
                "full_values": va_vals,
                "full_futures": va_futs,
                "full_time_summaries": va_tfs,
                "full_time_pairs": va_pairs,
                "full_timestamps": va_ts,
            },
            "test": {
                "values": te_vals,
                "futures": te_futs,
                "time_summaries": te_tfs,
                "time_pairs": te_pairs,
                "timestamps": te_ts,
                "full_values": te_vals,
                "full_futures": te_futs,
                "full_time_summaries": te_tfs,
                "full_time_pairs": te_pairs,
                "full_timestamps": te_ts,
            },
        }
        self._split_time_pairs = {"train": tr_corpus_pairs, "valid": va_pairs, "test": te_pairs}
        self._split_timestamps = {"train": tr_corpus_ts, "valid": va_ts, "test": te_ts}
        inspector.record_split("train", tr_vals, tr_futs, tr_tfs, tr_pairs, tr_ts)
        inspector.record_split("valid", va_vals, va_futs, va_tfs, va_pairs, va_ts)
        inspector.record_split("test", te_vals, te_futs, te_tfs, te_pairs, te_ts)

        target_device = self.device if self.device is not None else getattr(self.model, "device", torch.device("cpu"))
        try:
            self.model = self.model.to(target_device)
        except Exception:
            pass

        corpus_tensor = tr_corpus_vals if self.retrieval_target == "values" else tr_corpus_futs
        n_corpus = int(corpus_tensor.shape[0])
        chunk = min(self.max_encode_batch, 64)
        use_tensor_exact = self.precompute_engine == "tensor_exact" or (
            self.precompute_engine == "auto"
            and str(self.retrieval_backend_params.get("index", "flat")).lower() == "flat"
            and str(self.retrieval_backend_params.get("metric", "l2")).lower() in {"l2", ""}
        )

        self.retrievers = []
        retriever_cls = _VECTOR_BACKENDS[self.retrieval_backend]
        if not use_tensor_exact:
            for _ in range(self.channels):
                retr = retriever_cls(params=self.retrieval_backend_params)
                retr.metric = "l2"
                retr.begin_index(dim=self.hidden_dim, metric="l2", params=self.retrieval_backend_params)
                self.retrievers.append(retr)

        corpus_embedding_chunks: List[torch.Tensor] = []

        with torch.no_grad():
            for s in tqdm(range(0, n_corpus, chunk), desc=f"CausalRetrievalBuilder: building vector indices, chunk={chunk}"):
                e = min(n_corpus, s + chunk)
                x_chunk = corpus_tensor[s:e, :, :]
                model_device = getattr(self.model, "device", target_device)
                x_chunk = x_chunk.to(model_device, non_blocking=True)
                x_enc_in = x_chunk.permute(0, 2, 1).contiguous()

                h_out = self.model.encode(x_enc_in)
                if isinstance(h_out, torch.Tensor):
                    h_chunk = h_out.detach().cpu().numpy().astype(np.float32)
                else:
                    h_chunk = np.asarray(h_out, dtype=np.float32)

                if h_chunk.ndim != 3:
                    raise RuntimeError(f"model.encode must return 3D (B, C, H), got ndim={h_chunk.ndim}")
                if h_chunk.shape[1] != self.channels:
                    raise RuntimeError(
                        f"model.encode channel mismatch: expected {self.channels}, got {h_chunk.shape[1]}"
                    )
                if h_chunk.shape[2] != self.hidden_dim:
                    raise RuntimeError(
                        f"model.encode hidden dim mismatch: expected {self.hidden_dim}, got {h_chunk.shape[2]}"
                    )

                if self.normalize_embeddings:
                    h_chunk = self._zscore_np(h_chunk, axis=2, eps=self.normalize_eps)

                if use_tensor_exact:
                    corpus_embedding_chunks.append(torch.from_numpy(h_chunk.copy()))
                else:
                    meta_chunk = [{"timestamp": int(ts)} for ts in tr_corpus_ts[s:e]]
                    for ch in range(self.channels):
                        self.retrievers[ch].add(h_chunk[:, ch, :], meta=meta_chunk)

        if use_tensor_exact:
            corpus_embeddings = torch.cat(corpus_embedding_chunks, dim=0) if corpus_embedding_chunks else torch.empty(
                (0, self.channels, self.hidden_dim), dtype=torch.float32
            )
            qp = _TensorExactPrecomputer(
                channels=self.channels,
                hidden_dim=self.hidden_dim,
                topk=self.topk,
                model=self.model,
                corpus_embeddings=corpus_embeddings,
                corpus_timestamps=tr_corpus_ts,
                normalize_embeddings=self.normalize_embeddings,
                normalize_eps=self.normalize_eps,
                device=self.device,
                channel_batch_size=self.tensor_exact_channel_batch_size,
            )
        else:
            qp = _QueryPrecomputer(
                channels=self.channels,
                hidden_dim=self.hidden_dim,
                topk=self.topk,
                model=self.model,
                retrievers=self.retrievers,
                normalize_embeddings=self.normalize_embeddings,
                normalize_eps=self.normalize_eps,
                device=self.device,
            )

        self.retrieval_dict = {}
        q_train = tr_vals if self.retrieval_target == "values" else tr_futs
        q_valid = va_vals if self.retrieval_target == "values" else va_futs
        q_test = te_vals if self.retrieval_target == "values" else te_futs

        self.retrieval_dict["train"] = qp.precompute(
            "train", q_train, tr_ts, self.retrieval_target, batch_queries=self.retrieval_query_batch_size
        )
        self.retrieval_dict["valid"] = qp.precompute(
            "valid", q_valid, va_ts, self.retrieval_target, batch_queries=self.retrieval_query_batch_size
        )
        self.retrieval_dict["test"] = qp.precompute(
            "test", q_test, te_ts, self.retrieval_target, batch_queries=self.retrieval_query_batch_size
        )

        self._save_cache()
        self._inspector = inspector
        self._prepared = True

    def get_sample_with_neighbors(
        self,
        split: str,
        sample_idx: int,
        channel_idx: int,
        topk: Optional[int] = None,
    ):
        if not self._prepared:
            raise RuntimeError("CausalRetrievalBuilder has not been built yet. Call build_if_needed first.")
        if self._inspector is None:
            raise RuntimeError(
                "Neighbor inspector is not available from minimal caches. "
                "Rebuild with cache_payload='analysis' for neighbor inspection."
            )
        return self._inspector.get_sample_with_neighbors(
            signature=self.signature,
            split=split,
            sample_idx=sample_idx,
            channel_idx=channel_idx,
            topk=topk,
            retrieval_dict=self.retrieval_dict,
            kb_dict=self.kb_dict,
        )
