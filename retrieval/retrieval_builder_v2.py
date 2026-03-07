"""
RetrievalBuilder v2

Enhancements over the original builder:
 - Requires an explicit `signature` in the config for cache naming.
 - Persists per-split tensors for later inspection.
 - Exposes `get_sample_with_neighbors` to fetch per-sample/channel details along with
   their precomputed neighbors.

This revision further decomposes internal responsibilities into builder-owned helper
instances that are recreated on each `build_if_needed` invocation. The helpers keep
retrieval construction, cache management, and inspection logic decoupled while keeping
config inputs flexible via dicts.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from retrieval.embedding_model_factory import build_embedding_model
from retrieval.process import FaissRetrieval, FaissRetrievalV2, FaissRetrievalV3
from contracts.retrieval import IRetrievalProcess


class _DatasetCollector:
    def __init__(self, seq_len: int, pred_len: int, channels: int, channels_list: Optional[List[int]]) -> None:
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.channels_list = [int(c) for c in channels_list] if channels_list is not None else None

    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

    def collect(self, ds) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[Tuple, Tuple]]]:
        N = len(ds)
        vals = torch.zeros((N, self.seq_len, self.channels), dtype=torch.float32)
        futs = torch.zeros((N, self.pred_len, self.channels), dtype=torch.float32)
        tf_list: List[np.ndarray] = []
        tps: List[Tuple[Tuple, Tuple]] = []
        for i in range(N):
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
                    seq_x_selected = seq_x_np[:, :self.channels]
                    seq_y_selected = seq_y_np[:, :self.channels]
                else:
                    seq_x_selected = seq_x_np
                    seq_y_selected = seq_y_np

            vals[i, ...] = torch.as_tensor(seq_x_selected)
            futs[i, ...] = torch.as_tensor(seq_y_selected[-self.pred_len :, :])
            tf_first = np.asarray(seq_x_mark[0], dtype=np.float32)
            tf_list.append(tf_first)
            tps.append((self._timefeature_to_tuple(seq_x_mark[0]), self._timefeature_to_tuple(seq_y_mark[-1])))

        tfs = torch.as_tensor(np.stack(tf_list, axis=0), dtype=torch.float32)
        return vals, futs, tfs, tps


class _CorpusBuilder:
    def build(self,
              tr_vals: torch.Tensor,
              tr_futs: torch.Tensor,
              tr_tfs: torch.Tensor,
              tr_pairs: List[Tuple[Tuple, Tuple]],
              kb_stride: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[Tuple, Tuple]], np.ndarray, int]:
        stride = max(1, int(kb_stride))
        corpus_indices_np = np.arange(len(tr_vals))[::stride]
        corpus_indices = torch.as_tensor(corpus_indices_np, dtype=torch.long)
        tr_corpus_vals = tr_vals.index_select(0, corpus_indices)
        tr_corpus_futs = tr_futs.index_select(0, corpus_indices)
        tr_corpus_tfs = tr_tfs.index_select(0, corpus_indices)
        tr_corpus_pairs = [tr_pairs[i] for i in corpus_indices_np.tolist()]
        return tr_corpus_vals, tr_corpus_futs, tr_corpus_tfs, tr_corpus_pairs, corpus_indices_np, stride


class _CacheManager:
    def __init__(self, cache_dir: str, signature: str) -> None:
        self.cache_dir = cache_dir
        self.signature = signature
        self.paths = self._build_paths()

    def _build_paths(self) -> Dict[str, Dict[str, str]]:
        kb_paths = {
            'train': os.path.join(self.cache_dir, f"{self.signature}_kb_train.pt"),
            'valid': os.path.join(self.cache_dir, f"{self.signature}_kb_valid.pt"),
            'test': os.path.join(self.cache_dir, f"{self.signature}_kb_test.pt"),
        }
        retrieval_paths = {
            'train': os.path.join(self.cache_dir, f"{self.signature}_retr_train.pt"),
            'valid': os.path.join(self.cache_dir, f"{self.signature}_retr_valid.pt"),
            'test': os.path.join(self.cache_dir, f"{self.signature}_retr_test.pt"),
        }
        return {'kb': kb_paths, 'retrieval': retrieval_paths}

    def load(self, map_location: str = 'cpu') -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[Tuple[Tuple, Tuple]]]]]:
        all_paths = list(self.paths['kb'].values()) + list(self.paths['retrieval'].values())
        if not all(os.path.exists(p) for p in all_paths):
            return None

        kb_dict = {split: torch.load(path, map_location=map_location, weights_only=False) for split, path in self.paths['kb'].items()}
        retrieval_dict = {split: torch.load(path, map_location=map_location, weights_only=False)
                          for split, path in self.paths['retrieval'].items()}
        split_time_pairs = {split: kb_dict[split].get('time_pairs', []) for split in kb_dict}
        print(f"[info] Loaded RetrievalBuilder v2 caches with signature '{self.signature}' from {self.cache_dir}")
        return kb_dict, retrieval_dict, split_time_pairs

    def save(self, kb_dict: Dict[str, Any], retrieval_dict: Dict[str, Any]) -> None:
        torch.save(kb_dict['train'], self.paths['kb']['train'])
        torch.save(kb_dict['valid'], self.paths['kb']['valid'])
        torch.save(kb_dict['test'], self.paths['kb']['test'])
        torch.save(retrieval_dict['train'], self.paths['retrieval']['train'])
        torch.save(retrieval_dict['valid'], self.paths['retrieval']['valid'])
        torch.save(retrieval_dict['test'], self.paths['retrieval']['test'])


class _RetrieverFactory:
    def __init__(self,
                 channels: int,
                 hidden_dim: int,
                 retriever_index_params: Dict[str, Any],
                 retriever_impl: str,
                 model: Any,
                 device: torch.device,
                 normalize_embeddings: bool,
                 normalize_eps: float) -> None:
        self.channels = int(channels)
        self.hidden_dim = int(hidden_dim)
        self.retriever_index_params = dict(retriever_index_params or {'index': 'flat'})
        self.retriever_impl = str(retriever_impl or 'faiss').lower()
        self.model = model
        self.device = device
        self.normalize_embeddings = bool(normalize_embeddings)
        self.normalize_eps = float(normalize_eps)

    @staticmethod
    def _zscore_np(x: np.ndarray, axis: int, eps: float) -> np.ndarray:
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    def build(self) -> List[IRetrievalProcess]:
        if self.retriever_impl in ('faiss_v3', 'v3'):
            retriever_cls = FaissRetrievalV3
        elif self.retriever_impl in ('faiss_v2', 'v2'):
            retriever_cls = FaissRetrievalV2
        else:
            retriever_cls = FaissRetrieval
        retrievers: List[IRetrievalProcess] = []
        for _ in range(self.channels):
            retr = retriever_cls(params=self.retriever_index_params)
            retr.metric = 'l2'
            retr.begin_index(dim=self.hidden_dim, metric='l2', params=self.retriever_index_params)
            retrievers.append(retr)
        return retrievers

    def encode_corpus(
        self,
        retrievers: List[IRetrievalProcess],
        corpus_tensor: torch.Tensor,
        corpus_time_pairs: Optional[List[Tuple[Tuple, Tuple]]] = None,
        chunk: int = 64,
    ) -> Any:
        if self.model is None:
            raise RuntimeError('RetrievalBuilder requires a model with .encode() to build FAISS indices')

        target_device = self.device if self.device is not None else getattr(self.model, 'device', torch.device('cpu'))
        try:
            self.model = self.model.to(target_device)
        except Exception:
            pass

        N_corpus = int(corpus_tensor.shape[0])
        with torch.no_grad():
            for s in tqdm(range(0, N_corpus, chunk), desc=f"RetrievalBuilder: building FAISS indices, chunk={chunk}"):
                e = min(N_corpus, s + chunk)
                x_chunk = corpus_tensor[s:e, :, :]
                model_device = getattr(self.model, 'device', target_device)
                x_chunk = x_chunk.to(model_device, non_blocking=True)
                x_enc_in = x_chunk.permute(0, 2, 1).contiguous()

                H_out = self.model.encode(x_enc_in)
                if isinstance(H_out, torch.Tensor):
                    H_chunk = H_out.detach().cpu().numpy().astype(np.float32)
                else:
                    H_chunk = np.asarray(H_out, dtype=np.float32)

                if H_chunk.ndim != 3:
                    raise RuntimeError(f"model.encode must return a 3D array/Tensor (B, C, H); got ndim={H_chunk.ndim}.")
                if H_chunk.shape[1] != self.channels:
                    raise RuntimeError(
                        f"model.encode returned wrong channel dimension: expected C={self.channels} at axis=1, got {H_chunk.shape[1]}."
                    )
                if H_chunk.shape[2] != self.hidden_dim:
                    raise RuntimeError(
                        f"model.encode returned hidden-dim {H_chunk.shape[2]} but expected hidden_dim={self.hidden_dim}."
                    )

                if self.normalize_embeddings:
                    H_chunk = self._zscore_np(H_chunk, axis=2, eps=self.normalize_eps)

                meta_chunk: Optional[List[Dict[str, Any]]] = None
                if corpus_time_pairs is not None:
                    pair_chunk = corpus_time_pairs[s:e]
                    meta_chunk = [{'time_pair': pair} for pair in pair_chunk]

                for c in range(self.channels):
                    retrievers[c].add(H_chunk[:, c, :], meta=meta_chunk)

        return self.model


class _QueryPrecomputer:
    def __init__(self,
                 channels: int,
                 hidden_dim: int,
                 topk: int,
                 model: Any,
                 retrievers: List[IRetrievalProcess],
                 normalize_embeddings: bool,
                 normalize_eps: float,
                 device: torch.device) -> None:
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
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    @staticmethod
    def _build_filters_for_batch(
        query_pairs: List[Tuple[Tuple, Tuple]],
        s: int,
        e: int,
        retrieval_target: str,
    ) -> List[Optional[Dict[str, Any]]]:
        if retrieval_target != 'values':
            return [None] * (e - s)
        out: List[Optional[Dict[str, Any]]] = []
        for i in range(s, e):
            out.append({
                'retrieval_target': retrieval_target,
                'query_time_pair': query_pairs[i],
            })
        return out

    def precompute(self,
                   split: str,
                   query_tensor: torch.Tensor,
                   query_pairs: List[Tuple[Tuple, Tuple]],
                   retrieval_target: str,
                   batch_queries: Optional[int] = None) -> Dict[str, np.ndarray]:
        C = int(self.channels)
        K = int(self.topk)
        N = int(query_tensor.shape[0])
        nn_idx = np.zeros((C, N, K), dtype=np.int32)

        bq = int(batch_queries) if batch_queries is not None else min(16, max(1, N))

        for s in tqdm(range(0, N, bq), desc=f"RetrievalBuilder: precomputing Top-K neighbors in {split}, batch_queries={bq}"):
            e = min(N, s + bq)
            x_chunk = query_tensor[s:e, :, :]
            x_chunk = x_chunk.to(getattr(self.model, 'device', self.device), non_blocking=True)
            x_q = x_chunk.permute(0, 2, 1).contiguous()
            Q_out = self.model.encode(x_q)
            if isinstance(Q_out, torch.Tensor):
                Q = Q_out.detach().cpu().numpy().astype(np.float32)
            else:
                Q = np.asarray(Q_out, dtype=np.float32)

            if Q.ndim != 3:
                raise RuntimeError(f"model.encode (queries) must return a 3D array/Tensor (B, C, H); got ndim={Q.ndim}.")
            if Q.shape[1] != C:
                raise RuntimeError(f"model.encode (queries) returned wrong channel dim: expected C={C} at axis=1, got {Q.shape[1]}.")
            if Q.shape[2] != self.hidden_dim:
                raise RuntimeError(f"model.encode (queries) returned hidden-dim {Q.shape[2]} but expected {self.hidden_dim}.")

            if self.normalize_embeddings:
                Q = self._zscore_np(Q, axis=2, eps=self.normalize_eps)

            filters_list = self._build_filters_for_batch(query_pairs, s, e, retrieval_target)

            for c in range(C):
                Q_c = Q[:, c, :]

                results = self.retrievers[c].retrieve_batch(Q_c, top_k=K, filters_list=filters_list)
                for bi in range(e - s):
                    cands = results[bi]
                    if not cands:
                        nn_idx[c, s + bi, :] = -1
                    else:
                        take = [int(d.get('idx', -1)) for d in cands[:K]]
                        if len(take) < K:
                            take.extend([-1] * (K - len(take)))
                        nn_idx[c, s + bi, :] = np.asarray(take, dtype=np.int32)

        return {'nn_time_idx': nn_idx}


class _NeighborInspector:
    def __init__(self) -> None:
        self._raw_split_data: Dict[str, Dict[str, Any]] = {}

    def record_split(self,
                     split: str,
                     values: torch.Tensor,
                     futures: torch.Tensor,
                     time_summaries: Optional[torch.Tensor],
                     time_pairs: List[Tuple[Tuple, Tuple]]) -> None:
        self._raw_split_data[split] = {
            'values': values,
            'futures': futures,
            'time_summaries': time_summaries,
            'time_pairs': time_pairs,
        }

    def hydrate_from_kb(self, kb_dict: Dict[str, Dict[str, Any]]) -> None:
        hydrated: Dict[str, Dict[str, Any]] = {}
        for split, split_dict in kb_dict.items():
            if not all(k in split_dict for k in ('full_values', 'full_futures', 'full_time_summaries', 'full_time_pairs')):
                raise RuntimeError(
                    f"Cache for split '{split}' is missing full_* tensors; rebuild caches with RetrievalBuilder v2 helpers."
                )
            hydrated[split] = {
                'values': split_dict['full_values'],
                'futures': split_dict['full_futures'],
                'time_summaries': split_dict['full_time_summaries'],
                'time_pairs': split_dict['full_time_pairs'],
            }
        self._raw_split_data = hydrated

    def get_sample_with_neighbors(self,
                                  signature: str,
                                  split: str,
                                  sample_idx: int,
                                  channel_idx: int,
                                  topk: Optional[int],
                                  retrieval_dict: Dict[str, Dict[str, np.ndarray]],
                                  kb_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        split_key = split.lower()
        if split_key not in self._raw_split_data:
            raise ValueError(f"Unknown split '{split}'. Available: {list(self._raw_split_data.keys())}")

        if retrieval_dict is None or split_key not in retrieval_dict:
            raise RuntimeError(f"Retrieval results for split '{split_key}' are unavailable")

        split_raw = self._raw_split_data[split_key]
        values: torch.Tensor = split_raw['values']
        futures: torch.Tensor = split_raw['futures']
        time_summaries: Optional[torch.Tensor] = split_raw.get('time_summaries')
        time_pairs: List[Tuple[Tuple, Tuple]] = split_raw.get('time_pairs', [])

        if sample_idx < 0 or sample_idx >= values.shape[0]:
            raise IndexError(f"sample_idx {sample_idx} out of range for split '{split_key}'")
        if channel_idx < 0 or channel_idx >= values.shape[2]:
            raise IndexError(f"channel_idx {channel_idx} out of range (channels={values.shape[2]})")

        def _to_cpu(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.detach().cpu()

        sample_history = _to_cpu(values[sample_idx])
        sample_future = _to_cpu(futures[sample_idx])
        sample_summary = _to_cpu(time_summaries[sample_idx]) if time_summaries is not None else None
        sample_pair = time_pairs[sample_idx] if sample_idx < len(time_pairs) else None

        nn_time_idx = retrieval_dict[split_key]['nn_time_idx']
        if sample_idx >= nn_time_idx.shape[1]:
            raise IndexError(
                f"sample_idx {sample_idx} exceeds retrieval cache for split '{split_key}' (N={nn_time_idx.shape[1]})"
            )
        if channel_idx >= nn_time_idx.shape[0]:
            raise IndexError(
                f"channel_idx {channel_idx} exceeds retrieval cache (C={nn_time_idx.shape[0]})"
            )

        max_k = nn_time_idx.shape[-1]
        k = max_k if topk is None else min(int(topk), max_k)
        k = max(1, k)
        neighbor_indices = nn_time_idx[channel_idx, sample_idx, :k]

        train_kb = kb_dict['train']
        corpus_values: torch.Tensor = train_kb['values']
        corpus_futures: torch.Tensor = train_kb['futures']
        corpus_time_pairs: List[Tuple[Tuple, Tuple]] = train_kb.get('time_pairs', [])
        corpus_time_summaries: Optional[torch.Tensor] = train_kb.get('corpus_time_summaries')
        corpus_indices = train_kb['corpus_indices']

        neighbors: List[Dict[str, Any]] = []
        for idx in neighbor_indices:
            corpus_idx = int(idx)
            if corpus_idx < 0 or corpus_idx >= corpus_values.shape[0]:
                continue
            neighbor_history = _to_cpu(corpus_values[corpus_idx])
            neighbor_future = _to_cpu(corpus_futures[corpus_idx])
            neighbor_pair = corpus_time_pairs[corpus_idx] if corpus_idx < len(corpus_time_pairs) else None
            neighbor_summary = _to_cpu(corpus_time_summaries[corpus_idx]) if corpus_time_summaries is not None else None
            dataset_idx = int(corpus_indices[corpus_idx]) if corpus_indices is not None else corpus_idx
            neighbors.append({
                'rank': len(neighbors) + 1,
                'corpus_index': corpus_idx,
                'dataset_index': dataset_idx,
                'history': neighbor_history,
                'future': neighbor_future,
                'history_channel': neighbor_history[:, channel_idx],
                'future_channel': neighbor_future[:, channel_idx],
                'time_pair': neighbor_pair,
                'time_summary': neighbor_summary,
            })

        return {
            'signature': signature,
            'split': split_key,
            'sample_idx': sample_idx,
            'channel_idx': channel_idx,
            'sample': {
                'history': sample_history,
                'future': sample_future,
                'history_channel': sample_history[:, channel_idx],
                'future_channel': sample_future[:, channel_idx],
                'time_pair': sample_pair,
                'time_summary': sample_summary,
            },
            'neighbors': neighbors,
        }


class RetrievalBuilder:
    def __init__(self, retrieval_builder_config: Dict[str, Any], model: Any=None) -> None:
        """Create a RetrievalBuilder from a single config dict and a model instance.

        Parameters
        ----------
        retrieval_builder_config: Dict[str, Any]
            Configuration blob controlling every stage of the retrieval pipeline.
            Required keys:
              * seq_len: int, encoder history window length.
              * pred_len: int, decoder horizon length used to build futures tensors.
              * channels: int or List[int]; total channels to keep or explicit indices.
              * signature: str, unique cache namespace (prevents collisions between runs).
            Optional keys (defaults shown in parentheses):
              * hidden_dim: int (from model.hidden_dim if omitted) target embedding width.
              * topk: int (5) number of neighbors stored per query.
              * kb_stride: int (1) downsampling factor for the train knowledge base.
                            * retriever_index_params: Dict ({"index": "flat"}) FAISS index settings;
                                v3 supports "flat", "hnsw_flat", "ivf_flat", "ivf_pq" with optional
                                keys like nprobe/nlist/pq_m/pq_nbits/ef_search/ef_construction.
              * retriever_impl: str ("faiss_v2") retrieval backend: "faiss", "faiss_v2", or "faiss_v3".
              * normalize_embeddings: bool (False) enables per-channel z-score on embeddings.
              * normalize_eps: float (1e-6) numerical guard for normalization.
              * retrieval_target: str ("values") choose between values or futures for indexing.
              * max_encode_batch: int (2048) upper bound for encode chunk size.
              * cache_dir: str ("./cache/retrieval") root directory for persisted artifacts.
              * additional_signature: str ("") optional suffix baked into derived signature logs.
              * embedding_model: Dict configuration for `build_embedding_model` when `model` is None.
        model: Any
            Backbone exposing `.encode(torch.Tensor) -> torch.Tensor`. If None, an embedding
            model will be instantiated from `embedding_model` config above.
        """

        self.config = dict(retrieval_builder_config or {})
        self.model = model

        try:
            self.seq_len = int(self.config['seq_len'])
            self.pred_len = int(self.config['pred_len'])
            channels_config = self.config['channels']
            if isinstance(channels_config, list):
                self.channels_list = [int(c) for c in channels_config]
                self.channels = len(self.channels_list)
            elif isinstance(channels_config, int):
                self.channels_list = None
                self.channels = int(channels_config)
            else:
                raise ValueError('channels must be an int or a list of ints')
        except KeyError as exc:
            raise ValueError(f"Missing required retrieval_builder_config key: {exc}")

        embedding_cfg = self.config.get('embedding_model')
        if self.model is None:
            if embedding_cfg is None:
                raise ValueError('RetrievalBuilder requires either a model instance or embedding_model config')
            self.model = build_embedding_model(dict(embedding_cfg), seq_len=self.seq_len)

        model_hidden = self.model.hidden_dim
        self.hidden_dim = int(model_hidden)

        signature = self.config.get('signature')
        if signature is None or not str(signature).strip():
            raise ValueError("retrieval_builder_config must include a non-empty 'signature'")
        self.signature = str(signature).strip()

        self.topk = int(self.config.get('topk', 5))
        self.kb_stride = int(self.config.get('kb_stride', 1))
        self.retriever_index_params = self.config.get('retriever_index_params', {'index': 'flat'})
        self.retriever_impl = str(self.config.get('retriever_impl', 'faiss_v2')).lower()
        self.normalize_embeddings = bool(self.config.get('normalize_embeddings', False))
        self.normalize_eps = float(self.config.get('normalize_eps', 1e-6))
        self.retrieval_target = str(self.config.get('retrieval_target', 'values'))

        self.max_encode_batch = int(self.config.get('max_encode_batch', 2048))
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        self.cache_dir = str(self.config.get('cache_dir', './cache/retrieval'))
        self.additional_signature = str(self.config.get('additional_signature', ''))
        os.makedirs(self.cache_dir, exist_ok=True)

        self.kb_dict: Optional[Dict[str, Dict[str, Any]]] = None
        self.retrieval_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._split_time_pairs: Optional[Dict[str, List[Tuple[Tuple, Tuple]]]] = None

        self.retrievers: Optional[List[IRetrievalProcess]] = None
        self._inspector: Optional[_NeighborInspector] = None
        self._prepared = False

    # -----------------------------
    # Utilities
    # -----------------------------
    def _make_signature(self, train_len: int, valid_len: int, test_len: int) -> str:
        C = int(self.channels)
        K = int(self.topk)
        channels_str = f"c{C}" if self.channels_list is None else f"c{self.channels_list}"
        sig = (
            f"{self.additional_signature}_"
            f"tr{train_len}_va{valid_len}_te{test_len}_"
            f"sl{self.seq_len}_pl{self.pred_len}_{channels_str}_topk{K}_metricl2_hidden{self.hidden_dim}_stride{self.kb_stride}"
            f"_normHz{1 if self.normalize_embeddings else 0}_target{self.retrieval_target}_retr{self.retriever_impl}"
        )
        return sig

    def _ensure_prepared(self) -> None:
        if not self._prepared:
            raise RuntimeError('RetrievalBuilder has not been built yet. Call build_if_needed first.')

    # -----------------------------
    # Public build / lazy access
    # -----------------------------
    def build_if_needed(self, train_data, valid_data, test_data) -> None:
        if self._prepared:
            return

        train_len = len(train_data)
        valid_len = len(valid_data)
        test_len = len(test_data)
        derived_signature = self._make_signature(train_len, valid_len, test_len)
        print(
            f"RetrievalBuilder: Provided signature '{self.signature}'. "
            f"Derived signature for reference: '{derived_signature}'."
        )

        cache_manager = _CacheManager(self.cache_dir, self.signature)
        inspector = _NeighborInspector()

        loaded = cache_manager.load()
        if loaded is not None:
            self.kb_dict, self.retrieval_dict, self._split_time_pairs = loaded
            inspector.hydrate_from_kb(self.kb_dict)
            self._inspector = inspector
            self._prepared = True
            return

        dataset_collector = _DatasetCollector(self.seq_len, self.pred_len, self.channels, self.channels_list)
        corpus_builder = _CorpusBuilder()

        tr_vals, tr_futs, tr_tfs, tr_pairs = dataset_collector.collect(train_data)
        va_vals, va_futs, va_tfs, va_pairs = dataset_collector.collect(valid_data)
        te_vals, te_futs, te_tfs, te_pairs = dataset_collector.collect(test_data)

        tr_corpus_vals, tr_corpus_futs, tr_corpus_tfs, tr_corpus_pairs, corpus_indices_np, stride = corpus_builder.build(
            tr_vals, tr_futs, tr_tfs, tr_pairs, self.kb_stride
        )

        self.kb_dict = {
            'train': {
                'values': tr_corpus_vals,
                'futures': tr_corpus_futs,
                'corpus_time_summaries': tr_corpus_tfs,
                'time_summaries': tr_tfs,
                'time_pairs': tr_corpus_pairs,
                'corpus_indices': corpus_indices_np,
                'stride': stride,
                'full_values': tr_vals,
                'full_futures': tr_futs,
                'full_time_summaries': tr_tfs,
                'full_time_pairs': tr_pairs,
            },
            'valid': {
                'values': va_vals,
                'futures': va_futs,
                'time_summaries': va_tfs,
                'time_pairs': va_pairs,
                'full_values': va_vals,
                'full_futures': va_futs,
                'full_time_summaries': va_tfs,
                'full_time_pairs': va_pairs,
            },
            'test': {
                'values': te_vals,
                'futures': te_futs,
                'time_summaries': te_tfs,
                'time_pairs': te_pairs,
                'full_values': te_vals,
                'full_futures': te_futs,
                'full_time_summaries': te_tfs,
                'full_time_pairs': te_pairs,
            },
        }

        inspector.record_split('train', tr_vals, tr_futs, tr_tfs, tr_pairs)
        inspector.record_split('valid', va_vals, va_futs, va_tfs, va_pairs)
        inspector.record_split('test', te_vals, te_futs, te_tfs, te_pairs)

        self._split_time_pairs = {'train': tr_corpus_pairs, 'valid': va_pairs, 'test': te_pairs}

        retriever_factory = _RetrieverFactory(
            channels=self.channels,
            hidden_dim=self.hidden_dim,
            retriever_index_params=self.retriever_index_params,
            retriever_impl=self.retriever_impl,
            model=self.model,
            device=self.device,
            normalize_embeddings=self.normalize_embeddings,
            normalize_eps=self.normalize_eps,
        )
        retrievers = retriever_factory.build()
        self.model = retriever_factory.encode_corpus(
            retrievers,
            corpus_tensor=tr_corpus_vals if self.retrieval_target == 'values' else tr_corpus_futs,
            corpus_time_pairs=tr_corpus_pairs,
            chunk=min(self.max_encode_batch, 64),
        )
        self.retrievers = retrievers

        query_precomputer = _QueryPrecomputer(
            channels=self.channels,
            hidden_dim=self.hidden_dim,
            topk=self.topk,
            model=self.model,
            retrievers=retrievers,
            normalize_embeddings=self.normalize_embeddings,
            normalize_eps=self.normalize_eps,
            device=self.device,
        )

        self.retrieval_dict = {}
        query_tensor_train = tr_vals if self.retrieval_target == 'values' else tr_futs
        query_tensor_valid = va_vals if self.retrieval_target == 'values' else va_futs
        query_tensor_test = te_vals if self.retrieval_target == 'values' else te_futs
        self.retrieval_dict['train'] = query_precomputer.precompute(
            'train', query_tensor_train, tr_pairs, self.retrieval_target, batch_queries=32
        )
        self.retrieval_dict['valid'] = query_precomputer.precompute(
            'valid', query_tensor_valid, va_pairs, self.retrieval_target, batch_queries=32
        )
        self.retrieval_dict['test'] = query_precomputer.precompute(
            'test', query_tensor_test, te_pairs, self.retrieval_target, batch_queries=32
        )

        cache_manager.save(self.kb_dict, self.retrieval_dict)
        self._inspector = inspector
        self._prepared = True

    # -----------------------------
    # Public inspection API
    # -----------------------------
    def get_sample_with_neighbors(self,
                                  split: str,
                                  sample_idx: int,
                                  channel_idx: int,
                                  topk: Optional[int] = None) -> Dict[str, Any]:
        self._ensure_prepared()
        if self._inspector is None:
            raise RuntimeError('Neighbor inspector is not initialized; rebuild RetrievalBuilder caches.')
        return self._inspector.get_sample_with_neighbors(
            signature=self.signature,
            split=split,
            sample_idx=sample_idx,
            channel_idx=channel_idx,
            topk=topk,
            retrieval_dict=self.retrieval_dict,
            kb_dict=self.kb_dict,
        )
