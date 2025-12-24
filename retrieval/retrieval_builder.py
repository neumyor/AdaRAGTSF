"""
RetrievalBuilder

Encapsulates dataset preparation and FAISS retrieval index building extracted from
FutureFusionRA.prepare_dataset().

Public attributes (lazy-initialized):
 - kb_dict (dict): per-split dictionaries with 'values', 'futures', 'time_summaries', etc.
 - retrieval_dict (dict): per-split retrieval results {'nn_time_idx': np.ndarray}
 - _split_time_pairs (dict): per-split list of (earliest, latest) tuples

Usage:
 rb = RetrievalBuilder(model=backbone, cache_dir='./cache/retrieval', ...)
 rb.build_if_needed(train_data, valid_data, test_data)
 # or simply access rb.kb_dict and it will build lazily if not present (requires datasets previously provided)
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import time

from retrieval.process import FaissRetrieval
from contracts.retrieval import IRetrievalProcess


class RetrievalBuilder:
    def __init__(self, retrieval_builder_config: Dict[str, Any], model: Any) -> None:
        """Create a RetrievalBuilder from a single config dict and a model instance.

        Parameters are grouped and annotated below:

        Required in retrieval_builder_config:
            - seq_len: int
            - pred_len: int
            - channels: int or list of ints (number of channels or specific channel indices)
            - hidden_dim: int

        Retrieval / index options (optional, with defaults):
            - topk: int = 5
            - kb_stride: int = 4
            - retriever_index_params: dict = {'index': 'flat'}
            - normalize_embeddings: bool = False
            - normalize_eps: float = 1e-6

        Encoding / device options:
            - max_encode_batch: int = 2048
            - device: torch.device or None

        Cache / misc:
            - cache_dir: str = './cache/retrieval'

        model: backbone-like object exposing `.encode(torch.Tensor) -> torch.Tensor`.
        """
        # Keep the raw config for reference
        self.config = dict(retrieval_builder_config or {})

        # --- Dataset / model shape parameters (required) ---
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
                raise ValueError("channels must be an int or a list of ints")
            self.hidden_dim = int(self.config['hidden_dim'])
        except KeyError as e:
            raise ValueError(f"Missing required retrieval_builder_config key: {e}")

        # --- Retrieval / index options ---
        self.topk = int(self.config.get('topk', 5))
        self.kb_stride = int(self.config.get('kb_stride', 1))
        self.retriever_index_params = self.config.get('retriever_index_params', {'index': 'flat'})
        self.normalize_embeddings = bool(self.config.get('normalize_embeddings', False))
        self.normalize_eps = float(self.config.get('normalize_eps', 1e-6))
        self.retrieval_target = str(self.config.get('retrieval_target', 'values'))

        # --- Encoding / runtime options ---
        self.max_encode_batch = int(self.config.get('max_encode_batch', 2048))
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        # --- Cache / persistence ---
        self.cache_dir = str(self.config.get('cache_dir', './cache/retrieval'))
        self.additional_signature = str(self.config.get('additional_signature', ''))
        os.makedirs(self.cache_dir, exist_ok=True)

        # model instance (must provide .encode())
        self.model = model

        # public, lazy-initialized members
        # these will be created on-demand by build_if_needed()
        self.kb_dict: Optional[Dict[str, Dict[str, Any]]] = None
        self.retrieval_dict: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        self._split_time_pairs: Optional[Dict[str, List[Tuple[Tuple, Tuple]]]] = None

        # internal
        self._prepared = False

    # -----------------------------
    # Internal helpers
    # -----------------------------
    # -----------------------------
    # Utilities
    # -----------------------------
    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

    @staticmethod
    def zscore_np(x: np.ndarray, axis: int, eps: float) -> np.ndarray:
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    def _make_signature(self, train_len: int, valid_len: int, test_len: int) -> str:
        C = int(self.channels)
        K = int(self.topk)
        channels_str = f"c{C}" if self.channels_list is None else f"c{self.channels_list}"
        sig = (
            f"{self.additional_signature}_"
            f"tr{train_len}_va{valid_len}_te{test_len}_"
            f"sl{self.seq_len}_pl{self.pred_len}_{channels_str}_topk{K}_metricl2_hidden{self.hidden_dim}_stride{self.kb_stride}"
            f"_normHz{1 if self.normalize_embeddings else 0}_target{self.retrieval_target}"
        )
        return sig

    # -----------------------------
    # Public build / lazy access
    # -----------------------------
    def build_if_needed(self, train_data, valid_data, test_data) -> None:
        """Build kb_dict and retrieval_dict if not already prepared.

        This method will try to load caches from `cache_dir` and otherwise
        will rebuild indices and precompute top-k neighbors.
        """
        if self._prepared:
            return

        train_len = len(train_data)
        valid_len = len(valid_data)
        test_len = len(test_data)
        sig = self._make_signature(train_len, valid_len, test_len)

        print(f"RetrievalBuilder: Signature: {sig}")

        # prepare cache file paths
        cache_paths = self.cache_paths(self.cache_dir, sig)

        # Try load caches
        loaded = self.try_load_caches(cache_paths)
        if loaded is not None:
            self.kb_dict, self.retrieval_dict, self._split_time_pairs = loaded
            self._prepared = True
            return

        # Otherwise rebuild
        C = int(self.channels)
        K = int(self.topk)

        # Collect per-split tensors and time pairs using helper
        tr_vals, tr_futs, tr_tfs, tr_pairs = self.collect_split(train_data, self.seq_len, self.pred_len, self.channels, self.channels_list)
        va_vals, va_futs, va_tfs, va_pairs = self.collect_split(valid_data, self.seq_len, self.pred_len, self.channels, self.channels_list)
        te_vals, te_futs, te_tfs, te_pairs = self.collect_split(test_data, self.seq_len, self.pred_len, self.channels, self.channels_list)

        # Build train corpus (downsample by stride)
        tr_corpus_vals, tr_corpus_futs, tr_corpus_tfs, tr_corpus_pairs, corpus_indices_np, stride = \
            self.build_corpus_from_train(tr_vals, tr_futs, tr_tfs, tr_pairs, self.kb_stride)

        # Persist KB structure
        self.kb_dict = {
            'train': {
                'values': tr_corpus_vals,
                'futures': tr_corpus_futs,
                'corpus_time_summaries': tr_corpus_tfs,
                'time_summaries': tr_tfs,
                'time_pairs': tr_corpus_pairs,
                'corpus_indices': corpus_indices_np,
                'stride': stride,
            },
            'valid': {'values': va_vals, 'futures': va_futs, 'time_summaries': va_tfs, 'time_pairs': va_pairs},
            'test': {'values': te_vals, 'futures': te_futs, 'time_summaries': te_tfs, 'time_pairs': te_pairs},
        }

        # For exclusion lists during retrieval, use the corpus time pairs for train
        self._split_time_pairs = {'train': tr_corpus_pairs, 'valid': va_pairs, 'test': te_pairs}

        # 2) Build FAISS retrievers and encode corpus into them
        retrievers = self.build_retrievers(C, self.hidden_dim, self.retriever_index_params)
        self.retrievers = retrievers
        target_device = self.device if self.device is not None else getattr(self.model, 'device', torch.device('cpu'))
        corpus_tensor = tr_corpus_vals if self.retrieval_target == 'values' else tr_corpus_futs
        self.model = self.encode_corpus_into_retrievers(
            retrievers=retrievers,
            corpus_tensor=corpus_tensor,
            model=self.model,
            target_device=target_device,
            hidden_dim=self.hidden_dim,
            channels=C,
            normalize_embeddings=self.normalize_embeddings,
            normalize_eps=self.normalize_eps,
            zscore_fn=self.zscore_np,
            chunk=64,
        )

        # 3) Precompute Top-K neighbors
        self.retrieval_dict = {}
        query_tensor_train = tr_vals if self.retrieval_target == 'values' else tr_futs
        query_tensor_valid = va_vals if self.retrieval_target == 'values' else va_futs
        query_tensor_test = te_vals if self.retrieval_target == 'values' else te_futs
        self.retrieval_dict['train'] = self.precompute_topk_batched('train', query_tensor_train, tr_pairs, K=K, batch_queries=32)
        self.retrieval_dict['valid'] = self.precompute_topk_batched('valid', query_tensor_valid, va_pairs, K=K, batch_queries=32)
        self.retrieval_dict['test'] = self.precompute_topk_batched('test', query_tensor_test, te_pairs, K=K, batch_queries=32)

        # Persist caches
        torch.save(self.kb_dict['train'], cache_paths['kb']['train'])
        torch.save(self.kb_dict['valid'], cache_paths['kb']['valid'])
        torch.save(self.kb_dict['test'], cache_paths['kb']['test'])
        torch.save(self.retrieval_dict['train'], cache_paths['retrieval']['train'])
        torch.save(self.retrieval_dict['valid'], cache_paths['retrieval']['valid'])
        torch.save(self.retrieval_dict['test'], cache_paths['retrieval']['test'])

        self._prepared = True

    # -----------------------------
    # New helper methods for build_if_needed decomposition
    # -----------------------------
    @staticmethod
    def cache_paths(cache_dir: str, signature: str) -> Dict[str, Dict[str, str]]:
        kb_paths = {
            'train': os.path.join(cache_dir, f"{signature}_kb_train.pt"),
            'valid': os.path.join(cache_dir, f"{signature}_kb_valid.pt"),
            'test': os.path.join(cache_dir, f"{signature}_kb_test.pt"),
        }
        retrieval_paths = {
            'train': os.path.join(cache_dir, f"{signature}_retr_train.pt"),
            'valid': os.path.join(cache_dir, f"{signature}_retr_valid.pt"),
            'test': os.path.join(cache_dir, f"{signature}_retr_test.pt"),
        }
        return {'kb': kb_paths, 'retrieval': retrieval_paths}

    @staticmethod
    def try_load_caches(cache_paths: Dict[str, Dict[str, str]], map_location: str = 'cpu') -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, List[Tuple[Tuple, Tuple]]]]]:
        """Attempt to load kb and retrieval caches. Returns tuple if loaded, else None."""
        all_paths = list(cache_paths['kb'].values()) + list(cache_paths['retrieval'].values())
        if not all(os.path.exists(p) for p in all_paths):
            return None

        kb_dict = {split: torch.load(path, map_location=map_location, weights_only=False) for split, path in cache_paths['kb'].items()}
        retrieval_dict = {split: torch.load(path, map_location=map_location, weights_only=False)
                          for split, path in cache_paths['retrieval'].items()}
        split_time_pairs = {split: kb_dict[split].get('time_pairs', []) for split in kb_dict}
        return kb_dict, retrieval_dict, split_time_pairs

    @staticmethod
    def collect_split(ds, seq_len: int, pred_len: int, channels: int, channels_list: Optional[List[int]] = None):
        """Collect values, futures, time-summaries and time-pairs for a dataset split.

        Returns (vals, futs, tfs, tps) where vals: Tensor (N, seq_len, C), futs: (N, pred_len, C),
        tfs: time-feature tensor (N, ...), tps: list of (earliest, latest) tuples for each sample.
        """
        N = len(ds)
        vals = torch.zeros((N, seq_len, channels), dtype=torch.float32)
        futs = torch.zeros((N, pred_len, channels), dtype=torch.float32)
        tf_list: List[np.ndarray] = []
        tps: List[Tuple[Tuple, Tuple]] = []
        for i in range(N):
            _, seq_x, seq_y, seq_x_mark, seq_y_mark = ds[i]
            seq_x_np = np.asarray(seq_x, dtype=np.float32)
            seq_y_np = np.asarray(seq_y, dtype=np.float32)

            # Select or truncate channels
            if channels_list is not None:
                # Select specific channels
                max_channel = seq_x_np.shape[-1] - 1
                if any(c > max_channel for c in channels_list):
                    raise ValueError(f"Channel index {max(c for c in channels_list if c > max_channel)} exceeds available channels {max_channel}")
                seq_x_selected = seq_x_np[:, channels_list]
                seq_y_selected = seq_y_np[:, channels_list]
            else:
                # Truncate to first 'channels' if necessary
                actual_channels = seq_x_np.shape[-1]
                if channels < actual_channels:
                    seq_x_selected = seq_x_np[:, :channels]
                    seq_y_selected = seq_y_np[:, :channels]
                else:
                    seq_x_selected = seq_x_np
                    seq_y_selected = seq_y_np

            vals[i, ...] = torch.as_tensor(seq_x_selected)
            futs[i, ...] = torch.as_tensor(seq_y_selected[-pred_len:, :])
            tf_first = np.asarray(seq_x_mark[0], dtype=np.float32)
            tf_list.append(tf_first)
            tps.append((RetrievalBuilder._timefeature_to_tuple(seq_x_mark[0]),
                        RetrievalBuilder._timefeature_to_tuple(seq_y_mark[-1])))
        tfs = torch.as_tensor(np.stack(tf_list, axis=0), dtype=torch.float32)
        return vals, futs, tfs, tps

    @staticmethod
    def build_corpus_from_train(tr_vals, tr_futs, tr_tfs, tr_pairs, kb_stride: int):
        """Downsample training corpus according to kb_stride and return corpus tensors and metadata."""
        stride = max(1, int(kb_stride))
        corpus_indices_np = np.arange(len(tr_vals))[::stride]
        corpus_indices = torch.as_tensor(corpus_indices_np, dtype=torch.long)
        tr_corpus_vals = tr_vals.index_select(0, corpus_indices)
        tr_corpus_futs = tr_futs.index_select(0, corpus_indices)
        tr_corpus_tfs = tr_tfs.index_select(0, corpus_indices)
        tr_corpus_pairs = [tr_pairs[i] for i in corpus_indices_np.tolist()]
        return tr_corpus_vals, tr_corpus_futs, tr_corpus_tfs, tr_corpus_pairs, corpus_indices_np, stride

    @staticmethod
    def build_retrievers(channels: int, hidden_dim: int, retriever_index_params: Dict[str, Any]) -> List[IRetrievalProcess]:
        """Create Retrieval instances and initialize indices."""
        tmp_retrievers: List[IRetrievalProcess] = []
        for _ in range(channels):
            retr = FaissRetrieval(params=retriever_index_params)
            retr.metric = 'l2'
            retr.begin_index(dim=hidden_dim, metric='l2', params=retriever_index_params)
            tmp_retrievers.append(retr)
        return tmp_retrievers

    @staticmethod
    def encode_corpus_into_retrievers(
        retrievers: List[IRetrievalProcess],
        corpus_tensor: torch.Tensor,
        model: Any,
        target_device: torch.device,
        hidden_dim: int,
        channels: int,
        normalize_embeddings: bool,
        normalize_eps: float,
        zscore_fn: Callable[[np.ndarray, int, float], np.ndarray],
        chunk: int = 64,
    ) -> Any:
        """Encode training corpus in chunks using self.model.encode and add embeddings to retrievers.

        Raises on shape mismatches to preserve previous strict checks.
        """
        if model is None:
            raise RuntimeError('RetrievalBuilder requires a model with .encode() to build FAISS indices')

        # Determine device and move model if supported
        try:
            model = model.to(target_device)
        except Exception:
            pass

        N_corpus = int(corpus_tensor.shape[0])
        with torch.no_grad():
            for s in tqdm(range(0, N_corpus, chunk), desc=f"RetrievalBuilder: building FAISS indices, chunk={chunk}"):
                e = min(N_corpus, s + chunk)
                x_chunk = corpus_tensor[s:e, :, :]

                # Move to model device and ensure input shape matches EncoderDecoderModule: (B, C, L)
                model_device = getattr(model, 'device', target_device)
                x_chunk = x_chunk.to(model_device, non_blocking=True)
                x_enc_in = x_chunk.permute(0, 2, 1).contiguous()

                H_out = model.encode(x_enc_in)
                if isinstance(H_out, torch.Tensor):
                    H_chunk = H_out.detach().cpu().numpy().astype(np.float32)
                else:
                    H_chunk = np.asarray(H_out, dtype=np.float32)

                # Validate encode output shape: expect (B, C, H)
                if H_chunk.ndim != 3:
                    raise RuntimeError(f"model.encode must return a 3D array/Tensor (B, C, H); got ndim={H_chunk.ndim}.")
                if H_chunk.shape[1] != channels:
                    raise RuntimeError(f"model.encode returned wrong channel dimension: expected C={channels} at axis=1, got {H_chunk.shape[1]}.")
                if H_chunk.shape[2] != hidden_dim:
                    raise RuntimeError(f"model.encode returned hidden-dim {H_chunk.shape[2]} but RetrievalBuilder.expected hidden_dim={hidden_dim}.")

                # Optional normalization across hidden dimension
                if normalize_embeddings:
                    H_chunk = zscore_fn(H_chunk, axis=2, eps=normalize_eps)
                for c in range(channels):
                    retrievers[c].add(H_chunk[:, c, :])

        return model


    # -----------------------------
    # Precompute helper (original version)
    # -----------------------------
    @torch.no_grad()
    def precompute_topk_batched(self,
                                split: str,
                                query_tensor: torch.Tensor,
                                time_pairs: List[Tuple[Tuple, Tuple]],
                                K: Optional[int] = None,
                                batch_queries: Optional[int] = None) -> Dict[str, np.ndarray]:
        C = int(self.channels)
        K = int(self.topk) if K is None else int(K)
        N = int(query_tensor.shape[0])
        nn_idx = np.zeros((C, N, K), dtype=np.int32)

        bq = int(batch_queries) if batch_queries is not None else min(16, max(1, N))

        train_pairs = self._split_time_pairs['train']
        excl_lists: List[List[int]] = []
        if self.retrieval_target == 'values':  # Only exclude for historical retrieval
            # Previous overlap-based exclusion kept for reference.
            # for i in tqdm(range(N), desc=f"RetrievalBuilder: precomputing exclusion lists in {split}"):
            #     earliest_q, latest_q = time_pairs[i]
            #     ex_list = [j for j, (s_j, e_j) in enumerate(train_pairs) if (s_j < latest_q) and (e_j > earliest_q)]
            #     excl_lists.append(ex_list)

            # Enforce retrieval windows to end no later than the query start time to maintain strict causality.
            for i in tqdm(range(N), desc=f"RetrievalBuilder: precomputing exclusion lists in {split}"):
                earliest_q, _ = time_pairs[i]
                ex_list = [j for j, (_, e_j) in enumerate(train_pairs) if e_j > earliest_q]
                excl_lists.append(ex_list)
        else:
            excl_lists = [[] for _ in range(N)]  # No exclusions for future retrieval

        for s in tqdm(range(0, N, bq), desc=f"RetrievalBuilder: precomputing Top-K neighbors in {split}, batch_queries={bq}"):
            e = min(N, s + bq)
            x_chunk = query_tensor[s:e, :, :]

            # Move to model device
            x_chunk = x_chunk.to(getattr(self.model, 'device', self.device), non_blocking=True)

            # Encode queries. Ensure input follows contract (B, C, L)
            x_q = x_chunk.permute(0, 2, 1).contiguous()
            Q_out = self.model.encode(x_q)
            if isinstance(Q_out, torch.Tensor):
                Q = Q_out.detach().cpu().numpy().astype(np.float32)
            else:
                Q = np.asarray(Q_out, dtype=np.float32)

            # Validate query encode output shape
            if Q.ndim != 3:
                raise RuntimeError(f"model.encode (queries) must return a 3D array/Tensor (B, C, H); got ndim={Q.ndim}.")
            if Q.shape[1] != C:
                raise RuntimeError(f"model.encode (queries) returned wrong channel dim: expected C={C} at axis=1, got {Q.shape[1]}.")
            if Q.shape[2] != self.hidden_dim:
                raise RuntimeError(f"model.encode (queries) returned hidden-dim {Q.shape[2]} but expected {self.hidden_dim}.")

            if self.normalize_embeddings:
                Q = self.zscore_np(Q, axis=2, eps=self.normalize_eps)

            for c in range(C):
                Q_c = Q[:, c, :]
                filters_list: List[Optional[Dict]] = []
                for i in range(s, e):
                    ex_list = excl_lists[i]
                    filters_list.append({'exclude_indices': ex_list} if ex_list else None)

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
