"""
FutureFusionRA: Retrieval-augmented forecasting by weighted fusion of neighbors' future latent representations.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import logging

from retrieval.process import FaissRetrieval
from utils.tools import load_model_from_checkpoint
from models.contract import EncoderDecoderModule

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())
logger.addHandler(logging.FileHandler('FutureFusionRA.log'))

class Model(nn.Module):
    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        # --- Core settings ---
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len: int = int(getattr(configs, 'seq_len'))
        self.pred_len: int = int(getattr(configs, 'pred_len'))
        self.channels: int = int(getattr(configs, 'enc_in'))
        self.hidden_dim: int = int(getattr(configs, 'hidden_dim', 128))
        self.topk: int = int(getattr(configs, 'topk', 5))
        # Max batch processed per encoder pass to reduce peak memory
        self.max_encode_batch: int = int(getattr(configs, 'max_encode_batch', 2048))
        # Weight for neighbor encoding
        self.alpha: float = float(getattr(configs, 'alpha', 0.5))
        # Stride for building the train retrieval corpus (queries stay full)
        self.kb_stride: int = int(getattr(configs, 'kb_stride', 4))
        
        # --- Shared backbone model for all variables ---
        # Annotate as EncoderDecoderModule so static tools know encode/decode exist.
        self.model: EncoderDecoderModule

        # --- Gating configuration (simple) ---
        self.gate_hidden_dim: int = int(getattr(configs, 'gate_hidden_dim', 128))
        self.gate_mlp: Optional[nn.Module] = None
        self.timefeat_dim: Optional[int] = None
        self.gate_tau: float = float(getattr(configs, 'gate_tau', 1.0))
        self.gate_loss_weight: float = float(getattr(configs, 'gate_loss_weight', 0.5))

        # --- Embedding normalization (z-score along H) ---
        self.normalize_embeddings: bool = bool(getattr(configs, 'normalize_embeddings', False))
        self.normalize_eps: float = float(getattr(configs, 'normalize_eps', 1e-6))

        # Initialize from a trained checkpoint for backbone model (optional)
        ckpt_path = str(getattr(configs, 'ckpt_path', '') or '').strip()
        if ckpt_path:
            backbone, meta = load_model_from_checkpoint(ckpt_path, device=None, strict=False)
            # Verify encode/decode methods exist
            has_encode = hasattr(backbone, 'encode') and callable(getattr(backbone, 'encode'))
            has_decode = hasattr(backbone, 'decode') and callable(getattr(backbone, 'decode'))
            if not (has_encode and has_decode):
                raise ValueError(
                    f"Backbone loaded from '{ckpt_path}' must provide callable 'encode' and 'decode' methods."
                )
            self.model = backbone
            # Validate backbone API contract early
            self._assert_backbone_contract()
        else:
            raise ValueError(f"Backbone model must be initialized (self.model is None).")

        # --- Retrieval backend (FAISS L2 only) ---
        self.retrievers: List[FaissRetrieval] = []  # built for TRAIN split only, one per variable

        # --- KB and retrieval caches ---
        # kb_dict[split]['values']: torch.FloatTensor (N_split, seq_len, C) on CPU
        # retrieval_dict[split]['nn_time_idx']: np.ndarray (C, N_split, topk)
        self.kb_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        self.retrieval_dict: Dict[str, Dict[str, np.ndarray]] = {}

        # Split-wise time pairs for convenience
        self._split_time_pairs: Dict[str, List[Tuple[Tuple, Tuple]]] = {}

        # Cache control
        self._cache_dir = os.path.join('./cache', 'retrieval')
        os.makedirs(self._cache_dir, exist_ok=True)
        self._prepared: bool = False


    # -----------------------------
    # Utilities
    # -----------------------------
    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

    def _zscore_np(self, x: np.ndarray, axis: int) -> np.ndarray:
        """
        Z-score normalize numpy array x along given axis with epsilon clamp.
        Returns float32 array.
        """
        eps = float(self.normalize_eps)
        mu = x.mean(axis=axis, keepdims=True)
        sd = x.std(axis=axis, keepdims=True)
        sd = np.clip(sd, eps, None)
        y = (x - mu) / sd
        return y.astype(np.float32, copy=False)

    def _assert_backbone_contract(self) -> None:
        """
        Ensure backbone exposes required encode/decode APIs with expected shapes.
        Contract:
          - encode(B, C, L) -> (B, C, H)
          - decode(B, C, H) -> (B, pred_len, C)
        """
        assert self.model is not None, "Backbone model must be initialized (self.model is None)."
        assert hasattr(self.model, 'encode') and callable(getattr(self.model, 'encode')), "Backbone must provide callable 'encode'."
        assert hasattr(self.model, 'decode') and callable(getattr(self.model, 'decode')), "Backbone must provide callable 'decode'."

        B = 5
        L = int(self.seq_len)
        C = int(self.channels)
        H = int(self.hidden_dim)
        with torch.no_grad():
            x_dummy = torch.zeros((B, L, C), dtype=torch.float32)
            h = self.encode(x_dummy)
            assert isinstance(h, torch.Tensor), "encode() must return a torch.Tensor."
            assert h.dim() == 3 and h.shape[0] == B and h.shape[1] == C and h.shape[2] == H, (
                f"encode() must return shape (B,C,H) with H==hidden_dim. Got {tuple(h.shape)}; expected ({B},{C},{H})."
            )

            h_in = torch.zeros((B, C, H), dtype=torch.float32)
            y = self.decode(h_in)
            assert isinstance(y, torch.Tensor), "decode() must return a torch.Tensor."
            assert y.dim() == 3 and y.shape[0] == B and y.shape[1] == int(self.pred_len) and y.shape[2] == C, (
                f"decode() must return shape (B,pred_len,C). Got {tuple(y.shape)}; expected ({B},{int(self.pred_len)},{C})."
            )

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unified encode API (matches backbone contract):
        - Input x: (B, seq_len, C)
        - Calls backbone.encode with (B, C, L)
        - Returns: (B, C, hidden_dim)
        """
        x_bcl = x.permute(0, 2, 1).contiguous()
        h_bch = self.model.encode(x_bcl)  # (B, C, H)
        return h_bch

    @torch.no_grad()
    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """
        Unified decode API (matches backbone contract):
        - Input h: (B, C, H)
        - Calls backbone.decode and returns (B, pred_len, C)
        - Gradients are disabled to keep backbone frozen during training
        """
        y = self.model.decode(h)
        return y

    def _build_gate_mlp(self, timefeat_dim: int) -> None:
        input_dim = int(self.hidden_dim) * 2 + int(timefeat_dim) * 2
        self.gate_mlp = nn.Sequential(
            nn.Linear(input_dim, int(self.gate_hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(self.gate_hidden_dim), 1),
        )

    # Profiling removed: timing helpers were removed to simplify code.

    # -----------------------------
    # Dataset preparation
    # -----------------------------
    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data) -> None:
        """
        Build kb_dict and retrieval_dict with FAISS-L2 per-variable indices.

        Constraints (as requested):
        - No daily sampling; use the full training set as corpus.
        - FAISS metric is L2 only.
        - retrieval_dict stores only time indices (into TRAIN split), shape (C, N_split, K).
        - Exclude overlapping train windows via (earliest_time, latest_time) logic.
        - Build FAISS over encoder-encoded train series per variable; queries are encoded similarly.
        """
        if self._prepared:
            return

        C = int(self.channels)
        K = int(self.topk)
        seq_len = int(self.seq_len)
        pred_len = int(self.pred_len)

        sig = (
            f"tr{len(train_data)}_va{len(valid_data)}_te{len(test_data)}_"
            f"sl{seq_len}_pl{pred_len}_c{C}_topk{K}_metricl2_hidden{self.hidden_dim}_stride{self.kb_stride}"
            f"_normHz{1 if self.normalize_embeddings else 0}"
        )
        f_kb_tr = os.path.join(self._cache_dir, f"{sig}_kb_train.pt")
        f_kb_va = os.path.join(self._cache_dir, f"{sig}_kb_valid.pt")
        f_kb_te = os.path.join(self._cache_dir, f"{sig}_kb_test.pt")
        f_rt_tr = os.path.join(self._cache_dir, f"{sig}_retr_train.pt")
        f_rt_va = os.path.join(self._cache_dir, f"{sig}_retr_valid.pt")
        f_rt_te = os.path.join(self._cache_dir, f"{sig}_retr_test.pt")

        # Try load all caches
        if all(os.path.exists(p) for p in [f_kb_tr, f_kb_va, f_kb_te, f_rt_tr, f_rt_va, f_rt_te]):
            logger.info(f"[FutureFusionRA] Loading cached dataset from {f_kb_tr}, {f_kb_va}, {f_kb_te}, {f_rt_tr}, {f_rt_va}, {f_rt_te}")
            self.kb_dict['train'] = torch.load(f_kb_tr, map_location='cpu')
            self.kb_dict['valid'] = torch.load(f_kb_va, map_location='cpu')
            self.kb_dict['test'] = torch.load(f_kb_te, map_location='cpu')
            self.retrieval_dict['train'] = torch.load(f_rt_tr, map_location='cpu')
            self.retrieval_dict['valid'] = torch.load(f_rt_va, map_location='cpu')
            self.retrieval_dict['test'] = torch.load(f_rt_te, map_location='cpu')
            # Rebuild split time pairs (optional; not required for forward)
            self._split_time_pairs['train'] = self.kb_dict['train'].get('time_pairs', [])
            self._split_time_pairs['valid'] = self.kb_dict['valid'].get('time_pairs', [])
            self._split_time_pairs['test'] = self.kb_dict['test'].get('time_pairs', [])
        else:
            logger.info(f"[FutureFusionRA] No cached dataset found; rebuilding dataset caches...")

        # 1) Build kb_dict (values and time_pairs per split)
        def _collect_split(ds) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[Tuple, Tuple]]]:
            N = len(ds)
            vals = torch.zeros((N, seq_len, C), dtype=torch.float32)
            futs = torch.zeros((N, pred_len, C), dtype=torch.float32)
            tf_list: List[np.ndarray] = []
            tps: List[Tuple[Tuple, Tuple]] = []
            for i in range(N):
                _, seq_x, seq_y, seq_x_mark, seq_y_mark = ds[i]
                vals[i, ...] = torch.as_tensor(np.asarray(seq_x, dtype=np.float32))
                seq_y_np = np.asarray(seq_y, dtype=np.float32)
                # Use last pred_len steps as the future target window
                futs[i, ...] = torch.as_tensor(seq_y_np[-pred_len:, :], dtype=torch.float32)
                # First-step time features summary
                tf_first = np.asarray(seq_x_mark[0], dtype=np.float32)
                tf_list.append(tf_first)
                earliest = self._timefeature_to_tuple(seq_x_mark[0])
                latest = self._timefeature_to_tuple(seq_y_mark[-1])
                tps.append((earliest, latest))
            tfs = torch.as_tensor(np.stack(tf_list, axis=0), dtype=torch.float32)
            return vals, futs, tfs, tps

        tr_vals, tr_futs, tr_tfs, tr_pairs = _collect_split(train_data)
        va_vals, va_futs, va_tfs, va_pairs = _collect_split(valid_data)
        te_vals, te_futs, te_tfs, te_pairs = _collect_split(test_data)

        # Build downsampled training corpus by stride while keeping queries full-size
        stride = max(1, int(self.kb_stride))
        corpus_indices_np = np.arange(len(tr_vals))[::stride]
        corpus_indices = torch.as_tensor(corpus_indices_np, dtype=torch.long)
        tr_corpus_vals = tr_vals.index_select(0, corpus_indices)
        tr_corpus_futs = tr_futs.index_select(0, corpus_indices)
        tr_corpus_tfs = tr_tfs.index_select(0, corpus_indices)
        tr_corpus_pairs = [tr_pairs[i] for i in corpus_indices_np.tolist()]

        # Persist corpus as the train KB (used for retrieval and gathering)
        self.kb_dict['train'] = {
            'values': tr_corpus_vals,                     # corpus space
            'futures': tr_corpus_futs,                    # corpus space
            'corpus_time_summaries': tr_corpus_tfs,       # corpus space (for neighbors)
            'time_summaries': tr_tfs,                     # full train (for current sample)
            'time_pairs': tr_corpus_pairs,
            'corpus_indices': corpus_indices_np,
            'stride': stride,
        }
        self.kb_dict['valid'] = {'values': va_vals, 'futures': va_futs, 'time_summaries': va_tfs, 'time_pairs': va_pairs}
        self.kb_dict['test'] = {'values': te_vals, 'futures': te_futs, 'time_summaries': te_tfs, 'time_pairs': te_pairs}

        # For exclusion lists during retrieval, use the corpus time pairs for train
        self._split_time_pairs = {'train': tr_corpus_pairs, 'valid': va_pairs, 'test': te_pairs}

        logger.info(f"[FutureFusionRA] Train Set Sampling Stride: {self.kb_dict['train']['stride']}")
        logger.info(f"[FutureFusionRA] Train Corpus values: {self.kb_dict['train']['values'].shape}")

        # Build gate MLP lazily (requires time feature dim)
        self.timefeat_dim = int(tr_tfs.shape[1])
        self._build_gate_mlp(self.timefeat_dim)

        # 2) Build FAISS indices over encoder-encoded TRAIN series per variable
        self.retrievers = []
        # Build FAISS on the downsampled corpus only
        tr_vals_in = tr_corpus_vals  # (N_corpus, L, C)
        N = int(tr_vals_in.shape[0])
        H = int(self.hidden_dim)
        chunk = 64

        # 为每个通道初始化增量索引（L2，flat）
        tmp_retrievers: List[FaissRetrieval] = []
        for _ in range(C):
            retr = FaissRetrieval(params={'index': 'flat'})
            retr.metric = 'l2'
            retr.begin_index(dim=H, metric='l2', params={'index': 'flat'})
            tmp_retrievers.append(retr)
        
        self.model = self.model.to('cuda')
        with torch.no_grad():
            # 分块编码一次，按通道增量加入索引
            for s in tqdm(range(0, N, chunk), desc=f"FutureFusionRA: building FAISS indices, chunk={chunk}"):
                e = min(N, s + chunk)
                x_chunk = tr_vals_in[s:e, :, :]  # (bq, L, C) on CPU
                x_chunk = x_chunk.to(self.model.device, non_blocking=True)
                H_chunk = self.encode(x_chunk).detach().cpu().numpy().astype(np.float32) # (bq, C, H)
                
                # Optional z-score along H before adding to index
                if self.normalize_embeddings:
                    H_chunk = self._zscore_np(H_chunk, axis=2)

                # 按通道增量加入索引，避免构建整块 E_all
                for c in range(C):
                    tmp_retrievers[c].add(H_chunk[:, c, :])

            # 将临时索引赋给实例
            self.retrievers = tmp_retrievers

        # 3) Precompute Top-K using batched variant for speed
        logger.info("[FutureFusionRA] starting batched precompute Top-K per split (store TRAIN time indices only)")
        
        start_time = time.time()
        # Precompute: queries are full splits; neighbor indices refer to corpus space
        self.retrieval_dict['train'] = self.precompute_topk_batched('train', tr_vals, tr_pairs, K=K, batch_queries=512)
        self.retrieval_dict['valid'] = self.precompute_topk_batched('valid', va_vals, va_pairs, K=K, batch_queries=512)
        self.retrieval_dict['test'] = self.precompute_topk_batched('test', te_vals, te_pairs, K=K, batch_queries=512)
        logger.info(f"[FutureFusionRA] batched precompute done, total time: {time.time() - start_time:.2f} seconds")

        # 4) Persist caches
        torch.save(self.kb_dict['train'], f_kb_tr)
        torch.save(self.kb_dict['valid'], f_kb_va)
        torch.save(self.kb_dict['test'], f_kb_te)
        torch.save(self.retrieval_dict['train'], f_rt_tr)
        torch.save(self.retrieval_dict['valid'], f_rt_va)
        torch.save(self.retrieval_dict['test'], f_rt_te)

        self._prepared = True

    # -----------------------------
    # Alternative precompute: batched queries + per-channel batch retrieval
    # -----------------------------
    @torch.no_grad()
    def precompute_topk_batched(self,
                                split: str,
                                values: torch.Tensor,
                                time_pairs: List[Tuple[Tuple, Tuple]],
                                K: Optional[int] = None,
                                batch_queries: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Faster Top-K precompute via batched encoding and per-channel batch retrieval.

        - values: (N, L, C) torch.FloatTensor (CPU)
        - time_pairs: list of (earliest_tuple, latest_tuple) for this split
        - K: top-k (default: self.topk)
        - batch_queries: number of queries per chunk before retrieval (default: min(4096, N))

        Returns: {'nn_time_idx': np.ndarray (C, N, K)}
        """
        C = int(self.channels)
        K = int(self.topk) if K is None else int(K)
        N = int(values.shape[0])
        nn_idx = np.zeros((C, N, K), dtype=np.int32)

        bq = int(batch_queries) if batch_queries is not None else min(512, max(1, N))

        # Precompute exclusion lists for all queries
        train_pairs = self._split_time_pairs['train']
        excl_lists: List[List[int]] = []
        for i in tqdm(range(N), desc=f"FutureFusionRA: precomputing exclusion lists in {split}"):
            earliest_q, latest_q = time_pairs[i]
            ex_list = [j for j, (s_j, e_j) in enumerate(train_pairs) if (s_j < latest_q) and (e_j > earliest_q)]
            excl_lists.append(ex_list)

        # Iterate by chunks
        for s in tqdm(range(0, N, bq), desc=f"FutureFusionRA: precomputing Top-K neighbors in {split}, batch_queries={bq}"):
            e = min(N, s + bq)
            x_chunk = values[s:e, :, :]  # (Bq, L, C)
            x_chunk_in = x_chunk

            # Encode all variables at once -> (Bq, C, H)
            Q = self.encode(x_chunk_in).cpu().numpy().astype(np.float32)

            # Optional z-score along H before retrieval
            if self.normalize_embeddings:
                Q = self._zscore_np(Q, axis=2)

            # Per-channel batch retrieval
            for c in tqdm(range(C), desc=f"FutureFusionRA: precomputing Top-K neighbors in {split}, batch_queries={bq}, from {s} to {e}"):
                Q_c = Q[:, c, :]  # (Bq, H)
                # Build filters_list per query in chunk
                filters_list: List[Optional[Dict]] = []
                for i in range(s, e):
                    ex_list = excl_lists[i]
                    filters_list.append({'exclude_indices': ex_list} if ex_list else None)

                results = self.retrievers[c].retrieve_batch(Q_c, top_k=K, filters_list=filters_list)
                # Write back indices
                for bi in range(e - s):
                    cands = results[bi]
                    if not cands:
                        nn_idx[c, s + bi, :] = -1
                    else:
                        take = [int(d.get('idx', -1)) for d in cands[:K]]
                        if len(take) < K:
                            take.extend([-1] * (K - len(take)))
                        nn_idx[c, s + bi, :] = np.asarray(take, dtype=np.int32)

        logger.info(f"[FutureFusionRA] Batched precompute done for split='{split}'")
        return {'nn_time_idx': nn_idx}

    # -----------------------------
    # Forward / forecast
    # -----------------------------
    def _predict_var_from_neighbors(self, x_var: torch.Tensor, nbr_var_t: Optional[torch.Tensor], c: int) -> torch.Tensor:
        """
        x_var: (seq_len,) tensor for current sample-variable on device
        nbr_var_t: (K, seq_len) torch.FloatTensor neighbors (from TRAIN kb) or None/empty
        returns: (pred_len,) tensor on same device
        """
        device = x_var.device
        enc = self.encoder
        dec = self.decoder

        h_cur = enc(x_var.unsqueeze(0)).squeeze(0)  # (hidden_dim,)
        h_in = h_cur
        if nbr_var_t is not None and nbr_var_t.numel() > 0:
            nbr_t = nbr_var_t.to(device=device, dtype=torch.float32)  # (K, seq_len)
            h_nbr = enc(nbr_t).mean(dim=0)  # (hidden_dim,)
            h_in = self.alpha * h_nbr + (1 - self.alpha) * h_cur
        y_var = dec(h_in.unsqueeze(0)).squeeze(0)  # (pred_len,)
        return y_var

    def forecast(self, x: torch.Tensor, index: torch.Tensor, mode: str, y_true: Optional[torch.Tensor] = None) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Main entry to produce predictions. For each sample and variable, use precomputed
        neighbor indices to fetch raw TRAIN windows, encode, aggregate, and decode.
        x: (B, seq_len, C)
        index: (B,) long tensor of sample indices within the current split
        mode: 'train' | 'valid' | 'test'
        returns: y_hat (B, pred_len, C)
        """
        assert mode in ('train', 'valid', 'test')
        if not self._prepared:
            raise RuntimeError('LinearRA: prepare_dataset() must be called before forward')

        x_in = x.float()

        B, seq_len, C = x_in.shape

        nn_store = self.retrieval_dict.get(mode, {}).get('nn_time_idx', None)
        if nn_store is None:
            raise RuntimeError(f'LinearRA: retrieval_dict for split {mode} is missing')

        # Access training corpus tensors (CPU tensors)
        train_vals: torch.Tensor = self.kb_dict['train']['values']   # (N_corpus, L, C)
        train_fut: torch.Tensor = self.kb_dict['train']['futures']   # (N_corpus, pred_len, C)
        train_tfs: torch.Tensor = self.kb_dict['train']['corpus_time_summaries']  # (N_corpus, D_tf)

        # Convert sample indices to numpy for slicing nn_store (np.ndarray)
        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        K = int(self.topk)
        H = int(self.hidden_dim)
        pred_len = int(self.pred_len)
        device = x_in.device

        # profiling removed

        # Build neighbor index tensor for all channels: (C, B, K)
        
        nn_idx_list = [nn_store[c, idx_b_np, :] for c in range(C)]  # list of (B,K) np arrays
        nn_idx_all = np.stack(nn_idx_list, axis=0)  # (C,B,K)
        nn_idx_t = torch.from_numpy(nn_idx_all.astype(np.int64))  # CPU (C,B,K)
        valid_mask = (nn_idx_t >= 0)  # (C,B,K)
        nn_idx_clamped = nn_idx_t.clamp(min=0)  # (C,B,K)

        # Flatten to gather neighbors: (C*B*K,)
        sample_idx_flat = nn_idx_clamped.reshape(-1)
        total_rows = sample_idx_flat.shape[0]
        

        # Current model prediction from backbone (needed for target-scale stats)
        
        H_cur_all = self.encode(x_in)  # (B, C, H)
        y_cur = self.decode(H_cur_all)  # (B, pred_len, C)

        # Stats of current sample prediction per (B,C) over pred_len
        eps = 1e-6
        y_cur_mean = y_cur.mean(dim=1, keepdim=True)  # (B,1,C)
        y_cur_std = y_cur.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)  # (B,1,C)
        

        # ------------------------------
        # 内存友好版邻居未来提取（仅取对应通道，避免构造 (rows, P, C) 超大张量）
        # 逻辑：直接在 CPU 上使用高级索引一次取出 (rows, P) 的目标通道未来序列，再迁移到 device。
        # 等价于原先先取 (rows,P,C) 再按通道切片，但内存从 O(rows·P·C) 降为 O(rows·P)。
        # ------------------------------
        
        c_idx_flat_cpu = torch.arange(C, dtype=torch.long).repeat_interleave(B * K)  # (rows,) on CPU
        # 注意：sample_idx_flat 已在 CPU 上（来自 nn_idx_clamped），若存在 -1 已被 clamp 到 0，后续用 mask 过滤
        y_nbr_flat_cpu = train_fut[sample_idx_flat, :, c_idx_flat_cpu]  # (rows, pred_len) on CPU
        y_nbr_flat = y_nbr_flat_cpu.to(device)
        y_nbr_all = y_nbr_flat.view(C, B, K, pred_len)  # (C,B,K,pred_len)

        # Per-neighbor normalization (z-score over pred_len)
        nbr_mean = y_nbr_all.mean(dim=3, keepdim=True)  # (C,B,K,1)
        nbr_std = y_nbr_all.std(dim=3, unbiased=False, keepdim=True).clamp(min=eps)  # (C,B,K,1)
        y_nbr_norm = (y_nbr_all - nbr_mean) / nbr_std  # (C,B,K,pred_len)
        

        BK = int(B * K)
        # (B,K,C)
        nn_idx_bkc = nn_idx_clamped.permute(1, 2, 0).contiguous()
        # (B*K, C)
        nn_idx_bk_c = nn_idx_bkc.view(BK, C)
        # 预分配并按通道填充 (仅数据拷贝，不做编码)，最终单次编码
        
        # 单次批量索引 (CPU) -> 单次 H2D -> 单次编码
        rows_idx = nn_idx_bk_c  # (B*K, C) on CPU
        ch_idx = torch.arange(C, dtype=torch.long).unsqueeze(0).expand(BK, C)  # (B*K, C) on CPU
        # Gather neighbor histories for all channels in one go: (BK, C, L) on CPU
        vals_bk_c_l_cpu = train_vals[rows_idx, :, ch_idx]
        # Move once to device and permute to (BK, L, C)
        X_bk_lc = vals_bk_c_l_cpu.permute(0, 2, 1).contiguous().to(device, non_blocking=True)
        # 单次编码 (B*K, C, H)
        H_nbr_bk_c_h = self.encode(X_bk_lc)  # (B*K, C, H)
        # 还原为 (C, B, K, H)
        h_nbr_all = H_nbr_bk_c_h.view(B, K, C, H).permute(2, 0, 1, 3).contiguous()
        

        # Current encodings expanded
        h_cur_cbH = H_cur_all.permute(1, 0, 2)  # (C,B,H)
        h_cur_all = h_cur_cbH.unsqueeze(2).expand(-1, -1, K, -1)  # (C,B,K,H)

        # Time features（时间特征对齐）：按 (C,B,K,Dt) 展开；该步内存量小，保留全量实现
        
        cur_tfs = self.kb_dict[mode]['time_summaries'].index_select(0, index.detach().cpu()).to(device)  # (B,D_tf)
        cur_tfs_all = cur_tfs.unsqueeze(0).unsqueeze(2).expand(C, -1, K, -1)  # (C,B,K,D_tf)
        nbr_tfs_flat = train_tfs.index_select(0, sample_idx_flat).to(device)  # (rows,D_tf)
        nbr_tfs_all = nbr_tfs_flat.view(C, B, K, -1)  # (C,B,K,D_tf)

        # Concatenate features and compute gates
        gate_in = torch.cat([h_cur_all, h_nbr_all, cur_tfs_all, nbr_tfs_all], dim=3)  # (C,B,K, 2H+2D)
        gate_in_flat = gate_in.view(-1, gate_in.shape[3])  # (rows, dim)
        if self.gate_mlp is None:
            raise RuntimeError('gate_mlp is not initialized. Call prepare_dataset() first.')
        # Ensure gate module is on the right device
        try:
            gate_device = next(self.gate_mlp.parameters()).device
        except StopIteration:
            gate_device = device
        if gate_device != device:
            self.gate_mlp = self.gate_mlp.to(device)
        gate_logits_flat = self.gate_mlp(gate_in_flat).squeeze(-1)  # (rows,)
        gate_logits = gate_logits_flat.view(C, B, K)  # (C,B,K)
        

        # Mask invalid neighbors before softmax over K
        mask_bool = valid_mask.to(device)
        very_neg = torch.finfo(y_nbr_norm.dtype).min if y_nbr_norm.dtype.is_floating_point else -1e9
        gate_logits = torch.where(mask_bool, gate_logits, torch.full_like(gate_logits, fill_value=very_neg))
        # Apply temperature to inference gating for consistency with training
        tau = float(self.gate_tau) if self.gate_tau > 0 else 1.0
        gate_weights = F.softmax(gate_logits / tau, dim=2)  # (C,B,K)

        # Weighted sum in normalized (shape) space for neighbors
        
        y_weighted_norm_cbp = (gate_weights.unsqueeze(-1) * y_nbr_norm).sum(dim=2)  # (C,B,pred_len)

        # Fallback: if no valid neighbors, use current prediction per channel
        zero_valid = (mask_bool.sum(dim=2) == 0)  # (C,B)
        # Current prediction normalized (shape)
        y_cur_norm = (y_cur - y_cur_mean) / y_cur_std  # (B,pred_len,C)
        y_cur_cbp_norm = y_cur_norm.permute(2, 0, 1)  # (C,B,pred_len)
        y_weighted_norm_cbp = torch.where(zero_valid.unsqueeze(-1), y_cur_cbp_norm, y_weighted_norm_cbp)

        # Fuse in normalized space, then rescale back using current prediction stats
        y_nbr_weighted_norm = y_weighted_norm_cbp.permute(1, 2, 0)  # (B,pred_len,C)
        y_hat_norm = self.alpha * y_nbr_weighted_norm + (1 - self.alpha) * y_cur_norm  # (B,pred_len,C)
        y_hat = y_hat_norm * y_cur_std + y_cur_mean  # (B,pred_len,C)
        

        # Gate supervision: encourage higher gates for neighbors with futures similar to true future
        if (mode == 'train') and (y_true is not None):
            # Remove the prediction loss and only care about the gate loss
            y_hat = y_true[:, -pred_len:, :]
            # Extract true future window (B,pred_len,C)
            try:
                y_true_fut = y_true[:, -pred_len:, :].to(device)
            except Exception:
                y_true_fut = y_true.to(device)
                if y_true_fut.dim() == 3 and y_true_fut.shape[1] != pred_len:
                    y_true_fut = y_true_fut[:, -pred_len:, :]
            # (C,B,pred_len)
            y_true_cbp = y_true_fut.permute(2, 0, 1)

            # Per-sequence z-score to focus on shape similarity
            eps_sim = 1e-6
            # Reuse neighbor shape-normalized futures for consistency
            y_nbr_norm_shape = y_nbr_norm  # (C,B,K,pred_len)

            true_mu = y_true_cbp.mean(dim=2, keepdim=True)
            true_sd = y_true_cbp.std(dim=2, unbiased=False, keepdim=True).clamp(min=eps_sim)
            y_true_norm_shape = (y_true_cbp - true_mu) / true_sd  # (C,B,pred_len)

            # Distances: mean squared error over pred_len
            diff = y_nbr_norm_shape - y_true_norm_shape.unsqueeze(2)  # (C,B,K,pred_len)
            d_cbk = (diff * diff).mean(dim=3)  # (C,B,K)

            # Build target distribution w_star over K via masked softmax of -distance/tau
            tau = float(self.gate_tau) if self.gate_tau > 0 else 1.0
            very_neg = torch.finfo(d_cbk.dtype).min
            target_logits = -d_cbk / tau
            target_logits = torch.where(mask_bool, target_logits, torch.full_like(target_logits, fill_value=very_neg))
            w_star = F.softmax(target_logits, dim=2)  # (C,B,K)

            # Pred distribution: use masked gate logits computed above
            log_g = F.log_softmax(gate_logits, dim=2)  # (C,B,K)

            # Cross-entropy over K
            ce_cb = -(w_star * log_g).sum(dim=2)  # (C,B)
            # 用掩码平均替代分支置零：仅对存在有效邻居的 (C,B) 位置计入平均，保持计算图连续
            valid_cb = mask_bool.any(dim=2)  # (C,B) bool
            valid_w = valid_cb.to(ce_cb.dtype)  # (C,B)
            denom = valid_w.sum().clamp(min=1.0)
            aux_loss = (ce_cb * valid_w).sum() / denom
            aux_loss = aux_loss * float(self.gate_loss_weight)
            
            return y_hat, aux_loss

        return y_hat

    def forward(self, x_enc, index, mode='train', y_true: Optional[torch.Tensor] = None):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast']
        return self.forecast(x_enc, index, mode, y_true=y_true)


