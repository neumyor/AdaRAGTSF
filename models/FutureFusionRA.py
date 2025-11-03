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
import time
import logging

from retrieval.process import FaissRetrieval
from utils.tools import load_model_from_checkpoint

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
        self.alpha: float = float(getattr(configs, 'alpha', 1))
        # Stride for building the train retrieval corpus (queries stay full)
        self.kb_stride: int = int(getattr(configs, 'kb_stride', 4))
        
        # --- Shared backbone model for all variables ---
        self.model = None

        # Initialize from a trained checkpoint for backbone model (optional)
        ckpt_path = str(getattr(configs, 'ckpt_path', '') or '').strip()
        if ckpt_path:
            backbone, meta = load_model_from_checkpoint(ckpt_path, device=None, strict=False)
            # Verify encode/decode methods exist (参考 TimesNet.py)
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
        self._cache_dir = os.path.join('./cache', 'linear_ra')
        os.makedirs(self._cache_dir, exist_ok=True)
        self._prepared: bool = False

        # Flag: LinearRA has trainable parameters by default
        self.should_train: bool = True

    # -----------------------------
    # Utilities
    # -----------------------------
    @staticmethod
    def _timefeature_to_tuple(x) -> Tuple:
        return tuple(np.asarray(x).tolist())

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

        B = 2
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
            y = self.model.decode(h_in)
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
        if x.dim() != 3:
            raise ValueError("encode(x): expected x of shape (B, seq_len, C)")
        B, L, C = x.shape
        # Permute to (B, C, L) per new backbone contract
        x_bcl = x.permute(0, 2, 1).contiguous()
        h_bch = self.model.encode(x_bcl)  # (B, C, H)
        return h_bch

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
        )
        f_kb_tr = os.path.join(self._cache_dir, f"{sig}_kb_train.pt")
        f_kb_va = os.path.join(self._cache_dir, f"{sig}_kb_valid.pt")
        f_kb_te = os.path.join(self._cache_dir, f"{sig}_kb_test.pt")
        f_rt_tr = os.path.join(self._cache_dir, f"{sig}_retr_train.pt")
        f_rt_va = os.path.join(self._cache_dir, f"{sig}_retr_valid.pt")
        f_rt_te = os.path.join(self._cache_dir, f"{sig}_retr_test.pt")

        # Try load all caches
        if all(os.path.exists(p) for p in [f_kb_tr, f_kb_va, f_kb_te, f_rt_tr, f_rt_va, f_rt_te]):
            try:
                self.kb_dict['train'] = torch.load(f_kb_tr, map_location='cpu')
                self.kb_dict['valid'] = torch.load(f_kb_va, map_location='cpu')
                self.kb_dict['test'] = torch.load(f_kb_te, map_location='cpu')
                self.retrieval_dict['train'] = torch.load(f_rt_tr, map_location='cpu')
                self.retrieval_dict['valid'] = torch.load(f_rt_va, map_location='cpu')
                self.retrieval_dict['test'] = torch.load(f_rt_te, map_location='cpu')
                # Rebuild split time pairs (optional; not required for forward)
                self._split_time_pairs['train'] = self.kb_dict['train'].get('time_pairs', [])  # type: ignore[assignment]
                self._split_time_pairs['valid'] = self.kb_dict['valid'].get('time_pairs', [])  # type: ignore[assignment]
                self._split_time_pairs['test'] = self.kb_dict['test'].get('time_pairs', [])  # type: ignore[assignment]

                # Backward-compat: if futures not present, rebuild caches
                if 'futures' in self.kb_dict['train']:
                    self._prepared = True
                    logger.info(f"[FutureFusionRA] Loaded cached dataset.")
                    return
                else:
                    logger.info(f"[FutureFusionRA] Cache missing 'futures'; rebuilding dataset caches...")
            except Exception:
                pass

        # 1) Build kb_dict (values and time_pairs per split)
        def _collect_split(ds) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[Tuple, Tuple]]]:
            N = len(ds)
            vals = torch.zeros((N, seq_len, C), dtype=torch.float32)
            futs = torch.zeros((N, pred_len, C), dtype=torch.float32)
            tps: List[Tuple[Tuple, Tuple]] = []
            for i in range(N):
                _, seq_x, seq_y, seq_x_mark, seq_y_mark = ds[i]
                vals[i, ...] = torch.as_tensor(np.asarray(seq_x, dtype=np.float32))
                seq_y_np = np.asarray(seq_y, dtype=np.float32)
                # Use last pred_len steps as the future target window
                futs[i, ...] = torch.as_tensor(seq_y_np[-pred_len:, :], dtype=torch.float32)
                earliest = self._timefeature_to_tuple(seq_x_mark[0])
                latest = self._timefeature_to_tuple(seq_y_mark[-1])
                tps.append((earliest, latest))
            return vals, futs, tps

        tr_vals, tr_futs, tr_pairs = _collect_split(train_data)
        va_vals, va_futs, va_pairs = _collect_split(valid_data)
        te_vals, te_futs, te_pairs = _collect_split(test_data)

        # Build downsampled training corpus by stride while keeping queries full-size
        stride = max(1, int(self.kb_stride))
        corpus_indices_np = np.arange(len(tr_vals))[::stride]
        corpus_indices = torch.as_tensor(corpus_indices_np, dtype=torch.long)
        tr_corpus_vals = tr_vals.index_select(0, corpus_indices)
        tr_corpus_futs = tr_futs.index_select(0, corpus_indices)
        tr_corpus_pairs = [tr_pairs[i] for i in corpus_indices_np.tolist()]

        # Persist corpus as the train KB (used for retrieval and gathering)
        self.kb_dict['train'] = {
            'values': tr_corpus_vals,
            'futures': tr_corpus_futs,
            'time_pairs': tr_corpus_pairs,
            'corpus_indices': corpus_indices_np,
            'stride': stride,
        }
        self.kb_dict['valid'] = {'values': va_vals, 'futures': va_futs, 'time_pairs': va_pairs}
        self.kb_dict['test'] = {'values': te_vals, 'futures': te_futs, 'time_pairs': te_pairs}

        # For exclusion lists during retrieval, use the corpus time pairs for train
        self._split_time_pairs = {'train': tr_corpus_pairs, 'valid': va_pairs, 'test': te_pairs}

        logger.info(f"[FutureFusionRA] Train Set Sampling Stride: {self.kb_dict['train']['stride']}")
        logger.info(f"[FutureFusionRA] Train Corpus values: {self.kb_dict['train']['values'].shape}")


        # 2) Build FAISS indices over encoder-encoded TRAIN series per variable
        self.retrievers = []
        with torch.no_grad():
            # Build FAISS on the downsampled corpus only
            tr_vals_in = tr_corpus_vals  # (N_corpus, L, C)
            N = int(tr_vals_in.shape[0])
            H = int(self.hidden_dim)
            chunk = 64

            # 选择用于编码的设备；如可用则使用 CUDA
            model_has_params = any(True for _ in self.model.parameters())
            orig_device = next(self.model.parameters()).device if model_has_params else torch.device('cpu')
            use_cuda = torch.cuda.is_available()
            target_device = torch.device('cuda') if use_cuda else orig_device
            moved_to_cuda = False
            if use_cuda and orig_device.type != 'cuda':
                self.model = self.model.to(target_device)
                moved_to_cuda = True

            # 为每个通道初始化增量索引（L2，flat）
            tmp_retrievers: List[FaissRetrieval] = []
            for _ in range(C):
                retr = FaissRetrieval(params={'index': 'flat'})
                retr.metric = 'l2'
                retr.begin_index(dim=H, metric='l2', params={'index': 'flat'})
                tmp_retrievers.append(retr)

            # 分块编码一次，按通道增量加入索引
            for s in tqdm(range(0, N, chunk), desc=f"FutureFusionRA: building FAISS indices, chunk={chunk}"):
                e = min(N, s + chunk)
                x_chunk = tr_vals_in[s:e, :, :]  # (bq, L, C) on CPU
                if target_device.type == 'cuda':
                    x_chunk = x_chunk.to(target_device, non_blocking=True)
                # (bq, C, H)
                H_chunk = self.encode(x_chunk).detach().cpu().numpy().astype(np.float32)
                # 按通道增量加入索引，避免构建整块 E_all
                for c in range(C):
                    tmp_retrievers[c].add(H_chunk[:, c, :])

            # 将临时索引赋给实例
            self.retrievers = tmp_retrievers

            # 若为了加速临时迁移至 CUDA，这里迁回原设备，避免影响后续推理路径的设备假设
            if moved_to_cuda:
                self.model = self.model.to(orig_device)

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

    def forecast(self, x: torch.Tensor, index: torch.Tensor, mode: str) -> torch.Tensor:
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

        # Access training corpus futures (CPU tensor)
        train_fut: torch.Tensor = self.kb_dict['train']['futures']  # (N_train, pred_len, C)

        # Convert sample indices to numpy for slicing nn_store (np.ndarray)
        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        K = int(self.topk)
        H = int(self.hidden_dim)
        pred_len = int(self.pred_len)
        device = x_in.device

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
        y_cur = self.model.decode(H_cur_all)  # (B, pred_len, C)

        # Stats of current sample prediction per (B,C) over pred_len
        eps = 1e-6
        y_cur_mean = y_cur.mean(dim=1, keepdim=True)  # (B,1,C)
        y_cur_std = y_cur.std(dim=1, unbiased=False, keepdim=True).clamp(min=eps)  # (B,1,C)
        # Re-shape to broadcast over (C,B,K,pred_len)
        cur_mean_cb11 = y_cur_mean.permute(2, 0, 1).unsqueeze(2)  # (C,B,1,1)
        cur_std_cb11 = y_cur_std.permute(2, 0, 1).unsqueeze(2)    # (C,B,1,1)

        # Gather neighbors' future windows
        gathered_fut = train_fut.index_select(0, sample_idx_flat).to(device)  # (rows, pred_len, C)
        c_idx_flat = torch.arange(C, dtype=torch.long).repeat_interleave(B * K).to(device)
        row_idx = torch.arange(total_rows, dtype=torch.long, device=device)

        fut_full_t = gathered_fut.permute(0, 2, 1)  # (rows, C, pred_len)
        y_nbr_flat = fut_full_t[row_idx, c_idx_flat, :]  # (rows, pred_len)
        y_nbr_all = y_nbr_flat.view(C, B, K, pred_len)  # (C,B,K,pred_len)

        # Per-neighbor normalization (z-score over pred_len), then re-scale to current prediction stats
        nbr_mean = y_nbr_all.mean(dim=3, keepdim=True)  # (C,B,K,1)
        nbr_std = y_nbr_all.std(dim=3, unbiased=False, keepdim=True).clamp(min=eps)  # (C,B,K,1)
        y_nbr_norm = (y_nbr_all - nbr_mean) / nbr_std
        y_nbr_rescaled = y_nbr_norm * cur_std_cb11 + cur_mean_cb11  # (C,B,K,pred_len)

        # Apply mask and mean over K on rescaled futures
        mask = valid_mask.to(device=device, dtype=y_nbr_rescaled.dtype).unsqueeze(-1)  # (C,B,K,1)
        y_nbr_rescaled = y_nbr_rescaled * mask
        denom = mask.sum(dim=2).clamp(min=1.0)  # (C,B,1)
        y_nbr_mean = (y_nbr_rescaled.sum(dim=2) / denom).permute(1, 2, 0)  # (B,pred_len,C)

        # Linear fusion in observation space
        y_hat = self.alpha * y_nbr_mean + (1.0 - self.alpha) * y_cur

        return y_hat

    def forward(self, x_enc, index, mode='train'):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast']
        return self.forecast(x_enc, index, mode)


