"""
SimpleRA: Retrieval-augmented forecasting by weighted fusion of neighbors latent representations.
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

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())
logger.addHandler(logging.FileHandler('simplera.log'))

class RevIN(nn.Module):
    """
    Reversible Instance Normalization over time (per-sample, per-variable).
    Aligns with the minimal interface used in PhaseFormer/SimpleLinear.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x):  # x: (B, L, C)
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        xn = (x - mu) / sigma
        if self.affine:
            xn = xn * self.weight + self.bias
        return xn, (mu, sigma)

    def denormalize(self, y, stats):  # y: (B, L', C)
        mu, sigma = stats
        return y * sigma + mu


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
        # RevIN controls
        self.use_revin: bool = bool(getattr(configs, 'use_revin', True))
        self.revin_affine: bool = bool(getattr(configs, 'revin_affine', False))
        self.revin_eps: float = float(getattr(configs, 'revin_eps', 1e-5))
        if self.use_revin:
            self.revin = RevIN(num_features=self.channels, eps=self.revin_eps, affine=self.revin_affine)
        
        # --- Shared encoder/decoder for all variables ---
        self.encoder = nn.Linear(self.seq_len, self.hidden_dim)
        self.decoder = nn.Linear(self.hidden_dim, self.pred_len)

        # Optionally initialize from a trained SimpleLinear checkpoint
        ckpt_path = str(getattr(configs, 'simplelinear_ckpt', '') or '').strip()
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                state = torch.load(ckpt_path, map_location='cpu')
                if isinstance(state, dict) and 'state_dict' in state:
                    state = state['state_dict']
                
                # Strip 'module.' prefix if present
                state = {k.replace('module.', ''): v for k, v in state.items()}
                
                # Load matching weights
                with torch.no_grad():
                    for name, param in [('encoder.weight', self.encoder.weight),
                                       ('encoder.bias', self.encoder.bias),
                                       ('decoder.weight', self.decoder.weight),
                                       ('decoder.bias', self.decoder.bias)]:
                        if name in state and state[name].shape == param.shape:
                            param.copy_(state[name])
                
                print(f"[SimpleRA] Initialized encoder/decoder from SimpleLinear checkpoint: {ckpt_path}")
            except Exception as e:
                print(f"[SimpleRA] Warning: failed to load SimpleLinear checkpoint '{ckpt_path}': {e}")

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

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unified encode API.
        - encode(x): x is (B, seq_len, C), encode all variables independently and return (B, C, hidden_dim).
          If encoders are shared across variables, this performs a single batched pass over B*C vectors.
        """
        # Multi-variable path: x expected shape (B, seq_len, C)
        if x.dim() != 3:
            raise ValueError("encode(x): expected x of shape (B, seq_len, C) when c is None")
        B, L, C = x.shape
        device = x.device

        # Shared encoder for all variables: flatten across variables and batch once (chunked)
        enc = self.encoder.to(device)
        x_bc = x.permute(0, 2, 1).contiguous().view(B * C, L)  # (B*C, L)
        BC = x_bc.shape[0]
        if BC <= self.max_encode_batch:
            h_bc = enc(x_bc)
        else:
            outs_bc: List[torch.Tensor] = []
            for s in range(0, BC, self.max_encode_batch):
                e = min(BC, s + self.max_encode_batch)
                outs_bc.append(enc(x_bc[s:e]))
            h_bc = torch.cat(outs_bc, dim=0)
        h = h_bc.view(B, C, -1)
        return h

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
            f"sl{seq_len}_pl{pred_len}_c{C}_topk{K}_metricl2_hidden{self.hidden_dim}"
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
                self._prepared = True
                return
            except Exception:
                pass

        # 1) Build kb_dict (values and time_pairs per split)
        def _collect_split(ds) -> Tuple[torch.Tensor, List[Tuple[Tuple, Tuple]]]:
            N = len(ds)
            vals = torch.zeros((N, seq_len, C), dtype=torch.float32)
            tps: List[Tuple[Tuple, Tuple]] = []
            for i in range(N):
                _, seq_x, _, seq_x_mark, seq_y_mark = ds[i]
                vals[i, ...] = torch.as_tensor(np.asarray(seq_x, dtype=np.float32))
                earliest = self._timefeature_to_tuple(seq_x_mark[0])
                latest = self._timefeature_to_tuple(seq_y_mark[-1])
                tps.append((earliest, latest))
            return vals, tps

        tr_vals, tr_pairs = _collect_split(train_data)
        va_vals, va_pairs = _collect_split(valid_data)
        te_vals, te_pairs = _collect_split(test_data)

        self.kb_dict['train'] = {'values': tr_vals, 'time_pairs': tr_pairs}
        self.kb_dict['valid'] = {'values': va_vals, 'time_pairs': va_pairs}
        self.kb_dict['test'] = {'values': te_vals, 'time_pairs': te_pairs}

        self._split_time_pairs = {'train': tr_pairs, 'valid': va_pairs, 'test': te_pairs}


        # 2) Build FAISS indices over encoder-encoded TRAIN series per variable
        self.retrievers = []
        with torch.no_grad():
            # Apply RevIN to training corpus if enabled (per-sample normalization)
            if self.use_revin:
                tr_vals_in, _ = self.revin.normalize(tr_vals)
            else:
                tr_vals_in = tr_vals
            for c in range(C):
                x_c = tr_vals_in[:, :, c].contiguous()  # (N_train, seq_len) torch.FloatTensor (CPU)
                E_c = self.encode(x_c, c=c).cpu().numpy().astype(np.float32)  # (N_train, hidden_dim)
                retr = FaissRetrieval(params={'index': 'flat'})
                retr.metric = 'l2'
                retr.build_index(E_c, meta=None)
                self.retrievers.append(retr)

        # 3) Precompute Top-K using batched variant for speed
        logger.info("[SimpleRA] starting batched precompute Top-K per split (store TRAIN time indices only)")
        start_time = time.time()
        self.retrieval_dict['train'] = self.precompute_topk_batched('train', tr_vals, tr_pairs, K=K, batch_queries=4096)
        self.retrieval_dict['valid'] = self.precompute_topk_batched('valid', va_vals, va_pairs, K=K, batch_queries=4096)
        self.retrieval_dict['test'] = self.precompute_topk_batched('test', te_vals, te_pairs, K=K, batch_queries=4096)
        logger.info(f"[SimpleRA] batched precompute done, total time: {time.time() - start_time:.2f} seconds")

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

        bq = int(batch_queries) if batch_queries is not None else min(4096, max(1, N))

        # Precompute exclusion lists for all queries
        train_pairs = self._split_time_pairs['train']
        excl_lists: List[List[int]] = []
        for i in tqdm(range(N), desc=f"SimpleRA: precomputing exclusion lists in {split}"):
            earliest_q, latest_q = time_pairs[i]
            ex_list = [j for j, (s_j, e_j) in enumerate(train_pairs) if (s_j < latest_q) and (e_j > earliest_q)]
            excl_lists.append(ex_list)

        # Iterate by chunks
        for s in tqdm(range(0, N, bq), desc=f"SimpleRA: precomputing Top-K neighbors in {split}, batch_queries={bq}"):
            e = min(N, s + bq)
            x_chunk = values[s:e, :, :]  # (Bq, L, C)
            # Align with forecast path: apply RevIN if enabled
            if self.use_revin:
                x_chunk_in, _ = self.revin.normalize(x_chunk)
            else:
                x_chunk_in = x_chunk

            # Encode all variables at once -> (Bq, C, H)
            Q = self.encode(x_chunk_in).cpu().numpy().astype(np.float32)

            # Per-channel batch retrieval
            for c in range(C):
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

        logger.info(f"[SimpleRA] Batched precompute done for split='{split}'")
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

        # Optional RevIN normalization
        if self.use_revin:
            x_in, stats = self.revin.normalize(x.float())
        else:
            x_in, stats = x.float(), None

        B, seq_len, C = x_in.shape

        nn_store = self.retrieval_dict.get(mode, {}).get('nn_time_idx', None)
        if nn_store is None:
            raise RuntimeError(f'LinearRA: retrieval_dict for split {mode} is missing')

        # Pre-encode current window for all variables: (B, L, C) -> (B, C, H)
        H_cur_all = self.encode(x_in)  # (B, C, H)

        # Access training corpus (CPU tensor)
        train_vals: torch.Tensor = self.kb_dict['train']['values']  # (N_train, L, C)

        # Convert sample indices to numpy for slicing nn_store (np.ndarray)
        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        K = int(self.topk)
        H = int(self.hidden_dim)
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

        # Gather (C*B*K, L, C) then select per-row channel -> (C*B*K, L)
        gathered = train_vals.index_select(0, sample_idx_flat)  # CPU (C*B*K, L, C)
        c_idx_flat = torch.arange(C, dtype=torch.long).repeat_interleave(B * K)
        row_idx = torch.arange(total_rows, dtype=torch.long)
        nbr_all = gathered[row_idx, :, c_idx_flat]  # CPU (C*B*K, L)
        nbr_all = nbr_all.to(device)

        # Encode all neighbors in one shot (chunked internally): (C*B*K, L) -> (C*B*K, H)
        nbr_all_3d = nbr_all.unsqueeze(-1)  # (C*B*K, L, 1)
        H_nbr_3d = self.encode(nbr_all_3d)  # (C*B*K, 1, H)
        H_nbr_flat_all = H_nbr_3d.squeeze(1)  # (C*B*K, H)
        H_nbr_all = H_nbr_flat_all.view(C, B, K, H)  # (C,B,K,H)

        # Apply mask and mean over K
        mask = valid_mask.to(device=device, dtype=H_nbr_all.dtype).unsqueeze(-1)  # (C,B,K,1)
        H_nbr_all = H_nbr_all * mask
        denom = mask.sum(dim=2).clamp(min=1.0)  # (C,B,1)
        H_nbr_mean = (H_nbr_all.sum(dim=2) / denom).permute(1, 0, 2)  # (B,C,H)

        # Fuse with current encodings and decode in one shot
        H_in = self.alpha * H_nbr_mean + (1.0 - self.alpha) * H_cur_all  # (B,C,H)
        H_in_flat = H_in.reshape(B * C, H)
        y_flat = self.decoder(H_in_flat)  # (B*C, pred_len)
        y_hat = y_flat.view(B, C, self.pred_len).permute(0, 2, 1).contiguous()  # (B,pred_len,C)

        # Optional denormalization
        if self.use_revin and stats is not None:
            y_hat = self.revin.denormalize(y_hat, stats)

        return y_hat

    def forward(self, x_enc, index, mode='train'):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast']
        return self.forecast(x_enc, index, mode)


