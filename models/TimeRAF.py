"""
TimeRAF: Retrieval → Rerank → Prompt-like Fusion on top of a frozen PhaseFormer backbone.

Training updates only: twin-tower reranker MLPs and fusion MLP.
Forward returns (y_hat, aux_loss) in train mode when y_true is provided; otherwise returns y_hat.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from tqdm import tqdm
from models import PhaseFormer as PhaseFormerMod
from features.vectorizers.timeraf_vectorizer import TimeRAFVectorizer
from retrieval.process import MemoryRetrieval, FaissRetrieval
from retrieval.process.wrappers import MaskedRetrieval
from retrieval.masking import SlidingWindowMaskPolicy

# Module-level logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        dims = [in_dim] + hidden_dims
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(d_in, d_out))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()

        # basic configs
        # Window and model hyperparameters pulled from configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.topk = getattr(configs, 'topk', 10)
        self.rho = float(getattr(configs, 'rho', 0.2))  # candidate augmentation prob
        self.tau_m = float(getattr(configs, 'tau_m', 1.0))
        self.tau_s = float(getattr(configs, 'tau_s', 1.0))
        self.lambda_rerank = float(getattr(configs, 'lambda_rerank', 0.5))
        # Whether main loss gradients should flow into reranker towers (via alpha)
        self.grad_to_reranker = bool(getattr(configs, 'grad_to_reranker', True))

        # Load frozen PhaseFormer backbone
        # PhaseFormer is used solely as a representation+pseudo-decoder; its weights are frozen.
        # We keep it on CPU by default and move it to the needed device on demand.
        self.phaseformer = PhaseFormerMod.Model(configs).to(torch.device('cpu'))
        ckpt = getattr(configs, 'phaseformer_ckpt', '')
        assert os.path.exists(ckpt), f"PhaseFormer checkpoint not found: {ckpt}"
        self.phaseformer.load_state_dict(torch.load(ckpt, map_location='cpu'))
        for p in self.phaseformer.parameters():
            p.requires_grad = False
        self.phaseformer.eval()
        self._pf_runtime_device = torch.device('cpu')

        # Vectorizer encodes an input window via PhaseFormer into flattened vector v.
        self.vectorizer = TimeRAFVectorizer(self.phaseformer, seq_len=self.seq_len, channels=self.enc_in)

        # Retrieval backend & parameters (aligned with RAFT)
        self.retrieval_backend = str(getattr(configs, 'retrieval_backend', 'memory')).lower()  # 'memory' | 'faiss'
        self.faiss_index = str(getattr(configs, 'faiss_index', 'ivf_flat'))
        self.faiss_nlist = int(getattr(configs, 'faiss_nlist', 4096))
        self.faiss_nprobe = int(getattr(configs, 'faiss_nprobe', 16))
        self.faiss_pq_m = int(getattr(configs, 'faiss_pq_m', 64))
        self.faiss_pq_bits = int(getattr(configs, 'faiss_pq_bits', 8))
        # Metric for FAISS: 'l2' (distance) or 'ip' (inner product). For cosine-like, prefer 'ip' with L2-normalized vectors.
        self.faiss_metric = str(getattr(configs, 'faiss_metric', 'l2')).lower()

        # 统一遮蔽：仅在训练阶段应用滑动窗口自遮蔽（通过 context 控制）
        if self.retrieval_backend == 'faiss':
            # FAISS backend: choose index type and metric; prefer 'ip' when emulating cosine (with L2-normalized vectors)
            params = {
                'index': self.faiss_index,
                'nlist': self.faiss_nlist,
                'nprobe': self.faiss_nprobe,
                'pq_m': self.faiss_pq_m,
                'pq_bits': self.faiss_pq_bits,
            }
            base = FaissRetrieval(params=params)
            base.metric = 'ip' if self.faiss_metric == 'ip' else 'l2'
            self.retriever = MaskedRetrieval(
                base=base,
                policy=SlidingWindowMaskPolicy(),
            )
        else:
            # In-memory backend: cosine similarity with client-side masking
            self.retriever = MaskedRetrieval(
                base=MemoryRetrieval(metric='cosine', engine='numpy'),
                policy=SlidingWindowMaskPolicy(),
            )

        # Dimensions for towers and fusion
        # PhaseFormer exposes period_len (token count L) and latent_dim D per channel; we form:
        #   h_tokens = L, h_dim = C*D, flat_dim = L*C*D
        self.period_len = self.phaseformer.period_len
        self.latent_dim = self.phaseformer.latent_dim
        self.h_tokens = self.period_len  # n = L (tokens per period length)
        self.h_dim = self.enc_in * self.latent_dim  # d per token after concat over channels
        # Flattened sequence-feature dimension used for retrieval/rerank
        self.flat_dim = self.h_tokens * self.h_dim

        # Reranker twin towers (shared weights by default)
        # Two MLP towers project flattened query/candidate vectors to a shared space; dot-product yields scores.
        tower_hidden = [256, 256]  # default 3-layer incl. output
        self.share_towers = bool(getattr(configs, 'share_towers', True))
        if self.share_towers:
            self.tower = MLP(self.flat_dim, tower_hidden, 256, dropout=float(getattr(configs, 'tower_dropout', 0.0)))
            self.tower_q = self.tower
            self.tower_c = self.tower
        else:
            self.tower_q = MLP(self.flat_dim, tower_hidden, 256, dropout=float(getattr(configs, 'tower_dropout', 0.0)))
            self.tower_c = MLP(self.flat_dim, tower_hidden, 256, dropout=float(getattr(configs, 'tower_dropout', 0.0)))

        # Fusion MLP: maps concat(flatten(x̃), flatten(c_i)) to flattened prompt of shape (n*d)
        # The fusion network produces a prompt that is added to the query latent tokens and then decoded by PhaseFormer.
        fusion_hidden = int(getattr(configs, 'fusion_hidden', min(4096, max(1024, self.flat_dim // 2))))
        self.fusion_mlp = MLP(self.flat_dim * 2, [fusion_hidden], self.flat_dim, dropout=float(getattr(configs, 'fusion_dropout', 0.0)))
        
        # Cache directory and signature helpers
        self._cache_dir = os.path.join('./cache', 'timeraf')
        try:
            os.makedirs(self._cache_dir, exist_ok=True)
        except Exception:
            pass
        self._ckpt_tag = os.path.basename(getattr(configs, 'phaseformer_ckpt', '') or 'none')

        # Training signal: only towers and fusion are trainable
        self.should_train = True
        self._prepared = False
        self.retrieval_dict: Dict[str, torch.Tensor] = {}
        # Batched vectorization to cap memory usage
        self.encode_batch_size = int(getattr(configs, 'encode_batch_size', 256))

    # ---- Helpers to use backbone predictor ----
    @torch.no_grad()
    def _forward_phaseformer_to_Z(self, x: torch.Tensor):
        target_device = x.device
        # Ensure backbone lives on the same device as inputs to avoid transfers inside the loop
        if self._pf_runtime_device != target_device:
            self.phaseformer.to(target_device)
            self._pf_runtime_device = target_device
        pf = self.phaseformer
        x = x.float()
        # Optional RevIN normalization (time-wise per variable); keep stats for denormalization
        if pf.use_revin:
            x_in, stats = pf.revin.normalize(x)
        else:
            x_in, stats = x, None
        # Channel-first for period partitioning: (B,L,C) -> (B,C,L)
        x_ch_first = x_in.permute(0, 2, 1).contiguous()
        if pf.pad_seq_len > 0:
            x_ch_first = F.pad(x_ch_first, (0, pf.pad_seq_len), mode='circular')
        B, C, L_total = x_ch_first.shape
        # Split into periods, then switch to phase view (B,C,L,P_in)
        x_periods = x_ch_first.view(B, C, pf.num_periods_input, pf.period_len)
        phase_series = pf._to_phase_series(x_periods)
        Z = pf.embedding(phase_series)
        phase_series_cur = phase_series

        # Routing stack: propagate via cross-phase attention; intermediate layers output next phase_series
        for layer_index, unit in enumerate(pf.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(pf.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in
        return Z, stats  # (B,C,L,D), stats

    def _predict_from_Z(self, Z: torch.Tensor, stats):
        pf = self.phaseformer
        # Decode latent tokens into future phase steps and reassemble into the forecast horizon
        y_phase_steps = pf.predictor(Z)
        y_periods = pf._from_phase_steps_to_periods(y_phase_steps)
        B, C, P_out, L = y_periods.shape
        y_full = y_periods.reshape(B, C, -1)[..., : self.pred_len]
        y_hat = y_full.permute(0, 2, 1)
        if pf.use_revin and stats is not None:
            y_hat = pf.revin.denormalize(y_hat, stats)
        return y_hat

    # ---- KB preparation ----
    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        # Build cache signature consistent with RAFT-style caching
        sig = (
            f"tr{len(train_data)}_va{len(valid_data)}_te{len(test_data)}_"
            f"sl{self.seq_len}_pl{self.pred_len}_c{self.enc_in}_"
            f"topk{self.topk}_backend{getattr(self, 'retrieval_backend', 'memory')}_"
            f"metric{getattr(self, 'faiss_metric', 'l2')}_pf{self._ckpt_tag}"
        )
        f_train = os.path.join(self._cache_dir, f"{sig}_train.pt")
        f_valid = os.path.join(self._cache_dir, f"{sig}_valid.pt")
        f_test  = os.path.join(self._cache_dir, f"{sig}_test.pt")

        # Try to load cached top-k results (dict with 'idx' LongTensor (K,N) and 'vec' FloatTensor (K,N,D))
        if os.path.exists(f_train) and os.path.exists(f_valid) and os.path.exists(f_test):
            try:
                obj_tr = torch.load(f_train, map_location='cpu')
                obj_va = torch.load(f_valid, map_location='cpu')
                obj_te = torch.load(f_test,  map_location='cpu')

                def _normalize_loaded(x):
                    return {'idx': x['idx'].cpu().long(), 'vec': (x.get('vec', None).cpu() if isinstance(x.get('vec', None), torch.Tensor) else None)}

                self.retrieval_dict['train'] = _normalize_loaded(obj_tr)
                self.retrieval_dict['valid'] = _normalize_loaded(obj_va)
                self.retrieval_dict['test']  = _normalize_loaded(obj_te)
                self._prepared = True
                logger.info('TimeRAF: 从缓存加载检索Top-K结果完成')
                return
            except Exception:
                pass

        # 1) Encode train corpus (batched) and build single retrieval index
        Ntr = len(train_data)
        if Ntr == 0:
            raise ValueError("No training data provided")
        parts: List[np.ndarray] = []
        bs = max(1, int(self.encode_batch_size))
        for s in tqdm(range(0, Ntr, bs), desc="TimeRAF: 编码训练集"):
            e = min(Ntr, s + bs)
            xs = []
            for i in range(s, e):
                _, seq_x, _, _, _ = train_data[i]
                xs.append(np.asarray(seq_x))
            batch = np.stack(xs, axis=0)  # (b,S,C)
            v = self.vectorizer.encode(batch).astype(np.float32)  # (b, flat_dim)
            parts.append(v)
        V_tr = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

        logger.info(f"TimeRAF: 构建训练集向量库完成，向量库大小为 {V_tr.shape[0]}, 向量维度为 {V_tr.shape[1]}")

        # Normalize for FAISS-IP (cosine-like)
        if self.retrieval_backend == 'faiss' and getattr(self, 'faiss_metric', 'l2') == 'ip':
            norms = np.linalg.norm(V_tr, axis=1, keepdims=True) + 1e-12
            V_tr_use = V_tr / norms
        else:
            V_tr_use = V_tr

        # Build index
        self.retriever.build_index(V_tr_use, meta=None)

        # 2) Precompute Top-K per split: both indices (K,N) and vectors (K,N,D)
        def _precompute_topk(ds, split: str):
            N = len(ds)

            if N == 0:
                idx_t = torch.zeros((self.topk, 0), dtype=torch.long)
                vec_t = torch.zeros((self.topk, 0, V_tr_use.shape[1]), dtype=torch.float32)
                return {'idx': idx_t, 'vec': vec_t}

            X_list = []
            for i in range(N):
                _, seq_x, _, _, _ = ds[i]
                X_list.append(np.asarray(seq_x))

            X = np.stack(X_list, axis=0)  # (N,S,C)
            V_q = self.vectorizer.encode(X).astype(np.float32)  # (N,flat_dim)

            if self.retrieval_backend == 'faiss' and getattr(self, 'faiss_metric', 'l2') == 'ip':
                q_norms = np.linalg.norm(V_q, axis=1, keepdims=True) + 1e-12
                V_q = V_q / q_norms

            I = np.zeros((self.topk, N), dtype=np.int64)
            V = np.zeros((self.topk, N, V_tr_use.shape[1]), dtype=np.float32)
            context_base = {
                'n_train': int(Ntr),
                'seq_len': int(self.seq_len),
                'pred_len': int(self.pred_len),
            }

            for i in tqdm(range(N), desc=f"TimeRAF: 预计算{split}检索(分周期)"):
                filters = None
                if split == 'train':
                    filters = {'context': {**context_base, 'current_index': int(i)}}

                q = V_q[i]
                cands = self.retriever.retrieve(q, top_k=self.topk, filters=filters)
                idxs = []
                vecs = []

                for d in cands:
                    idx_val = int(d.get('idx', -1))
                    if idx_val < 0:
                        logging.warning(f"TimeRAF: Invalid index value {idx_val} for candidate {d}")
                        continue

                    raw = d.get('raw', None)
                    if isinstance(raw, (list, np.ndarray)):
                        vecs.append(np.asarray(raw, dtype=np.float32))
                    else:
                        raise ValueError(f"TimeRAF: Invalid raw vector for candidate {d}")

                    idxs.append(idx_val)

                if len(idxs) == 0:
                    fill_idx = 0
                    I[:, i] = np.asarray([fill_idx] * self.topk, dtype=np.int64)
                    V[:, i, :] = np.zeros((self.topk, V_tr_use.shape[1]), dtype=np.float32)
                elif len(idxs) < self.topk:
                    pad_idx = idxs[-1]
                    pad_vec = vecs[-1]
                    idxs = idxs + [pad_idx] * (self.topk - len(idxs))
                    vecs = vecs + [pad_vec] * (self.topk - len(vecs))
                    I[:, i] = np.asarray(idxs[: self.topk], dtype=np.int64)
                    V[:, i, :] = np.asarray(vecs[: self.topk], dtype=np.float32)
                else:
                    I[:, i] = np.asarray(idxs[: self.topk], dtype=np.int64)
                    V[:, i, :] = np.asarray(vecs[: self.topk], dtype=np.float32)

            return {'idx': torch.as_tensor(I, dtype=torch.long), 'vec': torch.as_tensor(V, dtype=torch.float32)}

        self.retrieval_dict['train'] = _precompute_topk(train_data, 'train')
        self.retrieval_dict['valid'] = _precompute_topk(valid_data, 'valid')
        self.retrieval_dict['test']  = _precompute_topk(test_data,  'test')

        # Save cache
        try:
            torch.save(self.retrieval_dict['train'], f_train)
            torch.save(self.retrieval_dict['valid'], f_valid)
            torch.save(self.retrieval_dict['test'],  f_test)
        except Exception:
            pass

        self._prepared = True
        return
        
    # ---- Core forward ----
    def _reranker_scores(self, v_q: torch.Tensor, v_c: torch.Tensor) -> torch.Tensor:
        # v_q: (K, d) or (d,), v_c: (K, d)
        if v_q.dim() == 1:
            vq = v_q.unsqueeze(0).expand(v_c.shape[0], -1)
        else:
            vq = v_q
        fq = self.tower_q(vq)
        fc = self.tower_c(v_c)
        scores = (fq * fc).sum(dim=1)  # dot product
        return scores

    def _fusion_prompt(self, h_q: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
        # h_q, h_c: (L, d)
        z = torch.cat([h_q.reshape(-1), h_c.reshape(-1)], dim=0).unsqueeze(0)  # (1, 2*L*d)
        p_flat = self.fusion_mlp(z)  # (1, L*d)
        p = p_flat.view(self.h_tokens, self.h_dim)  # (L, d)
        return p

    def _maybe_augment(self, vc_t: torch.Tensor) -> torch.Tensor:
        # Replace a fraction (rho) of candidate vectors with random vectors from the precomputed train pool
        try:
            if self.training and self.rho > 0.0 and isinstance(self.retrieval_dict.get('train', None), dict):
                K_eff = int(vc_t.shape[0])
                if K_eff <= 0:
                    return vc_t
                num_replace = int(max(0, round(self.rho * K_eff)))
                if num_replace > 0:
                    pool = self.retrieval_dict['train'].get('vec', None)  # (K_pool, N_pool, D) on CPU
                    if isinstance(pool, torch.Tensor) and pool.dim() == 3 and pool.shape[2] == vc_t.shape[1]:
                        K_pool, N_pool, _ = pool.shape
                        replace_idx = torch.randperm(K_eff)[:num_replace]
                        k_ids = torch.randint(low=0, high=K_pool, size=(num_replace,), dtype=torch.long)
                        n_ids = torch.randint(low=0, high=N_pool, size=(num_replace,), dtype=torch.long)
                        repl = pool[k_ids, n_ids, :]  # (num_replace, D), CPU
                        vc_t[replace_idx] = repl.to(vc_t.device, dtype=vc_t.dtype, non_blocking=True)
        except Exception:
            # Best-effort augmentation; safely ignore failures
            pass
        return vc_t

    def forward(self, x_enc: torch.Tensor, index: torch.Tensor, mode: str = 'train', y_true: Optional[torch.Tensor] = None):
        # y_true is only used in training to supervise reranking via an auxiliary KL loss.
        # In validation/test (or when not provided), training-only paths are disabled.
        assert self._prepared, "TimRAF is a RAF model, MUST call prepare_dataset() before forward()"
        device = x_enc.device

        B = x_enc.shape[0]
        y_true = y_true if (mode == 'train' and y_true is not None) else None

        # Compute current Z and stats, derive h_q and v_q for each sample
        Z_batch, stats_batch = self._forward_phaseformer_to_Z(x_enc)  # (B,C,L,D)
        pf = self.phaseformer
        L = pf.period_len
        C = self.enc_in
        D = self.latent_dim

        y_hat_list: List[torch.Tensor] = []
        aux_losses: List[torch.Tensor] = []

        for b in range(B):
            Z_b = Z_batch[b]  # (C,L,D)
            # Query tokens (L, C*D) and flattened vector (L*C*D) on device
            h_q_tokens = Z_b.permute(1, 0, 2).contiguous().view(L, C * D)
            q_flat = h_q_tokens.reshape(-1)

            # Fetch precomputed top-K candidate vectors from retrieval_dict (aligned with dataset index)
            rd_split = self.retrieval_dict.get(mode, None)
            idx_b = int(index[b])
            vc_cpu = rd_split['vec'][:, idx_b, :]  # (K, D) on CPU
            vc_t = vc_cpu.to(device, dtype=torch.float32, non_blocking=True)

            # Optional augmentation: replace a fraction of candidates with random train vectors
            if mode == 'train':
                vc_t = self._maybe_augment(vc_t)

            # If no candidates available, bypass fusion and decode directly
            if vc_t is None or vc_t.numel() == 0 or vc_t.shape[0] == 0:
                Z_in = Z_b.unsqueeze(0).to(device)
                stats_one = (stats_batch[0][b:b+1], stats_batch[1][b:b+1]) if stats_batch is not None else None
                y_hat_b = self._predict_from_Z(Z_in, stats_one)
                y_hat_list.append(y_hat_b)
                if y_true is not None:
                    aux_losses.append(torch.tensor(0.0, device=device))
                continue

            # For FAISS-IP mode, normalize candidate/query vectors to match retrieval (cosine-like) space
            vq_t = q_flat
            if self.retrieval_backend == 'faiss' and getattr(self, 'faiss_metric') == 'ip':
                vc_t = vc_t / (vc_t.norm(p=2, dim=1, keepdim=True) + 1e-12)
                vq_t = vq_t / (vq_t.norm(p=2) + 1e-12)

            # Reranker scores and weights
            # Twin-tower dot-product scores with temperature scaling; optionally stop gradients from alpha
            s = self._reranker_scores(vq_t, vc_t)  # (K,)
            alpha = torch.softmax(s / self.tau_s, dim=0)  # (K,)

            # Optional: block main-loss gradients from updating reranker via alpha
            if not self.grad_to_reranker:
                alpha = alpha.detach()

            # Prompts per candidate (vectorized)
            # For each candidate, condition fusion MLP on [q_flat || v_c_k] to produce a prompt p_k added to h_q_tokens
            K_eff = vc_t.shape[0]
            z_batch = torch.cat([q_flat.unsqueeze(0).expand(K_eff, -1), vc_t], dim=1)  # (K, 2*flat_dim)
            p_flat_batch = self.fusion_mlp(z_batch)  # (K, flat_dim)
            prompts = p_flat_batch.view(K_eff, self.h_tokens, self.h_dim)  # (K, L, d)

            # Optional independent fusion predictions for training (batched)
            indep_q = []
            if y_true is not None:
                # Teacher predictions per candidate are computed without gradients and used for KL guidance
                x_star_k = h_q_tokens.unsqueeze(0).expand(K_eff, -1, -1) + prompts  # (K, L, d)
                Z_star_k = x_star_k.view(K_eff, L, C, D).permute(0, 2, 1, 3).contiguous()  # (K,C,L,D)
                stats_one = None
                if stats_batch is not None:
                    mu = stats_batch[0][b:b+1]
                    sigma = stats_batch[1][b:b+1]
                    mu_k = mu.expand(K_eff, -1, -1)
                    sigma_k = sigma.expand(K_eff, -1, -1)
                    stats_one = (mu_k, sigma_k)
                with torch.no_grad():
                    y_hat_k = self._predict_from_Z(Z_star_k, stats_one)  # (K, pred_len, C)
                indep_q.append(y_hat_k)

            # Weighted fusion over K prompts for the final prediction
            x_star = h_q_tokens + (alpha.view(-1, 1, 1) * prompts).sum(dim=0)
            Z_star = x_star.view(L, C, D).permute(1, 0, 2).contiguous().unsqueeze(0)
            y_hat_b = self._predict_from_Z(Z_star, (stats_batch[0][b:b+1], stats_batch[1][b:b+1]) if stats_batch is not None else None)
            y_hat_list.append(y_hat_b)

            # Compute rerank KL loss (training-only): align reranker weights (Q) with
            # a teacher distribution (P) derived from per-candidate MSE to y_true.
            if y_true is not None and len(indep_q) > 0:
                y_gt_b = y_true[b:b+1]  # (1, L_total, C) in caller; later sliced by trainer
                preds = torch.cat(indep_q, dim=0)  # (K, pred_len, C)
                y_gt = y_gt_b[:, -self.pred_len:, :].expand(preds.shape[0], -1, -1)
                mse_each = F.mse_loss(preds, y_gt, reduction='none').mean(dim=(1, 2))  # (K,)
                q_scores = -mse_each.detach()
                P = torch.softmax(q_scores / self.tau_m, dim=0)
                Q = torch.softmax(s / self.tau_s, dim=0)
                eps = 1e-8
                P = torch.clamp(P, eps, 1.0)
                Q = torch.clamp(Q, eps, 1.0)
                kl = torch.sum(P * (torch.log(P) - torch.log(Q)))
                aux_losses.append(self.lambda_rerank * kl)
            elif y_true is not None:
                # Training but no independent predictions: add zero aux loss placeholder
                aux_losses.append(torch.tensor(0.0, device=device))

        y_hat = torch.cat(y_hat_list, dim=0)  # (B, pred_len, C)
        # In train mode with y_true, return (y_hat, aux_loss) for the trainer to add to main loss.
        if mode == 'train' and y_true is not None:
            aux = torch.stack(aux_losses, dim=0).mean() if len(aux_losses) > 0 else torch.tensor(0.0, device=device)
            return y_hat, aux
        return y_hat


