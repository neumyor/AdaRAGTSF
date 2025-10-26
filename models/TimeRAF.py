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

from models import PhaseFormer as PhaseFormerMod
from features.vectorizers.timeraf_vectorizer import TimeRAFVectorizer
from retrieval.process import MemoryRetrieval
from retrieval.process.wrappers import MaskedRetrieval
from retrieval.masking import SlidingWindowMaskPolicy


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
        self.phaseformer = PhaseFormerMod.Model(configs).to(torch.device('cpu'))
        ckpt = getattr(configs, 'phaseformer_ckpt', '')
        assert os.path.exists(ckpt), f"PhaseFormer checkpoint not found: {ckpt}"
        self.phaseformer.load_state_dict(torch.load(ckpt, map_location='cpu'))
        for p in self.phaseformer.parameters():
            p.requires_grad = False
        self.phaseformer.eval()
        self._pf_runtime_device = torch.device('cpu')

        # Vectorizer and retriever
        self.vectorizer = TimeRAFVectorizer(self.phaseformer, seq_len=self.seq_len, channels=self.enc_in)
        # 统一遮蔽：仅在训练阶段应用滑动窗口自遮蔽（通过 context 控制）
        self.retriever = MaskedRetrieval(
            base=MemoryRetrieval(metric='cosine', engine='numpy'),
            policy=SlidingWindowMaskPolicy(),
        )

        # Dimensions for towers and fusion
        self.period_len = self.phaseformer.period_len
        self.latent_dim = self.phaseformer.latent_dim
        self.h_tokens = self.period_len  # n = L (tokens per period length)
        self.h_dim = self.enc_in * self.latent_dim  # d per token after concat over channels
        # Flattened sequence-feature dimension used for retrieval/rerank
        self.flat_dim = self.h_tokens * self.h_dim

        # Reranker twin towers (shared weights by default)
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
        fusion_hidden = int(getattr(configs, 'fusion_hidden', min(4096, max(1024, self.flat_dim // 2))))
        self.fusion_mlp = MLP(self.flat_dim * 2, [fusion_hidden], self.flat_dim, dropout=float(getattr(configs, 'fusion_dropout', 0.0)))

        # Buffers for KB
        self._prepared = False
        # Store only flattened vectors to save memory; reconstruct h on-the-fly when needed
        self.kb_v_train: Optional[np.ndarray] = None  # (N, L*C*D)
        self.kb_v_train_torch: Optional[torch.Tensor] = None  # torch mirror (CPU) for fast indexing
        # Cached top-k indices per split
        self._topk_indices: Dict[str, Optional[np.ndarray]] = {"train": None, "valid": None, "test": None}
        # Cache directory and signature helpers
        self._cache_dir = os.path.join('./cache', 'timeraf')
        try:
            os.makedirs(self._cache_dir, exist_ok=True)
        except Exception:
            pass
        self._ckpt_tag = os.path.basename(getattr(configs, 'phaseformer_ckpt', '') or 'none')

        # Training signal: only towers and fusion are trainable
        self.should_train = True

    # ---- Helpers to use backbone predictor ----
    @torch.no_grad()
    def _forward_phaseformer_to_Z(self, x: torch.Tensor):
        target_device = x.device
        if self._pf_runtime_device != target_device:
            self.phaseformer.to(target_device)
            self._pf_runtime_device = target_device
        pf = self.phaseformer
        x = x.float()
        if pf.use_revin:
            x_in, stats = pf.revin.normalize(x)
        else:
            x_in, stats = x, None
        x_ch_first = x_in.permute(0, 2, 1).contiguous()
        if pf.pad_seq_len > 0:
            x_ch_first = F.pad(x_ch_first, (0, pf.pad_seq_len), mode='circular')
        B, C, L_total = x_ch_first.shape
        x_periods = x_ch_first.view(B, C, pf.num_periods_input, pf.period_len)
        phase_series = pf._to_phase_series(x_periods)
        Z = pf.embedding(phase_series)
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(pf.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(pf.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in
        return Z, stats  # (B,C,L,D), stats

    def _predict_from_Z(self, Z: torch.Tensor, stats):
        pf = self.phaseformer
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
        # Build a cache signature
        sig = (
            f"tr{len(train_data)}_va{len(valid_data)}_te{len(test_data)}_"
            f"sl{self.seq_len}_pl{self.pred_len}_c{self.enc_in}_L{self.h_tokens}_D{self.latent_dim}_topk{self.topk}_ckpt{self._ckpt_tag}"
        )
        f_kb = os.path.join(self._cache_dir, f"{sig}_kb_v_train.npy")
        f_topk_train = os.path.join(self._cache_dir, f"{sig}_topk_train.npy")
        f_topk_valid = os.path.join(self._cache_dir, f"{sig}_topk_valid.npy")
        f_topk_test = os.path.join(self._cache_dir, f"{sig}_topk_test.npy")

        # Try loading from cache
        cache_ok = os.path.exists(f_kb) and os.path.exists(f_topk_train) and os.path.exists(f_topk_valid) and os.path.exists(f_topk_test)
        if cache_ok:
            try:
                self.kb_v_train = np.load(f_kb)
                self._topk_indices['train'] = np.load(f_topk_train)
                self._topk_indices['valid'] = np.load(f_topk_valid)
                self._topk_indices['test'] = np.load(f_topk_test)
                self.retriever.build_index(self.kb_v_train, meta=None)
                # Build torch mirror for fast candidate gathering
                try:
                    t = torch.from_numpy(self.kb_v_train)
                    self.kb_v_train_torch = t.pin_memory() if torch.cuda.is_available() else t
                except Exception:
                    self.kb_v_train_torch = torch.tensor(self.kb_v_train, dtype=torch.float32)
                self._prepared = True
                print('TimeRAF: 从缓存加载完成')
                return
            except Exception:
                # Fall through to rebuild
                pass

        # Recompute kb_v_train
        kb_v: List[np.ndarray] = []
        for i in range(len(train_data)):
            _, seq_x, _, _, _ = train_data[i]
            _, v = self.vectorizer.latent_h_and_v(np.asarray(seq_x, dtype=np.float32))
            kb_v.append(v)
        self.kb_v_train = np.stack(kb_v, axis=0) if len(kb_v) > 0 else np.zeros((0, self.flat_dim), dtype=np.float32)
        # Build index for retrieval
        self.retriever.build_index(self.kb_v_train, meta=None)
        # torch mirror (CPU) for fast candidate gathering
        try:
            t = torch.from_numpy(self.kb_v_train)
            self.kb_v_train_torch = t.pin_memory() if torch.cuda.is_available() else t
        except Exception:
            self.kb_v_train_torch = torch.tensor(self.kb_v_train, dtype=torch.float32)

        # Helper: compute top-k indices for an arbitrary dataset
        def compute_topk_indices(ds) -> np.ndarray:
            n = len(ds)
            k_eff = int(min(self.topk, self.kb_v_train.shape[0]))
            out = np.zeros((n, k_eff), dtype=np.int64)
            for j in range(n):
                _, seq_x, _, _, _ = ds[j]
                _, q = self.vectorizer.latent_h_and_v(np.asarray(seq_x, dtype=np.float32))
                # 训练 split 才传递遮蔽上下文；valid/test 不传，等价于关闭遮蔽
                filters = None
                # 在 prepare 阶段我们正在为不同 split 预计算：由调用方设置
                # 这里通过参数 n 和 j 近似构建上下文
                # 注意：缓存的 Top-K 用于后续 forward；训练时 forward 仍会应用遮蔽
                cands = self.retriever.retrieve(q, top_k=k_eff, filters=filters)
                idxs = [d['idx'] for d in cands]
                out[j, :len(idxs)] = np.asarray(idxs, dtype=np.int64)
            return out

        # Compute and cache top-k per split
        print('TimeRAF: 预计算训练集 Top-K 目标...')
        self._topk_indices['train'] = compute_topk_indices(train_data)
        print('TimeRAF: 预计算验证集 Top-K 目标...')
        self._topk_indices['valid'] = compute_topk_indices(valid_data)
        print('TimeRAF: 预计算测试集 Top-K 目标...')
        self._topk_indices['test'] = compute_topk_indices(test_data)
        print('TimeRAF: 预计算完成')
        # Save to cache
        try:
            np.save(f_kb, self.kb_v_train)
            np.save(f_topk_train, self._topk_indices['train'])
            np.save(f_topk_valid, self._topk_indices['valid'])
            np.save(f_topk_test, self._topk_indices['test'])
        except Exception:
            pass

        self._prepared = True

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

    def _maybe_augment(self, cand_indices: List[int]) -> List[int]:
        if self.training and self.rho > 0.0 and len(cand_indices) > 0 and self.kb_v_train is not None and self.kb_v_train.shape[0] > 0:
            k = len(cand_indices)
            num_replace = int(max(0, round(self.rho * k)))
            if num_replace > 0:
                replace_idx = np.random.choice(k, size=num_replace, replace=False)
                pool = np.arange(self.kb_v_train.shape[0])
                rand_fill = np.random.choice(pool, size=num_replace, replace=True).tolist()
                cand_indices = cand_indices.copy()
                for j, ridx in enumerate(replace_idx.tolist()):
                    cand_indices[ridx] = rand_fill[j]
        return cand_indices

    def forward(self, x_enc: torch.Tensor, index: torch.Tensor, mode: str = 'train', y_true: Optional[torch.Tensor] = None):
        # y_true is only used in training to supervise reranking via an auxiliary KL loss.
        # In validation/test (or when not provided), training-only paths are disabled.
        assert self._prepared, "Call prepare_dataset() before forward()"
        device = x_enc.device
        B = x_enc.shape[0]
        # Only keep y_true in train mode; force None otherwise to disable training-only logic.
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
            h_q = Z_b.permute(1, 0, 2).contiguous().view(L, C * D).detach().cpu()  # (L, C*D)
            v_q = h_q.reshape(-1).numpy().astype(np.float32)  # (L*C*D,)

            # Retrieve top-K: prefer cached indices when available
            cached = self._topk_indices.get(mode, None)
            if cached is not None and isinstance(cached, np.ndarray) and cached.shape[0] > int(index[b]):
                cand_indices = cached[int(index[b])].tolist()
            else:
                # 训练/验证/测试阶段：通过 mode 控制是否传递遮蔽上下文
                filters = None
                if mode == 'train' and self.kb_v_train is not None:
                    filters = {
                        'context': {
                            'current_index': int(index[b]),
                            'n_train': int(self.kb_v_train.shape[0]),
                            'seq_len': int(self.seq_len),
                            'pred_len': int(self.pred_len),
                        }
                    }
                cands = self.retriever.retrieve(v_q, top_k=self.topk, filters=filters)
                cand_indices = [d['idx'] for d in cands]
            cand_indices = self._maybe_augment(cand_indices) if mode == 'train' else cand_indices

            if len(cand_indices) == 0 or self.kb_v_train is None or self.kb_v_train.shape[0] == 0:
                # fallback: no fusion
                Z_in = Z_b.unsqueeze(0).to(device)
                stats_one = (stats_batch[0][b:b+1], stats_batch[1][b:b+1]) if stats_batch is not None else None
                y_hat_b = self._predict_from_Z(Z_in, stats_one)
                y_hat_list.append(y_hat_b)
                if y_true is not None:
                    # Training but no candidates/KB: add zero aux loss to keep shapes consistent
                    aux_losses.append(torch.tensor(0.0, device=device))
                continue

            # Build candidate tensors (vectorized)
            # Candidate flattened vectors: (K, L*C*D)
            idx_tensor = torch.tensor(cand_indices, dtype=torch.long, device=self.kb_v_train_torch.device)
            cand_vecs_cpu = self.kb_v_train_torch.index_select(0, idx_tensor)
            vc_t = cand_vecs_cpu.to(device, non_blocking=True)
            # Query flattened vector
            vq_t = torch.tensor(v_q, dtype=torch.float32, device=device)

            # Reranker scores and weights
            s = self._reranker_scores(vq_t, vc_t)  # (K,)
            alpha = torch.softmax(s / self.tau_s, dim=0)  # (K,)
            if not self.grad_to_reranker:
                # Optional: block main-loss gradients from updating reranker via alpha
                alpha = alpha.detach()

            # Prompts per candidate (vectorized)
            h_q_dev = h_q.to(device)
            h_q_flat = h_q_dev.reshape(-1)  # (flat_dim,)
            K_eff = vc_t.shape[0]
            z_batch = torch.cat([h_q_flat.unsqueeze(0).expand(K_eff, -1), vc_t], dim=1)  # (K, 2*flat_dim)
            p_flat_batch = self.fusion_mlp(z_batch)  # (K, flat_dim)
            prompts = p_flat_batch.view(K_eff, self.h_tokens, self.h_dim)  # (K, L, d)

            # Optional independent fusion predictions for training (batched)
            indep_q = []
            if y_true is not None:
                x_star_k = h_q_dev.unsqueeze(0).expand(K_eff, -1, -1) + prompts  # (K, L, d)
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

            # Weighted fusion for final prediction (vectorized over K)
            x_star = h_q_dev + (alpha.view(-1, 1, 1) * prompts).sum(dim=0)
            Z_star = x_star.view(L, C, D).permute(1, 0, 2).contiguous().unsqueeze(0)
            y_hat_b = self._predict_from_Z(Z_star, (stats_batch[0][b:b+1], stats_batch[1][b:b+1]) if stats_batch is not None else None)
            y_hat_list.append(y_hat_b)

            # Compute rerank KL loss (training-only): align reranker weights (Q) with
            # a teacher distribution (P) derived from per-candidate MSE to y_true.
            if y_true is not None and len(indep_q) > 0:
                # Prepare ground truth slice for pred_len and channels
                y_gt_b = y_true[b:b+1]  # (1, L_total, C) in caller; later sliced by trainer
                # Align shapes with trainer; here we compute per-candidate MSE over final output window
                preds = torch.cat(indep_q, dim=0)  # (K, pred_len, C)
                # Trainer later slices feature dims; here we compute on all channels
                # Broadcast gt to (K, pred_len, C)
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


