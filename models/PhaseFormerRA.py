"""
PhaseFormerRA: Retrieval-augmented model using PhaseFormer latents for retrieval and fusion.

This version aligns caching, retrieval configuration, and encoding logic with TimeRAF:
- Vectorizer: ignore, use self.forward_phaseformer_to_Z to get Z (C,L,D)
- Retrieval: configurable backend ('memory' | 'faiss') with optional FAISS metric ('l2' | 'ip')
- Caching: stores precomputed Top-K indices and raw vectors per split with a TimeRAF-style signature
- Fusion: reconstruct candidate latents from cached vectors; use Top-K mean latent for fusion
"""

import os
import torch
import torch.nn as nn
import numpy as np

from models import PhaseFormer as PhaseFormerMod
from models.TimeRAF import logger
from retrieval.process import FaissRetrieval, MemoryRetrieval


class Model(nn.Module):
    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        # unify top-k naming
        self.topk = int(getattr(configs, 'topk', getattr(configs, 'topm', 20)))

        # Load trained PhaseFormer as representation + predictor backbone
        # Build PhaseFormer and place initially on CPU; moved to GPU on use
        self.phaseformer = PhaseFormerMod.Model(configs).to(torch.device('cpu'))
        ckpt = getattr(configs, 'phaseformer_ckpt', '')
        assert os.path.exists(ckpt), f"PhaseFormer checkpoint not found: {ckpt}"
        self.phaseformer.load_state_dict(torch.load(ckpt, map_location='cpu'))

        # Optionally freeze PhaseFormer
        freeze_phaseformer = bool(getattr(configs, 'freeze_phaseformer', 1))
        if freeze_phaseformer:
            for p in self.phaseformer.parameters():
                p.requires_grad = False
        self.phaseformer.eval()
        self._pf_runtime_device = torch.device('cpu')

        # Retrieval backend & parameters (aligned with TimeRAF)
        self.retrieval_backend = str(getattr(configs, 'retrieval_backend', 'memory')).lower()  # 'memory' | 'faiss'
        self.faiss_index = str(getattr(configs, 'faiss_index', 'ivf_flat'))
        self.faiss_nlist = int(getattr(configs, 'faiss_nlist', 4096))
        self.faiss_nprobe = int(getattr(configs, 'faiss_nprobe', 16))
        self.faiss_pq_m = int(getattr(configs, 'faiss_pq_m', 64))
        self.faiss_pq_bits = int(getattr(configs, 'faiss_pq_bits', 8))
        self.faiss_metric = str(getattr(configs, 'faiss_metric', 'l2')).lower()
        if self.retrieval_backend == 'faiss':
            params = {
                'index': self.faiss_index,
                'nlist': self.faiss_nlist,
                'nprobe': self.faiss_nprobe,
                'pq_m': self.faiss_pq_m,
                'pq_bits': self.faiss_pq_bits,
                'ondisk': bool(getattr(configs, 'faiss_ondisk', True)),
                'ondisk_path': getattr(configs, 'faiss_ondisk_path', './cache/faiss_invlists_pfra.dat'),
            }
            base = FaissRetrieval(params=params)
            base.metric = 'ip' if self.faiss_metric == 'ip' else 'l2'
            self.retriever = base
        else:
            self.retriever = MemoryRetrieval(metric='cosine', engine='numpy')

        # PhaseFormer latent/token dimensions (per-variable)
        self.period_len = self.phaseformer.period_len
        self.latent_dim = self.phaseformer.latent_dim
        self.h_tokens = self.period_len  # L
        self.var_h_dim = self.latent_dim  # D
        self.var_flat_dim = self.h_tokens * self.var_h_dim  # L*D
        # Per-variable retrievers built in prepare_dataset
        self.retrievers = []

        # Retrieval cache per split (per-variable): {'vec_mean': (C,N,L*D) FloatTensor}
        self.retrieval_dict = {}
        # Caching flags/state to avoid repeated prepare
        self._prepared = False
        # On-disk cache directory and signature helpers
        self._cache_dir = os.path.join('./cache', 'phaseformer_ra')
        self._ckpt_tag = os.path.basename(getattr(configs, 'phaseformer_ckpt', '') or 'none')
        # Batched vectorization to cap memory usage
        self.encode_batch_size = int(getattr(configs, 'encode_batch_size', 256))

        # Training intent flag: if no parameters require grad, signal skip training
        self.should_train = any(p.requires_grad for p in self.parameters())

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        # Cache signature and file paths (per-variable retrieval, TimeRAF-style)
        os.makedirs(self._cache_dir, exist_ok=True)
        sig = (
            f"tr{len(train_data)}_va{len(valid_data)}_te{len(test_data)}_"
            f"sl{self.seq_len}_pl{self.pred_len}_c{self.channels}_"
            f"topk{self.topk}_backend{getattr(self, 'retrieval_backend', 'memory')}_"
            f"metric{getattr(self, 'faiss_metric', 'l2')}_pf{self._ckpt_tag}_pervar1"
        )
        f_train = os.path.join(self._cache_dir, f"{sig}_train.pt")
        f_valid = os.path.join(self._cache_dir, f"{sig}_valid.pt")
        f_test  = os.path.join(self._cache_dir, f"{sig}_test.pt")

        # Try to load cached per-variable mean vectors
        if os.path.exists(f_train) and os.path.exists(f_valid) and os.path.exists(f_test):
            try:
                obj_tr = torch.load(f_train, map_location='cpu')
                obj_va = torch.load(f_valid, map_location='cpu')
                obj_te = torch.load(f_test,  map_location='cpu')

                def _normalize_loaded(x):
                    vm = x.get('vec_mean', None)
                    return {'vec_mean': (vm.cpu() if isinstance(vm, torch.Tensor) else None)}

                self.retrieval_dict['train'] = _normalize_loaded(obj_tr)
                self.retrieval_dict['valid'] = _normalize_loaded(obj_va)
                self.retrieval_dict['test']  = _normalize_loaded(obj_te)

                self._prepared = True
                return
            except Exception:
                pass

        # 1) Encode train corpus per variable and build per-variable retrieval indices
        from tqdm import tqdm
        Ntr = len(train_data)
        if Ntr == 0:
            raise ValueError("No training data provided")
        C = int(self.channels)
        bs = max(1, int(self.encode_batch_size))

        # Build a corpus with one sample per day (consecutive samples spaced by 1 day)
        def timefeature_to_tuple(x):
            return tuple(np.asarray(x).tolist())
        def extract_day_key(mark_row):
            t = timefeature_to_tuple(mark_row)
            # Use up to first 3 fields as day key when available
            return t[:3] if len(t) >= 3 else t

        corpus_indices = []
        corpus_day_keys = []
        last_day_key = None
        for i in range(Ntr):
            _, _, _, seq_x_mark_i, _ = train_data[i]
            cur_key = extract_day_key(seq_x_mark_i[0])
            if cur_key != last_day_key:
                corpus_indices.append(i)
                corpus_day_keys.append(cur_key)
                last_day_key = cur_key

        Nc = len(corpus_indices)
        if Nc == 0:
            raise ValueError("PhaseFormerRA: empty daily-spaced corpus constructed from train_data")

        V_tr_list = [np.zeros((Nc, self.var_flat_dim), dtype=np.float32) for _ in range(C)]
        for s in tqdm(range(0, Nc, bs), desc="PhaseFormerRA: 编码训练集(按变量, 每日采样)"):
            e = min(Nc, s + bs)
            idx_batch = corpus_indices[s:e]
            xs = []
            for i in idx_batch:
                _, seq_x, _, _, _ = train_data[i]
                xs.append(np.asarray(seq_x))
            batch_np = np.stack(xs, axis=0)
            with torch.no_grad():
                x_t = torch.tensor(batch_np, dtype=torch.float32, device=torch.device('cpu'))
                Z_b, _ = self._forward_phaseformer_to_Z(x_t)
                Z_b = Z_b.cpu()  # (b,C,L,D)
            bsz = Z_b.shape[0]
            L = Z_b.shape[2]
            D = Z_b.shape[3]
            for bi in range(bsz):
                gi = s + bi
                for c in range(C):
                    z_cl = Z_b[bi, c]  # (L,D)
                    V_tr_list[c][gi, :] = z_cl.contiguous().view(L * D).numpy().astype(np.float32)
        logger.info(f"PhaseFormerRA: 构建训练集向量库完成（按变量，每日采样），C={C}, N={Nc}, 维度={self.var_flat_dim}")
        # Persist per-corpus index day keys for later per-day de-dup in retrieval
        self._train_corpus_day_keys = corpus_day_keys

        # Build per-variable retrieval indices (with optional IP normalization)
        self.retrievers = []
        for c in tqdm(range(C), desc="PhaseFormerRA: 构建训练集向量库(按变量)"):
            V_tr_c = V_tr_list[c]
            if self.retrieval_backend == 'faiss' and getattr(self, 'faiss_metric', 'l2') == 'ip':
                norms = np.linalg.norm(V_tr_c, axis=1, keepdims=True) + 1e-12
                V_tr_use_c = V_tr_c / norms
            else:
                V_tr_use_c = V_tr_c

            if self.retrieval_backend == 'faiss':
                base = FaissRetrieval(params={
                    'index': self.faiss_index,
                    'nlist': self.faiss_nlist,
                    'nprobe': self.faiss_nprobe,
                    'pq_m': self.faiss_pq_m,
                    'pq_bits': self.faiss_pq_bits,
                })
                base.metric = 'ip' if self.faiss_metric == 'ip' else 'l2'
                retr = base
            else:
                retr = MemoryRetrieval(metric='cosine', engine='numpy')
            retr.build_index(V_tr_use_c, meta=None)
            self.retrievers.append(retr)

        # Precompute train-corpus time windows for exclusion filtering (based on daily-spaced corpus)
        self._train_corpus_time_pairs = []
        for idx in corpus_indices:
            _, _, _, seq_x_mark_i, seq_y_mark_i = train_data[idx]
            earliest_time_i = timefeature_to_tuple(seq_x_mark_i[0])
            latest_time_i = timefeature_to_tuple(seq_y_mark_i[-1])
            self._train_corpus_time_pairs.append((earliest_time_i, latest_time_i))

        # 2) Precompute Top-K per split and per variable: store only mean vector per variable
        def _precompute_mean_vecs(ds, split: str):
            N = len(ds)
            C_local = int(self.channels)
            if N == 0:
                vm = torch.zeros((C_local, 0, self.var_flat_dim), dtype=torch.float32)
                return {'vec_mean': vm}

            VM = np.zeros((C_local, N, self.var_flat_dim), dtype=np.float32)
            for i in tqdm(range(N), desc=f"PhaseFormerRA: 预计算{split}检索(按变量)"):
                _, seq_x, _, seq_x_mark_q, seq_y_mark_q = ds[i]
                x_np = np.asarray(seq_x)[None, ...]
                with torch.no_grad():
                    x_t = torch.tensor(x_np, dtype=torch.float32, device=torch.device('cpu'))
                    Z_i, _ = self._forward_phaseformer_to_Z(x_t)
                    Z_i = Z_i.squeeze(0).cpu()  # (C,L,D)
                L = Z_i.shape[1]
                D = Z_i.shape[2]

                # Build time-based exclusion list against train corpus (daily-spaced corpus)
                earliest_q = timefeature_to_tuple(seq_x_mark_q[0])
                latest_q = timefeature_to_tuple(seq_y_mark_q[-1])
                ex_list = [j for j, (s_j, e_j) in enumerate(self._train_corpus_time_pairs) if (s_j < latest_q) and (e_j > earliest_q)]

                for c in range(C_local):
                    z_cl = Z_i[c]  # (L,D)
                    q = z_cl.contiguous().view(L * D).numpy().astype(np.float32)
                    if self.retrieval_backend == 'faiss' and getattr(self, 'faiss_metric', 'l2') == 'ip':
                        norm = np.linalg.norm(q) + 1e-12
                        q = q / norm

                    filters = None
                    if split == 'train' or ex_list:
                        # current_index is not meaningful vs daily corpus; rely on exclude_indices
                        filters = {'context': {'n_train': int(N), 'seq_len': int(self.seq_len), 'pred_len': int(self.pred_len)}}
                        if ex_list:
                            filters['exclude_indices'] = ex_list

                    cands = self.retrievers[c].retrieve(q, top_k=max(self.topk * 3, self.topk), filters=filters)
                    # Per-day de-duplication among candidates
                    seen_day = set()
                    kept_vecs = []
                    for d in cands:
                        idx_val = int(d.get('idx', -1))
                        if idx_val < 0 or idx_val >= len(self._train_corpus_day_keys):
                            continue
                        day_key = self._train_corpus_day_keys[idx_val]
                        if day_key in seen_day:
                            continue
                        raw = d.get('raw', None)
                        if isinstance(raw, (list, np.ndarray)):
                            kept_vecs.append(np.asarray(raw, dtype=np.float32))
                            seen_day.add(day_key)
                        if len(kept_vecs) >= self.topk:
                            break
                    if len(kept_vecs) == 0:
                        VM[c, i, :] = np.zeros((self.var_flat_dim,), dtype=np.float32)
                    else:
                        VM[c, i, :] = np.asarray(kept_vecs, dtype=np.float32).mean(axis=0)

            return {'vec_mean': torch.as_tensor(VM, dtype=torch.float32)}

        self.retrieval_dict['train'] = _precompute_mean_vecs(train_data, 'train')
        self.retrieval_dict['valid'] = _precompute_mean_vecs(valid_data, 'valid')
        self.retrieval_dict['test']  = _precompute_mean_vecs(test_data,  'test')

        # Save cache
        torch.save(self.retrieval_dict['train'], f_train)
        torch.save(self.retrieval_dict['valid'], f_valid)
        torch.save(self.retrieval_dict['test'],  f_test)

        self._prepared = True

    @torch.no_grad()
    def _forward_phaseformer_to_Z(self, x: torch.Tensor):
        # Ensure PhaseFormer runs on the same device as input x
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
            x_ch_first = torch.nn.functional.pad(x_ch_first, (0, pf.pad_seq_len), mode='circular')
        B, C, L_total = x_ch_first.shape
        x_periods = x_ch_first.view(B, C, pf.num_periods_input, pf.period_len)
        phase_series = pf._to_phase_series(x_periods)
        Z = pf.embedding(phase_series)
        phase_series_cur = phase_series
        for layer_index, unit in enumerate(pf.routing_layers):
            Z, y_phase_steps_p_in = unit(phase_series_cur, Z)
            if layer_index < len(pf.routing_layers) - 1:
                phase_series_cur = y_phase_steps_p_in
        return Z, stats

    def _predict_from_Z(self, Z: torch.Tensor, stats):
        # Predictor runs on the same device as Z/PhaseFormer
        pf = self.phaseformer
        y_phase_steps = pf.predictor(Z)  # (B,C,L,P_out)
        y_periods = pf._from_phase_steps_to_periods(y_phase_steps)  # (B,C,P_out,L)
        B, C, P_out, L = y_periods.shape
        y_full = y_periods.reshape(B, C, -1)[..., : self.pred_len]
        y_hat = y_full.permute(0, 2, 1)
        if pf.use_revin and stats is not None:
            y_hat = pf.revin.denormalize(y_hat, stats)
        return y_hat

    def encoder(self, x: torch.Tensor, index: torch.Tensor, mode: str) -> torch.Tensor:
        # Compute current latent and fuse with per-variable mean latent from cache
        Z_x, stats = self._forward_phaseformer_to_Z(x)
        B = Z_x.shape[0]
        C = self.channels
        L = self.period_len
        D = self.latent_dim

        rd_split = self.retrieval_dict.get(mode, None)
        vm_cpu = rd_split.get('vec_mean', None)

        mean_list = []
        for b in range(B):
            idx_b = int(index[b])
            z_mean_vars = []
            for c in range(C):
                v = vm_cpu[c, idx_b, :]  # (L*D)
                if not isinstance(v, torch.Tensor) or v.numel() == 0:
                    z_mean_vars.append(torch.zeros((L, D), device=Z_x.device))
                else:
                    v_t = v.to(Z_x.device, dtype=torch.float32, non_blocking=True)
                    z_c = v_t.view(L, D)
                    z_mean_vars.append(z_c)
            z_mean = torch.stack(z_mean_vars, dim=0)  # (C,L,D)
            mean_list.append(z_mean)

        mean_latent = torch.stack(mean_list, dim=0)  # (B,C,L,D)
        Z_fused = 0.5 * (Z_x + mean_latent)
        y_hat = self._predict_from_Z(Z_fused, stats)
        return y_hat

    def forecast(self, x_enc, index, mode):
        return self.encoder(x_enc, index, mode)

    def forward(self, x_enc, index, mode='train'):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast']
        return self.forecast(x_enc, index, mode)


