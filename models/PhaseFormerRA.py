"""
PhaseFormerRA: Retrieval-augmented model using PhaseFormer latents for retrieval and fusion.

Pipeline:
- Vectorizer: use trained PhaseFormer to produce latent Z (C,L,D) before predictor; flatten to (C*L*D).
- Retrieval: MSE over flattened Z; Top-K with uniform weights.
- Fusion: average current Z and Top-K Z mean, then feed to PhaseFormer predictor to produce outputs.
  De-normalize using current sample stats (RevIN) only.
"""

import os
import torch
import torch.nn as nn
import numpy as np

from models import PhaseFormer as PhaseFormerMod
from features.vectorizers import PhaseFormerVectorizer
from retrieval.process import FaissRetrieval, MaskedRetrieval
from retrieval.masking import SlidingWindowMaskPolicy


class Model(nn.Module):
    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.topm = getattr(configs, 'topk', getattr(configs, 'topm', 20))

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

        # Vectorizer + retriever（默认使用大规模后端：FAISS IVF-Flat + On-Disk 倒排）
        self.vectorizer = PhaseFormerVectorizer(self.phaseformer, seq_len=self.seq_len, channels=self.channels)
        self.retriever = MaskedRetrieval(
            base=FaissRetrieval(params={
                'index': 'ivf_flat',
                'nlist': int(getattr(configs, 'faiss_nlist', 4096)),
                'nprobe': int(getattr(configs, 'faiss_nprobe', 16)),
                'ondisk': True,
                'ondisk_path': './cache/faiss_invlists_pfra.dat',
            }),
            policy=SlidingWindowMaskPolicy(),
        )

        # Cache top-k latent means per split: (N,C,L,D)
        self.retrieval_latent_mean = {}
        # Caching flags/state to avoid repeated prepare
        self._prepared = False
        self._train_latents = None  # list[Tensor(C,L,D)] on CPU
        self._index_vecs = None     # np.ndarray (N, C*L*D)
        # On-disk cache directory
        self._cache_dir = os.path.join('./cache', 'phaseformer_ra')

        # Training intent flag: if no parameters require grad, signal skip training
        self.should_train = any(p.requires_grad for p in self.parameters())

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        # On-disk cache: signature and file paths
        os.makedirs(self._cache_dir, exist_ok=True)
        # Use provided ckpt path name if available from config-loaded attribute
        sig = f"train{len(train_data)}_val{len(valid_data)}_test{len(test_data)}_sl{self.seq_len}_pl{self.pred_len}_c{self.channels}_topk{self.topm}"
        f_train = os.path.join(self._cache_dir, f"{sig}_train_mean.pt")
        f_valid = os.path.join(self._cache_dir, f"{sig}_valid_mean.pt")
        f_test = os.path.join(self._cache_dir, f"{sig}_test_mean.pt")

        if os.path.exists(f_train) and os.path.exists(f_valid) and os.path.exists(f_test):
            # Load cached means
            print(f"Loading cached means from {f_train}")
            print(f"Loading cached means from {f_valid}")
            print(f"Loading cached means from {f_test}")
            self.retrieval_latent_mean['train'] = torch.load(f_train, map_location='cpu')
            self.retrieval_latent_mean['valid'] = torch.load(f_valid, map_location='cpu')
            self.retrieval_latent_mean['test'] = torch.load(f_test, map_location='cpu')
            self._prepared = True
            return

        # 1) Build index over train latents
        train_latents = []  # list of (C,L,D)
        from tqdm import tqdm
        for i in tqdm(range(len(train_data)), desc="Building train latents"):
            _, seq_x, _, _, _ = train_data[i]
            Z = self.vectorizer.latent_one(np.asarray(seq_x, dtype=np.float32))
            train_latents.append(Z)

        # index vectors
        index_vecs = np.stack([z.reshape(-1).numpy().astype(np.float32) for z in train_latents], axis=0)
        print(f"Start building index, Index vectors shape: {index_vecs.shape}")
        self.retriever.build_index(index_vecs, meta=None)

        # 2) For each split, precompute mean of Top-K latents
        def precompute_mean(ds):
            out = []
            for i in range(len(ds)):
                _, seq_x, _, _, _ = ds[i]
                z_q = self.vectorizer.latent_one(np.asarray(seq_x, dtype=np.float32))  # (C,L,D)
                q_vec = z_q.reshape(-1).numpy().astype(np.float32)
                # 预计算阶段不启用遮蔽（便于稳定 cache）；训练时 forward 可再次遮蔽
                cands = self.retriever.retrieve(q_vec, top_k=self.topm, filters=None)
                if len(cands) == 0:
                    out.append(torch.zeros_like(z_q))
                    continue
                idxs = [d['idx'] for d in cands]
                z_stack = torch.stack([train_latents[j] for j in idxs], dim=0)  # (K,C,L,D)
                z_mean = z_stack.mean(dim=0)  # (C,L,D)
                out.append(z_mean)
            return torch.stack(out, dim=0)  # (N,C,L,D)

        print('PhaseFormerRA: 预计算训练集 Top-K latent 均值...')
        train_mean = precompute_mean(train_data)
        print('PhaseFormerRA: 预计算验证集 Top-K latent 均值...')
        valid_mean = precompute_mean(valid_data)
        print('PhaseFormerRA: 预计算测试集 Top-K latent 均值...')
        test_mean = precompute_mean(test_data)

        self.retrieval_latent_mean['train'] = train_mean
        self.retrieval_latent_mean['valid'] = valid_mean
        self.retrieval_latent_mean['test'] = test_mean

        # Save on-disk cache (CPU tensors)
        torch.save(train_mean.cpu(), f_train)
        torch.save(valid_mean.cpu(), f_valid)
        torch.save(test_mean.cpu(), f_test)

        # Save cache state (in-memory)
        self._train_latents = train_latents
        self._index_vecs = index_vecs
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
        # Compute current latent and fuse with precomputed mean latent
        Z_x, stats = self._forward_phaseformer_to_Z(x)
        mean_latent = self.retrieval_latent_mean[mode][index].to(Z_x.device)  # (B,C,L,D)
        Z_fused = 0.5 * (Z_x + mean_latent)
        y_hat = self._predict_from_Z(Z_fused, stats)
        return y_hat

    def forecast(self, x_enc, index, mode):
        return self.encoder(x_enc, index, mode)

    def forward(self, x_enc, index, mode='train'):
        assert self.task_name in ['long_term_forecast', 'short_term_forecast']
        return self.forecast(x_enc, index, mode)


