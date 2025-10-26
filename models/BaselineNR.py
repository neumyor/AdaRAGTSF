"""
BaselineNR: Normalize-for-retrieval Baseline

- Retrieval stage: standardize each window (per-window; configurable per-channel vs overall),
  then vectorize and perform MSE retrieval on normalized vectors.
- Targets: retrieved Top-K refer to original (unnormalized) target sequences.
- Encoder/Decoder: residual MLP identical to Baseline; latent-mean fusion.
"""

import torch
import torch.nn as nn
import numpy as np

from features.vectorizers import NormalizedRawVectorizer
from retrieval.process import MemoryRetrieval, MaskedRetrieval
from retrieval.masking import SlidingWindowMaskPolicy


class _ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = x + self.proj(residual)
        x = self.norm(x)
        return x


class Model(nn.Module):
    def __init__(self, configs, individual: bool = False):
        super(Model, self).__init__()

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.seq_len if self.task_name in ['classification', 'anomaly_detection', 'imputation'] else configs.pred_len
        self.channels = configs.enc_in
        self.topm = getattr(configs, 'topk', getattr(configs, 'topm', 20))

        # normalization options
        self.norm_eps = getattr(configs, 'norm_eps', 1e-6)
        self.norm_per_channel = getattr(configs, 'norm_per_channel', True)

        # latent dims
        self.latent_dim = getattr(configs, 'd_model', 256)
        self.hidden_dim = max(self.latent_dim * 2, 128)
        self.encoder_in_dim = self.pred_len * self.channels
        self.decoder_out_dim = self.pred_len * self.channels

        self.encoder_mlp = _ResidualMLP(self.encoder_in_dim, self.hidden_dim, self.latent_dim)
        self.decoder_mlp = _ResidualMLP(self.latent_dim, self.hidden_dim, self.decoder_out_dim)

        # components
        self.vectorizer = NormalizedRawVectorizer(
            seq_len=self.seq_len,
            channels=self.channels,
            per_channel=self.norm_per_channel,
            eps=self.norm_eps,
        )
        self.retriever = MaskedRetrieval(
            base=MemoryRetrieval(metric='l2', engine='numpy'),
            policy=SlidingWindowMaskPolicy(),
        )

        # cached topk targets per split (N,K,P,C)
        self.retrieval_topk_targets = {}

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        tr_x_list = []
        tr_y_list = []
        for i in range(len(train_data)):
            _, seq_x, seq_y, _, _ = train_data[i]
            tr_x_list.append(np.asarray(seq_x, dtype=np.float32))
            tr_y_list.append(np.asarray(seq_y[-self.pred_len:], dtype=np.float32))

        train_x_np = tr_x_list
        train_y = torch.tensor(np.stack(tr_y_list, axis=0), dtype=torch.float32).cpu()  # (N,P,C)

        # build index over normalized vectors
        self.vectorizer.fit(train_x_np)
        index_vecs = self.vectorizer.encode(train_x_np)  # (N,D)
        self.retriever.build_index(index_vecs, meta=None)

        def topk_targets(query_x_np: np.ndarray, topk: int, split: str, i: int):
            q = self.vectorizer.encode_one(query_x_np)
            filters = None
            if split == 'train':
                filters = {
                    'context': {
                        'current_index': int(i),
                        'n_train': int(len(train_data)),
                        'seq_len': int(self.seq_len),
                        'pred_len': int(self.pred_len),
                    }
                }
            cands = self.retriever.retrieve(q, top_k=topk, filters=filters)
            if len(cands) == 0:
                return torch.zeros((0, self.pred_len, self.channels), dtype=torch.float32)
            idxs = [d["idx"] for d in cands]
            return train_y[idxs]  # (K,P,C) original targets

        def precompute_topk(ds, split: str):
            out = []
            for i in range(len(ds)):
                _, seq_x, _, _, _ = ds[i]
                qx_np = np.asarray(seq_x, dtype=np.float32)
                out.append(topk_targets(qx_np, self.topm, split, i))
            return torch.stack(out, dim=0)  # (N,K,P,C)

        print('BaselineNR: 预计算训练集 Top-K 目标...')
        train_topk = precompute_topk(train_data, 'train')
        print('BaselineNR: 预计算验证集 Top-K 目标...')
        valid_topk = precompute_topk(valid_data, 'valid')
        print('BaselineNR: 预计算测试集 Top-K 目标...')
        test_topk = precompute_topk(test_data, 'test')

        self.retrieval_topk_targets['train'] = train_topk
        self.retrieval_topk_targets['valid'] = valid_topk
        self.retrieval_topk_targets['test'] = test_topk

    def _encode_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.encoder_mlp(flat)

    def _decode_to_seq(self, latent: torch.Tensor) -> torch.Tensor:
        out_flat = self.decoder_mlp(latent)
        return out_flat.view(-1, self.pred_len, self.channels)

    def encoder(self, x: torch.Tensor, index: torch.Tensor, mode: str) -> torch.Tensor:
        target_device = x.device
        index = index.to(target_device)

        x_tail = x[:, -self.pred_len:, :]
        enc_x = self._encode_flat(x_tail.reshape(x_tail.shape[0], -1))

        topk_targets = self.retrieval_topk_targets[mode][index].to(target_device)  # (B,K,P,C)
        B, K, P, C = topk_targets.shape
        enc_topk = self._encode_flat(topk_targets.view(B * K, P * C)).view(B, K, -1)
        enc_mean = enc_topk.mean(dim=1)

        latent = 0.5 * (enc_x + enc_mean)
        pred = self._decode_to_seq(latent)
        return pred

    def forecast(self, x_enc, index, mode):
        return self.encoder(x_enc, index, mode)

    def imputation(self, x_enc, index, mode):
        return self.encoder(x_enc, index, mode)

    def anomaly_detection(self, x_enc, index, mode):
        return self.encoder(x_enc, index, mode)

    def classification(self, x_enc, index, mode):
        enc_out = self.encoder(x_enc, index, mode)
        return enc_out.reshape(enc_out.shape[0], -1)

    def forward(self, x_enc, index, mode='train'):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast(x_enc, index, mode)
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            return self.imputation(x_enc, index, mode)
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc, index, mode)
        if self.task_name == 'classification':
            return self.classification(x_enc, index, mode)
        return None



