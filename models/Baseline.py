"""
最基础的Baseline模型（编码器-解码器 + MSE检索）：

- 检索：对输入窗口与训练窗口按 MSE 距离检索 Top-K 对应的目标窗口 (P,C)
- 编码：将当前输入序列的最近 P 步 `x_tail` 与检索到的 Top-K 目标序列，
        使用同一个残差 MLP 编码为相同维度的潜在向量
- 融合：在潜在空间进行均值融合：latent = mean([enc(x_tail)] ∪ {enc(topk_j)})
- 解码：将融合后的 latent 通过残差 MLP 解码为最终预测序列 (P,C)

接口遵循 `models/RAFT.py`：
- prepare_dataset(train/valid/test) 预构建检索索引并缓存每个样本的 Top-K 目标序列
- forward(x_enc, index, mode) 返回 (B, P, C)
"""

import torch
import torch.nn as nn
import numpy as np
from features.vectorizers import RawVectorizer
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

        if self.task_name in ['classification', 'anomaly_detection', 'imputation']:
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len

        self.channels = configs.enc_in
        self.topm = getattr(configs, 'topk', getattr(configs, 'topm', 20))

        # 模型维度
        self.latent_dim = getattr(configs, 'd_model', 256)
        self.hidden_dim = max(self.latent_dim * 2, 128)

        # 统一的编码输入维度：对齐到预测长度 P（使用输入序列的最后 P 步）
        self.encoder_in_dim = self.pred_len * self.channels
        self.decoder_out_dim = self.pred_len * self.channels

        # 残差 MLP 编码器与解码器
        self.encoder_mlp = _ResidualMLP(self.encoder_in_dim, self.hidden_dim, self.latent_dim)
        self.decoder_mlp = _ResidualMLP(self.latent_dim, self.hidden_dim, self.decoder_out_dim)

        # 组件：向量化与检索（统一为 MemoryRetrieval：metric='l2' 等价负 MSE 排序）
        self.vectorizer = RawVectorizer(seq_len=self.seq_len, channels=self.channels)
        # 统一遮蔽：默认在训练阶段采用滑动窗口自遮蔽
        self.retriever = MaskedRetrieval(
            base=MemoryRetrieval(metric='l2', engine='numpy'),
            policy=SlidingWindowMaskPolicy(),
        )

        # 缓存每个 split 的 Top-K 目标序列 (N, K, P, C)
        self.retrieval_topk_targets = {}

    @torch.no_grad()
    def prepare_dataset(self, train_data, valid_data, test_data):
        """
        基于 MSE 的检索：
        - 索引集合：训练集的 encoder 窗口 X_train 与对应的目标窗口 Y_train
        - 查询：对每个样本的 encoder 窗口与 X_train 计算逐样本 MSE，取 Top-K 的 Y_train
        - 缓存：将每个样本的 Top-K 目标序列 (K,P,C) 缓存，用于前向阶段的潜在空间融合
        """
        # 收集训练集的 encoder 窗口与预测目标
        tr_x_list = []
        tr_y_list = []
        for i in range(len(train_data)):
            _, seq_x, seq_y, _, _ = train_data[i]
            tr_x_list.append(np.asarray(seq_x, dtype=np.float32))  # (S,C)
            tr_y_list.append(np.asarray(seq_y[-self.pred_len:], dtype=np.float32))  # (P,C)

        train_x_np = tr_x_list  # list of (S,C)
        train_y = torch.tensor(np.stack(tr_y_list, axis=0), dtype=torch.float32).cpu()  # (N,P,C)

        # 构建索引
        self.vectorizer.fit(train_x_np)
        index_vecs = self.vectorizer.encode(train_x_np)  # (N, D)
        self.retriever.build_index(index_vecs, meta=None)

        def mse_topk_targets(query_x_np: np.ndarray, topk: int, split: str, i: int):
            # 使用框架检索接口，返回 Top-K 目标序列 (K,P,C)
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
            return train_y[idxs]  # (K,P,C)

        def precompute_topk(ds, split: str):
            out = []
            for i in range(len(ds)):
                _, seq_x, _, _, _ = ds[i]
                qx_np = np.asarray(seq_x, dtype=np.float32)
                topk_targets = mse_topk_targets(qx_np, self.topm, split, i)  # (K,P,C)
                out.append(topk_targets)
            return torch.stack(out, dim=0)  # (N,K,P,C)

        print('Baseline: 预计算训练集 Top-K 目标...')
        train_topk = precompute_topk(train_data, 'train')
        print('Baseline: 预计算验证集 Top-K 目标...')
        valid_topk = precompute_topk(valid_data, 'valid')
        print('Baseline: 预计算测试集 Top-K 目标...')
        test_topk = precompute_topk(test_data, 'test')

        self._cached_train_x = torch.tensor(np.stack(train_x_np, axis=0))  # (N,S,C)
        # 缓存每个样本的 Top-K 目标序列
        self.retrieval_topk_targets['train'] = train_topk  # (N,K,P,C)
        self.retrieval_topk_targets['valid'] = valid_topk
        self.retrieval_topk_targets['test'] = test_topk

    def _encode_flat(self, flat: torch.Tensor) -> torch.Tensor:
        # flat: (B, P*C)
        return self.encoder_mlp(flat)

    def _decode_to_seq(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: (B, D) -> (B,P,C)
        out_flat = self.decoder_mlp(latent)
        return out_flat.view(-1, self.pred_len, self.channels)

    def encoder(self, x: torch.Tensor, index: torch.Tensor, mode: str) -> torch.Tensor:
        # x: (B,S,C) index: (B,)
        target_device = x.device
        index = index.to(target_device)
        # 使用 CPU 索引访问 CPU 侧缓存，随后将切片结果搬到目标设备
        index_cpu = index if index.device.type == 'cpu' else index.cpu()

        # 取输入序列的最后 P 步，与目标长度对齐
        x_tail = x[:, -self.pred_len:, :]  # (B,P,C)
        x_tail_flat = x_tail.reshape(x_tail.shape[0], -1)  # (B,P*C)
        enc_x = self._encode_flat(x_tail_flat)  # (B,D)

        # 取该 batch 的 Top-K 目标序列并编码
        topk_targets = self.retrieval_topk_targets[mode][index_cpu].to(target_device)  # (B,K,P,C)
        B, K, P, C = topk_targets.shape
        topk_flat = topk_targets.view(B * K, P * C)
        enc_topk = self._encode_flat(topk_flat).view(B, K, -1)  # (B,K,D)
        enc_mean = enc_topk.mean(dim=1)  # (B,D)

        # 潜在空间均值融合
        latent = 0.5 * (enc_x + enc_mean)
        pred = self._decode_to_seq(latent)  # (B,P,C)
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


