"""
RAFT (Retrieval-Augmented Forecasting of Time-series) 模型实现

该模型结合了线性预测器和检索增强机制，通过从历史数据中检索相似模式
来提升时间序列预测性能。模型支持多种时间序列任务，包括预测、插值、
异常检测和分类。

核心思想：
1. 使用简单的线性层作为基础预测器
2. 通过检索机制从训练数据中找到相似的历史模式
3. 将检索结果与线性预测结果融合得到最终预测

参考论文：Retrieval-Augmented Forecasting of Time-series (RAFT)
论文链接：https://arxiv.org/abs/2505.04163
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np  # 用于增量索引构建（FAISS 训练样本堆叠）
from typing import List

from layers.Retrieval import RetrievalTool
from features.vectorizers import PeriodicVectorizer
from retrieval.process import MemoryRetrieval, MaskedRetrieval, FaissRetrieval
from retrieval.masking import SlidingWindowMaskPolicy
from tqdm import tqdm

class Model(nn.Module):
    """
    RAFT模型主体类
    
    该模型实现了检索增强的时间序列预测，结合了：
    - 线性预测器：提供基础预测能力
    - 检索机制：从历史数据中检索相似模式
    - 融合模块：整合多种信息源的预测结果
    """

    def __init__(self, configs, individual=False):
        """
        初始化RAFT模型
        
        参数:
            configs: 配置对象，包含模型的各种超参数
            individual (bool): 是否对不同变量使用独立模型，当前未使用
        """
        super(Model, self).__init__()
        
        # 设备选择由上层训练管道统一管理；模型内部不持有device状态
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        
        # 根据任务类型设置预测长度
        if self.task_name == 'classification' or self.task_name == 'anomaly_detection' or self.task_name == 'imputation':
            self.pred_len = configs.seq_len  # 这些任务的输出长度与输入长度相同
        else:
            self.pred_len = configs.pred_len  # 预测任务使用指定的预测长度
            
        self.channels = configs.enc_in  # 输入特征维度

        # 线性预测器：直接从输入序列预测目标序列
        self.linear_x = nn.Linear(self.seq_len, self.pred_len)
        
        # 检索相关参数
        self.n_period = configs.n_period  # 周期数量
        # Unify top-K naming: prefer configs.topk if available
        self.topm = getattr(configs, 'topk', getattr(configs, 'topm', 20))          # Top-K检索数量
        
        # 兼容：按需保留旧分支（RetrievalTool）
        # 新分支默认启用（多周期 + 向量化 + cosine），旧分支可通过 configs.use_legacy_retrieval 显式启用
        self.use_legacy_retrieval = bool(getattr(configs, 'use_legacy_retrieval', False))
        if self.use_legacy_retrieval:
            self.rt = RetrievalTool(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                channels=self.channels,
                n_period=self.n_period,
                topm=self.topm,
            )

        # 新框架：向量化与检索组件（默认启用）
        period_num = [16, 8, 4, 2, 1]
        self._periods = tuple(sorted(period_num[-1 * self.n_period:], reverse=True))
        self.vectorizer = PeriodicVectorizer(seq_len=self.seq_len, channels=self.channels, periods=self._periods)
        # 注意：具体检索器实例在 prepare_dataset 中按周期(g)分别构建，统一使用 cosine 度量并在查询前进行中心化

        self.period_num = self._periods
        # 强一致性检查：所有选定周期必须整除 pred_len；否则报错，避免分支间语义漂移
        invalid_periods = [g for g in self.period_num if (self.pred_len % g != 0)]
        if len(invalid_periods) > 0:
            raise ValueError(
                f"Invalid period(s) not dividing pred_len: {invalid_periods}; "
                f"pred_len={self.pred_len}, periods={self.period_num}. Please adjust configs.n_period or pred_len.")
        # 融合周期与索引：在通过上面的检查后，所有周期均可融合
        self._fusion_indices = tuple(range(len(self.period_num)))
        self._fusion_periods = self.period_num

        # 候选权重 softmax 温度（来自输入配置）；用于将原生度量 raw 转为权重
        self.candidate_weight_tau = float(getattr(configs, 'candidate_weight_tau', 0.1))
        
        # 为每个周期创建独立的线性层（pred_len % g == 0 已由上方检查保证）
        module_list = [nn.Linear(self.pred_len // g, self.pred_len) for g in self._fusion_periods]
        self.retrieval_pred = nn.ModuleList(module_list)

        # 最终融合层：将线性预测和检索预测结果融合
        self.linear_pred = nn.Linear(2 * self.pred_len, self.pred_len)

        # Retrieval backend preferences (default to in-memory cosine)
        # retrieval_backend: 'memory' (default) or 'faiss'
        self.retrieval_backend = str(getattr(configs, 'retrieval_backend', 'memory')).lower()
        # FAISS params (only used when retrieval_backend == 'faiss')
        self.faiss_index = str(getattr(configs, 'faiss_index', 'ivf_flat'))
        self.faiss_nlist = int(getattr(configs, 'faiss_nlist', 4096))
        self.faiss_nprobe = int(getattr(configs, 'faiss_nprobe', 16))
        self.faiss_pq_m = int(getattr(configs, 'faiss_pq_m', 64))
        self.faiss_pq_bits = int(getattr(configs, 'faiss_pq_bits', 8))
        # Metric for FAISS: 'l2' (distance) or 'ip' (inner product). For cosine, prefer 'ip' with L2-normalized vectors.
        self.faiss_metric = str(getattr(configs, 'faiss_metric', 'l2')).lower()

        # Cache directory for precomputed retrieval predictions
        self._cache_dir = os.path.join('./cache', 'raft')
        try:
            os.makedirs(self._cache_dir, exist_ok=True)
        except Exception:
            pass

#         if self.task_name == 'classification':
#             self.projection = nn.Linear(
#                 configs.enc_in * configs.seq_len, configs.num_class)

    def prepare_dataset(self, train_data, valid_data, test_data):
        """
        预处理数据集，预先计算所有样本的检索结果
        
        参数:
            train_data: 训练数据集
            valid_data: 验证数据集  
            test_data: 测试数据集
            
        该方法的目的是提高训练效率：
        1. 首先准备检索工具的训练数据
        2. 预先计算所有数据集的检索结果
        3. 存储检索结果以避免训练时重复计算
        4. 释放检索工具以节省内存
        """
        self.retrieval_dict = {}

        # Build a cache signature and file paths (independent of backend outputs' shapes)
        sig = (
            f"tr{len(train_data)}_va{len(valid_data)}_te{len(test_data)}_"
            f"sl{self.seq_len}_pl{self.pred_len}_c{self.channels}_"
            f"nper{self.n_period}_topk{self.topm}_backend{getattr(self, 'retrieval_backend', 'memory')}"
        )
        f_train = os.path.join(self._cache_dir, f"{sig}_train.pt")
        f_valid = os.path.join(self._cache_dir, f"{sig}_valid.pt")
        f_test  = os.path.join(self._cache_dir, f"{sig}_test.pt")

        # Try loading cached tensors (CPU) to skip expensive precomputation
        if os.path.exists(f_train) and os.path.exists(f_valid) and os.path.exists(f_test):
            try:
                self.retrieval_dict['train'] = torch.load(f_train, map_location='cpu')
                self.retrieval_dict['valid'] = torch.load(f_valid, map_location='cpu')
                self.retrieval_dict['test'] = torch.load(f_test,  map_location='cpu')
                print('RAFT: 从缓存加载检索结果完成')
                return
            except Exception:
                # Fallback to recompute if cache is invalid
                pass

        if self.use_legacy_retrieval:
            # 旧实现：预计算检索结果（含多周期维度）
            self.rt.prepare_dataset(train_data)
            print('正在计算训练集检索结果...')
            train_rt = self.rt.retrieve_all(train_data, train=True)
            print('正在计算验证集检索结果...')
            valid_rt = self.rt.retrieve_all(valid_data, train=False)
            print('正在计算测试集检索结果...')
            test_rt = self.rt.retrieve_all(test_data, train=False)
            del self.rt
            self.retrieval_dict['train'] = train_rt.detach().cpu()
            self.retrieval_dict['valid'] = valid_rt.detach().cpu()
            self.retrieval_dict['test'] = test_rt.detach().cpu()
            # Save cache
            try:
                torch.save(self.retrieval_dict['train'], f_train)
                torch.save(self.retrieval_dict['valid'], f_valid)
                torch.save(self.retrieval_dict['test'],  f_test)
            except Exception:
                pass
            return

        # 新实现：基于接口的索引构建与检索（多周期；窗口→向量→top-k→分周期目标加权）
        # 1) 收集训练窗与目标窗
        train_x = []
        train_y = []
        for i in tqdm(range(len(train_data)), desc='RAFT: 收集训练窗口'):
            _, seq_x, seq_y, _, _ = train_data[i]
            train_x.append(seq_x)
            train_y.append(seq_y[-self.pred_len:])
        train_x = [torch.as_tensor(x).cpu().numpy() for x in train_x]
        train_y = torch.as_tensor(torch.stack([torch.as_tensor(y) for y in train_y], dim=0)).cpu().numpy()  # (N,P,C)

        # 2) 构建索引（多周期对齐旧分支：每个有效周期一套 Vectorizer+Retrieval）
        # 使用 MemoryRetrieval(metric='cosine')，并在向量进入索引/检索前进行“中心化”。
        self.vectorizer.fit(train_x)  # 为了接口兼容性，实际上PeriodicVectorizer无需学习
        G_total = len(self.period_num)
        S, C = self.seq_len, self.channels
        Gf = G_total  # 所有周期均参与索引与融合（已通过整除性检查）
        per_period_vecs: List[List[np.ndarray]] = [[] for _ in range(Gf)]

        # 分周期目标分解（与旧分支 decompose_mg 等价：按 g 分组平均→重复→减去末步偏移）
        def decompose_targets_per_period(target_np: np.ndarray, periods: tuple) -> List[np.ndarray]:
            # target_np: (P,C) -> list of (P,C) per g
            P = target_np.shape[0]
            out = []
            for g in periods:
                num_groups = P // g
                if num_groups <= 0:
                    # 极端情形：预测长度短于周期，退化为减去末步偏移
                    cur = target_np - target_np[-1:, :]
                    out.append(cur.astype(np.float32))
                    continue
                x = target_np[: num_groups * g]
                x = x.reshape(num_groups, g, C).mean(axis=1)
                cur = np.repeat(x, repeats=g, axis=0)
                # 若长度不足 P（当 P 不是 g 的倍数），按旧分支语义可选择不补齐；
                # 但为了保持张量对齐与线性层形状一致，我们在此补齐到 P（重复末行）。
                if cur.shape[0] < P:
                    pad = np.repeat(cur[-1:, :], repeats=(P - cur.shape[0]), axis=0)
                    cur = np.concatenate([cur, pad], axis=0)
                cur = cur - cur[-1:, :]
                out.append(cur.astype(np.float32))
            return out

        # 生成训练集的分周期向量（中心化；归一化在检索器内部处理）
        for x in tqdm(train_x, desc='RAFT: 编码训练向量(多周期)'):
            vec_all = self.vectorizer.encode_one(x)  # (G*S*C,)
            assert vec_all.shape[0] == G_total * S * C
            for out_i, g_idx in enumerate(range(G_total)):
                start = g_idx * (S * C)
                end = (g_idx + 1) * (S * C)
                v = vec_all[start:end].astype(np.float32)
                v = v - float(v.mean())  # 中心化，与旧分支 periodic_batch_corr 的去均值对齐
                per_period_vecs[out_i].append(v)

        # 为每个有效周期构建一次性索引（cosine），并保留检索器实例用于后续检索
        from retrieval.masking import SlidingWindowMaskPolicy
        self._per_period_retrievers: List[MaskedRetrieval] = []
        for out_i in range(Gf):
            index_mat = np.stack(per_period_vecs[out_i], axis=0)  # (N, S*C)
            # Build backend per period
            if self.retrieval_backend == 'faiss':
                params = {
                    'index': self.faiss_index,
                    'nlist': self.faiss_nlist,
                    'nprobe': self.faiss_nprobe,
                    'pq_m': self.faiss_pq_m,
                    'pq_bits': self.faiss_pq_bits,
                }
                base = FaissRetrieval(params=params)
                # Select metric; for cosine use 'ip' with L2-normalized vectors
                base.metric = 'ip' if self.faiss_metric == 'ip' else 'l2'
                if base.metric == 'ip':
                    norms = np.linalg.norm(index_mat, axis=1, keepdims=True) + 1e-12
                    index_mat = index_mat / norms
                rt = MaskedRetrieval(base=base, policy=SlidingWindowMaskPolicy())
                rt.build_index(index_mat.astype(np.float32), meta=None)
            else:
                base = MemoryRetrieval(metric='cosine', engine='numpy')
                rt = MaskedRetrieval(base=base, policy=SlidingWindowMaskPolicy())
                rt.build_index(index_mat.astype(np.float32), meta=None)
            self._per_period_retrievers.append(rt)

        # 基于训练集目标一次性构建“训练域”的分周期目标张量，供所有 split 复用
        self._n_train = len(train_data)
        targets_mg_train = np.zeros((G_total, self._n_train, self.pred_len, self.channels), dtype=np.float32)
        for i in tqdm(range(self._n_train), desc='RAFT: 生成训练目标(分周期)'):
            mg_list = decompose_targets_per_period(train_y[i], self.period_num)
            for out_i, mg in enumerate(mg_list):
                targets_mg_train[out_i, i] = mg
        self._targets_mg_train = torch.as_tensor(targets_mg_train, dtype=torch.float32)  # (G, n_train, P, C)

        # 3) 预计算各 split 的检索预测（分周期 (G,N,P,C)），以对齐旧分支的 per-period 融合
        def precompute_pred_per_period(ds, split: str):
            N = len(ds)
            out = torch.zeros((G_total, N, self.pred_len, self.channels), dtype=torch.float32)
            it = tqdm(range(N), desc=f'RAFT: 预计算{split}检索(分周期)')
            for i in it:
                _, seq_x, _, _, _ = ds[i]
                vec_all = self.vectorizer.encode_one(torch.as_tensor(seq_x).cpu().numpy())  # (G*S*C,)
                for out_i, g_idx in enumerate(range(G_total)):
                    start = g_idx * (S * C)
                    end = (g_idx + 1) * (S * C)
                    q = vec_all[start:end].astype(np.float32)
                    q = q - float(q.mean())  # 去均值（与索引一致）
                    filters = None
                    if split == 'train':
                        filters = {
                            'context': {
                                'current_index': int(i),
                                'n_train': int(self._n_train),
                                'seq_len': int(self.seq_len),
                                'pred_len': int(self.pred_len),
                            }
                        }
                    # Normalize query if FAISS with IP metric is used
                    if hasattr(self, '_per_period_retrievers') and self.retrieval_backend == 'faiss' and self.faiss_metric == 'ip':
                        q_norm = float(np.linalg.norm(q)) + 1e-12
                        q_use = (q / q_norm).astype(np.float32)
                    else:
                        q_use = q.astype(np.float32)
                    cands = self._per_period_retrievers[out_i].retrieve(q_use, top_k=self.topm, filters=filters)
                    if len(cands) == 0:
                        continue
                    # 统一使用 raw+kind 生成 softmax 权重
                    tau = self.candidate_weight_tau
                    idxs = [d['idx'] for d in cands]
                    # raw now holds candidate vectors; use numeric score for weighting
                    raw = torch.as_tensor([float(d.get('score', 0.0)) for d in cands], dtype=torch.float32)
                    kind = cands[0].get('kind', 'similarity')
                    logits = -raw / tau if kind == 'distance' else raw / tau
                    weights = torch.softmax(logits, dim=0)
                    # 使用训练域分周期目标进行加权聚合（与旧分支保持一致的 mg 语义）
                    target_stack = self._targets_mg_train[out_i, idxs]  # (K,P,C)
                    pred = torch.tensordot(weights, target_stack, dims=1)  # (P,C)
                    out[out_i, i] = pred
            return out  # (G,N,P,C)

        print('正在计算训练集检索结果(多周期，新分支)...')
        train_per = precompute_pred_per_period(train_data, 'train')
        print('正在计算验证集检索结果(多周期，新分支)...')
        valid_per = precompute_pred_per_period(valid_data, 'valid')
        print('正在计算测试集检索结果(多周期，新分支)...')
        test_per = precompute_pred_per_period(test_data, 'test')

        # 供编码器 per-period 融合使用（形状对齐，包含全部周期，已通过整除性检查）：(G,N,P,C)
        self.retrieval_dict['train'] = train_per.cpu()
        self.retrieval_dict['valid'] = valid_per.cpu()
        self.retrieval_dict['test'] = test_per.cpu()
        # Save cache
        try:
            torch.save(self.retrieval_dict['train'], f_train)
            torch.save(self.retrieval_dict['valid'], f_valid)
            torch.save(self.retrieval_dict['test'],  f_test)
        except Exception:
            pass

    def encoder(self, x, index, mode):
        """
        编码器模块，融合线性预测和检索增强预测
        
        参数:
            x (torch.Tensor): 输入序列，形状为 (B, S, C)
            index (torch.Tensor): 样本索引，用于获取对应的检索结果
            mode (str): 模式标识 ('train', 'valid', 'test')
            
        返回:
            pred (torch.Tensor): 预测结果，形状为 (B, P, C)
            
        编码流程：
        1. 输入序列去中心化（减去最后时刻的值）
        2. 线性预测器直接预测
        3. 获取预先计算的检索结果并处理
        4. 融合线性预测和检索预测
        5. 恢复偏移量得到最终预测
        """
        # Use the input tensor's device as the single source of truth
        target_device = x.device
        index = index.to(target_device)
        # 使用 CPU 索引访问位于 CPU 的检索缓存，避免设备不匹配
        index_cpu = index if index.device.type == 'cpu' else index.cpu()
        
        bsz, seq_len, channels = x.shape
        assert (seq_len == self.seq_len) and (channels == self.channels)
        
        # 保存输入序列的最后时刻值作为偏移量，用于去中心化和恢复
        x_offset = x[:, -1:, :].detach()
        x_norm = x - x_offset  # 去中心化

        # 线性预测器：直接从输入序列预测目标序列
        x_pred_from_x = self.linear_x(x_norm.permute(0, 2, 1)).permute(0, 2, 1)  # (B, P, C)
        
        # 多周期检索结果融合（统一路径）：仅融合能整除 pred_len 的周期分量
        pred_from_retrieval = self.retrieval_dict[mode][:, index_cpu]  # (Gf, B, P, C) 或 (G_total, B, P, C)
        pred_from_retrieval = pred_from_retrieval.to(target_device)
        retrieval_pred_list = []
        # 确定使用的周期索引与对应的融合层顺序一致
        fusion_indices = self._fusion_indices
        fusion_periods = self._fusion_periods
        for j, g in enumerate(fusion_periods):
            # 兼容两种缓存形状：
            # - 如果缓存仅包含有效周期，则取第 j 个；
            # - 如果缓存包含全部周期，则以 fusion_indices[j] 取值。
            src_i = j if pred_from_retrieval.shape[0] == len(fusion_periods) else fusion_indices[j]
            pr = pred_from_retrieval[src_i]
            assert ((bsz, self.pred_len, channels) == pr.shape)
            pr = pr.reshape(bsz, self.pred_len // g, g, channels)
            pr = pr[:, :, 0, :]
            pr = self.retrieval_pred[j](pr.permute(0, 2, 1)).permute(0, 2, 1)
            pr = pr.reshape(bsz, self.pred_len, self.channels)
            retrieval_pred_list.append(pr)
        retrieval_pred_list = torch.stack(retrieval_pred_list, dim=1)
        retrieval_pred_list = retrieval_pred_list.sum(dim=1)
        
        # 融合线性预测和检索预测
        pred = torch.cat([x_pred_from_x, retrieval_pred_list], dim=1)
        pred = self.linear_pred(pred.permute(0, 2, 1)).permute(0, 2, 1).reshape(bsz, self.pred_len, self.channels)
        
        # 恢复偏移量，得到最终预测结果
        pred = pred + x_offset
        
        return pred

    def forecast(self, x_enc, index, mode):
        """时间序列预测任务"""
        return self.encoder(x_enc, index, mode)

    def imputation(self, x_enc, index, mode):
        """时间序列插值任务"""
        return self.encoder(x_enc, index, mode)

    def anomaly_detection(self, x_enc, index, mode):
        """时间序列异常检测任务"""
        return self.encoder(x_enc, index, mode)

    def classification(self, x_enc, index, mode):
        """时间序列分类任务"""
        # 使用编码器获得序列表示
        enc_out = self.encoder(x_enc, index, mode)
        # 将序列表示展平为向量
        output = enc_out.reshape(enc_out.shape[0], -1)
        # 通过分类头得到类别概率
        output = self.projection(output)
        return output

    def forward(self, x_enc, index, mode='train'):
        """
        模型前向传播
        
        参数:
            x_enc (torch.Tensor): 输入编码序列
            index (torch.Tensor): 样本索引
            mode (str): 运行模式 ('train', 'valid', 'test')
            
        返回:
            torch.Tensor: 根据任务类型返回相应的输出
        """
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, index, mode)
            return dec_out[:, -self.pred_len:, :]  # 返回预测部分 [B, P, C]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, index, mode)
            return dec_out  # 返回完整序列 [B, S, C]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc, index, mode)
            return dec_out  # 返回异常分数 [B, S, C]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, index, mode)
            return dec_out  # 返回类别概率 [B, N]
        return None
