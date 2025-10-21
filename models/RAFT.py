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

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Retrieval import RetrievalTool
from features.vectorizers import PeriodicVectorizer
from retrieval.process import TorchMemoryRetrieval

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
        
        # 设备和任务配置（添加CPU回退，便于测试与无GPU环境）
        self.device = torch.device(f'cuda:{configs.gpu}') if torch.cuda.is_available() else torch.device('cpu')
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
        
        # 兼容：保留原有检索工具，同时引入可插拔式组件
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
        self.retriever = TorchMemoryRetrieval(temperature=0.1)
        self.use_pluggable = True

        self.period_num = self._periods
        
        # 为每个周期创建独立的线性层（旧路径使用）
        module_list = [nn.Linear(self.pred_len // g, self.pred_len) for g in self.period_num if self.pred_len % g == 0]
        self.retrieval_pred = nn.ModuleList(module_list)

        # 最终融合层：将线性预测和检索预测结果融合
        self.linear_pred = nn.Linear(2 * self.pred_len, self.pred_len)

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
        self.retrieval_dict_single = {}

        if not self.use_pluggable:
            # 旧实现：预计算检索结果（含多周期维度）
            self.rt.prepare_dataset(train_data)
            print('正在计算训练集检索结果...')
            train_rt = self.rt.retrieve_all(train_data, train=True, device=self.device)
            print('正在计算验证集检索结果...')
            valid_rt = self.rt.retrieve_all(valid_data, train=False, device=self.device)
            print('正在计算测试集检索结果...')
            test_rt = self.rt.retrieve_all(test_data, train=False, device=self.device)
            del self.rt
            torch.cuda.empty_cache()
            self.retrieval_dict['train'] = train_rt.detach()
            self.retrieval_dict['valid'] = valid_rt.detach()
            self.retrieval_dict['test'] = test_rt.detach()
            return

        # 新实现：基于接口的索引构建与检索（窗口→向量→top-k→目标加权）
        # 1) 收集训练窗与目标窗
        train_x = []
        train_y = []
        for i in range(len(train_data)):
            _, seq_x, seq_y, _, _ = train_data[i]
            train_x.append(seq_x)
            train_y.append(seq_y[-self.pred_len:])
        train_x = [torch.as_tensor(x).cpu().numpy() for x in train_x]
        train_y = torch.as_tensor(torch.stack([torch.as_tensor(y) for y in train_y], dim=0)).cpu().numpy()  # (N,P,C)

        # 2) 构建索引
        self.vectorizer.fit(train_x)
        train_vecs = self.vectorizer.encode(train_x)  # (N, D)
        self.retriever.build_index(train_vecs, meta=None)

        # 3) 预计算各split的检索预测（单通道：直接预测序列 (P,C)）
        def precompute_pred(ds, train_targets_np):
            preds = []
            for i in range(len(ds)):
                _, seq_x, _, _, _ = ds[i]
                q = self.vectorizer.encode_one(torch.as_tensor(seq_x).cpu().numpy())
                cands = self.retriever.retrieve(q, top_k=self.topm)
                if len(cands) == 0:
                    preds.append(torch.zeros((self.pred_len, self.channels), dtype=torch.float32))
                    continue
                idxs = [d["idx"] for d in cands]
                weights = torch.as_tensor([d.get("weight", 1.0) for d in cands], dtype=torch.float32)
                weights = weights / (weights.sum() + 1e-8)
                target_stack = torch.as_tensor(train_targets_np[idxs], dtype=torch.float32)  # (K,P,C)
                pred = torch.tensordot(weights, target_stack, dims=1)  # (P,C)
                preds.append(pred)
            return torch.stack(preds, dim=0)  # (N,P,C)

        print('正在计算训练集检索结果(可插拔)...')
        train_single = precompute_pred(train_data, train_y)
        print('正在计算验证集检索结果(可插拔)...')
        valid_single = precompute_pred(valid_data, train_y)
        print('正在计算测试集检索结果(可插拔)...')
        test_single = precompute_pred(test_data, train_y)

        self.retrieval_dict_single['train'] = train_single
        self.retrieval_dict_single['valid'] = valid_single
        self.retrieval_dict_single['test'] = test_single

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
        
        bsz, seq_len, channels = x.shape
        assert (seq_len == self.seq_len) and (channels == self.channels)
        
        # 保存输入序列的最后时刻值作为偏移量，用于去中心化和恢复
        x_offset = x[:, -1:, :].detach()
        x_norm = x - x_offset  # 去中心化

        # 线性预测器：直接从输入序列预测目标序列
        x_pred_from_x = self.linear_x(x_norm.permute(0, 2, 1)).permute(0, 2, 1)  # (B, P, C)
        
        if not self.use_pluggable:
            # 旧路径：从多周期检索结果融合
            pred_from_retrieval = self.retrieval_dict[mode][:, index]  # (G, B, P, C)
            pred_from_retrieval = pred_from_retrieval.to(target_device)
            retrieval_pred_list = []
            for i, pr in enumerate(pred_from_retrieval):
                assert((bsz, self.pred_len, channels) == pr.shape)
                g = self.period_num[i]
                pr = pr.reshape(bsz, self.pred_len // g, g, channels)
                pr = pr[:, :, 0, :]
                pr = self.retrieval_pred[i](pr.permute(0, 2, 1)).permute(0, 2, 1)
                pr = pr.reshape(bsz, self.pred_len, self.channels)
                retrieval_pred_list.append(pr)
            retrieval_pred_list = torch.stack(retrieval_pred_list, dim=1)
            retrieval_pred_list = retrieval_pred_list.sum(dim=1)
        else:
            # 新路径：使用单一路径检索预测 (B,P,C)
            retrieval_pred_list = self.retrieval_dict_single[mode][index].to(target_device)
        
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
