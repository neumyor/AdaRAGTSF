"""
检索增强时间序列预测的检索工具模块

该模块实现了RAFT模型中的核心检索机制，通过周期性分解和相似度计算，
从训练数据中检索相似的时间序列片段来增强预测性能。

主要功能：
1. 多周期时间序列分解
2. 基于相关性的相似度计算
3. Top-K检索和概率加权
4. 批量检索处理

作者：RAFT团队
参考论文：Retrieval-Augmented Forecasting of Time-series (RAFT)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import math
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader

class RetrievalTool():
    def __init__(
        self,
        seq_len,
        pred_len,
        channels,
        n_period=3,
        temperature=0.1,
        topm=20,
        with_dec=False,
        return_key=False,
    ):
        """
        初始化检索工具
        
        参数:
            seq_len (int): 输入序列长度
            pred_len (int): 预测序列长度  
            channels (int): 时间序列的特征维度
            n_period (int): 使用的周期数量，默认为3
            temperature (float): softmax温度参数，控制检索概率的平滑度
            topm (int): Top-K检索中的K值，即检索最相似的K个样本
            with_dec (bool): 是否包含解码器输入，默认False
            return_key (bool): 是否返回检索键，默认False
        """
        # 定义不同的周期长度，用于多尺度分解
        period_num = [16, 8, 4, 2, 1]
        period_num = period_num[-1 * n_period:]  # 选择最后n_period个周期
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        
        self.n_period = n_period
        self.period_num = sorted(period_num, reverse=True)  # 按降序排列周期
        
        self.temperature = temperature
        # Unify top-K naming; keep internal field but treat as top-k
        self.topm = topm
        
        self.with_dec = with_dec
        self.return_key = return_key
        
    def prepare_dataset(self, train_data):
        """
        准备训练数据集，提取输入序列和目标序列并进行多周期分解
        
        参数:
            train_data: 训练数据集，包含时间序列数据
        
        该方法将：
        1. 提取所有训练样本的输入序列和目标序列
        2. 对数据进行多周期分解
        3. 存储分解后的数据供检索使用
        """
        train_data_all = []  # 存储所有输入序列
        y_data_all = []      # 存储所有目标序列

        for i in range(len(train_data)):
            td = train_data[i]
            train_data_all.append(td[1])  # 输入序列
            
            # 根据是否使用解码器选择不同的目标序列长度
            if self.with_dec:
                y_data_all.append(td[2][-(train_data.pred_len + train_data.label_len):])
            else:
                y_data_all.append(td[2][-train_data.pred_len:])  # 只取预测长度的目标序列
            
        # 转换为张量并进行多周期分解
        self.train_data_all = torch.tensor(np.stack(train_data_all, axis=0)).float()
        self.train_data_all_mg, _ = self.decompose_mg(self.train_data_all)
        
        self.y_data_all = torch.tensor(np.stack(y_data_all, axis=0)).float()
        self.y_data_all_mg, _ = self.decompose_mg(self.y_data_all)

        self.n_train = self.train_data_all.shape[0]  # 训练样本数量

    def decompose_mg(self, data_all, remove_offset=True):
        """
        多周期分解函数，将时间序列按不同周期进行分解
        
        参数:
            data_all (torch.Tensor): 输入数据，形状为 (T, S, C)
                T: 样本数量, S: 序列长度, C: 特征维度
            remove_offset (bool): 是否移除偏移量，默认True
            
        返回:
            mg (torch.Tensor): 分解后的多周期数据，形状为 (G, T, S, C)
                G: 周期数量
            offset (torch.Tensor): 偏移量，形状为 (G, T, 1, C)
        
        该方法实现了多尺度周期性分解：
        1. 对每个周期长度，将序列按该周期进行分组并求平均
        2. 将平均值扩展到原序列长度
        3. 可选择性地移除最后时刻的偏移量
        """
        data_all = copy.deepcopy(data_all)  # 深拷贝避免修改原数据

        mg = []  # 存储多周期分解结果
        for g in self.period_num:
            # 按周期g对序列进行分组，每组求平均
            cur = data_all.unfold(dimension=1, size=g, step=g).mean(dim=-1)
            # 将平均值重复扩展到原序列长度
            cur = cur.repeat_interleave(repeats=g, dim=1)
            
            mg.append(cur)
            
        mg = torch.stack(mg, dim=0)  # 形状: (G, T, S, C)

        if remove_offset:
            # 移除每个周期分量的偏移量（最后时刻的值）
            offset = []
            for i, data_p in enumerate(mg):
                cur_offset = data_p[:, -1:, :]  # 取最后时刻的值作为偏移
                mg[i] = data_p - cur_offset     # 去中心化
                offset.append(cur_offset)
        else:
            offset = None
            
        offset = torch.stack(offset, dim=0) if offset else None
            
        return mg, offset
    
    def periodic_batch_corr(self, data_all, key, in_bsz=512):
        """
        计算查询序列与训练数据之间的批量相关性
        
        参数:
            data_all (torch.Tensor): 训练数据，形状为 (G, T, S*C)
                G: 周期数量, T: 训练样本数, S*C: 展平的序列特征
            key (torch.Tensor): 查询键，形状为 (G, B, S*C)
                B: 批次大小
            in_bsz (int): 内部批次大小，用于内存优化
            
        返回:
            sim (torch.Tensor): 相似度矩阵，形状为 (G, B, T)
        
        该方法通过以下步骤计算相似度：
        1. 对查询键和训练数据进行中心化
        2. 分批计算归一化相关性以节省内存
        3. 使用余弦相似度衡量序列间的相似性
        """
        _, bsz, features = key.shape
        _, train_len, _ = data_all.shape
        
        # 对查询键进行中心化
        bx = key - torch.mean(key, dim=2, keepdim=True)
        
        # 计算需要的批次数量
        iters = math.ceil(train_len / in_bsz)
        
        sim = []
        for i in range(iters):
            start_idx = i * in_bsz
            end_idx = min((i + 1) * in_bsz, train_len)
            
            # 获取当前批次的训练数据并中心化
            cur_data = data_all[:, start_idx:end_idx].to(key.device)
            ax = cur_data - torch.mean(cur_data, dim=2, keepdim=True)
            
            # 计算归一化的批量矩阵乘法（余弦相似度）
            cur_sim = torch.bmm(F.normalize(bx, dim=2), F.normalize(ax, dim=2).transpose(-1, -2))
            sim.append(cur_sim)
            
        # 拼接所有批次的相似度结果
        sim = torch.cat(sim, dim=2)
        
        return sim
        
    def retrieve(self, x, index, train=True):
        """
        核心检索方法，根据输入序列检索相似的历史数据进行预测
        
        参数:
            x (torch.Tensor): 输入序列，形状为 (B, S, C)
                B: 批次大小, S: 序列长度, C: 特征维度
            index (torch.Tensor): 样本索引，用于训练时的自遮蔽
            train (bool): 是否为训练模式，影响自遮蔽策略
            
        返回:
            pred_from_retrieval (torch.Tensor): 检索得到的预测结果
                形状为 (G, B, P, C)，G: 周期数量, P: 预测长度
        
        检索流程：
        1. 对输入序列进行多周期分解
        2. 计算与训练数据的相似度
        3. 训练时应用自遮蔽避免数据泄露
        4. 选择Top-K最相似样本
        5. 使用softmax概率加权得到预测结果
        """
        index = index.to(x.device)
        
        bsz, seq_len, channels = x.shape
        # 修复：原断言使用了逗号导致恒为真，这里改为短路与，确保形状匹配
        assert (seq_len == self.seq_len) and (channels == self.channels), \
            f"Input shape mismatch: got S={seq_len},C={channels}; expected S={self.seq_len},C={self.channels}"
        
        # 对输入序列进行多周期分解
        x_mg, mg_offset = self.decompose_mg(x)  # 形状: (G, B, S, C)

        # 计算查询序列与训练数据的相似度
        sim = self.periodic_batch_corr(
            self.train_data_all_mg.flatten(start_dim=2),  # (G, T, S*C)
            x_mg.flatten(start_dim=2),  # (G, B, S*C)
        )  # 输出形状: (G, B, T)
            
        if train:
            # 训练时应用自遮蔽，避免使用未来信息
            # 创建滑动窗口索引，遮蔽当前样本及其邻近的时间窗口
            sliding_index = torch.arange(2 * (self.seq_len + self.pred_len) - 1).to(x.device)
            sliding_index = sliding_index.unsqueeze(dim=0).repeat(len(index), 1)
            sliding_index = sliding_index + (index - self.seq_len - self.pred_len + 1).unsqueeze(dim=1)
            
            # 确保索引在有效范围内
            sliding_index = torch.where(sliding_index >= 0, sliding_index, 0)
            sliding_index = torch.where(sliding_index < self.n_train, sliding_index, self.n_train - 1)

            # 创建自遮蔽掩码
            self_mask = torch.zeros((bsz, self.n_train)).to(x.device)
            self_mask = self_mask.scatter_(1, sliding_index, 1.)
            self_mask = self_mask.unsqueeze(dim=0).repeat(self.n_period, 1, 1)
            
            # 应用掩码，将被遮蔽位置的相似度设为负无穷
            sim = sim.masked_fill_(self_mask.bool(), float('-inf'))

        # 重塑相似度矩阵以便Top-K选择
        sim = sim.reshape(self.n_period * bsz, self.n_train)
                
        # 选择Top-K最相似的样本
        topm_index = torch.topk(sim, self.topm, dim=1).indices
        ranking_sim = torch.ones_like(sim) * float('-inf')
        
        # 只保留Top-K样本的相似度分数
        rows = torch.arange(sim.size(0)).unsqueeze(-1).to(sim.device)
        ranking_sim[rows, topm_index] = sim[rows, topm_index]
        
        # 恢复原始形状
        sim = sim.reshape(self.n_period, bsz, self.n_train)
        ranking_sim = ranking_sim.reshape(self.n_period, bsz, self.n_train)

        data_len, seq_len, channels = self.train_data_all.shape
            
        # 计算softmax概率权重
        ranking_prob = F.softmax(ranking_sim / self.temperature, dim=2)
        ranking_prob = ranking_prob.detach().cpu()  # (G, B, T)
        
        # 获取目标序列数据
        y_data_all = self.y_data_all_mg.flatten(start_dim=2)  # (G, T, P*C)
        
        # 使用概率权重对检索到的目标序列进行加权平均
        pred_from_retrieval = torch.bmm(ranking_prob, y_data_all).reshape(self.n_period, bsz, -1, channels)
        pred_from_retrieval = pred_from_retrieval.to(x.device)
        
        return pred_from_retrieval
    
    def retrieve_all(self, data, train=False, device=torch.device('cpu')):
        """
        对整个数据集进行批量检索
        
        参数:
            data: 数据集对象，包含待检索的时间序列数据
            train (bool): 是否为训练模式，默认False
            device: 计算设备，默认为CPU
            
        返回:
            retrievals (torch.Tensor): 所有样本的检索结果
                形状为 (G, N, P, C)，N为总样本数
        
        该方法用于预先计算所有样本的检索结果，以提高训练效率：
        1. 创建数据加载器进行批量处理
        2. 对每个批次调用retrieve方法
        3. 拼接所有批次的结果
        4. 在推理时避免重复计算
        """
        assert(self.train_data_all_mg != None), "必须先调用prepare_dataset方法"
        
        # 创建数据加载器，使用较大的批次大小以提高效率
        rt_loader = DataLoader(
            data,
            batch_size=1024,
            shuffle=False,
            num_workers=8,
            drop_last=False
        )
        
        retrievals = []
        with torch.no_grad():  # 禁用梯度计算以节省内存
            for index, batch_x, batch_y, batch_x_mark, batch_y_mark in tqdm(rt_loader):
                # 对当前批次进行检索
                pred_from_retrieval = self.retrieve(batch_x.float().to(device), index, train=train)
                pred_from_retrieval = pred_from_retrieval.cpu()  # 移回CPU以节省GPU内存
                retrievals.append(pred_from_retrieval)
                
        # 沿批次维度拼接所有检索结果
        retrievals = torch.cat(retrievals, dim=1)
        
        return retrievals