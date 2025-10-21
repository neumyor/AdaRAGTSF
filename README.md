# RAFT: Retrieval-Augmented Forecasting of Time-series

[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10.0-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

这是RAFT模型的官方PyTorch实现，该论文已被**ICML 2025**接收。RAFT是一种新颖的检索增强时间序列预测方法，通过从历史数据中检索相似模式来提升预测性能。

📄 **论文链接**: [Retrieval-Augmented Forecasting of Time-series (RAFT)](https://arxiv.org/abs/2505.04163)

## 🚀 核心创新

- **检索增强机制**: 从训练数据中检索相似的历史时间序列片段
- **多周期分解**: 支持多尺度周期性模式的捕获和利用
- **高效融合**: 将检索结果与线性预测有效结合
- **即插即用**: 可与现有时间序列预测框架轻松集成

## 🏗️ 项目结构

```
RAFT/
├── layers/
│   └── Retrieval.py          # 检索机制核心实现
├── models/
│   └── RAFT.py              # RAFT模型主体
├── data_provider/           # 数据处理模块
│   ├── data_factory.py      # 数据工厂
│   └── data_loader.py       # 数据加载器
├── exp/                     # 实验管理
│   ├── exp_basic.py         # 基础实验类
│   └── exp_long_term_forecasting.py  # 长期预测实验
├── utils/                   # 工具函数
│   ├── metrics.py           # 评估指标
│   ├── tools.py            # 通用工具
│   └── ...                 # 其他工具
├── run.py                   # 主运行脚本
└── README.md               # 项目说明
```

## 📦 环境要求

### 必需包
- Python >= 3.9.13
- PyTorch >= 1.10.0
- NumPy >= 1.24.3
- tqdm >= 4.65.0
- pandas
- scikit-learn

### 安装依赖
```bash
pip install torch==1.10.0 numpy==1.24.3 tqdm==4.65.0 pandas scikit-learn
```

## 🚀 快速开始

### 1. 数据准备
创建数据目录并放置数据集文件：
```bash
mkdir data
# 将数据集文件放置到 ./data/ 目录下
```

### 2. 基本使用
运行RAFT模型进行时间序列预测：
```bash
python run.py --data ETTh1 --seq_len 96 --pred_len 96 --n_period 3 --topk 20
```

### 3. 主要参数说明
- `--data`: 数据集名称 (ETTh1, ETTh2, ETTm1, ETTm2, custom)
- `--seq_len`: 输入序列长度 (默认: 96)
- `--pred_len`: 预测序列长度 (默认: 96)
- `--n_period`: 使用的周期数量 (默认: 3)
- `--topk`: Top-K检索数量 (默认: 20)
- `--batch_size`: 批次大小 (默认: 32)
- `--learning_rate`: 学习率 (默认: 0.0001)

### 4. 完整示例
```bash
# ETTh1数据集，96->96预测
python run.py --data ETTh1 --seq_len 96 --pred_len 96 --batch_size 32

# ETTm1数据集，336->96预测，使用更多检索样本
python run.py --data ETTm1 --seq_len 336 --pred_len 96 --topk 50
```

## 🔧 模型配置

### 检索参数
- `n_period`: 控制多周期分解的周期数量，影响模型对不同时间尺度模式的捕获能力
- `topk`: Top-K检索数量，决定从训练集中检索多少个最相似的样本
- `temperature`: softmax温度参数，控制检索概率分布的平滑度

### 训练参数
- `train_epochs`: 训练轮数 (默认: 10)
- `patience`: 早停耐心值 (默认: 10)
- `learning_rate`: 学习率 (默认: 0.0001)

## 📊 支持的数据集

- **ETT系列**: ETTh1, ETTh2 (小时级), ETTm1, ETTm2 (分钟级)
- **自定义数据集**: 支持CSV格式的时间序列数据

### 数据格式要求
- CSV文件，第一列为时间戳
- 数值列为时间序列特征
- 支持多变量时间序列

## 🎯 模型架构

RAFT模型包含以下核心组件：

1. **检索工具 (RetrievalTool)**
   - 多周期时间序列分解
   - 相似度计算和Top-K检索
   - 概率加权融合

2. **RAFT模型主体**
   - 线性预测器：提供基础预测能力
   - 检索增强模块：利用历史相似模式
   - 融合层：整合多种信息源

3. **训练策略**
   - 预先计算检索结果以提高效率
   - 自遮蔽机制避免数据泄露
   - 端到端训练优化

## 📈 性能评估

模型使用以下指标进行评估：
- **MAE**: 平均绝对误差
- **MSE**: 均方误差
- **RMSE**: 均方根误差
- **MAPE**: 平均绝对百分比误差
- **MSPE**: 均方百分比误差

## 🤝 致谢

本项目基于 [Time-Series-Library](https://github.com/thuml/Time-Series-Library) 构建，感谢原作者的贡献。

## 📝 引用

如果您在研究中使用了RAFT模型，请引用我们的论文：

```bibtex
@article{raft2025,
  title={Retrieval-Augmented Forecasting of Time-series (RAFT)},
  author={[Authors]},
  journal={International Conference on Machine Learning (ICML)},
  year={2025}
}
```

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件。
