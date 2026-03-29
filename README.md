# RAFLib

RAFLib 是一个面向**时间序列预测**的研究型代码库，核心方向是：

- 多种预测骨干模型（PhaseFormer / PatchTST / SegRNN / TSMixer）
- 检索增强预测（ConcatRetrievalRA / ConcatGateRA）
- 难样本分析与难度感知训练（difficulty pipeline）
- 基于 YAML 的统一实验配置与复现实验流程

> ⚠️ 说明：本 README 已按当前仓库实际结构重写，不再使用旧的 RAFT 项目模板描述。

---

## 1. 当前仓库能力概览

### 已支持模型（`run.py --model`）

- `PhaseFormer`
- `PatchTST`
- `SegRNN`
- `TSMixer`
- `ConcatRetrievalRA`
- `ConcatGateRA`

### 关键机制

- **检索增强**：从历史窗口构建 retrieval cache，检索相似样本辅助预测
- **可插拔骨干**：检索增强模型可挂接不同 backbone
- **难度估计**：支持基于误差的 difficulty 文件与 hard-gate / soft-gate 等策略
- **统一配置**：通过 YAML 分区（experiment/data/model/training/...）驱动训练与测试

---

## 2. 项目结构

```text
RAFLib/
├── configs/                 # YAML 实验配置
├── contracts/               # 协议与抽象定义
├── data/                    # 数据集（本地）
├── data_provider/           # 数据加载与切分
├── exp/                     # 训练/测试实验入口实现
├── layers/                  # 网络层模块
├── models/                  # 模型实现
├── retrieval/               # 检索构建与实现
├── scripts/                 # 批量实验与分析脚本
├── tools/                   # 分析工具与复用函数
├── run.py                   # 主入口（YAML 驱动）
├── requirements.txt
└── result_long_term_forecast.txt
```

---

## 3. 环境安装

建议使用 Python 3.10+（3.9 亦可，按依赖兼容情况调整）。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### PyTorch 说明

`requirements.txt` 当前使用：

- `torch==2.4.1`
- `torchvision==0.19.1`
- `torchaudio==2.4.1`

并默认使用 `cu121` 源。若你的 CUDA 版本不同，请按实际环境修改安装源或版本。

---

## 4. 快速开始

> 本仓库的 `run.py` 采用 **YAML 配置启动**，必须传 `--config`。

### 4.1 训练 PhaseFormer（weather 示例）

```bash
python3 run.py --config configs/weather_phaseformer_192_96.yaml
```

### 4.2 训练 ConcatRetrievalRA（weather 示例）

```bash
python3 run.py --config configs/weather_concatretrievalra_phaseformer_192_96.yaml
```

### 4.3 评估模式（只测试）

在 YAML 中设置：

- `experiment.is_training: 0`
- `checkpoint.eval_checkpoint: <checkpoint路径>`

然后执行：

```bash
python3 run.py --config <your_eval_config.yaml>
```

---

## 5. 数据准备

仓库中已包含多个常见数据文件（如 `data/weather/weather.csv`, `data/ETT/*.csv` 等）。

若使用自定义数据，请在 YAML 的 `data` 区域设置：

- `data`（如 `custom`）
- `root_path`
- `data_path`
- `features` / `target` / `freq`

参考：`configs/concatretrievalra_example.yaml`

---

## 6. YAML 配置约定（核心字段）

`run.py` 会将 YAML 拍平并映射到命令行参数，常见分区如下：

- `experiment`: 任务类型、模型名、训练开关、随机种子等
- `logging`: `log_root`, `log_dir`
- `checkpoint`: `init_checkpoint`, `eval_checkpoint`
- `data`: 数据集配置
- `window`: `seq_len`, `label_len`, `pred_len`
- `training`: epoch、batch size、lr、amp
- `device`: GPU 选择策略
- `retrieval`: cache 路径、embedding 归一化等
- `augmentation`: 数据增强开关
- `model`:
  - `name`
  - `params`
  - （可选）`backbone.model_class` + `backbone.params`（用于检索增强模型）

---

## 7. 输出与日志

默认输出根目录为 `./logs`，通常包含：

- `checkpoints/checkpoint.pth`
- `results/*.npy`（预测、指标、索引、中间结果）
- `log.txt`（训练日志）

检索缓存默认在：

- `./cache/retrieval`

---

## 8. 常用脚本与分析工具

- `scripts/`：批量实验、对比与 sweep
- `tools/`：难度分析、邻居质量分析、embedding 评估、数据导出

工具模块接口文档见：

- `tools/README_TOOLS.md`

---

## 9. 常见问题（FAQ）

### Q1: 运行时报 `python: command not found`
请使用：

```bash
python3 run.py --config ...
```

### Q2: 如何指定 GPU？
在 YAML 的 `device` 区域设置：

- `gpu_auto: false`
- `gpu: 0`（或其他卡号）

### Q3: 如何减少磁盘占用？
主要空间来自 `logs/` 和 `cache/`，可按实验阶段清理历史 `results/*.npy` 与旧 cache。

---

## 10. 许可证

本项目采用 MIT 许可证，见 `LICENSE`。

---

## 11. 致谢

本仓库部分训练/数据流程继承并扩展自时间序列社区常用工程范式（如 Time-Series-Library 风格管线），并在此基础上加入检索增强与难度分析能力。
