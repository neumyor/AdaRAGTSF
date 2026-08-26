# RAFLib

RAFLib 是一个研究型时间序列预测项目，核心问题是：

**检索增强什么时候能改善难样本上的预测效果？**

本项目比较同一数据集、同一预测窗口、同一通道选择、同一评估 split 下的
backbone baseline 和检索增强版本。评估重点不只是整体 MAE/MSE，也包括
top10/top20/top30/top40/top50 等高难度样本桶上的表现。

## 项目包含什么

当前模型组织方式：

- `models/`：只放预测 backbone，包括 `PhaseFormer`、`PatchTST`、`SegRNN`、`TSMixer`
- `retrieval_aug/`：放检索增强预测适配器，目前主入口是 `RetrievalAugmentedForecaster`
- `retrieval/`：放检索构建器、embedding 工厂、FAISS/LanceDB 等检索后端
- `tools/`：放难度生成、难样本分析、实验结果对比等 CLI 工具
- `configs/`：只保留有代表性的实验协议配置，不保存大规模 sweep 配置

重要设计原则：检索增强方法不是 backbone。检索增强实验应声明“适配器 + 内部
backbone”：

```yaml
model:
  name: RetrievalAugmentedForecaster
  backbone:
    model_class: PhaseFormer
```

这样可以清楚表达：同一个 backbone 可以单独训练，也可以被检索增强方法包裹；
同一个检索增强方法也可以搭配不同 backbone。

## 目录结构

```text
RAFLib/
├── run.py                  # YAML 驱动的训练/评估入口
├── configs/                # 代表性配置，不是 sweep 归档
│   ├── baselines/
│   └── retrieval_aug/
├── data_provider/          # 数据加载
├── exp/                    # 训练、验证、测试循环
├── models/                 # 预测 backbone
├── retrieval_aug/          # 检索增强预测适配器
├── retrieval/              # 检索构建器、embedding、FAISS/LanceDB 后端
├── tools/                  # 难度与分析工具
├── scripts/                # 稳定的小型命令封装
├── docs/                   # 设计与流程文档
├── reports/                # 人工整理的研究结论
└── outputs/                # 本地生成产物，git 忽略
```

相关文档：

- `docs/MODEL_CONDITIONED_DATA_GAP_LOG.md`：当前模型 × 数据困难区域、RAG 定向增强协议与结果日志（信息锚点）
- `docs/RAG_AUGMENTATION_RESEARCH_SUMMARY.md`：训练期 RAG 增强为何未能迁移到验证集，以及推理期 RAG 为何有效的易读总结
- `docs/rag_augmentation_report/REPORT.md`：包含汇总结果与四个具体样本可视化的中文 Matplotlib 报告
- `docs/RETRIEVAL_AUGMENTED_TAIL_SYNTHESIS_LOG.md`：早期尾部样本合成历史日志
- `configs/README.md`：配置目录和命名规则
- `scripts/README.md`：脚本封装约定
- `tools/README_TOOLS.md`：分析工具说明
- `AGENT.md`：后续 coding agent 维护规则

## 环境安装

本项目优先使用 `uv` 管理环境。推荐 Python 3.10+。

```bash
cd /home/wangjing/RAFLib
uv venv
uv pip install -r requirements.txt
```

之后通过 `uv run` 执行命令：

```bash
uv run pytest
uv run python run.py --config configs/baselines/weather_phaseformer_192_96.yaml
```

环境注意事项：

- `requirements.txt` 固定了 PyTorch `2.4.1`，并以 CUDA 12.1 wheel 为默认目标。
- 如果机器 CUDA 版本不同，请先安装匹配的 PyTorch wheel，或调整 `requirements.txt`
  中的 PyTorch 安装源。
- 如果没有可用 GPU，在 YAML 中设置 `device.use_gpu: false`。
- 很多单元测试不需要向量检索库，但检索增强实验需要安装所选
  `retrieval_backend` 对应的依赖；当前支持 `faiss` 和 `lancedb`。
- 不要提交 `.venv/`、`outputs/`、`cache/`、checkpoint、`.npy`、`.npz`、
  `.pt`、`.pth` 等本地生成文件。

## 数据准备

当前示例配置默认使用 Weather 数据：

```text
data/weather/weather.csv
```

对应 YAML 字段：

```yaml
data:
  data: custom
  root_path: ./data/weather/
  data_path: weather.csv
  features: M
  target: OT
  freq: h
  channel_limit: -1
```

其中 `features: M` 表示多变量预测，`channel_limit: -1` 表示使用全部加载通道。

## 完整实验流程

标准流程分为四步：

1. 训练 backbone baseline。
2. 用 baseline 的预测误差生成样本难度文件。
3. 训练对应的检索增强模型。
4. 按难度桶比较 baseline 和检索增强模型。

### 1. 训练 Baseline

```bash
uv run python run.py \
  --config configs/baselines/weather_phaseformer_192_96.yaml
```

该示例会训练 Weather 数据集上的 `PhaseFormer` baseline。主要参数由 YAML 控制：

```yaml
experiment:
  model: PhaseFormer
  model_id: weather_phaseformer_192_96
  des: baseline

window:
  seq_len: 192
  label_len: 96
  pred_len: 96

training:
  train_epochs: 10
  batch_size: 32
  learning_rate: 0.001
  loss: MSE
```

默认输出目录：

```text
outputs/runs/<setting>/
├── checkpoints/checkpoint.pth
├── log.txt
└── results/
    ├── test_metrics.npy
    ├── test_pred.npy
    ├── test_true.npy
    ├── test_indices.npy
    ├── val_*.npy
    └── train_*.npy
```

`<setting>` 由 `run.py` 根据任务名、模型 id、模型名、数据集、实验描述、
features、窗口长度和 run index 自动生成。

### 2. 生成难度文件

用 baseline checkpoint 生成每个样本的难度：

```bash
uv run python tools/generate_difficulty.py \
  --config configs/baselines/weather_phaseformer_192_96.yaml \
  --checkpoint outputs/runs/<baseline-setting>/checkpoints/checkpoint.pth \
  --dataset weather \
  --output-dir outputs/difficulty \
  --metric mae
```

输出文件：

```text
outputs/difficulty/weather_train_error_difficulty.npy
outputs/difficulty/weather_val_error_difficulty.npy
outputs/difficulty/weather_test_error_difficulty.npy
outputs/difficulty/weather_train_error_channel_difficulty.npz
outputs/difficulty/weather_val_error_channel_difficulty.npz
outputs/difficulty/weather_test_error_channel_difficulty.npz
```

`*_error_difficulty.npy` 是两列数组：

```text
[sample_index, normalized_difficulty]
```

常用参数：

```bash
--metric mae|mse
--splits train val test
--device cpu|cuda:0
--batch-limit N
```

### 3. 训练检索增强模型

```bash
uv run python run.py \
  --config configs/retrieval_aug/weather_phaseformer_context_concat_192_96.yaml
```

检索增强配置使用 `RetrievalAugmentedForecaster`，并在 `model.backbone` 中声明
内部 backbone：

```yaml
model:
  name: RetrievalAugmentedForecaster
  params:
    enc_in: 21
  backbone:
    model_class: PhaseFormer
    params:
      enc_in: 21
  retrieval_aug:
    retrieval_aug_method: context_concat
    fusion_layout: in_context
    concat_norm_mode: none
    retrieval_backend: faiss
    retrieval_backend_params:
      index: flat
      strict_history_only: false
      strict_timestamp_filter: true
    embedding_model:
      type: tail_focus
      keep_steps: 32
  gate:
    difficulty_mode: original
```

当前正式支持的检索增强方法：

```text
retrieval_aug_method: context_concat
```

`fusion_layout` 控制拼接顺序：

```text
in_context:    [邻居历史, 邻居未来, 当前历史]
standard_rag:  [当前历史, 邻居历史, 邻居未来]
history_align: [邻居历史, 当前历史, 邻居未来]
no_future:     [邻居历史, 当前历史]
```

`concat_norm_mode` 控制拼接上下文的归一化：

```text
none
local_revin
global_revin
```

如果要使用难度门控，可设置：

```yaml
model:
  gate:
    difficulty_mode: difficulty-hard-gate
    difficulty_results_dir: outputs/difficulty
    difficulty_file_suffix: error_difficulty
    difficulty_dataset_label: weather
```

模型会查找类似下面的文件：

```text
outputs/difficulty/weather_train_error_difficulty.npy
outputs/difficulty/weather_val_error_difficulty.npy
outputs/difficulty/weather_test_error_difficulty.npy
```

### 4. 难样本分析

baseline 和 retrieval run 都产生 `results/` 后，执行：

```bash
scripts/run_hard_sample_report.sh \
  weather \
  outputs/runs/<baseline-setting>/results \
  outputs/runs/<retrieval-setting>/results \
  outputs/difficulty/weather_test_error_difficulty.npy \
  outputs/reports/weather_hard_samples.json \
  10 20 30 40 50
```

该脚本会按照 baseline 生成的测试集难度文件排序，比较最难 top-k percent 样本上
baseline 和检索增强模型的 MAE/MSE。

## 只评估不训练

如果只想加载 checkpoint 做测试，配置：

```yaml
experiment:
  is_training: 0

checkpoint:
  eval_checkpoint: /absolute/or/relative/path/to/checkpoint.pth
```

然后运行：

```bash
uv run python run.py --config path/to/eval_config.yaml
```

如果想从已有 checkpoint 初始化后继续训练，配置：

```yaml
checkpoint:
  init_checkpoint: /path/to/checkpoint.pth
```

## 缓存机制

项目中主要有三类产物。

### 训练输出

训练会把 checkpoint、日志和预测结果写到 `outputs/runs/`。训练不会自动 resume；
如果要从旧权重初始化，需要显式设置 `checkpoint.init_checkpoint`。

### 检索缓存

检索增强模型会在训练前自动构建检索缓存。缓存目录由 YAML 控制：

```yaml
retrieval:
  retrieval_cache_dir: ./cache/retrieval
  retrieval_cache_payload: minimal
  kb_stride: 4
  max_encode_batch: 2048
  retrieval_query_batch_size: 32
  normalize_embeddings: false
  precompute_engine: auto
  tensor_exact_channel_batch_size: 16
```

`retrieval_cache_payload` 控制落盘内容：

- `minimal`：默认训练/评估模式，只保存 train corpus、时间戳元数据和
  train/validation/test 的预计算邻居索引。
- `analysis`：额外保存完整 split 窗口张量，用于 `get_sample_with_neighbors()`
  这类邻居检查工具；体积明显更大。

如果所需缓存文件都存在，会直接复用。删除 `cache/retrieval/` 下对应文件即可
强制重建。`minimal` 和 `analysis` 使用不同 cache namespace，避免训练缓存被
分析工具误读。

缓存签名包含核心检索字段，例如 `seq_len`、`pred_len`、通道数、`kb_stride`、
`topk`、归一化模式、embedding 标识和检索后端。

当前正式检索构建器是 `causal_retrieval_builder.py`。它负责时间戳因果约束、
缓存组织和 split 预计算；具体向量检索由 `retrieval_backend` 选择。当前默认
backend 是 `faiss`，它通过时间戳后过滤保证检索邻居满足
`corpus_timestamp < query_timestamp`。

`precompute_engine` 控制离线邻居缓存的生成方式：

- `auto`：默认值。对于 flat L2 检索，使用张量化 exact Top-K 一次处理多个通道，
  避免为每个通道分别发起小查询；这也是 Traffic 这类 862 通道数据集的推荐路径。
- `backend`：强制逐通道调用所选 `retrieval_backend`，用于验证真实后端语义或
  使用非 flat L2 索引。
- `tensor_exact`：强制使用张量化 exact Top-K。

`tensor_exact_channel_batch_size` 控制一次并行处理多少个通道。显存不足时调小；
GPU/CPU 内存充足时可调大以减少 Python 调度开销。训练 forward 也会复用预计算
邻居索引，并按 batch 一次性 gather 所有通道的邻居窗口，避免在 forward 中逐通道
循环制造 CPU 与小张量瓶颈。

ETTh1 上的真实后端基准见
`reports/retrieval_backend_etth1_benchmark.md`；当前常规实验仍推荐使用
`faiss`。

也可以切换到真实 LanceDB 后端：

```yaml
model:
  retrieval_aug:
    retrieval_backend: lancedb
    retrieval_backend_params:
      uri: ./cache/lancedb
      strict_timestamp_filter: true
      batch_search: exact
      defer_table_writes: true
    retrieval_query_batch_size: 1024
```

一次合成数据回测中，`minimal` cache 相比 `analysis` cache 从 2.866MB 降到
0.381MB，减少约 86.71%，加载时间从约 7.2ms 降到 0.7ms。实际收益会随
split 长度、窗口长度、通道数和 `kb_stride` 改变。

### 难度文件与分析报告

难度生成和 hard-sample report 没有智能缓存机制。脚本会读取已有输入，并覆盖写出
目标文件。

## 测试与仓库卫生

修改代码后至少运行：

```bash
uv run pytest
git diff --check
```

测试应尽量保持 CPU 友好，不依赖完整训练流程。实验产生的 checkpoint、预测文件、
检索缓存和报告草稿应放在 `outputs/` 或 `cache/` 等 git 忽略目录中。

## License

MIT. See [LICENSE](LICENSE).
