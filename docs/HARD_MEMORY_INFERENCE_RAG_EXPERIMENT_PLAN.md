# 训练困难迁移与单样本 Inference-time RAG：预注册实验方案

> 状态：`[PRE-REGISTERED / NOT RUN]`
>
> 日期：2026-08-26
>
> 配置：[`configs/analysis/hard_memory_inference_rag_poc.yaml`](../configs/analysis/hard_memory_inference_rag_poc.yaml)
>
> 代码：[`tools/run_hard_memory_inference_rag.py`](../tools/run_hard_memory_inference_rag.py)

## 1. 这轮实验只回答什么

本轮不再假设“训练集误差最高的样本就是未来需要增强的样本”，而是依次回答：

1. 训练时间块中发现的困难样本，对更晚验证时间块是否仍有辨识力？
2. 这种迁移性是否随时间、数据集和预测模型变化？
3. 从训练困难样本中进一步筛出的“RAG 可纠正困难样本”，是否比全部困难样本更适合作为 inference-time 记忆？
4. 只观察当前一条历史时，能否用固定的训练期标尺决定是否接受小幅 RAG 修正，同时保护正常样本？

核心假设是：

> 全部训练困难样本不是稳定类别；其中经过严格时间顺序 OOF 验证、能够被检索纠正的部分，才是更可迁移的 RAG 经验。推理时应把它们作为条件记忆，而不是重新定义未来必然困难的区域。

## 2. 数据访问边界

| 阶段 | 可使用历史 | 可使用未来标签 | 作用 | 是否调参 |
|---|---|---|---|---|
| Train rolling OOF | 该折 query 之前的训练历史 | 已成熟的训练 query 未来 | 建困难/可纠正记忆、校准距离和 donor 分散度 | 否，规则已冻结 |
| Validation | 当前单条 validation 历史 | 只在预测完成后评分 | 机制验证和时间迁移分析 | 否 |
| Test | 当前单条 test 历史 | 只在最终冻结后一次评分 | 最终确认 | 否 |

当前 validation 已在旧实验中被多次观察，因此本轮 validation 结果只能算新的机制证据，不能充当完全独立的最终确认。代码默认不执行；即使显式执行，读取 test 仍需要第二个 `--allow-test-labels` 开关。

## 3. 金标准与可部署量

### 3.1 训练困难金标准

在三个严格时间顺序的训练折中，模型只使用 query 之前的数据训练。每折分别将 OOF Base MAE 最高的 20% 标为困难：

```text
train_hard = fold-wise top-20% OOF Base error
```

这避免用模型已经训练过的样本误差定义困难。

### 3.2 RAG 可纠正困难金标准

同一个训练 OOF query 使用当时可见的历史记忆执行 Time-RAG。只有满足下式的困难样本进入可纠正记忆：

```text
train_correctable_hard
  = train_hard
    AND OOF_RAG_error < OOF_Base_error × (1 - 1%)
```

它排除了“虽然困难，但训练检索经验并不能帮助”的样本。

### 3.3 未来困难的两种事后定义

验证和测试都同时报告两种口径：

- `relative hard`：每个连续时间块中 Base 真实误差最高的 20%，用于比较方法对最困难尾部的能力；
- `absolute hard`：超过训练 OOF 误差 80% 分位固定阈值的样本，用于观察未来困难发生率是否从训练期的 20% 漂移。

两种困难标签只用于事后评分，绝不进入当前 query 的检索、门控或融合。

## 4. 实验组合

| 数据集 | 模型 | 主要控制变量 | 作用 |
|---|---|---|---|
| ETTh1 | TSMixer | 开发组合 | 检查机制是否可运行 |
| ETTm2 | TSMixer | 换数据集、模型不变 | 检查跨数据集成立性 |
| ETTm2 | SegRNN | 数据集不变、模型改变 | 检查模型条件性 |

统一窗口为 `seq_len=96`、`pred_len=24`。本轮复用已有冻结 Base 和 train-only rolling OOF 产物，不训练新预测模型，模型参数更新数为 0。

## 5. 方法对照

| 方法 | 记忆 | 当前 query 的处理 | 目的 |
|---|---|---|---|
| Base | 无 | 原预测 | 基线 |
| General-RAG-Fixed | 全部训练窗口 | 所有 query 固定加入最多 10% 检索残差 | 检查无门控平均收益 |
| General-RAG-Gated | 全部训练窗口 | OOF 标尺判断可靠后软修正 | 检查可靠性门控本身 |
| Hard-Memory-RAG | 全部 OOF 困难窗口 | 可靠时软修正 | 检查“困难记忆”是否有效 |
| Correctable-Hard-RAG | OOF 中被 RAG 明确改善的困难窗口 | 可靠时软修正 | 检查筛除不可纠正困难的价值 |
| Dual-Memory-RAG | 全部训练窗口 + 可纠正困难窗口 | 按两库可靠度组合，再软修正 | 主方法 |

所有检索都先在 frozen Base latent 中取候选，再按小时、星期、年内位置和新近度重排。donor 未来只以相对最后观测值的状态转移形式对齐到当前历史的水平和尺度。

单样本可靠度只使用两个量：

1. 当前 latent 到 donor 的距离；
2. donor 后续转移之间的分散度。

二者都映射到 train OOF 经验分布的固定百分位。不会对整个 validation/test 批次做 top-20% 排名。可靠度低于 `0.50` 时 `alpha=0`，预测逐值等于 Base；高于阈值后连续增加，最大为 `0.10`。检索残差还会按当前历史每通道标准差截断，防止少量异常 donor 产生大修正。

## 6. 实验步骤

### 步骤 A：构建时间顺序训练记忆

1. 读取三个已有 train-only rolling OOF 折；
2. 重建每折当时的 past-only 标准化；
3. 用该折 frozen 模型表征和时间戳执行 General Time-RAG；
4. 计算 OOF Base 和原始 RAG 的逐样本 MAE；
5. 生成 `hard`、`correctable-hard` 两类全局训练行号；
6. 只用更早折的困难记忆检索更晚折，得到部署门控所需的距离/分散度标尺。

### 步骤 B：困难性质时间迁移矩阵

先对训练 OOF 和 validation 三个连续块分别比较 Base 误差、latent 支持距离、donor 转移分散度和事后状态转移缺口。前两项预测时可见，最后一项使用真实未来，只用于解释“历史支持改变”还是“条件未来改变”。

将每个训练来源折的困难记忆分别用于三个未来 validation 连续块。每个单元格报告：

- 对未来真实困难的 AUROC 和 AP；
- 距离最近 20% query 的困难富集倍数；
- 该来源记忆对未来困难、正常、全部样本的 MAE 改善；
- 实际激活比例。

这里不比较不同时段样本集合的 Jaccard，因为它们不是同一批样本。比较的是“早期困难记忆能否定位并改善后期困难”。

### 步骤 C：严格单样本 inference-time 比较

对每条 validation 历史独立执行六种方法。阈值、ECDF、最大融合强度均来自训练 OOF 或本文件的固定配置，不使用 validation 其他 query，也不使用 validation 未来。

### 步骤 D：按时间块检查稳定性

除了全体指标，再顺序切成三个连续时间块，检查收益是否由一个局部时段造成，并记录固定训练标尺在未来各块的激活比例变化。

### 步骤 E：冻结后一次 test

只有主方法在 validation 达到预注册门槛，且不再修改记忆定义、检索、阈值、alpha 或截断规则，才复制配置并将 `evaluation.split` 改为 `test`。Test 只执行一次。

## 7. 预注册成功门槛

主方法 `Dual-Memory-RAG` 对每个组合要求：

- relative-hard MAE 改善至少 `0.50%`；
- normal MAE 退化不超过 `0.10%`；
- overall MAE 严格改善；
- 三个组合至少通过两个，其中必须包括一个 ETTm2 组合。

附加机制判断：如果 `Correctable-Hard-RAG` 没有稳定优于 `Hard-Memory-RAG`，则“可纠正筛选”不成立；即使 Dual 方法整体为正，也不能把收益归因于困难记忆筛选。

## 8. 待填充表格

### 表 A：训练 OOF 记忆构成

| 组合 | OOF query 数 | 困难记忆数 | 可纠正困难数 | 可纠正/困难 | OOF Base MAE | OOF General-RAG MAE |
|---|---:|---:|---:|---:|---:|---:|
| ETTh1 × TSMixer | — | — | — | — | — | — |
| ETTm2 × TSMixer | — | — | — | — | — | — |
| ETTm2 × SegRNN | — | — | — | — | — | — |

### 表 B：训练 OOF 与未来困难的性质差异

| 组合 | 时段 | Absolute-hard 占比 | 性质 | 困难均值 | 正常均值 | 困难/正常 | 相对 Train OOF 变化 |
|---|---|---:|---|---:|---:|---:|---:|
| ETTh1 × TSMixer | Train OOF | — | latent 距离 | — | — | — | 基准 |
|  | Validation Block 1 | — | latent 距离 | — | — | — | — |
|  | Validation Block 2 | — | latent 距离 | — | — | — | — |
|  | Validation Block 3 | — | latent 距离 | — | — | — | — |
|  | Train OOF / Validation 1–3 | — | donor 分散度 | — | — | — | — |
|  | Train OOF / Validation 1–3 | — | 事后状态转移缺口 | — | — | — | — |
| ETTm2 × TSMixer | 同上 | — | 同上 | — | — | — | — |
| ETTm2 × SegRNN | 同上 | — | 同上 | — | — | — | — |

这张表用于区分三种情况：未来历史离训练流形更远、相似历史对应的 donor 本身更不一致、或者历史仍相似但实际未来转移变得更陌生。

### 表 C：训练困难向 validation 的时间迁移

| 组合 | 来源训练折 | 目标 validation 块 | AUROC | AP | 最近 20% 困难富集 | 激活率 | 困难 MAE 改善 | 正常 MAE 改善 | Overall MAE 改善 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 × TSMixer | Fold 1 | Block 1 | — | — | — | — | — | — | — |
| ETTh1 × TSMixer | Fold 1 | Block 2 | — | — | — | — | — | — | — |
| ETTh1 × TSMixer | Fold 1 | Block 3 | — | — | — | — | — | — | — |
| ETTh1 × TSMixer | Fold 2 | Block 1–3 | — | — | — | — | — | — | — |
| ETTh1 × TSMixer | Fold 3 | Block 1–3 | — | — | — | — | — | — | — |
| ETTm2 × TSMixer | Fold 1–3 | Block 1–3 | — | — | — | — | — | — | — |
| ETTm2 × SegRNN | Fold 1–3 | Block 1–3 | — | — | — | — | — | — | — |

正式结果 CSV 会保留每个 `来源折 × 目标块` 的完整行；上表可在报告中按需要展开。

### 表 D：Validation 主结果

| 组合 | 方法 | 激活率 | Relative-hard MAE 改善 | Absolute-hard 样本占比 | Absolute-hard MAE 改善 | Normal MAE 改善 | Overall MAE 改善 | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ETTh1 × TSMixer | Base | 0% | 0% | — | 0% | 0% | 0% | — |
|  | General-RAG-Fixed | — | — | — | — | — | — | — |
|  | General-RAG-Gated | — | — | — | — | — | — | — |
|  | Hard-Memory-RAG | — | — | — | — | — | — | — |
|  | Correctable-Hard-RAG | — | — | — | — | — | — | — |
|  | **Dual-Memory-RAG** | — | — | — | — | — | — | — |
| ETTm2 × TSMixer | 同上六种 | — | — | — | — | — | — | — |
| ETTm2 × SegRNN | 同上六种 | — | — | — | — | — | — | — |

### 表 E：连续时间块稳定性

| 组合 | 方法 | Block 1 激活/Overall 改善 | Block 2 激活/Overall 改善 | Block 3 激活/Overall 改善 | 正向块数 |
|---|---|---|---|---|---:|
| ETTh1 × TSMixer | Correctable-Hard-RAG | — | — | — | — |
| ETTh1 × TSMixer | Dual-Memory-RAG | — | — | — | — |
| ETTm2 × TSMixer | Correctable-Hard-RAG | — | — | — | — |
| ETTm2 × TSMixer | Dual-Memory-RAG | — | — | — | — |
| ETTm2 × SegRNN | Correctable-Hard-RAG | — | — | — | — |
| ETTm2 × SegRNN | Dual-Memory-RAG | — | — | — | — |

### 表 F：冻结 Test 结果（现在保持为空）

| 组合 | Relative-hard 改善 | Absolute-hard 占比/改善 | Normal 改善 | Overall 改善 | 正向时间块 | 最终判断 |
|---|---:|---:|---:|---:|---:|---|
| ETTh1 × TSMixer | — | — | — | — | — | 未执行 |
| ETTm2 × TSMixer | — | — | — | — | — | 未执行 |
| ETTm2 × SegRNN | — | — | — | — | — | 未执行 |

## 9. 计划生成的结果与可视化

每个组合执行后写入忽略目录 `outputs/hard_memory_inference_rag/`：

- `method_results.csv`：六种方法 × 四种样本口径 × 全体/三个时间块；
- `property_shift.csv`：训练 OOF 与未来各块的困难性质和 absolute-hard 比例；
- `transfer_matrix.csv`：训练来源折 × 未来目标块的完整迁移结果；
- `activation_by_block.csv`：每种门控的激活率和平均 alpha；
- `predictions.npz`：复核用预测，不进入版本库；
- `figures/method_summary.png`：整体方法对比；
- `figures/hard_transfer_matrix.png`：困难记忆跨时间改善热图；
- `summary.json`：预注册 gate 和数据访问审计。

## 10. 运行方式（本轮不要执行正式命令）

安全查看计划，不加载任何数据、模型或标签：

```bash
uv run python tools/run_hard_memory_inference_rag.py \
  --config configs/analysis/hard_memory_inference_rag_poc.yaml
```

未来确认开始实验后才使用：

```bash
uv run python tools/run_hard_memory_inference_rag.py \
  --config configs/analysis/hard_memory_inference_rag_poc.yaml \
  --execute
```

最终 Test 必须先复制并冻结配置、将 split 改成 `test`，再显式加入：

```text
--execute --allow-test-labels
```

截至本文写入时，没有执行 `--execute`，表 A–F 均为预注册占位符，没有产生新的 validation 或 test 实验结果。
