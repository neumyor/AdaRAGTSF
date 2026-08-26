# RAG 长尾时间序列数据合成：实验主日志

> 本文件是项目转向“检索增强的少样本/长尾数据合成”后的**唯一信息锚点**。
> 新假设、实验协议、运行状态、结果与结论应先更新到这里，再同步到其他报告。

## 0. 日志状态

| 字段 | 当前值 |
|---|---|
| 最后更新 | 2026-08-24 |
| 当前阶段 | E1C test no-go 保持不变；E1D–E1F 已完成 validation-only 尾部检测与合成机制诊断 |
| 旧方向 | 推理时把检索历史拼接到预测模型输入，改善难样本预测 |
| 新方向 | 训练时检索相似案例并合成长尾样本；最终预测模型推理时不需要检索 |
| 第一验证数据集 | ETTh1 |
| 第一预测器 | TSMixer，`seq_len=96`，`pred_len=24` |
| 当前最重要结论 | ensemble disagreement + nonlinear history score 已显著改善尾部识别；低权重、小扰动合成消除了大部分退化，但仍未产生稳定且独立于 replay 的训练收益 |

状态标签统一使用：

- `[OBSERVED]`：可由当前本地 artifact 复核的既有结果。
- `[LEGACY]`：历史文档中的定性结果，原始 artifact 不完整，不作为新论文主证据。
- `[PLANNED]`：已预注册但尚未执行。
- `[RUNNING]`：正在执行。
- `[FAILED]`：执行失败或未达到预注册门槛；保留原因。
- `[STOPPED]`：前置 gate 未通过，按预注册流程不继续后续阶段。
- `[CONFIRMED]`：经多随机种子和公平对照复核的结果。

结果记录纪律：`PENDING` 不能被解释为 0，也不能写入摘要结论；测试集只在方案和超参数冻结后评估一次。

## 1. 新研究问题与可检验主张

### 1.1 一句话故事

在训练分布稀疏、预测困难的时间序列区域，用 RAG 从**训练集**检索结构相似的历史案例，以这些案例为约束生成连贯且非重复的监督窗口，补足长尾数据；随后在增强后的数据集上训练普通预测模型，在**不增加推理成本**的前提下改善长尾预测。

这里的 RAG 指 `retrieve -> align -> synthesize -> filter`，不是把文本知识喂给大语言模型。

### 1.2 主张边界

计划验证的主张是：

> 在预测架构、参数量、优化步数和测试协议相同的条件下，面向训练集长尾区域的检索约束合成，比重复采样、通用增强和随机邻居合成更能降低长尾测试误差，同时不显著损害整体与头部样本表现。

目前**不能**声称这个主张成立。既有检索预测结果只说明“相似历史案例包含可利用信号”和“收益集中在部分难样本”，是新方向的动机证据，不是数据合成有效性的证据。

### 1.3 核心假设

| ID | 假设 | 反证条件 |
|---|---|---|
| H1 | 训练集的低密度/高 OOF 误差区域对应更差的测试表现 | 长尾分数与测试误差无稳定关系，或只反映时间位置 |
| H2 | 真实近邻的未来演化比随机邻居更接近目标未来 | 近邻未来误差不优于随机/季节性对照 |
| H3 | 检索约束合成能提高长尾覆盖且保持局部真实性 | 合成样本近乎复制，或偏离真实流形、破坏跨通道关系 |
| H4 | 尾部定向合成优于等预算的重复采样、通用增强和随机邻居合成 | B6 未稳定超过 B2/B3/B4 |
| H5 | 收益来自训练数据补全，而不是额外模型容量、训练步数或测试信息 | 固定步数/同架构后收益消失，或存在数据泄漏 |
| H6 | 模型分歧与非线性 history-only 特征能稳定识别预测困难尾部 | 时间留出确认段的相关性/recall 不优于旧 Ridge |
| H7 | 保护真实样本曝光、降低辅助权重并过滤不一致邻居后，合成监督能优于 real-only 与等权 replay | 改善不稳定、置信区间跨 0，或不优于 replay |

## 2. 当前项目已经告诉了我们什么

### 2.1 可复核的代表性设定 `[OBSERVED]`

以下是当前工作区中三组可直接复核的代表性运行，不与历史大表混用：

- 数据集：ETTh1、ETTm1、Weather，多变量预测。
- backbone：TSMixer；输入 96，预测 24；训练 1 epoch；seed 2026。
- 指标位于标准化尺度，`inverse=false`。
- 旧检索模型：`no_future`、top-1、`tail_focus=last24`、`tensor_exact`、无 difficulty gate。
- knowledge-base stride：ETTh1 为 8，ETTm1/Weather 为 16。
- 旧融合方式：邻居历史 96 与当前历史 96 拼接，检索模型实际接收长度 192。

配置来源：

- [`resources_etth1_tsmixer_96_24.yaml`](../configs/baselines/resources_etth1_tsmixer_96_24.yaml)
- [`resources_ettm1_tsmixer_96_24.yaml`](../configs/baselines/resources_ettm1_tsmixer_96_24.yaml)
- [`resources_weather_tsmixer_96_24.yaml`](../configs/baselines/resources_weather_tsmixer_96_24.yaml)
- [`resources_etth1_tsmixer_context_concat_96_24.yaml`](../configs/retrieval_aug/resources_etth1_tsmixer_context_concat_96_24.yaml)
- [`resources_ettm1_tsmixer_context_concat_96_24.yaml`](../configs/retrieval_aug/resources_ettm1_tsmixer_context_concat_96_24.yaml)
- [`resources_weather_tsmixer_context_concat_96_24.yaml`](../configs/retrieval_aug/resources_weather_tsmixer_context_concat_96_24.yaml)

### 2.2 全测试集结果 `[OBSERVED]`

正数表示旧检索预测相对 baseline 改善，计算式为
`100 * (baseline - retrieval) / baseline`。

| 数据集 | N | Baseline MAE | Retrieval MAE | MAE 改善 | Baseline MSE | Retrieval MSE | MSE 改善 | 样本级 MAE 胜率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 2,857 | 0.503487 | 0.474652 | +5.727% | 0.564254 | 0.473201 | +16.137% | 71.58% |
| ETTm1 | 11,497 | 0.365840 | 0.371303 | -1.493% | 0.307372 | 0.302828 | +1.478% | 43.69% |
| Weather | 10,516 | 0.180998 | 0.177749 | +1.795% | 0.119753 | 0.118317 | +1.199% | 55.29% |

源 artifact 是相应 `outputs/runs/.../results/test_{pred,true}.npy`；运行目录可由上述配置的 `experiment.model_id` 唯一定位。

### 2.3 难样本桶结果 `[OBSERVED]`

ETTh1 使用全部 2,857 个测试窗口；ETTm1 和 Weather 的已有分析各抽样 3,000 个窗口。因此后两者的“整体”数值与上一表略有差异。

| 数据集 | 分桶标准 | 桶 | MAE 改善 | MSE 改善 |
|---|---|---:|---:|---:|
| ETTh1 | 全部样本 | 100% | +5.727% | +16.137% |
| ETTh1 | 可部署 TS-Hardness | top 10% | +5.178% | +16.045% |
| ETTh1 | 测试真误差 oracle，仅诊断 | top 10% | +9.052% | +20.213% |
| ETTm1 | 抽样整体 | 100% | -1.513% | +1.620% |
| ETTm1 | 可部署 TS-Hardness | top 10% | +0.589% | +6.801% |
| ETTm1 | 测试真误差 oracle，仅诊断 | top 10% | +3.413% | +7.595% |
| Weather | 抽样整体 | 100% | +1.897% | +1.296% |
| Weather | 可部署 TS-Hardness | top 10% | +4.032% | +6.126% |
| Weather | 测试真误差 oracle，仅诊断 | top 10% | +4.450% | +3.579% |

源 artifact：

- [`retrieval_gain_by_hardness_etth1_tsmixer_96_24.json`](../outputs/reports/retrieval_gain_by_hardness_etth1_tsmixer_96_24.json)
- [`retrieval_gain_by_hardness_ettm1_tsmixer_96_24.json`](../outputs/reports/retrieval_gain_by_hardness_ettm1_tsmixer_96_24.json)
- [`retrieval_gain_by_hardness_weather_tsmixer_96_24.json`](../outputs/reports/retrieval_gain_by_hardness_weather_tsmixer_96_24.json)

### 2.4 长尾识别能力 `[OBSERVED]`

| 数据集 | TS-Hardness 与 baseline 真误差的 Spearman | 仅 local-risk 的 Spearman | TS-Hardness top-10% recall | local-risk top-10% recall |
|---|---:|---:|---:|---:|
| ETTh1 | 0.3934 | 0.4288 | 0.3042 | 0.3217 |
| ETTm1 | 0.4771 | 0.4867 | 0.3000 | 0.2867 |
| Weather | 0.3327 | 0.3377 | 0.1567 | 0.1767 |

这说明当前难度分数有中等但不充分的排序信息；简单 local-risk 有时比复合分数更强。新实验不应只依赖一个“难度”定义，也不能用测试真误差选择训练样本。

### 2.5 “困难”不等于“检索受益” `[OBSERVED]`

使用 prediction-delta 特征的 learned ridge selector，与真实 retrieval gain 的 Spearman 相关分别为：ETTh1 `0.2548`、ETTm1 `0.0735`、Weather `0.1798`。固定 TS-Hardness 与 gain 的相关约为 `0.170`、`0.093`、`0.174`。

含义：直接学习“哪个测试样本该启用检索”的跨数据集稳定性弱，尤其是 ETTm1。新方向应把检索信号用于**训练集局部补全**，并以最终预测效果检验，而不是继续把主要赌注放在推理时二元路由器上。

### 2.6 必须正视的旧实验混杂因素 `[OBSERVED]`

旧 `no_future` 检索仍把 `[neighbor history(96), current history(96)]` 拼接为长度 192，而 baseline 输入长度为 96。TSMixer 参数量随序列长度变化：

| 数据集组 | Baseline 参数量 | Retrieval 参数量 |
|---|---:|---:|
| ETTh1 / ETTm1 | 9,087 | 17,631 |
| Weather | 9,997 | 18,541 |

因此，旧结果不能严格区分“检索信息”“更长上下文”和“更多参数”的贡献。新故事的重要优势是：所有组最终都训练并评估同一个 96→24 模型，推理输入、参数量和延迟天然相同；同时还必须固定 optimizer update 数，排除合成组多训练的影响。

### 2.7 检索基础设施 `[OBSERVED]`

ETTh1 后端基准中，FAISS 为 `3.7491 s / 6.628 MB`，优化后的 LanceDB exact batch（query batch 1024）为 `3.1828 s / 7.412 MB`；逐 query LanceDB 为 `78.8575 s`，批处理快约 24.8 倍。因果检查通过，测试 top-1 与参考结果重合约 99.96%。

这支持复用现有检索工程，但不构成预测或数据合成有效性的证据。详见 [`retrieval_backend_etth1_benchmark.md`](../reports/retrieval_backend_etth1_benchmark.md)。

### 2.8 从既有结果得出的研究决策

1. ETTh1 是最合适的第一 proof-of-concept：旧信号最强，可先验证机制是否成立。
2. ETTm1 是必要压力测试：旧方法整体 MAE 退化，但 hard top-10% 转正，最能检验“只补尾部”是否比“处处增强”合理。
3. Weather 用于多通道与弱整体增益检验，不在第一轮增加过多搜索成本。
4. `no_future` 已说明仅靠邻居历史就有信号；合成阶段可以使用**训练样本**的历史与标签未来，但不能接触验证/测试未来。
5. 旧 hardness 只适合作为候选尾部信号。首轮必须分别报告低密度尾部、OOF 困难尾部以及二者交集。
6. 历史状态页中的 Traffic/Electricity 等结论标为 `[LEGACY]`，在 artifact 补齐前不用于新主张：[`EXPERIMENT_STATUS.md`](EXPERIMENT_STATUS.md)。

## 3. 长尾的操作性定义

连续时间序列没有天然类别频次，“少样本/长尾”必须在训练集窗口空间中定义。首轮并行保留三种概念，不提前揉成一个不可解释的分数。

### 3.1 分布稀有度 `R_density`

对训练窗口历史 `X_i` 计算表征 `z_i`，排除与自身时间重叠的候选后，用第 k 个近邻距离或局部平均距离表示低密度程度：

```text
R_density(i) = mean_distance(z_i, k nearest non-overlapping train windows)
```

首轮 `k=8`。分数仅在训练集上拟合并确定分位点，再把同一规则应用到 val/test。需同时报告每个窗口的有效非重叠近邻数，防止滑窗重叠制造“伪样本丰富”。

### 3.2 可学习困难度 `R_oof`

把真实训练区间按时间块切成 expanding/blocked folds。每一折只用更早的块训练轻量 baseline，预测后续块，获得 out-of-fold MAE：

```text
R_oof(i) = MAE(y_i, baseline_oof(x_i))
```

不得使用在同一窗口上拟合过的模型误差，也不得用测试误差定义训练尾部。最早、没有足够历史可供训练的 warm-up 块不参与 OOF 尾部标注。再用训练集 OOF 误差作为监督，拟合只读取历史窗口的 hardness estimator `h_oof(X)`；val/test 的可部署 `hard-tail` 由该估计器和 train 冻结阈值确定，不读取 val/test 标签。测试真误差桶另列为 post-hoc oracle。

为降低一次训练噪声，初期用 3 个时间 fold；正式实验用 5 个 fold，或先证明 3-fold 排序已经稳定。

### 3.3 业务/动态稀有度 `R_event`

作为解释性分组而非首轮生成门控，包括：极值幅度、高波动、突变、稀有趋势/季节组合。它回答收益是否真的落在关心的动态上，但不替代 H1/H2 的密度与困难定义。

### 3.4 首轮尾部组

固定报告：

- `density-tail`: `R_density` top 20%。
- `hard-tail`: `R_oof` top 20%。
- `rare-hard`: 两者 top 20% 的交集。
- `head`: 两个分数都不在 top 20%。
- 灵敏度分析：top 10% / 20% / 30%，不得只挑最好分位点。

## 4. 候选方法：Retrieve–Align–Synthesize–Filter

每个监督窗口写作 `W_i=[X_i,Y_i]`，其中 `X_i` 长 96，`Y_i` 长 24。合成只发生在真实训练 split 内。

### 4.1 Retrieve

对尾部 seed 的**完整多变量历史窗口**检索 top-k 训练邻居，首轮 `k=8`。所有通道共享同一组邻居，避免逐通道检索后拼出不存在的跨变量关系。

候选必须满足：

- 来自真实训练集；
- 与 seed 的时间间隔至少为 `seq_len + pred_len = 120`；
- 不与 seed 共享原始时间点；
- 若做因果生成，只允许邻居结束时间早于 seed 起点；首轮同时记录 `train-only non-overlap` 和更严格 `causal` 两种池的覆盖率，主实验优先 causal。

### 4.2 Align

对邻居的 `[X,Y]` 一起做同一种对齐，不能只对齐历史后原样复制未来。对齐参数只能从两者的历史 `X` 估计，再把同一变换应用到相应的 `X` 和 `Y`，防止未来标签反向改变合成输入。首轮采用可逆的局部 location-scale 对齐；趋势对齐仅在消融中加入，避免过度工程化。

### 4.3 Synthesize

最小可行版本使用局部检索混合，不先上 diffusion：

```text
W_syn = lambda * W_seed
      + (1 - lambda) * sum_j alpha_j * Align(W_neighbor_j)
      + epsilon
```

- `lambda ~ Uniform(0.6, 0.9)`，确保合成样本仍围绕尾部 seed。
- `alpha ~ Dirichlet(1)`，在 top-k 邻居上归一化；首轮每次随机选 2–4 个邻居参与。
- `epsilon` 为低幅、平滑的局部残差噪声；幅度从训练残差估计，候选为局部标准差的 0%、1%、3%。
- 同一混合权重用于所有通道；历史和未来作为一个窗口一起变换。
- scaler 只在**真实训练集**拟合；合成样本不能重新影响归一化统计量。

若该简单版本不能超过强对照，不进入条件 VAE/diffusion。只有在 H2/H3/H4 初步成立后，才考虑学习
`p([X,Y] | tail seed, retrieved train examples, time condition)`。

### 4.4 Filter

每个合成样本至少通过：

1. 数值有限、形状和时间对齐正确；
2. 单变量范围与多变量相关结构不过度越界；
3. 到最近真实训练窗口的距离不接近 0，排除复制；
4. 到 seed 邻域的距离不超过训练局部分布阈值，排除离群幻觉；
5. 记录 seed ID、neighbor IDs、时间范围、随机种子、混合权重和生成器版本。

## 5. 公平性与泄漏协议

这些规则是结果可用的前置条件，而不是结果出来后的补充检查。

1. 保持数据集原始 chronological train/val/test 边界；不随机打散原始时间点。
2. 检索库、tail detector、OOF 模型、生成器、scaler 和过滤阈值都只接触真实 train。
3. val 只用于选固定的合成设置和 early stopping；test 不参与样本选择、阈值、检索或生成。
4. val/test 永远保持真实且不增强；合成样本只加入 train。
5. 主比较使用完全相同的预测器结构、输入 96、输出 24、batch size 和参数量。
6. 主比较固定 optimizer updates；固定 epoch 只作为补充结果，因为增强数据会改变每个 epoch 的步数。
7. B0 之外的每组加入相同数量的额外样本；不让 B6 通过更大预算获胜。
8. 滑窗相关性用时间块 bootstrap 计算置信区间，不能把窗口当作独立同分布样本做普通 t-test。
9. 所有 artifact 带 dataset/split/seed/config hash/git commit；合成 lineage 可回溯。
10. 任何使用测试真误差定义的 oracle 桶只能标为 `post-hoc diagnostic`，不能称为可部署长尾识别。

## 6. 分阶段实验步骤

### E0：零训练成本的邻居效用审计 `[OBSERVED]`

目的：在编写生成器前判断“历史相近是否意味着未来可迁移”。分成两部分：已有
`test_neighbor_fut.npy` 只做冻结的回顾性诊断，不能驱动参数或 go/no-go；真正的 go/no-go 审计在 train/val 上重建，只使用 train 检索库。

步骤：

1. E0a（回顾性）：对齐当前 test run 的 `test_true.npy`、`test_neighbor_fut.npy`、indices 和 hardness artifact，只记录一次结果。
2. E0b（决策用）：以真实 train 建库，为 train OOF/val 查询生成 top-k 邻居及未来；val 只做评估，不进入检索库。
3. 计算真实 top-1/top-k 邻居未来相对目标未来的 MAE/MSE。
4. 构造等量 random-neighbor、seasonal-naive 和 seed last-value 对照。
5. 按 density 与 `h_oof(X)` 分桶；测试真误差 oracle 只出现在 E0a 的解释表。
6. 计算历史距离与未来 transfer error 的 Spearman，以及真实近邻超过随机邻居的样本比例。

Go 条件以 E0b val 为准：真实近邻未来 MAE 至少比随机邻居低 5%，且在 ETTh1 尾部方向一致。实际结果为整体 `+20.462%`、density top-20% `+21.472%`，gate 通过。注意 seasonal-naive 的 MAE `0.447567` 仍优于 retrieved top-k 的 `0.577482`；因此本结果只证明检索相关性，不把邻居未来宣称为预测器。

### E1：ETTh1 最小可行训练验证 `[FAILED]`

目的：以最少计算回答 B6 是否可能优于“只是多看几次尾部样本”。

步骤：

1. 用真实 train 拟合 scaler，生成非重叠窗口及 3-fold blocked OOF 误差。
2. 计算 `R_density`、`R_oof`，冻结 top-20% 阈值。
3. 对 `rare-hard` 优先、其余 tail 次优先分配合成预算，生成 1×tail 数量的样本。
4. 运行 B0、B1、B2、B3、B4、B6，先用 seeds `2024/2025/2026`。
5. 用 val 冻结一个设置；仅当预注册门槛基本满足时才评估 test。
6. 记录 overall/tail/head 指标、训练时间、重复率与 block-bootstrap 置信区间。

最终 E1C 已执行 B0–B6 × seeds `2024/2025/2026`。B6 相对 B1 的 overall MAE、rare-hard MAE/MSE 分别为 `-1.430%/-0.883%/-0.973%`，只有 1/3 seeds 的 rare-hard MAE 方向为正，未达到任何主要成功门槛。完整结果见第 9、10、11 节。

### E1-opt：尾部检测与合成机制诊断 `[OBSERVED]`

用户授权在 E1C no-go 后继续改进，但为避免反复使用既有 test，E1D–E1F **从未加载 test split**。ETTh1 validation 按时间切为 development 1,368 窗口、120-window gap、confirmation 1,369 窗口；所有候选只在 development 选择，三 seeds 只在 confirmation 做一次确认。

改进步骤：

1. 尾部特征加入 level/scale、近期状态漂移、趋势、自相关、季节差分，以及 last/seasonal/trend 三种无标签预测器的分歧。
2. 比较 Ridge、ExtraTrees、Histogram Gradient Boosting、三模型 TSMixer ensemble disagreement、retrieval disagreement 与排序融合。
3. 检测器按 development 内三个连续时间子块的**最差 Spearman**选择，降低单一时期偶然领先。
4. 合成只使用训练标签筛选 top-8 中未来形状最一致的因果邻居；插值幅度从原来的 10%–40% 收缩到 5%–20%。
5. 每个 optimizer update 始终保留 256 个真实样本，再加 64 个辅助样本；replay 与 synthesis 使用相同权重，避免合成样本替换真实曝光。
6. 依次筛选辅助权重 `0.25 -> 0.01/0.025/0.05/0.10/0.25`、训练 seed 来源，以及 mixed/seed-preserving/level-shifted 三种 target 构造。

最终 E1F 检测器在 confirmation 上达到 Spearman `0.5409`、top-20 recall `0.4635`，旧 Ridge 为 `-0.0941/0.1314`，H6 通过。最终合成相对 real-only 的 overall/tail MAE 仅改善 `0.1138%/0.0503%`，tail block-bootstrap 95% CI `[-0.1080%,0.2418%]`，且仅 1/3 seeds 改善；H7 未通过。

### E2：机制与预算消融 `[STOPPED]`

仅当 E1 出现可信正信号后执行：

- 合成预算：tail 数量的 `0.5x / 1x / 2x`。
- 尾部选择：density-only / OOF-hard-only / rare-hard union / all-sample。
- 检索：真实 top-k / random / seasonal / 无邻居。
- 生成：duplicate / jitter / global mixup / retrieve-mix / retrieve-mix+filter。
- 邻居约束：non-overlap / causal。
- 将最佳设定扩展为 5 seeds，并报告均值、标准差和 95% block-bootstrap CI。

E1C gate 未通过，因此没有运行原 E2 的 `0.5x/1x/2x` 合成预算、diffusion 或五种子确认。后续 E1-opt 仅在 validation 内诊断 detector、辅助损失权重和简单 target 构造，不改变该预注册 no-go 决策。

### E3：外部有效性 `[STOPPED]`

按顺序执行，避免过早铺开：

1. ETTm1：检验尾部定向合成能否修复旧方法“整体 MAE 负、hard-tail 正”的冲突。
2. Weather：检验高维多变量一致性和弱信号场景。
3. PatchTST：检验是否跨 backbone；预测器仍保持各组同架构。
4. `pred_len=96`：检验较长预测范围；在 24 步结论冻结之后再做。

由于 ETTh1 proof-of-concept 未成立，没有把负信号扩展到 ETTm1/Weather/PatchTST，以免进行无依据的大规模搜索。

## 7. 实验组与固定设定

### 7.1 对照矩阵

| ID | 训练集处理 | 要排除/验证的解释 | 状态 |
|---|---|---|---|
| B0 | 仅真实训练数据 | 标准 baseline | `[OBSERVED]` |
| B1 | 仅真实数据，但匹配 B6 的 optimizer updates | 收益是否只是多训练 | `[OBSERVED]` |
| B2 | 重复采样同一批 tail seed，等预算 | 收益是否只是重加权/过采样 | `[OBSERVED]` |
| B3 | tail 上做通用增强，等预算；val 选择 global mixup | 通用增强是否已经足够 | `[OBSERVED]` |
| B4 | tail + 随机邻居合成，等预算 | 检索邻居本身是否重要 | `[OBSERVED]` |
| B5 | 所有样本都做检索合成，等总预算 | 尾部定向是否重要 | `[OBSERVED]` |
| B6 | tail-only retrieve-align-synthesize-filter | 候选方法 | `[FAILED]` |

B0 与 B1 都必须保留：B0 表示常规训练基线，B1 是主要公平性对照。主论文比较为 B6 vs B1/B2/B3/B4，而不是只报 B6 vs B0。

### 7.2 E1 冻结设定

| 维度 | 设定 |
|---|---|
| Dataset | ETTh1，原始 chronological split |
| Task | multivariate forecasting |
| Window | 96 history → 24 future，`label_len=48` |
| Predictor | TSMixer；所有组参数完全相同 |
| Loss | MSE；同时报告 MAE/MSE |
| Seeds | 初筛 2024、2025、2026；确认扩为 5 seeds |
| Tail | density top20%、OOF-hard top20%、交集单独报告 |
| OOF | 3 blocked expanding folds；仅真实 train；`h_oof(X)` 外推到 val/test |
| Retrieval | global joint-multichannel；top-k=8；优先 causal；至少 non-overlap |
| Synthesis | `lambda U(0.6,0.9)`；2–4 neighbors；Dirichlet weights；1×tail budget |
| Normalization | scaler 仅由真实 train 拟合 |
| Training fairness | 相同 optimizer update 数；记录 batch 中真实/合成比例 |
| Selection | val 选择一次设置，冻结后 test 一次 |

E1 已在运行前冻结到 [`etth1_tsmixer_rag_tail_96_24.yaml`](../configs/synthesis/etth1_tsmixer_rag_tail_96_24.yaml)：Adam、learning rate `1e-3`、batch size `256`、主公平比较 `1,000` optimizer updates、无 scheduler、无 early stopping。B0 使用 30 个完整 epoch（实际 1,020 updates）表示常规 epoch baseline，B1–B6 严格使用 1,000 updates，并统一采用 shuffle 后无放回循环、跨周期补齐 batch。OOF 每折 300 updates；训练 seed 的 hard-tail 直接使用 blocked OOF 真误差，history-only Ridge 只用于 val/test 分组。B3 只用 seed 1337 的 val 在 jitter/scaling/global-mixup 中选择一次，冻结后才运行三 seeds 和 test。合成残差噪声首轮固定为 0。

### 7.3 E1-opt validation-only 固定设定

| 维度 | 设定 |
|---|---|
| Split discipline | val development 1,368 / gap 120 / confirmation 1,369；test 不加载 |
| Detector target | 已冻结 B1 三 seeds 的样本 MAE 均值；只用于 development 选择与 confirmation 评价 |
| Robust selection | development 再分 3 个连续子块，最大化最差子块 Spearman |
| Final detector | 75% ensemble-disagreement rank + 25% histogram-gradient rank |
| Train seed | final detector 在 train-valid-retrieval 中的 top20，共 1,669 个 |
| Retrieval filter | strict-causal top8；仅对训练 seed 用真实 future 选一致邻居 |
| Final perturbation | history 向邻居移动 5%；future 保持 seed label |
| Exposure control | 每步 256 real 始终保留；另加 64 auxiliary，loss weight 0.01 |
| Fair control | 同一 seed、同一 auxiliary batch/weight 的真实 tail replay |
| Seeds | development 选择 1337；confirmation 为 2024/2025/2026 |

三轮配置分别为 [`tail_optimization`](../configs/synthesis/etth1_tsmixer_tail_optimization_96_24.yaml)、[`tail_optimization_v2`](../configs/synthesis/etth1_tsmixer_tail_optimization_v2_96_24.yaml)、[`tail_optimization_v3`](../configs/synthesis/etth1_tsmixer_tail_optimization_v3_96_24.yaml)。

## 8. 指标、统计与成功门槛

### 8.1 预测指标

主指标：

- overall MAE/MSE；
- density-tail、hard-tail、rare-hard 的 MAE/MSE；
- head MAE/MSE；
- sample-wise MAE 的 P90/P95 和 worst-group MAE；
- per-channel MAE，防止平均值掩盖少数通道退化。

辅助指标：相对改善率、样本级胜率、训练时间、推理时间和参数量。新方法推理时间与 B0 应基本一致。

### 8.2 合成质量指标

- nearest-real distance 分布与近零复制率；
- tail 区域 coverage：真实 tail 到合成集的距离变化；
- precision/proximity：合成样本到真实训练流形的距离；
- 单通道边际分布、跨通道相关矩阵、频谱与 trend/seasonality 统计偏差；
- lineage 冲突和过滤拒绝率。

这些指标用于解释，不能替代下游预测提升。

### 8.3 预注册成功门槛

E1 进入 E2 至少满足：

1. B6 相对 B1 的 `rare-hard` MAE 改善 ≥3%，MSE 改善为正；
2. overall MAE 不劣于 B1 超过 0.5%；
3. B6 至少比 B2/B3/B4 中最强者的 tail MAE 再好 1%，理想目标 2%；
4. 初筛 3 seeds 至少 2 个方向一致；确认实验使用 5 seeds 和区间估计；
5. head MAE 无明显退化，合成近零复制率不过高；
6. 所有泄漏与公平性检查通过。

若只改善 post-hoc oracle-hard 桶而不改善可部署的 density/OOF 桶，不能宣布成功。

## 9. 结果总表

### 9.1 既有动机证据

| 实验 ID | 结论 | 状态 |
|---|---|---|
| OLD-R1 | ETTh1 旧检索预测整体 MAE/MSE 改善 +5.727%/+16.137% | `[OBSERVED]` |
| OLD-R2 | ETTm1 整体 MAE -1.493%，但 TS-Hardness top10 MAE/MSE +0.589%/+6.801% | `[OBSERVED]` |
| OLD-R3 | Weather 整体增益较小，TS-Hardness top10 MAE/MSE +4.032%/+6.126% | `[OBSERVED]` |
| OLD-R4 | learned gain selector 相关性弱，困难度不能直接等同于 retrieval benefit | `[OBSERVED]` |
| OLD-C1 | 旧模型存在输入长度/参数量混杂，不能作为新方法因果证据 | `[OBSERVED]` |

### 9.2 新方向实验结果

| 实验 ID | 数据集 | 比较 | Overall MAE Δ | Rare-hard MAE Δ | Head MAE Δ | 结论 | 状态 |
|---|---|---|---:|---:|---:|---|---|
| SYN-E0 | ETTh1 val | retrieved top-k vs random top-k | +20.462% | density top20: +21.472% | N/A | gate 通过；但不优于 seasonal-naive | `[OBSERVED]` |
| SYN-E1C-B1 | ETTh1 test | B1 vs B0 | +0.735% | +0.389% | +0.783% | fixed-update real-data control 最强 | `[OBSERVED]` |
| SYN-E1C-B2 | ETTh1 test | B2 vs B1 | -2.215% | -1.885% | -2.300% | 重复采样有害 | `[OBSERVED]` |
| SYN-E1C-B3 | ETTh1 test | B3 vs B1 | -1.784% | -1.462% | -1.829% | global mixup 有害 | `[OBSERVED]` |
| SYN-E1C-B4 | ETTh1 test | B4 vs B1 | -1.693% | -1.243% | -1.748% | 随机邻居合成有害 | `[OBSERVED]` |
| SYN-E1C-B5 | ETTh1 test | B5 vs B1 | -1.511% | -1.220% | -1.513% | 全样本检索合成仍未超过真实数据 | `[OBSERVED]` |
| SYN-E1C-B6 | ETTh1 test | B6 vs B1 | -1.430% | -0.883% | -1.524% | 优于其他增强组但未超过真实数据 | `[FAILED]` |
| SYN-E1D | ETTh1 val-confirm | protected consistent synth vs real | -1.591% | detector-tail: -2.200% | N/A | weight 0.25 仍过强 | `[FAILED]` |
| SYN-E1E | ETTh1 val-confirm | low-weight synth vs real | +0.097% | detector-tail: +0.049% | N/A | 已近中性，未超过 replay | `[OBSERVED]` |
| SYN-E1F | ETTh1 val-confirm | label-preserving synth vs real | +0.114% | detector-tail: +0.050% | N/A | CI 跨 0，仅 1/3 seeds 改善 | `[FAILED]` |
| SYN-E3-M1 | ETTm1 | best B6 vs controls | N/A | N/A | N/A | E1 gate 未通过 | `[STOPPED]` |
| SYN-E3-W | Weather | best B6 vs controls | N/A | N/A | N/A | E1 gate 未通过 | `[STOPPED]` |

符号约定：表中 `Δ = 100 * (control - method) / control`，正数表示改善。每次运行完成后，同时填入 seed-level 明细，禁止只填最优 seed。

### 9.3 E1C 三随机种子绝对结果

数值为 mean ± sample standard deviation；rare-hard 是 history-only density top20 与 hardness top20 的交集，共 234 个 test 窗口。

| Group | Overall MAE | Overall MSE | Rare-hard MAE | Rare-hard MSE | Head MAE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.387295 ± 0.003647 | 0.333886 ± 0.006382 | 0.377989 ± 0.007275 | 0.320721 ± 0.012656 | 0.380477 ± 0.003852 |
| B1 | **0.384449 ± 0.001864** | **0.331043 ± 0.005195** | **0.376520 ± 0.007132** | **0.319011 ± 0.012810** | **0.377496 ± 0.002355** |
| B2 | 0.392967 ± 0.006428 | 0.339167 ± 0.008900 | 0.383616 ± 0.009398 | 0.324442 ± 0.013934 | 0.386177 ± 0.006347 |
| B3 | 0.391308 ± 0.005585 | 0.337815 ± 0.008857 | 0.382023 ± 0.009184 | 0.324476 ± 0.013590 | 0.384399 ± 0.005183 |
| B4 | 0.390958 ± 0.005916 | 0.338335 ± 0.008693 | 0.381201 ± 0.008723 | 0.324734 ± 0.013029 | 0.384095 ± 0.005833 |
| B5 | 0.390258 ± 0.003477 | 0.336527 ± 0.007107 | 0.381114 ± 0.008189 | 0.324860 ± 0.013206 | 0.383209 ± 0.002776 |
| B6 | 0.389946 ± 0.006848 | 0.336427 ± 0.009273 | 0.379844 ± 0.010388 | 0.322115 ± 0.013994 | 0.383250 ± 0.006390 |

### 9.4 E1-opt 尾部检测结果

确认段共有 1,369 个窗口，top20 为 274 个；target 是既有 B1 三 seeds 的平均样本 MAE。以下所有 score 都只读取 history、既有模型预测或严格因果邻居，不读取 confirmation label。

| 实验/检测器 | Confirm Spearman | Top20 recall | 所选尾部相对 overall 难度 lift | Gate |
|---|---:|---:|---:|---|
| Legacy Ridge hardness | -0.0941 | 0.1314 | -7.31% | fail |
| E1D compact histogram gradient | 0.1286 | 0.3431 | +14.02% | fail: correlation <0.20 |
| E1E ensemble disagreement | **0.5454** | 0.4343 | +30.58% | pass |
| E1F 75% ensemble + 25% nonlinear rank | 0.5409 | **0.4635** | **+32.71%** | pass |

### 9.5 E1-opt 合成机制确认结果

数值为 confirmation 三 seeds mean ± sample standard deviation；每个方法都保持相同的 1,000 updates 和 256 real/update。不同轮的 tail MAE 不可横比，因为 detector mask 随检测器改进而变化。

| 实验/方法 | Overall MAE | Detector-tail MAE | 相对 real overall/tail | 相对 replay tail | 结论 |
|---|---:|---:|---:|---:|---|
| E1D real-only | 0.380725 ± 0.002213 | 0.434097 ± 0.000559 | control | N/A | HGB detector 的 tail |
| E1D future-consistent, α=0.20, w=0.25 | 0.386781 ± 0.001621 | 0.443648 ± 0.002180 | -1.591% / -2.200% | +1.101% | 保护 real 仍不足，权重过强 |
| E1E real-only | 0.380725 ± 0.002213 | 0.497152 ± 0.007023 | control | N/A | ensemble tail |
| E1E consistent, α=0.10, w=0.01 | 0.380356 ± 0.002387 | 0.496906 ± 0.007868 | +0.097% / +0.049% | -0.016% | 与 replay/real 基本等价 |
| E1F real-only | 0.380725 ± 0.002213 | 0.505260 ± 0.007249 | control | N/A | blended-detector tail |
| E1F replay, w=0.01 | 0.380364 ± 0.002307 | 0.505339 ± 0.007837 | +0.095% / -0.016% | control | 低权重 replay 近中性 |
| E1F seed-label synth, α=0.05, w=0.01 | **0.380292 ± 0.002373** | **0.505006 ± 0.008099** | +0.114% / +0.050% | +0.066% | 幅度太小，非稳定增益 |

E1F synth vs real 的 detector-tail block-bootstrap 95% CI 为 `[-0.1080%, +0.2418%]`；只有 seed 2024 改善 real-only。它相对 replay 的 tail 差异虽为 `+0.066%`，但效应远低于预注册的 1% 实用门槛，不能称为 RAG 合成收益。

## 10. 当前分析与 go/no-go 决策

### 10.1 当前最合理的判断

- **H2 得到支持，但 H4 被否定。** E0 证明检索邻居未来比随机邻居有信息；E1C 却证明这些信息经过当前局部混合后，不能转化为优于真实数据训练的预测模型。
- **E1C 的尾部识别不可靠，但 E1-opt 已确认一条改进路径。** 旧 density/Ridge 在 E1C test 上相关性弱；在完全不加载 test 的 E1F validation-confirmation 中，75% ensemble disagreement rank + 25% nonlinear history rank 达到 Spearman `0.5409`、top20 recall `0.4635`、hardness lift `32.71%`。因此后续应废弃 `density ∩ Ridge-hardness`，用鲁棒时间子块选择的模型分歧检测器。
- **失败不是简单复制或数值越界。** B6 exact/near-copy rate 都为 0，范围越界率仅 `4.56e-5`，合成窗口到 seed 的平均 RMS 为 `0.1690`；合成质量检查通过了最低要求，但下游任务效用为负。
- **公平训练消除了虚假小增益。** 有放回抽样的 E1A/E1B 曾显示 B6 相对 B1 约 `+0.63%/+0.37%` overall MAE；改为各组一致的无放回循环后，E1C 变为 `-1.43%`，说明前两轮的小幅正数主要是采样方差，不能使用。
- **B6 相对其他增强仍有弱排序优势，但不足以支撑 RAG 主张。** B6 的 rare-hard MAE 比 B2/B3/B4 分别好约 `0.99%/0.58%/0.36%`，但所有增强组都差于 B1。检索可能让“有害增强少害一点”，还不是新增有效监督。
- **post-hoc 真困难样本也没有被改善。** 在 B1 真误差 top20 上，B6 MAE `0.562049`，比 B1 的 `0.553936` 差 `1.465%`。因此不能把失败完全归咎于可部署分桶不准。
- **合成退化的第一来源是尾部监督过强。** 保持每步 256 个真实样本后，辅助权重 0.25 仍使 tail 退化 `2.20%`；降到 0.01 后退化消失，overall/tail 变为 `+0.114%/+0.050%`。因此后续若保留合成，只能作为弱正则而不能作为 1×tail 数据替代。
- **未来标签混合不是剩余瓶颈的充分解释。** mixed future、seed future、level-shifted seed 三种构造均未形成可复现增益；最佳 seed-label 合成只比 replay 好 `0.066%`。当前离线插值 RAG 没有提供足够的新监督信息。
- **训练 seed 定义存在显著分歧。** direct OOF-hard 与 ensemble-disagreement top20 仅交 312 个，Jaccard `0.1311`；E1E development 选择后者。这说明模型难度具有明显时间/模型条件性，不能继续把单次 OOF 真误差当作静态“长尾真值”。
- **按预注册规则仍不进入 diffusion 或既有 test 调参。** 可信优化路径是保留新 detector，在新的未触碰数据集上确认；合成侧应转向 retrieval-conditioned residual/consistency loss 或在线邻居条件化，而不是继续细调离线 mixup。任何新方法都应重新预注册并使用独立确认集。

### 10.2 已确认与已排除的优化路径

1. **确认保留：模型分歧 detector。** 默认 score 使用 `0.75 * rank(ensemble disagreement) + 0.25 * rank(HistGradient history score)`；候选选择必须看多个连续时间子块的最差表现，不能只看整段均值。
2. **确认保留：真实曝光保护。** 任何辅助机制都必须在每个 update 完整保留 real batch；合成/重放只能作为额外 loss，首个安全权重为 `0.01`。
3. **确认保留：训练期一致性过滤。** 若仍生成样本，只在 strict-causal retrieved top8 内、使用训练标签筛选未来一致邻居，并采用不超过 5% 的 history 扰动。
4. **已排除：离线 convex-mix 是主要增益来源。** 强混合、弱混合、mixed future、seed future、level-shifted future 均没有稳定超过 real-only；继续微调 α/权重的预期价值低。
5. **下一候选机制：retrieval-conditioned residual objective。** 不再把邻居插值窗口当作独立样本；先用 OOF teacher 得到 seed/neighbor residual，只在邻居 residual 方向一致且 detector 高置信时加入小权重 residual-consistency loss。必须保留 real replay、随机邻居 residual 和无 retrieval 三个对照。
6. **下一确认位置：新数据集的 validation。** 先在未用于本轮选择的 ETTm1 validation 重复 detector gate；只有 detector 与 residual objective 都通过，才预注册一次 test 评估。

### 10.3 结果出现后如何解释

| 观察 | 解释 | 下一步 |
|---|---|---|
| B6 > B2/B3/B4，tail 提升且 overall 稳定 | 检索约束合成得到初步支持 | 扩 5 seeds、预算消融、ETTm1 |
| B2 ≈ B6 > B1 | 主要是尾部重加权，不是合成新信息 | 简化为 sampling/weighted loss 方向 |
| B3 ≈ B6 > B2 | 通用局部增强足够，RAG 必要性弱 | 检查检索表征或收缩主张 |
| B4 ≈ B6 | 邻居相关性无贡献，收益可能来自 mixup 正则 | 先回到 E0 改检索，不升级生成器 |
| Tail 提升但 head/overall 明显下降 | 分配预算或分布偏移有问题 | 降预算、混入率或加 head-preservation constraint |
| 合成质量好但预测无提升 | 质量指标与任务效用不一致 | 以预测结果为准，停止复杂化 |
| ETTh1 成功、ETTm1 失败 | 可能只适合检索结构清晰的数据 | 分析 neighbor transferability，限定适用条件 |

## 11. Artifact 与逐次运行记录规范

建议新增 artifact 布局；实现时若路径调整，应先改本节：

```text
outputs/
├── tail_profiles/<dataset>/<protocol_hash>/
│   ├── density_scores.npz
│   ├── oof_errors.npz
│   └── summary.json
├── synthetic/<dataset>/<generator_hash>/
│   ├── samples.npz
│   ├── lineage.jsonl
│   └── quality.json
└── synthesis_runs/<experiment_id>/<seed>/
    ├── resolved_config.yaml
    ├── log.txt
    └── results.json
```

每次实验在本节下追加以下记录，不覆盖历史：

```markdown
### YYYY-MM-DD / <experiment-id> / seed=<seed>

- Status: [RUNNING|FAILED|OBSERVED|CONFIRMED]
- Git commit / dirty state:
- Config / config hash:
- Dataset split hash:
- Real/synthetic counts and tail definition:
- Retrieval/generator/filter settings:
- Fixed optimizer updates and wall time:
- Artifact paths:
- Overall/tail/head metrics:
- Leakage/fairness checks:
- Interpretation:
- Decision and next action:
```

### 2026-08-24 / SYN-E0 / seed=2026

- Status: `[OBSERVED]`
- Git commit / dirty state: 工作树包含本轮研究日志及 E0 实现，尚未提交。
- Config: `configs/baselines/resources_etth1_tsmixer_96_24.yaml`；96→24，7 通道，top-k=8，KB stride=8。
- Dataset: train/val/test 窗口数分别为 8,521/2,857/2,857。
- Retrieval: 714 维全多变量 TS 特征；`corpus_start + 120 <= query_start`；对齐参数只由历史估计。
- Artifact: `outputs/reports/synthesis_e0_neighbor_utility_etth1.{json,npz}`。
- E0a（隔离的 test 回顾诊断）：旧 saved top1 相对 random top1，整体 MAE/MSE 改善 `+18.379%/+34.743%`；不参与方法选择。
- E0b（决策用 val）：retrieved top-k MAE/MSE `0.577482/0.705367`，random top-k `0.726049/1.067064`，改善 `+20.462%/+33.896%`。
- E0b density top20：retrieved top-k MAE/MSE `0.718753/1.026847`，random top-k `0.915285/1.594490`，改善 `+21.472%/+35.600%`。
- Diagnostic: 历史距离与 top1 future MAE 的 Spearman 为 `0.4978`；seasonal-naive 整体 MAE/MSE 为 `0.447567/0.511293`，明显优于直接邻居平均。
- Leakage/fairness: val 不进入检索库；完整窗口严格因果；test 结果隔离；所有 location/scale 参数仅由历史估计。
- Interpretation: H2 的“真实邻居优于随机邻居”得到支持，但邻居未来不是强预测器。继续 E1 的局部合成训练，不能把 E0 解释为下游预测增益。

### 2026-08-24 / SYN-E1A、E1B / seeds=2024,2025,2026

- Status: `[FAILED]`，保留为协议修正记录，不作为最终主结果。
- E1A artifact: `outputs/synthesis_runs/SYN-E1/ab5cf5f7aff0/summary.json`。
- E1A issue/result: 训练 seed 使用 Ridge 预测困难度而非预注册的直接 OOF 误差，固定步数又采用有放回抽样；B6 vs B1 overall/rare-hard MAE 为 `+0.632%/+0.859%`，但不如 B3 且仅 1/3 tail seeds 为正，gate 已失败。
- E1B artifact: `outputs/synthesis_runs/SYN-E1B/741e9474b6f5/summary.json`。
- E1B correction/result: hard seed 改为直接 blocked OOF 误差，但仍采用有放回抽样；B6 vs B1 overall/rare-hard MAE 为 `+0.366%/+0.634%`，不如 B4 且仅 1/3 tail seeds 为正，gate 再次失败。
- Decision: 两轮小幅正值不足以使用；公平性审计要求所有固定步数组采用与 epoch baseline 一致的 shuffle/no-replacement 数据覆盖，产生最终 E1C。

### 2026-08-24 / SYN-E1C / seeds=2024,2025,2026

- Status: `[FAILED]`，这是最终公平版本和当前主证据。
- Config/hash: `configs/synthesis/etth1_tsmixer_rag_tail_96_24.yaml` / `8dcc3c0aa244`。
- Artifact: `outputs/tail_profiles/ETTh1/8dcc3c0aa244/{profile.npz,summary.json}`；`outputs/synthesis_runs/SYN-E1C/8dcc3c0aa244/summary.json` 及各 run 的 checkpoint、prediction、synthetic、lineage、results。
- Dataset/profile: train/val/test 为 8,521/2,857/2,857；8,345 个 train seed 有完整 causal top8；density-tail 1,669、direct-OOF hard-tail 1,023、交集 323、union/合成预算 2,369。
- OOF: 三折各 300 updates，OOF 覆盖 5,113 个窗口；history-only Ridge 对 OOF error 的训练内 Spearman `0.7419`。
- B3 selection: seed 1337、val only、test 未访问；jitter/scaling/global-mixup 的 rare-hard val MAE 为 `0.441828/0.440655/0.436987`，冻结 global mixup。
- Training: TSMixer 9,087 参数；B0 30 epochs/1,020 updates；B1–B6 均 1,000 updates、batch 256、shuffle/no-replacement cycles；预测架构和推理完全一致。
- Primary result: B1 overall MAE/MSE `0.384449/0.331043`；B6 `0.389946/0.336427`，相对变化 `-1.430%/-1.626%`。
- Tail result: B1 rare-hard MAE/MSE `0.376520/0.319011`；B6 `0.379844/0.322115`，相对变化 `-0.883%/-0.973%`，仅 1/3 seeds 的 MAE 为正。
- Fair controls: B6 rare-hard MAE 比 B2/B3/B4 好 `0.988%/0.576%/0.362%`，但未达到“超过最强对照至少 1%”门槛，并且全部增强组都差于 B1。
- Statistics: B6 vs B1 overall MAE 的时间块 bootstrap 为 `-1.430%`，条件于三 seeds 的 95% CI `[-1.833%,-1.078%]`；seed-level 方向也不一致。
- Detector diagnostic: density/hardness 对平均 B1 test error 的 Spearman `0.0060/0.1593`，top20 recall `0.2308/0.2395`。
- Oracle diagnostic: B1 error top20 上 B1/B6 MAE `0.553936/0.562049`，B6 退化 `1.465%`；仅作 post-hoc 解释。
- Quality: B6 exact-copy/near-copy 均为 0，平均 seed RMS `0.168957`，range violation `4.56e-5`，跨通道相关差 Frobenius `0.1726`。
- Gate: tail MAE ≥3%、overall 不劣于 0.5%、超过最强增强对照 ≥1%、至少 2/3 seeds 为正，四项均未满足；`passed=false`。
- Decision: 停止 E2/E3。当前实验否定“这套 tail detector + retrieve-mix 能补足 ETTh1 长尾并训练出更优模型”；不否定所有可能的生成模型，但不支持在本协议上继续复杂化。

### 2026-08-24 / SYN-E1D / validation-only

- Status: `[FAILED]` mechanism diagnosis；test 未加载。
- Config/hash: `configs/synthesis/etth1_tsmixer_tail_optimization_96_24.yaml` / `6be371828dc2`。
- Artifact: `outputs/synthesis_optimization/SYN-E1D/6be371828dc2/summary.json`，以及 detector/synthesis summary、checkpoint、prediction、synthetic 和 lineage。
- Split: val development 1,368 / gap 120 / confirmation 1,369。
- Detector: development 单块选择 compact histogram gradient；confirmation Spearman/recall `0.1286/0.3431`，旧 Ridge 为 `-0.0941/0.1314`。recall 改善但绝对相关门槛未通过。
- Synthesis: 始终保留 256 real/update，并以 weight 0.25 加入 64 auxiliary；future-consistent α=0.20 相对 real overall/tail `-1.591%/-2.200%`，相对 replay tail `+1.101%`。
- Decision: 邻居过滤比 replay 少害，但尾部辅助监督本身过强；进入鲁棒 detector 与 weight/seed-source 筛选。

### 2026-08-24 / SYN-E1E / validation-only

- Status: detector `[CONFIRMED]`，synthesis `[FAILED]`；test 未加载。
- Config/hash: `configs/synthesis/etth1_tsmixer_tail_optimization_v2_96_24.yaml` / `ac615b379feb`。
- Artifact: `outputs/synthesis_optimization/SYN-E1E/ac615b379feb/summary.json`。
- Detector: development 分成三个连续子块，按最差子块 Spearman 选择 ensemble disagreement；confirmation Spearman/recall `0.5454/0.4343`，gate 通过。
- Seed source: direct-OOF hard 1,023、ensemble-disagreement 1,669，交集 312、Jaccard `0.1311`；development 选择 ensemble seed。
- Synthesis: 筛选 α `0.10/0.20` 与 weight `0.01/0.025/0.05/0.10/0.25`；选择 future-consistent α=0.10、w=0.01。相对 real overall/tail `+0.097%/+0.049%`，相对 replay tail `-0.016%`，只有 1/3 seeds 改善，gate=false。
- Decision: 0.01 是“不会明显破坏 baseline”的安全量级，但尚无合成独立效应。

### 2026-08-24 / SYN-E1F / validation-only

- Status: detector `[CONFIRMED]`，synthesis `[FAILED]`；这是当前最终优化诊断，test 未加载。
- Config/hash: `configs/synthesis/etth1_tsmixer_tail_optimization_v3_96_24.yaml` / `ac4b00fd09b3`。
- Artifact: `outputs/synthesis_optimization/SYN-E1F/ac4b00fd09b3/summary.json`。
- Detector: 新增 HGB/ensemble rank blends；鲁棒选择 75% ensemble + 25% HGB。confirmation Spearman `0.5409`、recall `0.4635`、tail lift `32.71%`，相对 legacy `-0.0941/0.1314/-7.31%` 是明确改善。
- Target screen: mixed-future、seed-future、level-shifted-seed × α `0.05/0.10` × weight `0.01/0.025/0.05`；development 选择 seed-future、α=0.05、w=0.01。
- Confirmation: real/synth overall `0.380725/0.380292`，detector-tail `0.505260/0.505006`；相对改善 `+0.114%/+0.050%`，tail CI `[-0.108%,+0.242%]`，仅 1/3 seeds 优于 real。
- Replay control: replay tail `0.505339`，synth 好 `0.066%`；数值极小，虽 bootstrap CI 为正，仍远低于 1% 实用门槛，不能宣布 RAG 增益。
- Decision: H6 成立、H7 不成立。冻结 detector 方向；停止离线邻居插值细调，把下一候选改为 retrieval-conditioned residual/consistency objective，并要求新数据集确认。

## 12. 执行队列

| 优先级 | 任务 | 产物 | 状态 |
|---:|---|---|---|
| P0 | 实现并运行 E0 neighbor utility audit | `outputs/reports/synthesis_e0_neighbor_utility_*.json` | `[OBSERVED]` gate passed |
| P0 | 实现 non-overlap/causal tail retrieval 与 lineage | tail profile + neighbor map | `[OBSERVED]` |
| P0 | 实现简单 retrieve-mix generator 和复制/离群过滤 | synthetic dataset + quality report | `[OBSERVED]` |
| P0 | 冻结 ETTh1 E1 优化器、更新数、early stopping | tracked YAML/protocol | `[OBSERVED]` |
| P1 | 运行 ETTh1 B0–B6 × 3 seeds | seed-level results | `[OBSERVED]` |
| P1 | 按成功门槛做 go/no-go | 本日志结论更新 | `[FAILED]` no-go |
| P1-opt | validation-only detector screen 与时间块确认 | E1D–E1F detector summaries | `[CONFIRMED]` ensemble/nonlinear blend |
| P1-opt | protected-real、weight、seed-source、target-mode 合成筛选 | E1D–E1F synthesis summaries | `[FAILED]` effect ≈ 0 |
| P2 | 5 seeds、预算消融、ETTm1/Weather | confirmation results | `[STOPPED]` by E1 gate |

## 13. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-08-24 | 建立研究信息锚点；整理当前可复核结果；冻结新故事、证据边界、E0–E3、B0–B6、公平性协议和成功门槛。 |
| 2026-08-24 | 完成 SYN-E0：严格因果 val gate 通过；记录 seasonal-naive 更强的限定；进入 E1。 |
| 2026-08-24 | 完成 E1A/E1B 协议敏感性运行；发现 predicted-hardness 与有放回抽样混杂，不采用其小幅正值。 |
| 2026-08-24 | 完成最终 E1C B0–B6 × 3 seeds；B6 未超过 B1，gate=false；停止 E2/E3 并记录负结果。 |
| 2026-08-24 | 完成 E1D–E1F validation-only 优化诊断；确认 ensemble/nonlinear 尾部检测路径，排除强辅助权重与三种离线 target 构造，合成 gate 仍失败。 |
