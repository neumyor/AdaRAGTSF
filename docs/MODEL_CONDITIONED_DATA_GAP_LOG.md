# 模型 × 数据困难区域与 RAG 定向增强：实验日志

> **2026-08-25 主线纠偏：** 本项目研究的是完整数据上“基础模型困难、且检索增强预测可改善”的样本在模型 × 数据联合空间中的性质，以及如何定向增强这类样本；不是人为删除样本后的缺失数据恢复。
> 当前主线结果见第 10–27 节。第 14 节回答“困难样本究竟具有什么性质”，第 15–22 节说明训练期静态补齐为何不稳定，第 23–25 节验证 query 条件 inference-time RAG，第 26 节检验“只用困难区增强样本训练一个专门模型”，第 27 节探索如何保留完整数据 Base 并安全使用该专门能力。下面第 1–9 节的随机挖洞实验保留为偏题的负面方法诊断，**不得再作为项目主张或主实验依据**。

## 0. 当前主线状态

| 项目 | 当前证据 |
|---|---|
| 最新实验 ID | `ITRAG-TIME-FROZEN-V1` |
| 数据协议 | ETTh1 development 选 alpha=0.1；ETTh1 confirmation + ETTm2 两模型冻结推理验证 |
| 人工删除样本 | **0** |
| 目标预测模型 | TSMixer、SegRNN |
| 困难本质 | `[CONFIRMED: model-conditioned transition novelty]` |
| 训练期静态增强 | `[FAILED: ETTm2 冻结确认 0/2]` |
| 推理期风险定位 | `[PASS: ETTm2 误差抬升 1.095–1.117×、困难富集 1.379–1.388×]` |
| 固定方法 | `Time-RAG；risk top-20%；alpha=0.1；不更新模型参数` |
| ETTm2 TSMixer | `[PASS: 目标区 +4.343%，overall +0.970%，优于 Latent/Consensus]` |
| ETTm2 SegRNN | `[PASS: 目标区 +1.155%，overall +0.253%，优于 Latent/Consensus]` |
| 困难增强集单独训练 | `[MIXED: ETTm2×TSMixer 困难样本 +14.110%，但 ETTh1 全面失败；不能替代完整数据模型]` |
| Base + RAG specialist | `[EXPLORATORY PASS: 5% soft fusion 在 3/3 组合同时避免正常区 MAE 退化]` |
| 冻结确认 | `[PASS: 2/2 combinations pass all inference gates]` |
| Test | **未构造、未读取** |
| 总判定 | **Inference-time 动态 RAG 概念验证 GO；训练期静态数据合成主张仍为 NO-GO** |

第 14 节表明困难由“输入偏离训练支持 + 模型内部表征偏离训练流形 + 相似历史之后出现训练邻域未覆盖的状态转移”共同形成。第 16–22 节表明训练阶段无法稳定预知真正后续需求。第 25 节则支持新的主线解释：具体 query 到来后，可以用它的历史表征和时间条件动态检索训练 donor，并以小幅软融合修正基础预测；这比提前固定合成库更直接地匹配当前需求。

正确的因果链是：

```text
完整数据训练基础模型
  -> 由当前 query 的历史、latent 越界与单模型不确定性定位高风险
  -> 只从真实训练轨迹中动态检索条件与时间匹配的 donor
  -> 小强度融合 Base 与检索预测；低风险 query 保持 Base
  -> 在时间隔离 confirmation 和新数据/模型上冻结确认
```

随机挖洞回答的是“能否恢复被删数据”，训练期合成回答的是“能否提前猜中未来需求”；二者都不是当前 inference-time 因果链。它们仍作为负面证据保留，用于说明为什么动态 query 条件检索是必要的。

## 1. 当前状态

| 项目 | 状态 |
|---|---|
| 实验 ID | `MCG-POC-ETTh1` |
| 配置哈希 | `bc55c60c0574` |
| 数据集/窗口 | ETTh1，96→24，多变量 7 通道 |
| 预测模型 | TSMixer、PatchTST |
| 随机种子 | 2026（概念验证单种子） |
| 测试集 | **未构造、未读取** |
| 缺口检测 | `[PARTIAL PASS]` |
| 模型特异性 | `[FAILED]` |
| RAG 覆盖填补 | `[FAILED]` |
| RAG 下游效用 | `[FAILED: 未超过 Replay]` |
| 优化轮次 | OPT1 时间隔离诊断；OPT2 预测一致性重排；OPT3 Pareto 筛选 |
| 最新优化判定 | `[PARTIAL: 离线门控通过，下游门控失败]` |
| 总判定 | **`NO-GO`，完整 POC 未通过** |

## 2. 概念验证只回答三个问题

1. 人为造成的数据覆盖缺口能否在统一数据地图中被明确显示？
2. 不读取 validation 标签的缺口分数，能否预测移除数据造成的真实模型损失？
3. 模型条件 RAG 能否填补这些区域，并优于等预算的真实样本 Replay？

本轮不研究自然缺口、不增加第三个模型、不做多随机种子确认，也不使用 test。

## 3. 实验设定

### 3.1 共享数据空间与受控挖洞

- 每个历史窗口提取 112 维 history-only 特征，包括位置、尺度、趋势、差分、自相关、季节性和无标签代理预测分歧。
- 特征仅用 train 拟合标准化器，再用 PCA 降到 10 维进行距离计算和 KMeans 聚类；二维图只展示 PCA 前两维。
- 训练空间划分为 20 个区域；不读取未来标签，选择同时具有足够 train 支持和 validation 历史需求的 4 个区域。
- 在每个选定区域移除最接近高维聚类中心的 70% 训练窗口，保留边缘 30% 作为少样本 seed。

| 缺口 | Cluster | 原训练窗口 | 移除 | 保留 seed | Validation 需求 |
|---|---:|---:|---:|---:|---:|
| H1 | 1 | 378 | 264 | 114 | 226 |
| H2 | 3 | 712 | 498 | 214 | 530 |
| H3 | 10 | 284 | 198 | 86 | 139 |
| H4 | 14 | 351 | 245 | 106 | 319 |

总计从 8,521 个训练窗口中移除 1,205 个，占 `14.14%`；Gap 训练集剩余 7,316 个窗口。四个区域覆盖 1,214 个 validation 窗口。

### 3.2 模型条件缺口分数

每个目标模型只正常训练一次，在 20%、40%、60%、80%、100% updates 保存 validation 预测。检测不训练集成模型，也不读取 validation 未来：

```text
GapScore_m(region)
  = rank(local kNN coverage deficit)
  × rank(single-run snapshot prediction variation_m)
  × sqrt(rank(validation history demand))
```

事后使用 validation 标签计算因果缺口损失：

```text
Damage_m(region) = MAE_m(Gap, region) - MAE_m(Full, region)
```

### 3.3 四个公平训练组

| 组别 | 训练数据 | 说明 |
|---|---|---|
| Full | 完整真实训练集 | 数据完整上界 |
| Gap | 挖洞后真实训练集 | 缺口基线 |
| Replay | Gap + 重复选定的缺口 seed | 排除“多看真实样本”的贡献 |
| RAG-Fill | Gap + 检索残差条件合成 | 候选方法 |

两个模型统一使用 400 optimizer updates、real batch 256。Replay 与 RAG-Fill 统一使用 auxiliary batch 64、loss weight 0.05 和 732 个辅助样本；每一步的真实样本曝光完全保留。

RAG-Fill 从保留 seed 出发，检索 8 个严格因果邻居，对历史进行位置/尺度对齐和 5%–15% 小幅插值，再用当前 Gap 模型对 seed/邻居的训练残差构造未来监督。validation 只提供无标签历史用于候选覆盖排序。

## 4. 可视化证据

### 4.1 缺口确实存在且具有目标需求

![四个受控缺口局部图](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/controlled_gap_local_views.png)

红色空心点是移除的训练窗口，灰点是仍可训练的数据，蓝点是 validation 历史需求。四个区域均同时具有明确的数据移除和下游需求，因此不是孤立离群点。

完整共享坐标图见 [`controlled_gap_atlas.png`](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/controlled_gap_atlas.png)。高维区域在二维投影中存在重叠，缺口计算始终使用 10 维坐标。

### 4.2 History-only 分数能够定位有害缺口

![缺口分数与因果损失](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/gap_score_vs_causal_damage.png)

| 模型 | 四区域 Spearman | Top-2 是否包含最大损失区 | 判定 |
|---|---:|---:|---|
| TSMixer | `0.80` | 是 | 检测 gate 通过 |
| PatchTST | `1.00` | 是 | 检测 gate 通过 |

各区域实际损失如下，数值为 `Gap MAE - Full MAE`：

| 区域 | TSMixer | PatchTST |
|---|---:|---:|
| H1 | `+0.018440` | `+0.026439` |
| H2 | `+0.002428` | `+0.003989` |
| H3 | `+0.001462` | `+0.001374` |
| H4 | `+0.008401` | `+0.011554` |

这说明“覆盖不足 × 单模型训练动态”能够找到真正因数据移除而受损的区域，检测概念得到初步支持。

同坐标模型缺口热力图见 [`model_conditioned_gap_maps.png`](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/model_conditioned_gap_maps.png)。

### 4.3 当前证据不支持明显的模型特异区域

缺口分数排序：

- TSMixer：H1 > H2 > H4 > H3；
- PatchTST：H1 > H4 > H2 > H3。

但真实因果损失排序对两个模型完全相同：

```text
H1 > H4 > H2 > H3
```

PatchTST 的损失幅度通常更大，但没有出现“TSMixer 缺 A、PatchTST 缺 B”的明确区域互换。因此分数排序的一处差别目前更可能是模型动态噪声，不能作为模型条件缺口成立的证据。

### 4.4 RAG 生成点没有深入填满缺口

![RAG 填补前后覆盖](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/rag_coverage_before_after.png)

| 模型 | 合成样本 | 流形过滤后 precision | kNN 覆盖距离改善 | 20% gate |
|---|---:|---:|---:|---|
| TSMixer | 732 | 100% | `3.57%` | 失败 |
| PatchTST | 732 | 100% | `3.50%` | 失败 |

绿色生成点基本位于现有训练数据和移除区域的边界，真实性高，但没有深入覆盖红色缺口中心。这与此前“局部插值没有提供足够新监督”的结论一致。

### 4.5 RAG 有改善，但弱于 Replay

![预测性能结果](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/figures/poc_forecasting_results.png)

| 模型 | 组别 | Overall MAE | 缺口区域 MAE |
|---|---|---:|---:|
| TSMixer | Full | `0.436995` | `0.457414` |
| TSMixer | Gap | `0.442476` | `0.464281` |
| TSMixer | Replay | `0.440314` | **`0.461007`** |
| TSMixer | RAG-Fill | `0.440597` | `0.461430` |
| PatchTST | Full | `0.420478` | `0.440915` |
| PatchTST | Gap | `0.427555` | `0.450772` |
| PatchTST | Replay | `0.424023` | **`0.444687`** |
| PatchTST | RAG-Fill | `0.424695` | `0.445780` |

RAG-Fill 相对 Gap：

- TSMixer 恢复 `41.51%` 的 Full–Gap 缺口损失；
- PatchTST 恢复 `50.64%`；
- 两个模型 overall MAE 均未退化。

但 Replay 恢复得更多：RAG-Fill 的缺口 MAE 比 Replay 分别高 `0.000423` 和 `0.001093`。因此不能把改善归因于 RAG 新信息；当前结果更符合“增加缺口 seed 的曝光就已经足够”。

## 5. 预注册门槛复核

| 门槛 | TSMixer | PatchTST | 总判定 |
|---|---:|---:|---|
| 区域 Spearman ≥ 0.40 | 0.80，通过 | 1.00，通过 | 通过 |
| Top-2 包含最大损失区 | 通过 | 通过 | 通过 |
| 覆盖改善 ≥ 20% | 3.57%，失败 | 3.50%，失败 | 失败 |
| 恢复 Full–Gap 损失 ≥ 20% | 41.51%，通过 | 50.64%，通过 | 通过 |
| RAG 优于 Replay | 失败 | 失败 | 失败 |
| Overall 退化不超过 0.5% | 通过 | 通过 | 通过 |
| 两模型真实缺口排序不同 | 相同 | 相同 | 失败 |

总 gate 为 `false`，不启动三随机种子确认。

## 6. 当前结论与决策

### 可以支持的结论

1. “数据空间区域”比“单个困难样本”更容易形成可解释、可干预的对象。
2. 只用训练覆盖和目标模型单次训练动态，就能较好预测哪些受控区域的数据移除会伤害模型。
3. 用真实样本或合成辅助监督重新增加缺口区域的曝光，确实能恢复一部分性能。

### 不能支持的结论

1. 还没有证据证明同一 ETTh1 数据集对 TSMixer 和 PatchTST 存在位置明显不同的真实缺口；当前只看到损失幅度不同。
2. 当前检索残差合成没有超过等预算 Replay，不能声称 RAG 提供了额外训练信息。
3. 合成样本真实性高不等于覆盖有效；当前生成器只改善约 3.5% 的覆盖距离。

### 决策

完整项目实验暂不启动。下一步若继续，应仍保持小规模，只修改一个问题：让生成目标直接朝向无标签缺口中心，而不是围绕保留 seed 做局部插值；同时必须继续与等预算 Replay 比较。在该修改达到覆盖 gate 且胜过 Replay 前，不增加数据集、随机种子或 diffusion 模型。

## 7. 可复核产物

- 配置：[`etth1_model_conditioned_gap_96_24.yaml`](../configs/gap_poc/etth1_model_conditioned_gap_96_24.yaml)
- 实现：[`run_model_conditioned_gap_poc.py`](../tools/run_model_conditioned_gap_poc.py)
- 测试：[`test_model_conditioned_gap_poc.py`](../tests/test_model_conditioned_gap_poc.py)
- 完整机器可读结果：[`summary.json`](../outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/summary.json)
- 运行目录：`outputs/model_conditioned_gap_poc/MCG-POC-ETTh1/bc55c60c0574/`

复现命令：

```bash
pytest -q tests/test_model_conditioned_gap_poc.py tests/test_tail_synthesis_utils.py tests/test_tail_synthesis_optimization.py
MPLCONFIGDIR=/tmp/matplotlib-gap-poc python -u tools/run_model_conditioned_gap_poc.py \
  --config configs/gap_poc/etth1_model_conditioned_gap_96_24.yaml \
  --stage all
```

本次相关测试结果：`13 passed`。

## 8. 目标中心 RAG 优化（2026-08-25）

### 8.1 为什么需要优化

初始 RAG-Fill 从缺口边缘的保留 seed 出发，只做 5%–15% 插值，覆盖距离仅改善约 3.5%。生成点虽然留在训练流形上，却没有进入缺口中心；其未来监督又主要是 Gap 模型预测加训练残差，因此接近 replay，无法提供足够新信息。

本轮只改这两个最直接的问题，不增加检测器或生成模型：

1. 让目标历史本身成为检索 query，而不是从边界 seed 猜测目标位置；
2. 先按 history-only 结构距离找 64 个严格因果候选，再用当前 Gap 模型的预测一致性重排，保留 8 个邻居；
3. 对邻居未来做位置/尺度对齐，构造 retrieval-future 与 residual-correction 两类伪标签；
4. 每个 update 仍保留完整的 256 个真实样本，伪样本只作为 batch 64、weight 0.05 的辅助损失；最终仍与相同基础协议的 Replay 比较。

这里使用受控移除的 1,205 个训练窗口历史作为“已知历史、未知未来”的目标池。未来在检索、质量筛选和伪标签构造时隐藏，只在受控离线诊断中揭示，用于判断伪标签是否真的更准；最终下游结果只看独立 validation，test 始终未构造、未读取。该设定是机制 POC，并不等同于已经解决自然数据集里目标历史也不可直接获得的情况。

### 8.2 OPT1：直接使用早期 validation 历史 `[FAILED EARLY]`

为避免时间泄漏，将 validation 按时间切为 development、120-window embargo 和 confirmation。development 历史作为目标 query，只有 development 标签用于离线诊断，confirmation 只检查历史覆盖。

| 模型 | 最佳伪标签相对原预测 | Confirmation 覆盖改善 | 离线 gate |
|---|---:|---:|---|
| TSMixer | `-0.731%` | `4.908%` | 失败 |
| PatchTST | `+0.097%` | `4.956%` | 失败 |

伪标签没有达到 2% 改善门槛，因此按 gate 没有训练新模型。结论是：较早 validation 历史不能代表更晚 confirmation 的缺口中心，纯结构检索的未来迁移也太弱。

### 8.3 OPT2：受控目标历史 + 预测一致性重排 `[OFFLINE PASS / DOWNSTREAM FAIL]`

OPT2 把 query 改为受控移除窗口的历史。结构检索后，分别用 TSMixer 和 PatchTST 的 Gap 模型预测来重排邻居，因此同一目标历史可以为不同模型获得不同邻居与伪标签。保留预测一致性最高的 45% 目标窗口。

此前使用“覆盖绝对改善 ≥20%”作为 gate 并不合理：即使把 1,205 个真实移除窗口全部加回，覆盖距离最多也只能改善 `9.239%`。因此改为预先可计算的 oracle 归一化恢复率：

```text
CoverageRecovery
  = (GapDistance - AugmentedDistance)
  / (GapDistance - FullAddbackDistance)
```

| 模型 | 选中窗口 | 最佳伪标签改善 | 绝对覆盖改善 | Oracle 覆盖恢复 | 离线 gate |
|---|---:|---:|---:|---:|---|
| TSMixer | 542 | `4.020%` | `5.850%` | `63.312%` | 通过 |
| PatchTST | 542 | `2.714%` | `5.620%` | `60.829%` | 通过 |

预测一致性重排使伪标签质量首次在两个模型上都超过 2%，且恢复超过一半理论可恢复覆盖，说明这条检索优化有效。但从头训练的新模型仍未通过下游 gate：

| 模型 | Target-RAG 缺口 MAE | Full–Gap 损失恢复 | 相对 Replay |
|---|---:|---:|---:|
| TSMixer | `0.463723` | `8.127%` | `-0.589%` |
| PatchTST | `0.450259` | `5.202%` | `-1.253%` |

### 8.4 注入强度探针 `[REJECTED]`

Target-RAG 的最终辅助 MSE 很低，weight 0.05 后的目标值约为 Replay 的六分之一。为判断是否只是训练信号太弱，额外做了一个单点探针：weight 提高到 0.25，并加入同权重、只使用 Gap 教师原预测的 Self-Train 对照。

| 模型 | RAG w=0.25 缺口 MAE | Self-Train w=0.25 | 结论 |
|---|---:|---:|---|
| TSMixer | `0.477251` | `0.476248` | 二者均明显退化，RAG 更差 |
| PatchTST | `0.454524` | `0.455691` | RAG 略好于自训练，但仍差于 Gap/Replay |

因此问题不是简单的权重不足；固定教师伪标签过强时会把学生拉回 Gap 教师行为。继续扫描 loss weight 的价值低，停止该方向。

### 8.5 OPT3：质量—覆盖 Pareto 筛选 `[BEST, BUT STILL NO-GO]`

对目标保留比例做离线 Pareto 诊断后，只确认一个共享设置：保留预测一致性最高的 35%，共 422 个窗口。这是两个模型上都能保持 oracle 覆盖恢复 ≥50%，同时比 45% 点具有更高伪标签质量的最保守点。

![OPT3 离线门控与下游结果](../outputs/model_conditioned_gap_optimization/MCG-OPT3-PARETO-TARGET-RAG/c7c651fba291/figures/controlled_target_rag_summary.png)

| 模型 | 最佳伪标签 | 伪标签改善 | 绝对覆盖改善 | Oracle 覆盖恢复 |
|---|---|---:|---:|---:|
| TSMixer | aligned future, β=0.50 | `4.450%` | `4.995%` | `54.062%` |
| PatchTST | aligned future, β=0.50 | `3.571%` | `4.973%` | `53.829%` |

独立 validation 的最终结果：

| 模型 | 组别 | Overall MAE | 缺口 MAE |
|---|---|---:|---:|
| TSMixer | Full | `0.436995` | `0.457414` |
| TSMixer | Gap | `0.442476` | `0.464281` |
| TSMixer | Replay | **`0.440314`** | **`0.461007`** |
| TSMixer | Target-RAG-35% | `0.442027` | `0.463691` |
| PatchTST | Full | `0.420478` | `0.440915` |
| PatchTST | Gap | `0.427555` | `0.450772` |
| PatchTST | Replay | **`0.424023`** | **`0.444687`** |
| PatchTST | Target-RAG-35% | `0.427461` | `0.449762` |

OPT3 相对 Gap 的 overall MAE 分别改善 `0.102%`、`0.022%`，没有整体退化；缺口损失恢复分别为 `8.597%`、`10.244%`。相较 OPT2，PatchTST 的恢复率从 5.20% 提升到 10.24%，说明更严格筛选方向正确。但 Target-RAG 缺口 MAE仍比 Replay 高 `0.582%`、`1.141%`，没有达到“至少优于 Replay 0.5%”的门槛。

### 8.6 本轮最终结论

可以保留的机制结论：

1. **目标中心 query 有效。** 它把绝对覆盖改善从约 3.5% 提高到约 5%，并能恢复约 54% 的理论可恢复覆盖。
2. **预测一致性重排有效且确实是模型条件机制。** 同一结构候选池经不同预测模型重排后，两个模型都获得了比自身原预测更准的伪标签。
3. **质量优先于数量。** 35% 点优于 45% 点，尤其使 PatchTST 的下游恢复率接近翻倍。

当前已经排除的简单路径：

1. 直接跨时间使用早期 validation 历史；
2. 只靠提高辅助 loss weight；
3. 把固定离线伪标签作为辅助监督，从随机初始化重新训练完整模型。

最关键的新认识是：当前瓶颈已经从“找不到缺口/找不到邻居”移动到“局部更准的检索修正无法通过固定伪标签重训稳定传播”。若进入下一阶段，应改变训练目标而不是继续调检索规模或权重：从已训练 Gap 模型出发，只学习高置信 retrieval correction，并用真实数据 rehearsal 约束漂移；同时必须为 Replay 做同更新数的微调对照，并在新的时间确认块上重新预注册。该方案涉及新的训练协议，本轮不继续扩张。

## 9. 优化产物与复现

- OPT1 配置：[`etth1_target_centered_rag_96_24.yaml`](../configs/gap_poc/etth1_target_centered_rag_96_24.yaml)
- OPT2 配置：[`etth1_controlled_target_rag_96_24.yaml`](../configs/gap_poc/etth1_controlled_target_rag_96_24.yaml)
- OPT3 配置：[`etth1_controlled_target_rag_pareto_96_24.yaml`](../configs/gap_poc/etth1_controlled_target_rag_pareto_96_24.yaml)
- 目标中心实现：[`run_target_centered_rag_optimization.py`](../tools/run_target_centered_rag_optimization.py)
- 预测一致性实现：[`run_controlled_target_rag_optimization.py`](../tools/run_controlled_target_rag_optimization.py)
- 新增测试：[`test_target_centered_rag_optimization.py`](../tests/test_target_centered_rag_optimization.py)、[`test_controlled_target_rag_optimization.py`](../tests/test_controlled_target_rag_optimization.py)
- OPT1 结果：[`summary.json`](../outputs/model_conditioned_gap_optimization/MCG-OPT1-TARGET-RAG/287c0cdfc6f9/summary.json)
- OPT2 结果：[`summary.json`](../outputs/model_conditioned_gap_optimization/MCG-OPT2-CONTROLLED-TARGET-RAG/a4515688b31e/summary.json)
- OPT3 结果：[`summary.json`](../outputs/model_conditioned_gap_optimization/MCG-OPT3-PARETO-TARGET-RAG/c7c651fba291/summary.json)

最新复现命令：

```bash
pytest -q \
  tests/test_controlled_target_rag_optimization.py \
  tests/test_target_centered_rag_optimization.py \
  tests/test_model_conditioned_gap_poc.py \
  tests/test_tail_synthesis_utils.py \
  tests/test_tail_synthesis_optimization.py

MPLCONFIGDIR=/tmp/matplotlib-gap-opt python -u \
  tools/run_controlled_target_rag_optimization.py \
  --config configs/gap_poc/etth1_controlled_target_rag_pareto_96_24.yaml \
  --stage all
```

最终相关测试结果：`18 passed`；`git diff --check` 通过；所有优化运行均记录 `test_accessed=false`。

## 10. 正确主线 POC：模型 × 数据联合空间

### 10.1 问题定义

本轮不删除任何训练样本。使用原项目已经观察到的同一组完整数据预测：

- baseline：普通 TSMixer；
- RAG inference：`RetrievalAugmentedForecaster(TSMixer)`；
- train/validation 预测按保存的 sample index 恢复到原始时间顺序；
- 只读取 train 和 validation，test 文件虽然存在于旧运行目录中，但本脚本从未加载。

“困难”与“用于定位困难区域的特征”严格分离：

- **事后金标准：** validation 上 baseline 的样本 MAE；
- **联合空间输入：** 112 维 history-only 趋势、周期、波动、状态变化特征，以及历史尺度归一化的 baseline 预测形状和 RAG 修正形状；
- 联合空间不读取真实未来。数据块和模型行为块分别由 train 拟合标准化与 8 维 PCA，等权拼接成 16 维，再由 train-only KMeans 划为 20 个区域；二维 PCA 仅用于显示。

validation 按时间切为 1,368 个 development、120-window embargo 和 1,369 个 confirmation。development 标签只用于选择同时满足以下性质的区域：

1. baseline 平均误差不低于 development 全体；
2. RAG 平均误差改善为正；
3. 至少包含 40 个 development 样本；
4. 按误差抬升、RAG 改善、困难样本富集和支持量排序，选择直到覆盖至少 20% development。

选择后冻结 cluster IDs，confirmation 不再修改空间、聚类或区域。

### 10.2 区域发现结果 `[CONFIRMED]`

![模型×数据联合空间中的困难且 RAG 可改善区域](../outputs/joint_hard_rag_poc/JHR-OPT2-REGION-CONSISTENT-ETTh1/64f092f4f78b/figures/joint_hard_rag_regions.png)

冻结区域为 clusters `4/1/18`。其表现为：

| 指标 | Development | Confirmation |
|---|---:|---:|
| 区域样本 | 334 / 1,368 | 177 / 1,369 |
| 区域 baseline MAE | `0.685853` | `0.551689` |
| 相对同期全体误差抬升 | `+9.141%` | `+3.569%` |
| 困难样本富集 | `1.241×` | `1.242×` |
| 区域 RAG MAE | `0.615232` | `0.505783` |
| 区域 RAG 改善 | `10.297%` | `8.321%` |
| 全体 RAG 改善 | `8.268%` | `6.408%` |
| 区域 RAG 改善富集 | `1.245×` | `1.298×` |
| RAG 对单样本有益的比例 | `91.92%` | `81.36%` |

冻结门槛全部通过：confirmation 误差抬升 ≥3%、困难富集 ≥1.15×、RAG 改善 ≥3%、RAG 改善相对全体富集 ≥1.10×。这证明了用户所说的核心对象确实存在：**困难且检索可改善的样本不是随机散点，而能在模型 × 数据空间中形成时间外可复现区域。**

### 10.3 这些样本具有什么性质

![冻结区域的历史属性](../outputs/joint_hard_rag_poc/JHR-OPT2-REGION-CONSISTENT-ETTh1/64f092f4f78b/figures/joint_region_properties.png)

下表是相对同期全体的 train-standardized mean shift；八个最显著属性在 development 与 confirmation 中方向全部一致。

| 历史属性 | Development | Confirmation | 解释 |
|---|---:|---:|---|
| LUFL 平均水平 | `+0.943` | `+0.336` | 低有用负载水平偏高 |
| LUFL 波动 | `+0.889` | `+0.267` | 低有用负载变化更强 |
| LULL 平均水平 | `+0.869` | `+0.503` | 低无用负载水平偏高 |
| LULL 窗口末值 | `+0.837` | `+0.583` | 窗口结束仍处高位 |
| MUFL 窗口末值 | `-0.736` | `-1.127` | 中有用负载末值偏低 |
| HUFL 窗口末值 | `-0.646` | `-1.029` | 高有用负载末值偏低 |
| HULL 窗口末值 | `+0.442` | `+0.756` | 高无用负载末值偏高 |

因此该区域对应一种可描述的多变量负载状态组合，而不是笼统的“低密度”或单个高误差点。几个简单模型行为标量在区域内外接近，说明区分信息主要存在于完整的多步、多通道预测与 RAG 修正形状中，而不是“修正幅度越大越困难”这种单一阈值。

## 11. 完整数据上的定向 RAG 增强

### 11.1 公平训练组

所有组都使用完整的 8,521 个真实训练窗口，不存在 Full/Gap 对照。每个 update 固定保留 256 个真实样本、共 1,000 updates；增强组额外使用 auxiliary batch 64、weight 0.01。三个随机种子为 `2024/2025/2026`。

| 组别 | 辅助数据 | 回答的问题 |
|---|---|---|
| Base | 无 | 完整数据普通训练基线 |
| Hard-Replay | 重复目标联合区域真实 seed | 只增加困难区域曝光是否足够 |
| Generic-RAG-Aug | 等预算随机区域 seed 的 RAG 合成 | 不做定向时的 RAG 增强 |
| Targeted-RAG-Aug | 目标区域 seed 的 RAG 合成 | 联合空间定向是否有额外价值 |

RAG 合成使用严格完整窗口因果邻居；先在 16 维联合空间检索 top-8，再以训练标签选择未来演化最一致的邻居。没有生成未知伪标签，监督来自真实 seed/neighbor 的完整历史—未来轨迹。

### 11.2 三轮机制优化

| 轮次 | 关键变化 | Target vs Base 目标区 | Target vs Generic 目标区 | Target vs Replay 目标区 | Overall vs Base |
|---|---|---:|---:|---:|---:|
| JHR-POC | α=0.05，seed future | `+0.041%` | `+0.029%` | `-0.010%` | `+0.028%` |
| JHR-OPT1 | α=0.10，history/future 同步混合 | `+0.048%` | `+0.071%` | `-0.003%` | `-0.014%` |
| JHR-OPT2 | 再要求邻居属于同一联合区域 | `+0.045%` | `+0.040%` | `-0.023%` | `+0.031%` |

JHR-POC 的合成历史相对 seed RMS 仅约 3.2%，未来完全相同，因此实质接近带微扰 Replay。OPT1 让历史和未来同时向高一致性邻居移动；OPT2 进一步把被选邻居的同区率从 `70.27%` 提高到 `100%`，保留 1,334 个有同区严格因果邻居的目标 seed。

### 11.3 最终 JHR-OPT2 结果 `[NO-GO]`

![定向 RAG 增强训练结果](../outputs/joint_hard_rag_poc/JHR-OPT2-REGION-CONSISTENT-ETTh1/64f092f4f78b/figures/targeted_rag_training_results.png)

数值为三个随机种子 confirmation mean：

| 组别 | Overall MAE | 目标区域 MAE | 非目标区域 MAE |
|---|---:|---:|---:|
| Base | `0.380551` | `0.400075` | `0.377652` |
| Hard-Replay | `0.380479` | **`0.399802`** | `0.377610` |
| Generic-RAG-Aug | `0.380779` | `0.400054` | `0.377917` |
| Targeted-RAG-Aug | **`0.380434`** | `0.399896` | **`0.377545`** |

Targeted-RAG 的 overall MAE 数值上比 Base 改善 `0.0306%`，目标区改善 `0.0447%`，且比 Generic-RAG 的 overall/目标区分别好 `0.0905%/0.0395%`。这支持“模型 × 数据定向优于随机增强”的方向。

但效应远小于 1% 实用门槛：Targeted-RAG 目标区相对 Base 的时间块 bootstrap 95% CI 为 `[-0.0319%, +0.1871%]`，跨 0；只有 2/3 seeds 改善。Hard-Replay 的目标区 MAE仍比 Targeted-RAG 低 `0.0235%`。因此不能声称已经实现稳定或有意义的整体性能提升，增强 gate 为 `false`。

## 12. 修正后的结论与后续边界

本轮支持的主张：

1. **联合空间视角成立。** 无需用 validation 误差直接作为空间特征，就能找到时间外稳定的困难且 RAG 可改善区域。
2. **这些区域具有稳定的数据性质。** 多变量负载组合在 development/confirmation 中方向一致，可作为后续生成约束。
3. **定向有弱但一致的价值。** 三轮中 Targeted-RAG 均优于同机制 Generic-RAG；OPT2 同时取得最佳 overall mean。

本轮尚不支持的主张：

1. 当前 RAG 插值增强没有超过目标区域真实样本 Replay；
2. `+0.031%` overall 数值变化远不足以称为性能提升；
3. 当前只确认了 ETTh1 × TSMixer，尚未证明跨模型区域差异。

当前瓶颈不再是“困难样本找错了”，而是生成器仍沿真实 seed 与已有邻居做局部凸插值，提供的新训练信息太少。因为 confirmation 已用于三轮机制诊断，本文件不再用同一 confirmation 扫 α、weight 或更多 target mode。若继续，应在新的时间块或新数据集上预注册一个真正改变信息内容的生成器，例如学习联合区域内的状态转移组合，而不是继续微调局部插值参数；并继续保留 Hard-Replay 与 Generic-RAG 两个控制。

### 12.1 正确主线产物

- 主配置：[`etth1_tsmixer_joint_hard_rag_poc_96_24.yaml`](../configs/synthesis/etth1_tsmixer_joint_hard_rag_poc_96_24.yaml)
- Mixed-future 配置：[`etth1_tsmixer_joint_hard_rag_mixed_96_24.yaml`](../configs/synthesis/etth1_tsmixer_joint_hard_rag_mixed_96_24.yaml)
- 最终同区检索配置：[`etth1_tsmixer_joint_hard_rag_region_consistent_96_24.yaml`](../configs/synthesis/etth1_tsmixer_joint_hard_rag_region_consistent_96_24.yaml)
- 实现：[`run_joint_hard_rag_augmentation_poc.py`](../tools/run_joint_hard_rag_augmentation_poc.py)
- 测试：[`test_joint_hard_rag_augmentation_poc.py`](../tests/test_joint_hard_rag_augmentation_poc.py)
- JHR-POC 结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-POC-ETTh1/c95e52bc9fd9/summary.json)
- JHR-OPT1 结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT1-MIXED-ETTh1/4442721f55f3/summary.json)
- JHR-OPT2 结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT2-REGION-CONSISTENT-ETTh1/64f092f4f78b/summary.json)

截至 OPT2 的相关测试为 `23 passed`；所有 JHR 结果均记录 `test_accessed=false`。

## 13. RAG 状态转移拼接探索（JHR-OPT3–OPT7）`[EXPLORATORY]`

### 13.1 为什么替换线性插值

OPT2 的 Targeted-RAG 虽然方向上优于 Generic-RAG，但目标区改善只有 `0.0447%`，并且仍不如直接 Hard-Replay。其合成样本只是 seed 与一个相似邻居之间的 `α=0.10` 凸插值，提供的新状态转移信息有限。

本轮保持联合空间、冻结区域、因果检索、训练 updates、辅助权重和三个随机种子不变，只把生成器改成：

1. 保留 seed 的前 50% 历史；
2. 从同一联合 cluster 的严格因果 top-8 邻居中选择具有不同真实未来演化的 donor；
3. 仅用历史标准差将 donor 在拼接点对齐到 seed；
4. 用 12 个历史步平滑过渡；
5. 后半段历史和未来标签完整来自同一条变换后的 donor 状态转移。

因此它不产生伪标签，也不是只对真实标签加噪声，而是用检索到的真实轨迹构造新的“seed 前缀—donor 状态转移”组合。

![RAG 状态转移拼接示例](../outputs/joint_hard_rag_poc/JHR-OPT5-ROBUST-TRANSITION-ETTh1/c84b5a60690a/figures/transition_graft_examples.png)

蓝色虚线是拼接点，黑色点线是预测边界。拼接后历史和未来保持同源，且未来相对原 seed 明显变化。

### 13.2 逐步探索结果

以下均为相对各自同预算 Base 的 confirmation 改善；正值表示 MAE 降低。由于 OPT3–OPT7 已反复查看同一 confirmation，本节只能用于机制诊断，不能作为新的独立确认。

| 轮次 | 唯一改动 | Overall | 原宽目标区 | vs Hard-Replay 目标区 | vs Generic 目标区 | 正向 seeds |
|---|---|---:|---:|---:|---:|---:|
| OPT2 | 原同区线性插值 | `+0.031%` | `+0.045%` | `-0.023%` | `+0.040%` | 2/3 |
| OPT3 | 状态转移拼接 | `+0.166%` | `+0.100%` | `+0.032%` | `-0.057%` | 2/3 |
| OPT5 | 再加训练集 5% 通道尺度下限 | **`+0.171%`** | **`+0.102%`** | **`+0.034%`** | `-0.066%` | 3/3（一个近似持平） |
| OPT6 | donor 使用次数均衡 | `+0.102%` | `+0.063%` | `-0.005%` | `-0.021%` | 3/3 |
| OPT7 | 只保留历史数据空间仍属目标区的拼接 | `+0.060%` | `-0.014%` | `-0.097%` | `-0.149%` | 1/3 |

OPT4 另行尝试只保留 RAG 收益相对全体富集的 clusters `4/18`。该区域在 confirmation 中只有 36 个样本，虽然误差抬升 `22.46%`、困难富集 `3.05×`、RAG 改善 `11.84%`，定向增强却使该小区域退化 `0.912%`。因此“区域越窄越困难”不等于“越适合合成训练”。

### 13.3 当前最佳：鲁棒状态转移拼接 OPT5

![OPT5 四组训练对比](../outputs/joint_hard_rag_poc/JHR-OPT5-ROBUST-TRANSITION-ETTh1/c84b5a60690a/figures/targeted_rag_training_results.png)

| 组别 | Overall MAE | 目标区域 MAE |
|---|---:|---:|
| Base | `0.380551` | `0.400075` |
| Hard-Replay | `0.380479` | `0.399802` |
| Generic transition RAG | **`0.379810`** | **`0.399404`** |
| Targeted transition RAG | `0.379899` | `0.399668` |

相对旧线性 Targeted-RAG，OPT5 的 overall/目标区分别改善 `0.1408%/0.0570%`；相对 Base 改善 `0.1714%/0.1017%`；目标区也数值上超过 Hard-Replay `0.0335%`。这说明状态转移拼接确实比局部插值提供了更多训练信息。

但目标区相对 Base 的时间块 bootstrap 95% CI 为 `[-0.0508%, +0.3158%]`，仍跨 0；且同机制 Generic transition RAG 的 overall/目标区相对 Base 改善更大，分别为 `0.1946%/0.1676%`。增强 gate 仍为 `false`。

### 13.4 为什么还不能称为“补齐困难区域”

生成诊断显示，OPT5 的目标合成样本虽然 seed 与 donor 都属于冻结联合区域，但完成拼接后：

- 在 history-only 数据 PCA 空间中，只有 `45.6%` 以目标区域真实样本为最近邻；
- 5-NN 目标区域平均亲和度只有 `0.452`；
- 即生成的完整历史经常离开原目标数据形态。

OPT7 用 5-NN 亲和度 ≥`0.60` 过滤，保留 601/1,334 个样本并同步缩小所有控制组的增强池，但没有改善目标区。这说明只保证数据形态相似仍不够；困难区域由“数据性质 + 模型行为”共同定义，拼接后是否仍触发目标模型的困难/RAG 可改善行为尚未被约束。

donor 均衡也从反面支持这一点：OPT6 将目标唯一 donor 比例从 `35.3%` 提到 `66.2%`，性能反而下降。真正重要的不是机械增加 donor 数量，而是生成后的样本是否仍落在模型条件的有效缺口中。

### 13.5 本轮判定与下一步

本轮支持：

1. RAG 状态转移拼接优于原线性插值，并数值上略微超过 Hard-Replay；
2. 它能产生真实标签同源、明显不同于 seed 的训练轨迹；
3. 鲁棒尺度下限是必要的数值保护。

本轮不支持：

1. 当前定向机制优于同预算 Generic transition augmentation；
2. 当前方法已稳定补齐困难区域；
3. `+0.171%` overall 已达到实用提升。

下一步最有依据的单点改进不是再调 splice、weight 或 donor 数量，而是**用冻结的基础模型与检索预测器重新评估合成历史，将合成样本投回完整的模型 × 数据联合空间，只保留仍属于困难且 RAG 可改善区域的候选**。这需要让两个冻结模型能对合成历史生成预测行为特征。正式验证必须换用未参与 OPT3–OPT7 选择的新时间块或新数据集，然后只评估一次。

### 13.6 产物

- 生成实现：[`tail_synthesis_utils.py`](../tools/tail_synthesis_utils.py)
- 实验入口：[`run_joint_hard_rag_augmentation_poc.py`](../tools/run_joint_hard_rag_augmentation_poc.py)
- OPT3 原状态转移：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT3-TRANSITION-GRAFT-ETTh1/88ea73e93ba1/summary.json)
- OPT4 高精度区域负结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT4-HIGH-PRECISION-TRANSITION-ETTh1/c7fd6529a4d8/summary.json)
- OPT5 当前最佳：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT5-ROBUST-TRANSITION-ETTh1/c84b5a60690a/summary.json)
- OPT6 donor 均衡负结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT6-BALANCED-TRANSITION-ETTh1/aaa46d3c8857/summary.json)
- OPT7 history-only 区域保持负结果：[`summary.json`](../outputs/joint_hard_rag_poc/JHR-OPT7-REGION-PRESERVING-TRANSITION-ETTh1/f4c42b4377c4/summary.json)

所有运行均使用完整真实训练集、`artificial_samples_removed=0`、`test_accessed=false`；加入状态转移机制后的最终相关测试为 `29 passed`。

## 14. 困难时序样本的本质探索（HSG-POC）

### 14.1 本轮先回答什么

此前的联合区域实验已经证明 ETTh1 × TSMixer 上存在困难且 RAG 推理可改善的样本，但它仍把困难区域当作聚类结果来使用，没有回答这些样本为什么困难。本轮暂停合成，不使用 RAG 定义样本，也不删除训练数据，只研究三个问题：

1. 困难样本在可解释的数据性质空间中有什么共同特征？
2. 它们在目标模型的内部表征空间、相对训练流形的位置有什么特征？
3. 这些特征能否同时经受“同数据集换模型”和“同模型换数据集”的检验？

实验组合为 ETTh1 × TSMixer/PatchTST/SegRNN，以及 Weather × TSMixer。所有模型使用完整 train，窗口统一为 96→24，每个组合训练 `2024/2025/2026` 三个随机种子。Validation 仍分成 development、120-window embargo 和较晚的 confirmation；test 未构造、未读取。

困难样本金标准是每个时间块中三种子 ensemble 的标准化数据空间样本 MAE 前 20%。这里的“标准化数据空间”是数据加载器按训练集统计量缩放后的模型训练空间，不再除以单个窗口或通道的局部标准差。

本轮专门修正了一处重要数值伪象：初版局部归一化在 Weather 的长期常量通道上把正常 MAE 从 `0.204` 放大到 `114.5`，并制造了接近完美的行为相关性。修正后困难定义与模型实际训练/评估目标一致；仅相对形态特征使用 train-only 20% 分位尺度下限。相关单元测试为 `8 passed`。

### 14.2 测量的四层空间

| 层次 | 不读取未来的量 | 事后解释量 |
|---|---|---|
| 数据性质 | 水平、窗口波动、趋势、端点位移、粗糙度、自相关、周期差、多通道相关和有效秩等 | 无 |
| 数据训练流形 | train-only PCA 重构残差、kNN 距离、坐标范数、邻居未来分散度 | 实际未来相对数据邻居未来中心的转移新颖度 |
| 模型内部表征流形 | 预测头之前的 TSMixer hidden、PatchTST encoder、SegRNN GRU hidden；再测 train-only PCA/kNN 几何 | 实际未来相对模型表征邻居未来中心的转移新颖度 |
| 模型无标签行为 | 预测幅度、趋势、粗糙度、相对最后观测的偏离、三种子预测分歧 | 无 |

“转移新颖度”需要揭示 validation 未来，因此只用于回答困难本质，明确标为 oracle，完全不进入无标签探针。它不是可部署检测器。

### 14.3 同一数据集换模型：既有共享困难，也有模型专属困难

![ETTh1 三模型困难样本重合](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/etth1_cross_model_overlap.png)

| ETTh1 模型对 | 误差排序 Spearman | Top-20% 困难集合 Jaccard |
|---|---:|---:|
| TSMixer / PatchTST | `0.861` | `0.723` |
| TSMixer / SegRNN | `0.729` | `0.370` |
| PatchTST / SegRNN | `0.710` | `0.367` |

确认段所有窗口中，`9.57%` 对三个模型都困难，`9.64%` 对恰好两个模型困难，`12.05%` 只对一个模型困难。由于每个模型各自只有 20% 困难样本，三模型共有的 9.57% 已说明存在显著的数据固有困难核心；SegRNN 与另外两者只有约 0.37 的集合重合，又说明模型内部表征和归纳偏置会产生很大的专属困难尾部。

三种子之间的困难集合 Jaccard 在 confirmation 为 `0.831–0.887`，ensemble 困难样本被各单种子共同判难的平均比例为 `0.947–0.965`。因此上述模型差异明显大于同架构随机初始化噪声。

![同一 ETTh1 数据空间上的三模型误差](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/etth1_cross_model_data_maps.png)

三幅图使用完全相同的数据流形坐标；颜色是各模型误差分位，青色空心点是该模型确认段的困难样本。困难点部分共享、部分变化，直观显示了困难不能只由数据坐标单独定义。

### 14.4 数据空间与训练流形性质

不控制其他因素时，确认段 Spearman 如下；正值表示该量越大越困难：

| 性质 | ETTh1 TSMixer | ETTh1 PatchTST | ETTh1 SegRNN | Weather TSMixer |
|---|---:|---:|---:|---:|
| 窗口内波动幅度 | `0.575` | `0.584` | `0.516` | `0.051` |
| 数据流形 PCA 重构残差 | `0.364` | `0.345` | `0.229` | `0.403` |
| 数据流形 kNN 距离 | `0.270` | `0.231` | `0.044` | `0.333` |
| 端点位移 | `0.240` | `0.238` | `0.100` | `0.350` |

结论分两层：

1. 在 ETTh1 中，高局部幅度是共享的直接困难来源；但该性质在 Weather 上几乎不成立，所以它不是跨数据集本质。
2. PCA 重构残差在四个组合中始终为正，说明困难历史更常含有训练数据主流低维结构难以重构的成分。kNN 距离总体也为正，但 SegRNN 上很弱；“历史稀疏”是风险因素，不是充分定义。

更细的粗糙度、自相关、频谱熵、多通道有效秩等方向会随数据集变化。例如通道有效秩在 ETTh1 的三个模型上总体为正，在 Weather × TSMixer 上为负。由此不能把“高频”“低周期性”或“多变量复杂度高”中的任何一个写成困难时序样本的普遍定义。

![跨组合性质相关性](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/property_correlation_heatmap.png)

### 14.5 模型内部表征与模型训练流形性质

![模型内部表征流形](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/latent_manifold_maps.png)

各图是对应模型预测头之前的表征，颜色为误差分位。不同架构把同一 ETTh1 历史组织成完全不同的流形，这解释了为什么同一数据样本可能只对某一种模型困难。

| 表征流形性质 | ETTh1 TSMixer | ETTh1 PatchTST | ETTh1 SegRNN | Weather TSMixer |
|---|---:|---:|---:|---:|
| latent PCA 重构残差 | `0.406` | `0.403` | `0.528` | `0.240` |
| latent kNN 距离 | `0.396` | `0.170` | `0.484` | `0.385` |

两项在四个组合的确认段全部为正，且通常比原始数据流形距离更强。也就是说，真正与某个模型困难相关的不是只看输入是否少见，而是该输入经过模型编码后，是否落到该模型训练表征流形的边缘或流形外。该效应对 SegRNN 尤其明显：仅用四个 latent 几何量，在较早 development 拟合线性探针、到较晚 confirmation 测试，AUROC 达 `0.781`。

但这一结论也不是“离 latent 中心越远必然困难”。ETTh1 × TSMixer 的 latent 线性探针只有 `0.428`，表明表征几何的有效形式依赖模型；应使用距离、重构残差和不确定性组合，而不能固定一个全局半径阈值。

### 14.6 控制简单形态后，最接近“本质”的性质

为排除“流形距离只是大幅度/大趋势的另一种写法”，本轮在 development 与 confirmation 内分别对秩相关控制了四个基本数据量：窗口幅度、水平、趋势强度和端点位移。

![控制基本数据形态后的相关性](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/conditional_property_correlation_heatmap.png)

| 条件相关性质 | ETTh1 TSMixer | ETTh1 PatchTST | ETTh1 SegRNN | Weather TSMixer |
|---|---:|---:|---:|---:|
| **模型表征邻域的未来转移新颖度** | **`0.381`** | **`0.476`** | **`0.449`** | **`0.290`** |
| 数据邻域的未来转移新颖度 | `0.341` | `0.345` | `0.419` | `0.379` |
| 三种子预测分歧 | `0.315` | `0.229` | `0.294` | `0.312` |
| latent kNN 距离 | `0.146` | `0.088` | `0.245` | `0.257` |

前两项在四个组合的 development 和 confirmation 中方向全部为正。最稳定、最接近本质的描述因此是：

> **困难样本往往不是“眼前历史完全没见过”，而是模型把当前历史归入某个已有邻域后，真实未来却发生了该邻域训练样本没有充分覆盖的状态转移。输入离训练支持越远、模型内部表征越偏离训练流形，发生这种条件转移缺口的风险越高。**

模型表征邻域的转移新颖度通常强于原始数据邻域，说明“相似历史”应由目标预测模型如何理解该历史来定义，而不能只依赖手工特征或欧氏距离。这也是“模型 × 数据空间”的实质。

需要避免一个循环论证：转移新颖度使用真实未来，与预测误差共享 outcome，因此只能解释困难，不能在预测前直接检测困难。当前最稳定的无标签替代量是三种子预测分歧；更低成本的候选是单模型 latent 距离/PCA 残差。它们可以定位高风险区域，但不能取代事后 MAE 金标准。

### 14.7 无标签定位能力与当前边界

![时间外无标签线性探针](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/figures/block_probe_heatmap.png)

从较早 development 学习、在较晚 confirmation 测试时，各组合最佳无标签特征块 AUROC 为：

| 组合 | 最佳特征块 | AUROC |
|---|---|---:|
| ETTh1 × TSMixer | 模型预测行为 | `0.622` |
| ETTh1 × PatchTST | latent 流形 | `0.679` |
| ETTh1 × SegRNN | latent 流形 | `0.781` |
| Weather × TSMixer | 模型预测行为 | `0.753` |

这已经明显高于随机，但不存在一个在所有组合上都最佳的固定检测器；简单拼接所有特征有时反而因时间分布漂移而变差。本轮因此只确认性质和优化方向，不宣称已经得到最终困难检测器，也不启动新的增强训练。

### 14.8 对 RAG 增强主线的直接含义

本轮证据否定了两种过于简单的叙事：

1. 不能随机挖掉数据再让 RAG 恢复；那只是在测试缺失数据补全。
2. 不能只在输入空间找低密度点或围绕高误差 seed 做局部插值；真正缺的是条件状态转移，而不只是历史点数量。

下一轮最小可证伪方案应围绕“模型条件转移覆盖”设计：

1. 用冻结基础模型建立 train 的 latent 邻域；训练样本未来已知，可做 leave-one-out 转移新颖度图，不需要额外困难检测模型。
2. 目标区域由 latent 越界/重构残差与低成本模型不确定性定位；高误差只用于验证该区域，不作为空间输入。
3. RAG 检索与目标模型表征相近、但包含稀有真实后续转移的 donor，合成新的“历史条件—状态转移”组合。
4. 合成后必须重新投影到目标模型 latent 空间，并检查它是否减少该区域的转移覆盖缺口；再与 Hard-Replay、随机/非定向 transition RAG 做等预算比较。

这比 OPT3–OPT7 的改进更具体：RAG 不再追求“生成历史仍属于旧聚类”，而是追求“在目标模型认为相似的历史条件下，补充训练中稀少、但真实验证未来会发生的状态转移”。

### 14.9 本轮判定与产物

当前判定为：**困难样本性质发现通过；最终无标签检测器尚未冻结；新的 RAG 增强实验暂未开始。**

- 配置：[`hard_sample_geometry_poc.yaml`](../configs/analysis/hard_sample_geometry_poc.yaml)
- 实现：[`run_hard_sample_geometry_study.py`](../tools/run_hard_sample_geometry_study.py)
- 测试：[`test_hard_sample_geometry_study.py`](../tests/test_hard_sample_geometry_study.py)
- 机器可读结果：[`summary.json`](../outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/summary.json)
- 运行目录：`outputs/hard_sample_geometry/HSG-POC-CROSS-MODEL-DATASET-V2/df174d8cd236/`

复现命令：

```bash
MPLCONFIGDIR=/tmp/mpl-hsg pytest -q tests/test_hard_sample_geometry_study.py
MPLCONFIGDIR=/tmp/mpl-hsg python -u tools/run_hard_sample_geometry_study.py \
  --config configs/analysis/hard_sample_geometry_poc.yaml
```

本轮测试结果为 `8 passed`；所有组合均记录 `rag_used_in_hard_definition=false`、`artificial_samples_removed=0`、`test_accessed=false`。

## 15. 模型条件状态转移补齐：预注册方案（MCTR-POC-V1）

> 本节在运行训练结果前写入。实现与结果完成后只追加第 16 节，不修改本节门槛。

### 15.1 核心假设

第 14 节发现：控制历史幅度、水平、趋势和端点位移后，困难度最稳定地对应“真实未来偏离目标模型表征邻域内已见未来转移”。因此本轮检验：

> 如果 RAG 在目标模型 latent 邻域中检索训练集已知的稀有真实转移，并将其拼接到同一模型条件下的新历史前缀上，那么它应比重复稀有样本和非定向状态转移拼接更有效地降低目标区域的条件转移覆盖缺口，并最终降低普通预测模型的 MAE。

### 15.2 开发与冻结确认组合

| 组合 | 角色 | 原因 |
|---|---|---|
| ETTh1 × TSMixer | 机制开发对照 | 第 14 节已查看该组合 validation，只能作为探索结果 |
| ETTh2 × TSMixer | 冻结跨数据集确认 | 同一模型、未参与第 14 节性质选择的新数据集 |
| ETTh2 × SegRNN | 冻结跨模型确认 | 同一新数据集、不同表征机制 |

每个组合使用完整 train、96→24、多变量预测和 `2024/2025/2026` 三个训练种子。一个 seed=2026 的普通 Base 同时作为 frozen latent atlas，不额外训练检测器。Validation 按时间划分 development、120-window embargo、confirmation；所有生成规则和门槛对三个组合完全相同；test 不构造、不读取。

### 15.3 Train-only 模型条件转移图谱

1. 从 frozen Base 的预测头之前提取每个 train 历史的内部表征；只用 train 拟合标准化器和 16 维 whitened PCA。
2. 每个训练窗口只检索其完整窗口结束时间不晚于当前历史开始的 32 个严格因果 latent 邻居。
3. 未来转移定义为相对历史末值、由 train-only 稳健尺度归一化的完整 24 步变化。
4. 一个训练样本的转移新颖度，是其真实转移到 latent 邻居转移中心的 RMS 距离。目标 train seeds 固定为有效样本中的前 20%。
5. 对 validation 只使用历史 latent：风险分数由“邻居训练转移新颖度”与“到训练 latent 的距离”等权秩几何平均得到；development 与 confirmation 各自无标签取前 20% 为目标区域。

Validation 未来只用于事后检查目标区是否真的更难，以及合成库是否缩小 oracle 转移覆盖缺口，不进入区域定位、检索、donor 选择或生成。

### 15.4 四个等预算训练组

| 组别 | 辅助样本 | 作用 |
|---|---|---|
| Base | 无 | 完整真实数据普通训练 |
| Transition-Replay | 重复 top-20% 新颖转移真实样本 | 排除增加稀有样本曝光的贡献 |
| Generic-Transition-RAG | 等量随机 seed + latent 因果邻居中的 future-diverse donor | 排除状态转移拼接本身的贡献 |
| Model-Conditioned-Transition-RAG | top-20% 新颖转移 seed + latent 邻域中训练转移新颖度最高的 donor | 待验证方法 |

两个 RAG 组都使用同一个真实状态转移拼接器：保留 seed 前 50% 历史，用 12 步平滑连接 donor 后半历史，并令未来完整来自同一条对齐后的真实 donor 轨迹。所有组每步固定保留 real batch 256、共 1,000 updates；三个辅助组统一 auxiliary batch 64、loss weight 0.01，样本预算完全相等。

### 15.5 合成投影与覆盖证据

所有合成历史重新输入 frozen Base 并投回该模型 latent atlas，报告：

1. 合成历史对 top-20% 新颖转移训练区的 latent kNN 亲和度；
2. 相对训练流形的 latent 距离；
3. 合成转移相对其 latent 训练邻域的转移新颖度；
4. 在 validation confirmation 目标区内，真实未来转移到 latent 近邻候选转移的最小 RMS 距离，在 Base/Replay/Generic/Targeted 四种参考库下的变化。

第 4 项是 oracle 机制解释，只回答是否真的补到了缺失转移，不作为部署时检测输入。

### 15.6 预注册门槛

单组合只有同时满足以下条件才算通过：

1. 无标签目标区 confirmation MAE 相对同期全体抬升至少 5%，困难样本富集至少 1.15×；
2. Targeted 在目标区的 oracle 条件转移覆盖距离相对 Base 改善为正，并优于 Generic；
3. Targeted 目标区 MAE 相对 Base 改善至少 0.20%，overall 不退化；
4. Targeted 目标区 MAE同时优于等预算 Replay 和 Generic；
5. 至少 2/3 seeds 的目标区 MAE优于对应 Base；非目标区相对 Base 退化不超过 0.50%。

项目级结论只有两个冻结确认组合都通过时才为 GO。ETTh1 × TSMixer 无论结果如何都不计入项目级 gate，也不据此修改 ETTh2 的任何设置。

预注册配置：[`model_conditioned_transition_rag_poc.yaml`](../configs/synthesis/model_conditioned_transition_rag_poc.yaml)。

## 16. MCTR-POC-V1 实验结果（2026-08-25）`[NO-GO]`

### 16.1 实现与数值审计

实现严格遵守第 15 节协议：完整真实训练集、单个 frozen Base latent atlas、train-only 转移新颖度、严格因果 top-32 检索、四组等预算训练、三个随机种子和未改动的通过门槛。

analyze 阶段发现 ETTh2 存在近乎恒定通道。旧状态转移拼接器只计算“每通道分位尺度下限”，常量通道的下限仍接近零，最初使合成相对 RMS 虚假达到数百至数万。正式下游训练前，将实现修正为：

```text
scale_floor[channel]
  = max(channel train-window 20% quantile,
        all train-window/channel 20% quantile)
```

这一修正与预注册的 train-only 稳健尺度定义一致，不读取任何 validation 标签，也没有修改检索、donor 选择、训练预算或 gate。修正后各组合合成历史 RMS 为 `0.94–1.45`、未来 RMS 为 `2.17–3.09`，不再存在数值爆炸。新旧相关测试共 `22 passed`。

### 16.2 无标签目标区能否定位困难样本

| 组合 | Confirmation 目标区/全体 MAE | 误差抬升 | 困难富集 | 风险—误差 Spearman | Gate |
|---|---:|---:|---:|---:|---|
| ETTh1 × TSMixer | `0.45963 / 0.38300` | `+20.01%` | `2.061×` | `0.136` | 通过 |
| ETTh2 × TSMixer | `0.31780 / 0.32903` | `-3.41%` | `0.529×` | `0.053` | **失败** |
| ETTh2 × SegRNN | `0.28607 / 0.24610` | `+16.24%` | `1.878×` | `0.299` | 通过 |

同一 ETTh2 数据上，基于“邻居训练转移新颖度 × latent 距离”的风险分数对 SegRNN 有效、对 TSMixer 反而选择了容易样本。这再次说明数据集不能拥有一个独立于模型的固定困难区；但也说明当前单模型 latent 风险公式本身不够通用，不能替代第 14 节表现更稳定的模型分歧信号。

### 16.3 生成器是否完成了它被要求的目标

| 组合 | Targeted 对稀有转移训练区亲和度 | Generic 亲和度 | Targeted 合成转移新颖度 | Generic 新颖度 |
|---|---:|---:|---:|---:|
| ETTh1 × TSMixer | `0.450` | `0.206` | `1.724` | `1.378` |
| ETTh2 × TSMixer | `0.412` | `0.213` | `2.159` | `1.476` |
| ETTh2 × SegRNN | `0.391` | `0.229` | `1.985` | `1.381` |

![ETTh2 TSMixer 合成样本回投](../outputs/model_conditioned_transition_rag/MCTR-POC-V1/6b40bbf9763f/combinations/ETTh2/TSMixer/figures/synthetic_latent_projection.png)

Targeted 的亲和度约为 Generic 的 1.7–2.2 倍，转移新颖度也稳定更高。也就是说，实现没有“定向失败”：它确实把样本投到了目标模型的稀有转移区域，并生成了更罕见的状态转移。

### 16.4 但稀有转移不等于验证分布需要的缺口

下表是 confirmation 无标签目标区的 oracle 条件转移覆盖距离相对 Base 改善；正值越大越好：

| 组合 | Replay | Generic | Model-Conditioned Targeted |
|---|---:|---:|---:|
| ETTh1 × TSMixer | `0.000%` | `+0.715%` | **`-1.636%`** |
| ETTh2 × TSMixer | `0.000%` | `+4.728%` | **`-6.267%`** |
| ETTh2 × SegRNN | `0.000%` | `-0.442%` | **`-1.386%`** |

Targeted 在三个组合上都让真实验证转移离最近候选更远，并且全部差于 Generic。原因是当前 donor 规则最大化“训练集中有多稀有”，却没有回答“后续验证分布缺的是什么”。它会把合成预算推向极端训练尾部；极端尾部是真实的，但可能不是未来需求。

因此第 14 节的本质结论需要补充一个限定：**转移新颖度适合描述困难 outcome，但不能单独充当生成目标。补缺必须同时满足条件相似、转移稀缺和未来需求匹配。**

### 16.5 三种子下游结果

![跨组合结果摘要](../outputs/model_conditioned_transition_rag/MCTR-POC-V1/6b40bbf9763f/figures/cross_combination_summary.png)

数值均为 confirmation 三种子 mean：

| 组合 | 组别 | Overall MAE | 无标签目标区 MAE |
|---|---|---:|---:|
| ETTh1 × TSMixer | Base | `0.380551` | **`0.452557`** |
|  | Transition-Replay | `0.380937` | `0.453143` |
|  | Generic-Transition-RAG | **`0.380067`** | `0.455085` |
|  | Model-Conditioned-Transition-RAG | `0.380530` | `0.454482` |
| ETTh2 × TSMixer | Base | `0.323212` | `0.316616` |
|  | Transition-Replay | `0.326188` | `0.322527` |
|  | Generic-Transition-RAG | `0.320178` | `0.314673` |
|  | Model-Conditioned-Transition-RAG | **`0.319865`** | **`0.313159`** |
| ETTh2 × SegRNN | Base | `0.244856` | `0.283776` |
|  | Transition-Replay | `0.244711` | `0.283187` |
|  | Generic-Transition-RAG | **`0.244206`** | **`0.281180`** |
|  | Model-Conditioned-Transition-RAG | `0.244282` | `0.282385` |

Targeted 相对各控制的变化：

| 组合 | Overall vs Base | 目标区 vs Base | 目标区 vs Replay | 目标区 vs Generic | 正向 seeds |
|---|---:|---:|---:|---:|---:|
| ETTh1 × TSMixer | `+0.005%` | **`-0.425%`** | `-0.296%` | `+0.133%` | `0/3` |
| ETTh2 × TSMixer | `+1.035%` | `+1.092%` | `+2.905%` | `+0.481%` | `2/3` |
| ETTh2 × SegRNN | `+0.235%` | `+0.490%` | `+0.283%` | **`-0.429%`** | `2/3` |

ETTh1 目标区相对 Base 的时间块 bootstrap 95% CI 为 `[-0.867%, -0.222%]`，确认退化。ETTh2 × TSMixer 的 Targeted 虽然获得约 1% 改善且优于全部训练控制，但其目标区事前并不困难、oracle 覆盖又明显恶化，不能将收益解释为“补齐困难转移”，更可能是一般辅助正则化。ETTh2 × SegRNN 有正收益，但 Generic 的目标区更好。

### 16.6 预注册 gate 与结论

| Gate | ETTh1 TSMixer | ETTh2 TSMixer | ETTh2 SegRNN |
|---|---|---|---|
| 目标区确实困难 | 通过 | **失败** | 通过 |
| Targeted 改善且胜过 Generic 覆盖 | **失败** | **失败** | **失败** |
| 目标区 ≥0.20% 且 overall 不退化 | **失败** | 通过 | 通过 |
| 胜过 Replay 与 Generic | **失败** | 通过 | **失败** |
| ≥2/3 seeds 改善 | **失败** | 通过 | 通过 |
| 单组合总 gate | **NO-GO** | **NO-GO** | **NO-GO** |

两个冻结确认组合通过数为 `0/2`，项目 gate 为 **NO-GO**。不能声称当前方法通过 RAG 补齐了模型条件困难区域。

### 16.7 真正明确的下一优化路径

本轮已经排除“把训练转移新颖度最大化”这一简单实现。下一版若继续，不应调 top-k、splice 或辅助权重，而应只改变 donor 目标：

1. **风险定位加入单模型不确定性。** 使用同一个 frozen Base 的 MC-dropout 或训练快照分歧，不再额外训练三个检测模型；与 latent 越界联合，先解决 ETTh2 × TSMixer 选择容易样本的问题。
2. **从 rarity-only 改为 demand-matched。** 转移新颖度只作为最低稀缺门槛；donor 排序应匹配目标历史的无标签“未来需求方向”，候选方向可来自基础预测与检索增强预测的修正、简单预测器共识或 dropout 预测分布，而不是选择最极端 donor。
3. **覆盖 gate 前置。** 只要开发组合上 Targeted 的 oracle 覆盖仍不优于 Generic，就不再进行下游训练。这样可直接排除“生成很新但补错位置”的方案。
4. **再次确认必须换新数据。** ETTh2 已用于本轮最终判断，下一次冻结确认应使用未查看 outcome 的 ETTm1 或其他数据集。

这条优化路径仍只需要一个目标预测模型和一个现有 RAG/不确定性推理过程，不需要另训复杂困难检测器。

### 16.8 产物与复现

- 配置：[`model_conditioned_transition_rag_poc.yaml`](../configs/synthesis/model_conditioned_transition_rag_poc.yaml)
- 实现：[`run_model_conditioned_transition_rag.py`](../tools/run_model_conditioned_transition_rag.py)
- 测试：[`test_model_conditioned_transition_rag.py`](../tests/test_model_conditioned_transition_rag.py)
- 完整结果：[`summary.json`](../outputs/model_conditioned_transition_rag/MCTR-POC-V1/6b40bbf9763f/summary.json)
- 运行目录：`outputs/model_conditioned_transition_rag/MCTR-POC-V1/6b40bbf9763f/`

复现命令：

```bash
MPLCONFIGDIR=/tmp/mpl-mctr pytest -q \
  tests/test_model_conditioned_transition_rag.py \
  tests/test_hard_sample_geometry_study.py \
  tests/test_joint_hard_rag_augmentation_poc.py

MPLCONFIGDIR=/tmp/mpl-mctr python -u \
  tools/run_model_conditioned_transition_rag.py \
  --config configs/synthesis/model_conditioned_transition_rag_poc.yaml \
  --stage all
```

全部运行记录 `artificial_samples_removed=0`、`validation_labels_used_for_targeting=false`、`test_accessed=false`。

## 17. 时间感知转移需求匹配：预注册方案（TATR-BACKTEST-V1）

> 本节在运行结果前写入。由于 MCTR-V1 已证明“训练中最稀有”不等于“未来需要”，本轮只做训练集内部滚动离线验证；门槛通过前不训练新的增强模型，不读取 validation/test。

### 17.1 要验证的假设

训练集与后续数据的差异可能来自季节位置和缓慢时间漂移。时间戳若有效，应让我们在相似模型表征中优先选择与目标时段日历相符、且更接近当前阶段的真实历史—未来转移，而不是选择绝对最稀有转移。

本轮直接检验两个问题：

1. 加入日历周期与新近度后，由过去训练转移预测未来转移的误差是否低于只用 latent 相似度？
2. 再加入同一个 frozen Base 的 MC-dropout 预测共识后，能否稳定优于 MCTR-V1 的“最大稀有度 donor”？

### 17.2 数据、模型与独立性

| 组合 | 角色 |
|---|---|
| ETTh1 × TSMixer | 机制开发 |
| ETTm1 × TSMixer | 冻结跨数据集确认 |
| ETTm1 × SegRNN | 冻结跨模型确认 |

ETTm1 在前述实验中没有用于方法选择。每个组合只使用 train，并建立三个按时间前移的回测：过去参考段分别截至 55%/70%/85%，随后 10% 为未来 query 段。每折的 Base 只用该折过去参考窗口训练 600 updates；query 的历史和时间戳可见，query 未来在所有检索、打分和 donor 选择结束前隐藏。ETTm1 每四个窗口取一个用于图谱评估，以保持约小时级密度并控制精确检索规模；模型训练同样只使用这些过去窗口。Validation 和 test 都不构造、不读取。

### 17.3 时间信息与四种方法

每个窗口使用预测起点的已知时间戳，编码小时、星期和年内位置的正余弦。新近度是 donor 与 query 的真实时间距离。先在 frozen Base 的预测头前 latent 空间找 64 个候选，再比较：

| 方法 | 未来转移估计/选择 |
|---|---|
| Rarity-Max | latent 候选中选择训练转移新颖度最大的单个 donor；对应 MCTR-V1 |
| Latent-Mean | 8 个最近 latent 邻居真实转移的均值 |
| Latent-Time | 在 64 个 latent 候选内按 latent + 日历距离 + 新近度重排，取前 8 个真实转移均值 |
| Time-Model-Consensus | `50% Latent-Time 转移均值 + 50% frozen Base 的 8 次 MC-dropout 平均预测转移` |

除比较转移原型与真实 query 转移的 RMS 外，还从同一 latent 候选池选择最接近各原型的真实 donor，比较 donor 与 query 真实转移的 RMS。这直接模拟下一步 RAG 会检索到哪条真实轨迹。

风险定位不训练新检测器，使用 latent 距离、时间邻居转移分散度和 MC-dropout 分歧的等权秩几何平均，事后检查它与 Base 真实预测误差的 Spearman 和 top-20% 困难富集。

### 17.4 预注册门槛

每个冻结组合必须同时满足：

1. Latent-Time 原型 RMS 相对 Latent-Mean 改善至少 2%；
2. Latent-Time donor RMS 相对 Latent-Mean donor 改善至少 1%；
3. 三折中至少两折的时间原型改善为正；
4. Time-Model-Consensus 原型 RMS 相对 Rarity-Max 改善至少 5%，且不差于 Latent-Time；
5. 风险分数与 Base 误差 Spearman 至少 0.10，top-20% 困难富集至少 1.15×。

项目 gate 仍要求 ETTm1 的 TSMixer 与 SegRNN 两个冻结组合全部通过。若失败，只允许根据开发折分析时间戳在哪类条件下有用，不启动增强训练，也不查看 test。

预注册配置：[`time_aware_transition_backtest.yaml`](../configs/analysis/time_aware_transition_backtest.yaml)。

## 18. TATR-BACKTEST-V1 实验结果（2026-08-25）`[NO-GO，但确定下一条候选路径]`

### 18.1 实际执行与防泄漏审计

正式结果严格使用第 17 节预注册设置。ETTh1 × TSMixer 是机制开发组合；此前未用于 outcome 选择的 ETTm1 × TSMixer、ETTm1 × SegRNN 是冻结确认组合。每个组合均做三折滚动训练：参考段截止 55%/70%/85%，随后 10% 是未来 query。所有折只构造 `train` 数据；query 未来在候选检索、时间重排、模型预测和 donor 选择完成后才用于离线打分。

| 数据 | 每折过去参考窗口 | 每折未来 query | 采样说明 |
|---|---:|---:|---|
| ETTh1 | 4,567 / 5,845 / 7,123 | 852 | 每小时一个窗口 |
| ETTm1 | 4,707 / 5,998 / 7,290 | 861 | 每四个 15 分钟窗口取一个，约每小时一个 |

共训练 9 个折内 Base，每个 600 updates。人工样本数为 0，增强模型数为 0，validation/test 均未构造、未读取。配套测试为 `20 passed`。

首次预运行后审计发现：ETT 加载器默认先用完整官方 train 拟合标准化器，使滚动折的尺度统计间接包含该折未来值。该预运行哈希 `dab222064ee1` 因此在形成结论前作废。正式运行没有更改方法、权重或 gate，只把配置明确为 `fold_scaling: past_reference_unique_timesteps`，并在每折用 query 历史开始前的唯一时间点重拟合尺度；同时让 `train` 加载器只解析官方训练边界内的 CSV 行，时间戳函数也只读取本轮所需行。以下仅报告新哈希 `ef56f9810cc9`。

### 18.2 时间戳本身能否解决未来需求错配

下表为三折平均，正值代表加入日历位置与新近度后优于只看 latent 相似度：

| 组合 | 原型 RMS 改善 | donor RMS 改善 | 改善折数 | 预注册时间 gate |
|---|---:|---:|---:|---|
| ETTh1 × TSMixer | `+4.135%` | `+3.466%` | `3/3` | 通过 |
| ETTm1 × TSMixer | `+0.295%` | **`-0.204%`** | `1/3` | **失败** |
| ETTm1 × SegRNN | `+1.880%` | `+1.259%` | `3/3` | **失败：原型未达到 2% 幅度** |

![跨组合时间感知诊断](../outputs/time_aware_transition_backtest/TATR-BACKTEST-V1/ef56f9810cc9/figures/cross_combination_summary.png)

同一 TSMixer 在 ETTh1 上有效、在 ETTm1 上略退化，说明时间规律依赖数据集；同一 ETTm1 上 SegRNN 有小幅收益、TSMixer 没有，说明有效时间邻居也依赖模型表征。因此“训练集和后续数据有时间差异”这个判断只对了一部分：**差异不能仅用日历相同或离现在更近来概括。** 时间戳适合作为条件特征或弱先验，不能单独决定缺口和 donor。

### 18.3 模型预测方向带来了稳定的 demand matching 信号

Time-Model-Consensus 把 Latent-Time 邻居转移均值与同一个 Base 的 8 次 MC-dropout 平均预测各占 50%，不额外训练检测器。其真实未来转移原型 RMS 如下：

| 组合 | Rarity-Max | Latent-Mean | Latent-Time | Time-Model-Consensus |
|---|---:|---:|---:|---:|
| ETTh1 × TSMixer | 2.4598 | 1.2576 | 1.2056 | **0.9383** |
| ETTm1 × TSMixer | 2.2007 | 0.9626 | 0.9598 | **0.8551** |
| ETTm1 × SegRNN | 2.2108 | 0.9409 | 0.9232 | **0.8563** |

![ETTm1 × SegRNN 方法对比](../outputs/time_aware_transition_backtest/TATR-BACKTEST-V1/ef56f9810cc9/combinations/ETTm1/SegRNN/figures/method_comparison.png)

它相对 Rarity-Max 的原型误差改善 `61.14–61.86%`，相对 Latent-Time 改善 `7.24–22.18%`。更重要的是，当它被用于从同一 latent 候选池选择一条真实 RAG donor 时，donor RMS 相对 Latent-Time 仍改善：

| 组合 | donor RMS：Latent-Time | donor RMS：Consensus | 改善 | 胜出折数 |
|---|---:|---:|---:|---:|
| ETTh1 × TSMixer | 1.3473 | **1.1642** | `+13.584%` | `3/3` |
| ETTm1 × TSMixer | 1.0386 | **0.9600** | `+7.568%` | `3/3` |
| ETTm1 × SegRNN | 0.9960 | **0.9541** | `+4.207%` | `3/3` |

这比“预测原型本身更准”更有意义：它证明模型预测方向可以在已有真实历史转移库中选出更接近后续真实需求的 donor。它仍不是增强效果；目前只能声称 **demand-matched retrieval 机制有稳定离线证据**。

### 18.4 不额外训练模型的风险定位也通过

风险分数只组合 frozen Base 的 latent 距离、时间邻居分散度和 MC-dropout 分歧：

| 组合 | 风险—Base 误差 Spearman | top-20% 困难富集 | 目标区误差抬升 |
|---|---:|---:|---:|
| ETTh1 × TSMixer | `0.194` | `1.331×` | `1.081×` |
| ETTm1 × TSMixer | `0.294` | `1.601×` | `1.177×` |
| ETTm1 × SegRNN | `0.199` | `1.400×` | `1.154×` |

三个组合都超过预注册的 Spearman `0.10`、困难富集 `1.15×` 门槛。相较 MCTR-V1 在 ETTh2 × TSMixer 上把容易样本选为目标，本轮单模型不确定性与邻域不一致性的联合风险更稳定。这支持保留风险定位器，而且不需要训练额外的“困难检测模型”。

### 18.5 Gate、结论与停止规则

| 组合 | 通过检查 | 失败项 | 单组合结果 |
|---|---:|---|---|
| ETTh1 × TSMixer | `7/7` | 无 | PASS（开发组合） |
| ETTm1 × TSMixer | `4/7` | 时间原型、时间 donor、正向折数 | **NO-GO** |
| ETTm1 × SegRNN | `6/7` | 时间原型幅度 | **NO-GO** |

冻结确认通过数为 `0/2`，所以项目 gate 为 **NO-GO**。按预注册停止规则，本轮没有启动合成和增强训练，也没有查看 validation/test。

但 NO-GO 否定的是“时间戳足以修正 rarity-only”，不是所有 demand matching。当前最小且最有证据的下一版应当：

1. 保留已经跨数据、跨模型通过的单模型风险分数，只对高风险历史投入增强预算；
2. latent 负责限制候选必须处在相似历史条件中，时间戳仅作弱先验；
3. 不再选择最稀有 donor，改选与目标模型预测转移方向最接近的真实 donor；
4. 先在未用于本轮判断的新数据上复现 donor 覆盖改善，再比较 Base / Replay / Generic-RAG / Consensus-RAG 下游训练；复现失败则不训练增强模型。

这条路径仍然只有目标预测模型本身，没有引入额外检测模型。它也保留了项目原本的核心逻辑：先找到模型容易出错且历史支持不足的区域，再让 RAG 从相似条件中补充与该模型未来需求方向一致的真实转移。

### 18.6 产物与复现

- 配置：[`time_aware_transition_backtest.yaml`](../configs/analysis/time_aware_transition_backtest.yaml)
- 实现：[`run_time_aware_transition_backtest.py`](../tools/run_time_aware_transition_backtest.py)
- 测试：[`test_time_aware_transition_backtest.py`](../tests/test_time_aware_transition_backtest.py)
- 完整结果：[`summary.json`](../outputs/time_aware_transition_backtest/TATR-BACKTEST-V1/ef56f9810cc9/summary.json)
- 运行目录：`outputs/time_aware_transition_backtest/TATR-BACKTEST-V1/ef56f9810cc9/`

复现命令：

```bash
MPLCONFIGDIR=/tmp/mpl-tatr pytest -q \
  tests/test_time_aware_transition_backtest.py \
  tests/test_model_conditioned_transition_rag.py \
  tests/test_hard_sample_geometry_study.py

MPLCONFIGDIR=/tmp/mpl-tatr python -u \
  tools/run_time_aware_transition_backtest.py \
  --config configs/analysis/time_aware_transition_backtest.yaml
```

## 19. 风险区域 × 模型共识 donor 增强：预注册方案（CDRAG-POC-V1）

> 本节在运行新结果前写入。TATR 只证明共识 donor 在全部滚动 query 上更接近未来，尚未证明它在高风险样本上仍成立，更未证明合成训练有效。本轮严格按三道门顺序执行；前一道失败就停止后续计算。

### 19.1 唯一方法变化

保留现有单模型风险定位、latent 候选池和状态转移拼接器，不增加检测模型，不调整辅助损失。唯一变化是 donor 规则：在严格更早的 64 个 latent 候选中，不再选择最稀有转移，而选择最接近 `50% 时间邻居转移均值 + 50% Base MC-dropout 预测转移` 的真实 donor。时间只作为弱先验，模型预测方向负责 demand matching。

### 19.2 第一道门：高风险 donor screen

复用 TATR 正式九折诊断，只看每折风险 top-20% query。两个冻结组合 ETTm1 × TSMixer、ETTm1 × SegRNN 必须同时满足：Consensus donor RMS 相对 Latent-Time 改善至少 3%，相对 Rarity-Max 改善至少 5%，且至少 2/3 折优于 Latent-Time。失败则不生成样本。

### 19.3 第二道门：合成与覆盖

若 donor screen 通过，在 ETTh1 × TSMixer 三个滚动 query 的高风险历史上生成两套等量样本：Risk-Latent-RAG 使用 Latent-Mean donor，Risk-Consensus-RAG 使用共识 donor。二者使用完全相同的 50% splice、12 步平滑、尺度限制和样本 seed。

Consensus 必须同时满足：高风险 query 转移覆盖相对 Latent 至少改善 2%；合成样本最近训练流形距离不超过 Latent 的 1.10 倍；donor 唯一率不低于 Latent 的 0.80 倍。随后将固定的合成库投到完整 train 拟合的 anchor atlas，只用 validation 历史定位 top-20% 风险区；confirmation 必须确实更难（误差抬升至少 1.05×、困难富集至少 1.15×），且 Consensus 对该区域的 oracle 条件转移覆盖既优于 Base、也优于 Latent。失败则不训练增强组。

### 19.4 第三道门：四组等预算训练

只有第二道门通过才训练三个种子：Base、Risk-Replay、Risk-Latent-RAG、Risk-Consensus-RAG。所有组保留完整真实训练数据、每步 real batch 256、共 1,000 updates；三个辅助组等量使用 batch 64、loss weight 0.01。

Consensus-RAG 必须满足：confirmation 高风险区 MAE 相对 Base 改善至少 0.20%，overall 不退化，同时优于 Replay 和 Latent-RAG，至少 2/3 seeds 改善，非目标区退化不超过 0.50%。本轮仍不读取 test。只有开发组合通过，才另行预注册未参与方法选择的新数据集冻结确认。

预注册配置：[`consensus_donor_rag_poc.yaml`](../configs/synthesis/consensus_donor_rag_poc.yaml)。

## 20. CDRAG-POC-V1 开发实验结果（2026-08-25）`[DEVELOPMENT PASS]`

### 20.1 复现性审计

进入冻结确认前发现：TATR 折模型从缓存恢复后，MC-dropout 没有显式重设随机种子，导致重复分析时风险排序和 donor 有小幅变化。该问题不涉及标签泄漏，但不满足完全复现要求。正式开发结果前已为每个数据集 × 模型 × 时间折固定独立 MC seed，并重新生成 TATR 诊断、合成库和全部下游模型；相同配置连续运行两次的 TATR `summary.json` SHA256 均为 `448ca4ef...a20083e`。以下只报告确定性重跑结果。

### 20.2 第一道门：高风险 donor screen 通过

| 组合 | Consensus donor vs Latent-Time | vs Rarity-Max | 正向折数 | Gate |
|---|---:|---:|---:|---|
| ETTh1 × TSMixer | `+15.97%` | `+55.62%` | `3/3` | 通过（开发） |
| ETTm1 × TSMixer | `+7.39%` | `+57.08%` | `3/3` | 通过（冻结 screen） |
| ETTm1 × SegRNN | `+3.45%` | `+50.19%` | `2/3` | 通过（冻结 screen） |

这补齐了 TATR 的关键缺口：模型共识 donor 不仅在全部 query 上更好，在真正由无标签风险分数选出的 top-20% 样本上也保持优势。

### 20.3 第二道门：合成与覆盖 `8/8` 通过

三个 ETTh1 滚动 query 共提供 513 个不重叠高风险 seed，两种 RAG 使用完全相同的 seed 和拼接器。

| 指标 | Risk-Latent-RAG | Risk-Consensus-RAG | 结果 |
|---|---:|---:|---|
| 对 seed 真实转移 RMS | 1.4532 | **1.2177** | Consensus 改善 `16.21%` |
| 最近训练 latent 流形距离 | 3.1411 | **3.0419** | 比值 `0.968`，未离开流形 |
| 唯一 donor 比例 | 0.493 | **0.509** | 比值 `1.032`，未集中坍缩 |
| confirmation 目标区覆盖改善 vs Base | `+0.873%` | **`+1.272%`** | Consensus 进一步改善 |

confirmation 风险区相对全体误差抬升 `1.187×`、top-20% 困难富集 `1.769×`，确认风险定位有效。合成计数、query 覆盖、validation 覆盖、流形距离、donor 多样性和困难定位八项门槛全部通过。

### 20.4 第三道门：等预算下游训练 `6/6` 通过

数值为 confirmation 三种子平均：

| 组别 | Overall MAE | 风险目标区 MAE | 非目标区 MAE |
|---|---:|---:|---:|
| Base | 0.380551 | 0.447321 | 0.363843 |
| Risk-Replay | 0.380337 | 0.447116 | 0.363627 |
| Risk-Latent-RAG | 0.379413 | 0.446508 | 0.362624 |
| Risk-Consensus-RAG | **0.379158** | **0.445821** | **0.362477** |

Consensus-RAG 相对 Base 的 overall/目标区改善为 `0.366%/0.335%`；目标区同时优于 Replay `0.290%`、Latent-RAG `0.154%`，并在 `3/3` seeds 上优于 Base。相对 Base 的目标区时间块 bootstrap 95% CI 为 `[0.127%, 0.542%]`。六项预注册训练门槛全部通过。

因此当前判定是 **DEVELOPMENT PASS，而不是项目 GO**。这首次形成了完整证据链：风险区域可定位 → 共识 donor 更匹配真实需求 → 合成样本保持在流形附近并缩小未来覆盖缺口 → 等预算训练优于 Replay 与普通 latent RAG。

开发结果：[`summary.json`](../outputs/consensus_donor_rag/CDRAG-POC-V1/af7d557603ea/summary.json)。

## 21. ETTm2 冻结确认：预注册方案（CDRAG-FROZEN-ETTM2-V1）

> 本节在读取 ETTm2 实验 outcome 前写入。ETTm2 未参与第 15–20 节的方法、权重或 gate 选择。下面所有参数从 CDRAG-POC-V1 原样冻结。

冻结组合为 ETTm2 × TSMixer 和 ETTm2 × SegRNN。先使用同样的三折 55→65% / 70→80% / 85→95% train-only 回测建立严格因果 donor lineage；随后分别执行第 19 节的三道门。窗口仍为 96→24，ETTm2 每四个 15 分钟窗口取一个用于滚动图谱，风险比例 20%，候选 64、时间邻居 8、MC-dropout 8 次、共识权重 0.5、拼接比例 0.5、平滑 12 步、辅助 batch 64、loss weight 0.01、最终训练 1,000 updates × 3 seeds，全部不变。

每个冻结组合必须独立通过：

1. 高风险 Consensus donor 相对 Latent-Time 至少改善 3%、相对 Rarity-Max 至少改善 5%，且至少 2/3 折为正；
2. 合成 query 覆盖相对 Latent 至少改善 2%，流形距离比不超过 1.10，donor 唯一率比不低于 0.80；
3. confirmation 风险区误差抬升至少 1.05×、困难富集至少 1.15×，Consensus oracle 覆盖同时优于 Base 与 Latent；
4. 下游目标区相对 Base 至少改善 0.20%、overall 不退化、优于 Replay 与 Latent、至少 2/3 seeds 改善、非目标区退化不超过 0.50%。

项目只有在 TSMixer 与 SegRNN 两个冻结组合全部通过时才为 GO；任一组合在前一道门失败，就按顺序停止该组合后续阶段。Validation 未来只用于固定目标后的离线 outcome，test 不构造、不读取。

冻结配置：[`time_aware_transition_backtest_ettm2_frozen.yaml`](../configs/analysis/time_aware_transition_backtest_ettm2_frozen.yaml)、[`consensus_donor_rag_ettm2_frozen.yaml`](../configs/synthesis/consensus_donor_rag_ettm2_frozen.yaml)。

## 22. ETTm2 冻结确认结果（2026-08-25）`[NO-GO]`

### 22.1 第一道 donor screen 通过

| 冻结组合 | Consensus donor vs Latent-Time | vs Rarity-Max | 正向折数 | Gate |
|---|---:|---:|---:|---|
| ETTm2 × TSMixer | `+3.469%` | `+60.257%` | `2/3` | 通过 |
| ETTm2 × SegRNN | `+3.714%` | `+60.710%` | `3/3` | 通过 |

因此“在训练内部的高风险滚动 query 上，共识 donor 比时间/latent donor 更接近真实未来”在新数据和两个模型上仍成立。但 TSMixer 只略高于预注册的 3% 门槛，后续覆盖 gate 尤其关键。

### 22.2 合成质量通过，但真正后续覆盖出现分叉

| 指标 | ETTm2 × TSMixer | ETTm2 × SegRNN |
|---|---:|---:|
| 合成 query 覆盖 vs Latent | `+9.130%` | `+3.151%` |
| Consensus/Latent 流形距离比 | `1.004` | `0.994` |
| Consensus/Latent donor 唯一率比 | `1.083` | `0.968` |
| confirmation 风险区误差抬升 | `1.113×` | `1.102×` |
| confirmation 困难富集 | `1.353×` | `1.393×` |
| Latent-RAG confirmation 覆盖 vs Base | `+0.877%` | `+0.115%` |
| Consensus-RAG confirmation 覆盖 vs Base | **`-0.298%`** | **`+0.125%`** |
| 合成 gate | **6/8，失败** | **8/8，通过** |

![ETTm2 × TSMixer 合成与覆盖](../outputs/consensus_donor_rag/CDRAG-FROZEN-ETTM2-V1/cb42ce10fd80/combinations/ETTm2/TSMixer/figures/synthesis_gate.png)

两组合的合成样本都保持在与 Latent-RAG 相当的模型流形附近，且没有 donor 坍缩；风险定位也有效。真正失败的是需求从 train-internal rolling block 向官方 validation confirmation 的迁移：TSMixer 的共识 donor 在滚动 query 上明显更准，但固定合成库到了后续风险区反而使 oracle 覆盖退化 `0.298%`，比 Latent-RAG 低约 `1.176` 个百分点。按预注册规则，ETTm2 × TSMixer 在此停止，没有训练任何增强组。

SegRNN 的 Consensus 覆盖虽通过，但相对 Base 只改善 `0.125%`、相对 Latent 只多 `0.010` 个百分点，是非常弱的机制裕量，因此继续接受下游训练门检验。

### 22.3 SegRNN 下游收益存在，但没有方法特异性

数值为 confirmation 三种子平均：

| 组别 | Overall MAE | 风险目标区 MAE | 非目标区 MAE |
|---|---:|---:|---:|
| Base | 0.186407 | 0.205190 | 0.181710 |
| Risk-Replay | 0.186172 | **0.204947** | 0.181477 |
| Risk-Latent-RAG | **0.186155** | **0.204945** | 0.181456 |
| Risk-Consensus-RAG | 0.186158 | 0.204975 | **0.181453** |

![ETTm2 × SegRNN 下游结果](../outputs/consensus_donor_rag/CDRAG-FROZEN-ETTM2-V1/cb42ce10fd80/combinations/ETTm2/SegRNN/figures/downstream_training.png)

Consensus-RAG 相对 Base 的 overall/目标区改善为 `0.133%/0.105%`，且 `3/3` seeds 都为正；目标区时间块 bootstrap 95% CI 为 `[0.060%, 0.150%]`。但它没有达到预注册的 `0.20%` 最小幅度，并略差于 Replay `-0.014%`、Latent-RAG `-0.015%`，最终只通过 3/6 个下游检查。该小收益更像共享辅助训练正则化，而不是共识 donor 带来的特异增益。

### 22.4 项目结论

| 组合 | Donor screen | 合成/覆盖 | 下游训练 | 总 Gate |
|---|---|---|---|---|
| ETTh1 × TSMixer | 通过 | 通过 | 通过 | 开发 PASS |
| ETTm2 × TSMixer | 通过 | **失败** | 按规则未运行 | **NO-GO** |
| ETTm2 × SegRNN | 通过 | 通过 | **失败** | **NO-GO** |

两个冻结组合通过数为 `0/2`，项目判定 **NO-GO**。不能声称当前方法已经稳定实现“用 RAG 补齐困难区域并提升模型”。本轮更精确地确定了边界：

1. 单模型风险定位已经较稳定，不需要另训困难检测器；
2. 共识 donor 在局部滚动块中稳定优于 rarity-only 和 latent/time donor；
3. 主要瓶颈仍是 **train-internal 需求能否代表真正后续时段需求**；
4. 即便 oracle 覆盖略有改善，若裕量太小，也可能只得到与 Replay/普通 RAG 相同的正则化收益。

因此下一次若继续，不能再调 splice、权重或 top-k；应先研究如何利用“已知但无标签的目标时段历史与时间戳”进行目标条件需求匹配，并明确区分普通 inductive 增强和使用目标历史的 transductive 增强。在这一问题解决前，不再扩大下游训练规模，也不查看 test。

### 22.5 产物与复现

- 实现：[`run_consensus_donor_rag_poc.py`](../tools/run_consensus_donor_rag_poc.py)
- 测试：[`test_consensus_donor_rag_poc.py`](../tests/test_consensus_donor_rag_poc.py)
- 开发结果：[`summary.json`](../outputs/consensus_donor_rag/CDRAG-POC-V1/af7d557603ea/summary.json)
- ETTm2 冻结结果：[`summary.json`](../outputs/consensus_donor_rag/CDRAG-FROZEN-ETTM2-V1/cb42ce10fd80/summary.json)
- ETTm2 donor 回测：[`summary.json`](../outputs/time_aware_transition_backtest/TATR-BACKTEST-ETTM2-FROZEN/a4fee8e4aa2e/summary.json)

正式流程全程记录 `validation_labels_used_for_targeting=false`、`test_accessed=false`。ETTm2 × TSMixer 在覆盖失败后没有启动增强训练。
相关的 donor、时间回测、转移覆盖与困难几何测试合计 `24 passed`。

## 23. Query 条件 inference-time RAG：预注册方案（ITRAG-POC-V1）

> 本节在运行 inference-time outcome 前写入。第 22 节说明固定训练增强库无法可靠预知真正后续需求。本轮不再训练或更新模型，而是在每个 validation query 到来时，使用其已观测历史动态检索训练 donor。Validation 未来只在全部检索和融合完成后评分，test 不构造、不读取。

### 23.1 方法与对照

固定使用 seed 2026 的已有 Base，不进行任何梯度更新。对每个 query：先投到 Base latent 空间，在完整训练库中找 64 个候选；所有训练 donor 的时间都严格早于 validation query。donor future 以最后观测值对齐到 query，尺度比只由双方历史估计并裁剪到 `[0.67, 1.50]`。

比较四种预测：

| 方法 | 推理时检索预测 |
|---|---|
| Base | 不检索 |
| Latent-RAG | 8 个最近 latent donor 对齐未来的均值 |
| Time-RAG | latent 候选经日历位置和新近度重排后，前 8 个 donor 对齐未来的均值 |
| Query-Consensus-RAG | 用 `50% Time 邻居转移均值 + 50% 当前 query 的 MC-dropout 预测转移` 构造方向，从 64 个候选中选择最接近的单个真实 donor |

风险分数仍为 latent 距离、Time 邻居转移分散度、MC-dropout 分歧的秩几何平均。只有每个时间段风险 top-20% query 使用软融合，其余 80% 完全保持 Base：

```text
final = Base + alpha × (retrieved - Base)
```

### 23.2 开发、冻结与门槛

融合系数候选固定为 `[0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]`。Latent、Time、Consensus 各自在 ETTh1 validation development 前半段选择目标区 MAE 最低的 alpha，平局取更小值；随后三个 alpha 全部冻结，不再因 confirmation outcome 修改。

开发门要求 Consensus：alpha 至少 0.05，目标区相对 Base 改善至少 0.20%，并优于各自最佳 alpha 的 Latent-RAG 和 Time-RAG。冻结评估包括 ETTh1 后半 confirmation，以及 ETTm2 × TSMixer/SegRNN 的 confirmation；每个组合的目标区必须确实困难（误差抬升至少 1.05×、困难富集至少 1.15×），Consensus 目标区相对 Base 改善至少 0.20%、overall 不退化，并优于 Latent/Time。项目 gate 要求 ETTm2 两模型全部通过。

本轮回答的是“具体 query 到来后动态 RAG 是否有效”，不是训练数据合成。若通过，后续再讨论无需标签的 test-time adaptation；若失败，不通过查看真实未来来调整 query donor。

预注册配置：[`inference_time_consensus_rag_poc.yaml`](../configs/analysis/inference_time_consensus_rag_poc.yaml)。

## 24. ITRAG-POC-V1 开发结果与简化冻结方案

Query-Consensus-RAG 的首道开发门为 **NO-GO**，因此原协议没有读取 ETTm2 inference outcome。ETTh1 development 的最佳 alpha 均为 `0.1`：Latent-RAG、Time-RAG、Query-Consensus-RAG 的风险目标区 MAE 分别为 `0.523185 / 0.522013 / 0.522597`，Base 为 `0.527353`。三种动态检索均改善 Base，但 Consensus 虽改善 `0.902%`，仍比更简单的 Time-RAG 差 `0.112%`，违反“优于 Time”门槛。

这否定了“模型预测共识是 inference-time 必要部件”，没有否定 query 条件动态 RAG。根据 development 唯一选择，不再修改检索方式：冻结最简单且最优的 **Time-RAG，alpha=0.1**，随后只评估 ETTh1 confirmation 和尚未读取 inference outcome 的 ETTm2 × TSMixer/SegRNN。

新冻结门槛保持目标区相对 Base 至少改善 `0.20%`、overall 不退化、风险区误差抬升至少 `1.05×`、困难富集至少 `1.15×`，并要求 Time-RAG 同时优于 Latent-RAG 和 Query-Consensus-RAG。项目仍要求 ETTm2 两模型全部通过。

冻结配置：[`inference_time_time_rag_frozen.yaml`](../configs/analysis/inference_time_time_rag_frozen.yaml)。

## 25. ITRAG-TIME-FROZEN-V1 结果（2026-08-25）`[POC GO]`

### 25.1 冻结方法

正式确认只使用 ETTh1 development 选出的 `Time-RAG + alpha=0.1`。每个 query 在 frozen Base latent 空间检索训练候选，经小时/星期/年内位置与新近度重排，平均 8 个 donor 的对齐未来；只在无标签风险 top-20% query 上执行：

```text
prediction = 0.9 × Base + 0.1 × Time-RAG
```

模型参数更新数为 0。Validation 未来没有进入风险、检索、donor 或融合，只用于最终 MAE；test 未构造、未读取。

### 25.2 冻结结果

| 组合 | 风险区误差抬升 | 困难富集 | 目标区 vs Base | Overall vs Base | vs Latent | vs Consensus | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| ETTh1 × TSMixer confirmation | `1.200×` | `1.769×` | `+0.988%` | `+0.237%` | `-0.415%` | `-0.264%` | 4/6 |
| ETTm2 × TSMixer | `1.117×` | `1.379×` | **`+4.343%`** | **`+0.970%`** | `+0.599%` | `+1.354%` | **6/6** |
| ETTm2 × SegRNN | `1.095×` | `1.388×` | **`+1.155%`** | **`+0.253%`** | `+0.482%` | `+0.510%` | **6/6** |

![冻结 inference-time Time-RAG](../outputs/inference_time_consensus_rag/ITRAG-TIME-FROZEN-V1/66113564ae49/figures/time_rag_frozen_summary.png)

ETTm2 两个冻结组合均通过全部门槛，项目 gate 为 `2/2`，因此 inference-time 方向获得 **概念验证 GO**。同一方法在 ETTh1 confirmation 也明显优于 Base，但不如 Latent-RAG 和 Query-Consensus-RAG，说明时间重排不是每个时段都应当固定占优；更稳妥的主张是“query 条件动态检索 + 小强度融合有效”，而不是“Time-RAG 普遍最优”。

### 25.3 为什么它比训练期静态增强成功

训练期方法只能从训练内部滚动块猜测未来需要什么，ETTm2 × TSMixer 因而出现“训练 query 覆盖 +9.13%，真正 validation 覆盖却 -0.30%”。Inference-time RAG 已经看到当前 query 的完整历史，直接为该 query 选择 donor，不需要提前把某类未来模式永久写入训练分布。

最终改善也不是来自重新训练或普通正则化：模型参数完全不变，低风险 80% 预测逐值保持 Base，只有被风险分数选中的 20% query 接受 10% 检索修正。ETTm2 上 Time-RAG 同时优于 Base、Latent-RAG 和更复杂的 Query-Consensus-RAG。

### 25.4 仍然存在的边界

1. 当前风险 top-20% 是在一个无标签 query 批次/时间段内排序得到的，因此属于 **label-free batch/transductive inference**；它没有读取未来标签，但还不是完全独立的单条在线推理。部署前应在 development 上固定风险阈值，再做顺序流式回放。
2. alpha 只在 ETTh1 development 选择一次并成功迁移到 ETTm2，但当前 Base 仍是单一 seed 2026。下一步应补多模型种子和流式阈值确认。
3. Test 仍被保留。只有上述在线化确认通过后，才应进行一次最终 test 评估。
4. 该结果支持 inference-time retrieval augmentation，不支持把训练期数据合成改写成成功结果；训练期 CDRAG 的冻结结论仍为 NO-GO。

### 25.5 产物与复现

- 开发配置：[`inference_time_consensus_rag_poc.yaml`](../configs/analysis/inference_time_consensus_rag_poc.yaml)
- 冻结配置：[`inference_time_time_rag_frozen.yaml`](../configs/analysis/inference_time_time_rag_frozen.yaml)
- 通用实现：[`run_inference_time_consensus_rag_poc.py`](../tools/run_inference_time_consensus_rag_poc.py)
- 冻结实现：[`run_inference_time_time_rag_frozen.py`](../tools/run_inference_time_time_rag_frozen.py)
- 测试：[`test_inference_time_consensus_rag_poc.py`](../tests/test_inference_time_consensus_rag_poc.py)
- 开发结果：[`summary.json`](../outputs/inference_time_consensus_rag/ITRAG-POC-V1/098c3b6f77ba/summary.json)
- 冻结结果：[`summary.json`](../outputs/inference_time_consensus_rag/ITRAG-TIME-FROZEN-V1/66113564ae49/summary.json)

冻结结果连续两次运行的 `summary.json` SHA256 均为 `6bf866fd...92a256`；相关测试合计 `28 passed`。

## 26. 只用困难区增强样本训练专门模型（HARD-AUG-ONLY-POC-V1，2026-08-26）`[MIXED]`

### 26.1 问题与实验边界

本轮直接检验：不再把困难区 RAG 合成样本作为完整训练集的弱辅助项，而是只用这批样本训练一个独立预测模型，它在困难样本、正常样本和全部样本上会怎样。

这里复用第 20–22 节已经冻结的 `Risk-Consensus-RAG` 合成产物，不重新挑 donor、不修改生成器。为了避免把“只训练合成样本”与“只反复训练少量困难样本”混为一谈，设置四组：

| 训练组 | 实际训练数据 |
|---|---|
| Full-real | 完整真实训练集，普通模型基线 |
| Hard-real-only | 只用生成合成样本时对应的真实困难 seed |
| Synth-only | **只用困难 seed 对应的 Consensus-RAG 合成样本** |
| Hard+Synth-only | 只用真实困难 seed 与对应合成样本，各占一半 |

数据规模为：ETTh1 完整训练窗口 `8,521`，困难真实/合成各 `513`；ETTm2 完整训练窗口 `34,441`，困难真实/合成各 `519`。因此本轮严格回答“小而窄的困难区样本池能否独立训练模型”，不是继续改变完整数据上的辅助损失权重。

每组使用相同模型结构、batch size `256`、学习率 `1e-3` 和种子 `2024/2025/2026`。在 `50/100/200/500/1000` 次更新保存候选点，只根据时间上更早的 validation development 区域中、冻结无标签风险 top-20% 的 MAE 选择停止点；confirmation 完全不参与选择，test 未构造、未读取。固定 `1000` 次更新的结果另作审计，防止结论由停止点选择制造。

主表里的“困难样本”采用评估金标准：冻结 anchor Base 在 confirmation 上真实误差最高的 20%；“正常样本”是其余 80%。这个真实未来误差只用于事后分组评分，不进入训练、checkpoint 选择或 RAG 合成。同时另报不使用未来标签的风险检测 top-20%，检查未来可部署的路由区域。

### 26.2 三个组合的结果

以下均为 confirmation 标准化 MAE 的三种子均值 ± 样本标准差，越低越好。

| 组合 | 训练组 | 困难 20% | 正常 80% | 全部 |
|---|---|---:|---:|---:|
| ETTh1 × TSMixer | Full-real | `0.602566 ± 0.012094` | `0.328368 ± 0.005605` | `0.383248 ± 0.006831` |
|  | Hard-real-only | `0.697317 ± 0.036797` | `0.396695 ± 0.028041` | `0.456863 ± 0.029762` |
|  | Synth-only | `0.658681 ± 0.002814` | `0.375276 ± 0.002847` | `0.431998 ± 0.002637` |
|  | Hard+Synth-only | `0.654788 ± 0.013873` | `0.360787 ± 0.013488` | `0.419630 ± 0.013411` |
| ETTm2 × TSMixer | Full-real | `0.355495 ± 0.029897` | `0.220231 ± 0.016320` | `0.247289 ± 0.019036` |
|  | Hard-real-only | `0.382373 ± 0.065914` | `0.253387 ± 0.034770` | `0.279189 ± 0.040837` |
|  | **Synth-only** | **`0.305334 ± 0.005927`** | `0.228927 ± 0.007462` | **`0.244211 ± 0.005953`** |
|  | Hard+Synth-only | `0.334883 ± 0.025047` | `0.224168 ± 0.004816` | `0.246315 ± 0.008853` |
| ETTm2 × SegRNN | Full-real | `0.281985 ± 0.001486` | **`0.162507 ± 0.001319`** | **`0.186407 ± 0.000887`** |
|  | Hard-real-only | `0.280651 ± 0.001935` | `0.175595 ± 0.002721` | `0.196610 ± 0.002541` |
|  | Synth-only | `0.281903 ± 0.002380` | `0.168722 ± 0.002238` | `0.191363 ± 0.002266` |
|  | Hard+Synth-only | **`0.274166 ± 0.001211`** | `0.166039 ± 0.000700` | `0.187668 ± 0.000790` |

相对 Full-real 的 MAE 变化更容易看出取舍；正数为改善，负数为退化：

| 组合 | 困难池模型 | 困难 20% | 正常 80% | 全部 | 无标签检测困难区 |
|---|---|---:|---:|---:|---:|
| ETTh1 × TSMixer | Synth-only | `-9.313%` | `-14.285%` | `-12.720%` | `-14.181%` |
|  | Hard+Synth-only | `-8.667%` | `-9.873%` | `-9.493%` | `-12.216%` |
| ETTm2 × TSMixer | **Synth-only** | **`+14.110%`** | `-3.949%` | **`+1.245%`** | **`+8.262%`** |
|  | Hard+Synth-only | `+5.798%` | `-1.788%` | `+0.394%` | `+6.219%` |
| ETTm2 × SegRNN | Synth-only | `+0.029%` | `-3.824%` | `-2.658%` | `-0.855%` |
|  | **Hard+Synth-only** | **`+2.773%`** | `-2.173%` | `-0.676%` | **`+0.987%`** |

![ETTh1 × TSMixer 困难池单独训练](../outputs/hard_augmented_only_poc/HARD-AUG-ONLY-POC-V1/ee4f9aa9df94/combinations/ETTh1/TSMixer/figures/hard_augmented_only_results.png)

ETTh1 上三个窄数据池模型在困难、正常和全部样本上都明显差于 Full-real。RAG 合成比只复制真实困难 seed 好，但没有补回完整数据所提供的状态覆盖。

![ETTm2 × TSMixer 困难池单独训练](../outputs/hard_augmented_only_poc/HARD-AUG-ONLY-POC-V1/ee4f9aa9df94/combinations/ETTm2/TSMixer/figures/hard_augmented_only_results.png)

ETTm2 × TSMixer 是明确的正例：Synth-only 在真实困难区改善 `14.110%`，MSE 改善 `26.277%`，三个种子的困难 MAE 都改善；无标签检测困难区也改善 `8.262%`。它在正常区退化 `3.949%`，但困难区收益足够大，使全部样本仍改善 `1.245%`。固定训练 `1000` 次更新时，困难/正常/全部变化为 `+14.899%/-4.056%/+1.395%`，方向不变，排除了 checkpoint 选择造成假象。

![ETTm2 × SegRNN 困难池单独训练](../outputs/hard_augmented_only_poc/HARD-AUG-ONLY-POC-V1/ee4f9aa9df94/combinations/ETTm2/SegRNN/figures/hard_augmented_only_results.png)

ETTm2 × SegRNN 只在 Hard+Synth-only 上形成较弱的专门化：真实困难区改善 `2.773%`、无标签检测困难区改善 `0.987%`，且两者均为 `3/3` seeds 正向；但正常区退化 `2.173%`，导致全部样本仍退化 `0.676%`。Synth-only 本身没有形成有效专门模型。

### 26.3 结果说明了什么

第一，**“只用困难增强样本训练”可以形成专门模型，但不是稳定成立的通用方案。** 三个组合只有 ETTm2 × TSMixer 同时改善困难区和全部样本；ETTh1 全面失败，SegRNN 则是困难区收益不足以抵消正常区损失。这再次说明困难区域和合成样本效用是 `数据集 × 模型` 条件化的，不能给同一训练策略一个全局结论。

第二，ETTm2 × TSMixer 的收益确实包含 RAG 合成提供的信息，不只是困难样本过采样。相同数量的 Hard-real-only 在困难/正常/全部样本上分别退化 `7.561%/15.055%/12.900%`，而 Synth-only 变为改善 `14.110%`、退化 `3.949%`、改善 `1.245%`。也就是说，当前合成数据在这个组合上扩展了困难 seed，而不是简单重复它们。

第三，完整真实数据仍承担不可替代的基础覆盖。困难池只含 ETTh1 完整训练集的 `6.0%`、ETTm2 的 `1.5%`；单独训练会主动放弃大量正常状态和转移。正常区在三个组合中都没有稳定改善，所以不能把困难池模型直接当作新的统一预测模型。

第四，本轮提示的最小优化路径不是继续把困难样本塞回一个统一模型，而是验证 **Base + 专门模型的条件路由**：低风险样本保留 Full-real Base，只在 development 已证明专门模型有收益的高风险 query 上切换或小幅融合专门模型。现有无标签风险区在 ETTm2 × TSMixer 上已有 `+8.262%`、SegRNN Hard+Synth-only 上已有 `+0.987%` 的专门模型收益，具备初步可路由信号；ETTh1 的负结果说明必须设置 development 开启门，不能默认所有组合都启用。这个路由方案尚未在流式固定阈值下验证，因此只作为下一步候选，不计为本轮已通过结果。

本轮不会改写第 22 节“训练期静态统一增强 NO-GO”的结论。它新增的证据是：训练期合成样本有时能训练出区域专门能力，但这种能力应被隔离并按 query 使用，而不应被假定为能稳定改善一个覆盖全空间的单模型。

### 26.4 产物与复现

- 配置：[`hard_augmented_only_poc.yaml`](../configs/synthesis/hard_augmented_only_poc.yaml)
- 实现：[`run_hard_augmented_only_poc.py`](../tools/run_hard_augmented_only_poc.py)
- 测试：[`test_hard_augmented_only_poc.py`](../tests/test_hard_augmented_only_poc.py)
- 完整结果：[`summary.json`](../outputs/hard_augmented_only_poc/HARD-AUG-ONLY-POC-V1/ee4f9aa9df94/summary.json)

三组合 × 四训练组 × 三种子全部完成；新增测试 `3 passed`。运行过程记录 `validation_labels_used_for_training=false`、`confirmation_used_for_checkpoint_selection=false`、`test_accessed=false`。

## 27. 避免困难增强损害正常样本：Base + RAG specialist（2026-08-26）`[EXPLORATORY PASS]`

### 27.1 问题诊断

第 26 节的正常区退化并不等价于“困难样本增强必然损害正常样本”。真正发生的是：只见过 `1.5%–6.0%` 狭窄困难样本池的 specialist 被强制负责整个时间轴，因此它缺少正常状态和转移的覆盖。ETTm2 × TSMixer 的 Synth-only 在困难区改善 `14.110%`，却在正常区退化 `3.949%`，正是局部能力与全局覆盖之间的冲突。

本轮不再重训模型，而是复用三种子 Full-real Base 和只由 Consensus-RAG 合成样本训练的 Synth-only specialist，比较以下使用方式：

| 方法 | 预测方式 |
|---|---|
| Base | 只用完整真实数据模型 |
| Specialist | 所有 query 都只用困难增强 specialist |
| HardReal controls | 将只用真实困难 seed 训练的模型以相同方式融合，检验收益是否只是普通 ensemble |
| Global-Soft | 所有 query 使用 `0.95 Base + 0.05 specialist` |
| BatchRisk-Soft | 当前时间块风险 top-20% 软融合；保留为 transductive 对照 |
| StreamingRisk-HardSwitch | development 固定风险阈值，命中后完全切换到 specialist |
| **StreamingRisk-Soft** | development 固定风险阈值，命中后只加入 `5%` specialist 残差；其余 query 逐值等于 Base |
| CausalDayEMA / Hysteresis | 对风险做一个日周期因果 EMA，或使用开关迟滞，检验相邻重叠窗口的时间连续性 |

`5%` 是跨三个 development 组合同时满足困难、正常、overall MAE 不退化的最小非零统一强度，不再针对 confirmation 调整。由于该分析建立在已经多次探索过的 validation 上，本节只能标为探索性证据，不能替代新数据上的冻结确认。

### 27.2 严格流式风险，而不是未来批次 top-20%

风险仍由 latent 距离、Time donor 转移分散度和 MC-dropout 不确定性的几何平均构成，但不再把 confirmation query 放在一起排序。三个原始分量分别只相对 development 经验分布计算百分位，再在 development 固定 80% 阈值；confirmation query 按时间顺序独立打分。

这产生了非常有解释力的结果：

| 组合 | Development 激活比例 | Confirmation 激活比例 |
|---|---:|---:|
| ETTh1 × TSMixer | `20.03%` | `3.73%` |
| ETTm2 × TSMixer | `20.01%` | `47.53%` |
| ETTm2 × SegRNN | `20.01%` | `15.59%` |

同一个 development 阈值在未来时段不应被强行维持为 20%。ETTm2 × TSMixer confirmation 有接近一半 query 超过旧阈值，表明它进入了整体更高风险的时间状态；ETTh1 则只有 `3.73%`。这种风险比例漂移正是时序分布变化的表现，也解释了为什么提前固定“增强训练集比例”容易错配未来需求。

### 27.3 核心结果：软融合消除了正常区损害

以下是 confirmation 相对 Base 的三种子平均 MAE 变化，正数为改善。

| 组合 | 方法 | 困难 20% | 正常 80% | 全部 |
|---|---|---:|---:|---:|
| ETTh1 × TSMixer | Specialist | `-9.313%` | `-14.285%` | `-12.720%` |
|  | Global-Soft | **`+0.230%`** | **`+0.494%`** | **`+0.411%`** |
|  | StreamingRisk-HardSwitch | `-0.757%` | `-0.541%` | `-0.609%` |
|  | **StreamingRisk-Soft** | `+0.002%` | **`+0.037%`** | **`+0.026%`** |
| ETTm2 × TSMixer | Specialist | `+14.110%` | `-3.949%` | `+1.245%` |
|  | Global-Soft | **`+1.498%`** | **`+1.373%`** | **`+1.409%`** |
|  | StreamingRisk-HardSwitch | `+10.555%` | `+1.747%` | `+4.280%` |
|  | **StreamingRisk-Soft** | **`+1.022%`** | **`+0.911%`** | **`+0.943%`** |
| ETTm2 × SegRNN | Specialist | `+0.029%` | `-3.824%` | `-2.658%` |
|  | Global-Soft | **`+0.203%`** | **`+0.363%`** | **`+0.315%`** |
|  | StreamingRisk-HardSwitch | `-0.155%` | `-0.061%` | `-0.089%` |
|  | **StreamingRisk-Soft** | **`+0.035%`** | **`+0.064%`** | **`+0.055%`** |

StreamingRisk-Soft 的 MSE 变化分别为：

| 组合 | 困难 MSE | 正常 MSE | Overall MSE |
|---|---:|---:|---:|
| ETTh1 × TSMixer | `-0.020%` | `+0.048%` | `+0.016%` |
| ETTm2 × TSMixer | `+1.949%` | `+1.977%` | `+1.966%` |
| ETTm2 × SegRNN | `+0.041%` | `+0.102%` | `+0.076%` |

ETTh1 困难 MSE 的 `-0.020%` 在预设 `0.10%` 无实质损害容忍范围内；其余困难、正常和 overall MAE/MSE 全部非负。因此本轮候选检查为 `3/3` 组合通过。ETTm2 两组合的困难、正常、全部 MAE 均为 `3/3` seeds 正向；ETTh1 的正常和全部也是 `3/3` seeds 正向，困难 MAE 均值基本不变。

![ETTh1 specialist 路由](../outputs/hard_specialist_routing_poc/HARD-SPECIALIST-ROUTING-POC-V1/194c248d8a8e/combinations/ETTh1/TSMixer/figures/routing_results.png)

![ETTm2 × TSMixer specialist 路由](../outputs/hard_specialist_routing_poc/HARD-SPECIALIST-ROUTING-POC-V1/194c248d8a8e/combinations/ETTm2/TSMixer/figures/routing_results.png)

![ETTm2 × SegRNN specialist 路由](../outputs/hard_specialist_routing_poc/HARD-SPECIALIST-ROUTING-POC-V1/194c248d8a8e/combinations/ETTm2/SegRNN/figures/routing_results.png)

### 27.4 为什么是 RAG specialist，而不只是多模型平均

将只用真实困难样本训练的 Hard-real-only 模型以相同 `5%` 方式融合，是必要控制：

| 组合 | 方法 | 困难 MAE | 正常 MAE | 全部 MAE |
|---|---|---:|---:|---:|
| ETTh1 × TSMixer | HardReal-StreamingRisk-Soft | `-0.037%` | `-0.001%` | `-0.012%` |
|  | **RAG StreamingRisk-Soft** | **`+0.002%`** | **`+0.037%`** | **`+0.026%`** |
| ETTm2 × TSMixer | HardReal-StreamingRisk-Soft | `+0.046%` | `+0.150%` | `+0.120%` |
|  | **RAG StreamingRisk-Soft** | **`+1.022%`** | **`+0.911%`** | **`+0.943%`** |
| ETTm2 × SegRNN | HardReal-StreamingRisk-Soft | `+0.060%` | `+0.040%` | `+0.046%` |
|  | RAG StreamingRisk-Soft | `+0.035%` | **`+0.064%`** | **`+0.055%`** |

ETTh1 和 ETTm2 × TSMixer 上，RAG specialist 明显优于真实困难样本 specialist；SegRNN 上真实困难 specialist 的困难区略好，但 RAG 的正常区与 overall 更好。因此收益并非只来自“随便加入第二个模型”，但 RAG 优势也不是每个模型、每个子区域都一致。

### 27.5 时间连续性探索的结论

一日周期 EMA 和迟滞门控在 ETTm2 有小幅提升：例如 ETTm2 × TSMixer 的 CausalDayEMA-Soft 困难/正常/overall 为 `+1.338%/+1.113%/+1.178%`，高于逐点 StreamingRisk-Soft。但它在 ETTh1 confirmation 几乎不激活，overall 为 `-0.001%`；迟滞门控也让 ETTh1 困难 MAE 轻微退化 `0.015%`。

原因是时间序列中的困难既可能是持续状态，也可能是短时突变。一个完整日周期的平均适合持续 regime，却会稀释单点突变。当前证据不支持把长时间平滑设为通用默认值；逐 query 风险是跨组合更稳的最小方案，迟滞或日周期平滑只能按数据集在 development 单独开启。

将 confirmation 顺序分成三个连续时间块后，StreamingRisk-Soft 的 normal 和 overall MAE 在全部 `9/9` 个块都非负。ETTm2 × TSMixer 的 overall 改善为 `+0.191%/+1.541%/+0.873%`，SegRNN 为 `+0.092%/+0.033%/+0.037%`。少数块的困难 MAE 有很小退化：ETTh1 第一块 `-0.049%`、SegRNN 第三块 `-0.007%`，都未超过 `0.10%` 容忍范围。这说明结果不是由一个孤立时段拉高，但困难区收益仍会随 regime 改变。

### 27.6 当前最简优化方案

当前证据支持两个复杂度不同的版本：

1. **精度优先、最简单：Global-Soft。** 保留 Full-real Base，对所有 query 固定加入 `5%` RAG specialist 残差。它在三组合的困难、正常、overall MAE 全部改善，且幅度高于风险路由。缺点是每个 query 都要运行 specialist，也没有“低风险预测逐值不变”的结构保证。
2. **保护优先、更加可部署：StreamingRisk-Soft。** 风险阈值只由 development 固定，当前 query 单独评分；低风险预测逐值保持 Base，高风险预测使用 `0.95 Base + 0.05 specialist`。它的收益较小，但明确隔离了 specialist 的作用范围，并在三组合中没有产生实质正常区损害。

风险分量消融还检查了能否去掉 8 次 MC-dropout。只保留 `latent distance × donor transition dispersion` 时，ETTh1、ETTm2 × TSMixer、ETTm2 × SegRNN 的困难/正常/overall MAE 分别为 `-0.019%/+0.036%/+0.019%`、`+0.770%/+0.649%/+0.684%`、`+0.042%/+0.061%/+0.055%`。这说明无需 MC-dropout 的低成本版本有希望，但它在 ETTm2 × TSMixer development 的 overall 为 `-0.090%`，尚未达到与完整三分量风险相同的一致性。

更极简的 latent-only 风险在 confirmation 上甚至达到 ETTh1 `+0.007%/+0.014%/+0.012%`、ETTm2 × TSMixer `+1.416%/+1.305%/+1.337%`、SegRNN `+0.057%/+0.071%/+0.067%`；但 ETTm2 × TSMixer development overall 为 `-0.194%`。因此它是值得在新数据冻结验证的降成本候选，不能用已经观察过的 confirmation 结果直接替换当前三分量风险。

若继续把方法做得更适合时序数据，优先顺序应是：

1. 将 specialist 修正从绝对值预测改为**相对最后观测值、并按当前历史尺度归一化的状态转移残差**，避免 level/scale 漂移；
2. 将二值门控改为随风险连续增加但上限受控的 `alpha(q) ∈ [0, 0.05]`，减少相邻重叠窗口的跳变；
3. 预测窗口的真实值在 `pred_len` 延迟后到达时，只用已经成熟的过去窗口更新 specialist 权重，实现因果在线 regime 适配；
4. 日周期 EMA、迟滞和按小时/星期的阈值只作为 development 可选项，不设为所有数据集默认值。

这里最重要的时序原则是：**不要提前规定未来永远有 20% 困难样本，也不要让局部 specialist 接管整个时间轴；应保留全局 Base，根据当前 query 所处的风险状态，以小而连续的残差进行修正。**

### 27.7 产物与复现

- 配置：[`hard_specialist_routing_poc.yaml`](../configs/analysis/hard_specialist_routing_poc.yaml)
- 实现：[`run_hard_specialist_routing_poc.py`](../tools/run_hard_specialist_routing_poc.py)
- 测试：[`test_hard_specialist_routing_poc.py`](../tests/test_hard_specialist_routing_poc.py)
- 完整结果：[`summary.json`](../outputs/hard_specialist_routing_poc/HARD-SPECIALIST-ROUTING-POC-V1/194c248d8a8e/summary.json)

本轮不训练新模型，只复用已有三种子 Base/specialist 预测。Confirmation 当前或未来标签不参与风险、阈值、路由或融合，test 未构造、未读取。新增路由测试 `3 passed`。由于方案是在已有 validation 证据上形成，下一步仍需在未参与方法选择的新数据/时间段上冻结确认后，才能升级为正式主结论。

## 28. 训练困难迁移与单样本 Hard-memory RAG（预注册，尚未运行）

下一轮已收敛为两个连续问题：先测量不同训练时间块的 OOF 困难经验能否定位并改善更晚时间块，再比较全部训练记忆、全部困难记忆和“OOF 中已被 RAG 证明确实可纠正”的困难记忆。推理端只观察当前单条历史，风险标尺完全由训练 OOF 固定；低可靠 query 保持 Base，test 在方法冻结前继续锁定。

完整实验步骤、成功门槛和待填结果表见 [`HARD_MEMORY_INFERENCE_RAG_EXPERIMENT_PLAN.md`](HARD_MEMORY_INFERENCE_RAG_EXPERIMENT_PLAN.md)。实现为 [`run_hard_memory_inference_rag.py`](../tools/run_hard_memory_inference_rag.py)，默认仅打印计划，必须显式传入 `--execute` 才会加载评价数据。截至本节写入，**没有运行新 validation/test 实验，也没有填写任何预注册结果表**。
