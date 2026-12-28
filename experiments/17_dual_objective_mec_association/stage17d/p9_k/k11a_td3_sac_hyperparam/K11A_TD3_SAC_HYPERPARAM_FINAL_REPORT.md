# K11-A TD3 / SAC 超参数敏感性与 SAC 自动温度上限实验 最终报告

- 实验：`K11-A-TD3-SAC-Hyperparam`；生成时间：2026-12-28 19:25:59（北京时间）；分支：`exp/citynav-mec-fixed50m-topdown`
- 工作目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam`；服务器运行目录：`/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam`；日志目录：`/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`
- 性质：**仅训练与训练行为诊断**（training-only）；未运行 Dev-300、C1 checkpoint 筛选、Val-Seen、Val-Unseen、Test 或任何闭环评估；未自动续训、未修改历史实验、未替换/删除历史结果。
- 奖励与指标说明：原始 episode reward 即 K10-A 奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`（已由配置审计与逐轮记录核验）；所有窗口指标使用严格完整窗口，M100 自第100轮起、M150自第150轮、M200自第200轮，无二次平滑、无外推。`SLE_train` 为训练代理指标 `SR*(1-0.9*L/400)`，**不是闭环SLE**。

## 结论摘要（先结论，后详细分析）

1. **TD3超参数敏感性**：在统一3×256、固定学习率、Batch、5000轮、seed42、fresh Ep0协议下，T0（LR1e-4,B128）、T1（LR5e-5,B128）、T2（LR1e-4,B64）最后500轮（Ep4501–5000）平均训练Reward分别为 **0.6070 / 0.6070 / 0.6070**，SR分别为 **42.80% / 42.80% / 42.80%**，成功单步时延分别为 **146.022 / 146.022 / 146.022 ms**，SLE_train分别为 **0.2874 / 0.2874 / 0.2874**。本次训练窗口内最后500轮Reward最高的TD3配置为 **T0**。逐轮核对显示T1/T0仅1个Episode、T2/T0仅4个Episode的原始Reward存在微小差异（分别最大0.001754与0.007672），其余逐轮Reward完全一致；结合离线探针T0/T1/T2确定性动作均坍缩为单一节点node5，说明在当前探索/更新/坍缩条件下改变LR或Batch未改变执行动作分布，因而未产生可测训练差异，该结论不能外推为其他探索/正则条件下的LR/Batch无关。
2. **TD3后续6000轮建议**：T1/T2 未在训练阶段最后500轮超过T0，因此若未来安排TD3 6000轮候选，**优先仍以T0配置（3×256、固定LR 1e-4、B128）为默认基准**；T1/T2可作为已完成的敏感性对照，不建议仅凭短窗口差异直接更改主配置。但TD3三类配置均呈现动作高度集中/离线确定性坍缩风险（见第2节），若未来继续TD3路线，应同时针对动作集中问题设计诊断与（另行获授权的）正则/探索实验，而不是只调LR/Batch。
3. **SAC温度上限结论**：S1（alpha_max=0.001）在更新级 **13717/53152（25.81%）** 次更新触碰原上限，首次发生在Ep1060；S3（0.003）与S4（0.010）在全部更新中上限触碰次数分别为 **0 / 0**，实际α最大值分别约 **0.0015 / 0.0015**，说明放宽后α确实越过了旧的0.001，但**没有触碰新的0.003/0.010上限**。S3/S4中α>0.001的更新数分别为 **10521 / 10521**。
4. **SAC是否需要继续放宽**：当前证据显示新的0.003与0.010上限均未成为绑定约束，S3/S4实际温度轨迹非常接近且未触及新上限；在没有更新/性能显著超过S1且α未达到上限的证据前，不建议仅为了“更大上限”继续放宽alpha_max。逐轮结果核对显示S3/S4除墙钟计时及alpha_max元数据外，训练结果字段差异数为0，即两条4000轮轨迹在实际训练行为上一致；这是上限未绑定条件下的真实复现，不构成任何额外收益证据。
5. **SAC候选配置建议**：按最后500轮训练Reward优先（SLE_train为次排序）得到本轮推荐候选为 **S1**（S1/S3/S4 最后500轮Reward：**0.6791 / 0.6751 / 0.6751**；SLE_train：**0.3049 / 0.2957 / 0.2957**）。该结论仅代表训练阶段单seed参考，不是闭环最优声明；如后续需要固定SAC训练预算，建议优先保留与该候选一致的alpha_max设置，并将0.001–0.003作为已验证范围，不将0.010作为默认。
6. **五类算法候选基线**：本文第5节汇总DDQN、DDPG、TD3、SAC、PPO五类训练阶段候选；**训练预算分别标注为4000/5000/6000轮实际记录，绝不把4000/5000轮实验补齐或外推成6000轮**。
7. **交付与验收**：Figures 1–7（300dpi PNG+PDF+源CSV+脚本）、完整逐轮日志/分段导出、TD3离线探针、SAC更新级温度诊断、配置审计、Checkpoint SHA清单、最终验收清单与GitHub Stage5推送均按流程生成/推送；最终远端验证状态记录在 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/GITHUB_VERIFY.json`。

## 一、实验概述与配置审计

### 1.1 四组新增实验与共同不变量

| 编号 | 任务名 | 算法 | 相对参照的唯一计划差异 | 轮数 | 实际配置 | 运行数据目录（服务器） |
|---|---|---|---|---:|---|---|
| T1 | `K11-A-TD3-T1-LR5e5-B128` | TD3 | 相对T0：Actor/Critic固定LR 1e-4→5e-5 | 5000 | 3×256, LR5e-5, Batch128, fresh Ep0 seed42 | `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T1-LR5e5-B128` |
| T2 | `K11-A-TD3-T2-LR1e4-B64` | TD3 | 相对T0：Batch128→64；LR保持1e-4 | 5000 | 3×256, LR1e-4, Batch64, fresh Ep0 seed42 | `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T2-LR1e4-B64` |
| S3 | `K11-A-SAC-S3-Eta03-AlphaMax003` | SAC | 相对S1：alpha_max 0.001→0.003 | 4000 | 3×256, LR1e-4, Batch128, eta0.3, auto alpha, init3e-4, min1e-5, max0.003, alpha_lr1e-4, fresh Ep0 seed42 | `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003` |
| S4 | `K11-A-SAC-S4-Eta03-AlphaMax010` | SAC | 相对S1：alpha_max 0.001→0.010 | 4000 | 3×256, LR1e-4, Batch128, eta0.3, auto alpha, init3e-4, min1e-5, max0.010, alpha_lr1e-4, fresh Ep0 seed42 | `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S4-Eta03-AlphaMax010` |

- 共同不变量：159维K11-A状态（含专家闭环SR特征）、冻结predictor/专家（stage14r）、10维MEC动作与映射、可行性掩码、K10-A奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)`、fresh Ep0 seed42、原seed/任务顺序/环境/折扣/replay/warmup/target更新/梯度裁剪/优化器/更新频率；未加载历史权重/优化器/replay；未自动续训；未进行Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环。
- 配置审计：`audit/config_audit.json` / `audit/CONFIG_AUDIT.md`，配置差异审计 `all_pass=True`；预检 `audit/preflight_tests.json` `all_pass=True`。审计证明T1仅改Actor/Critic LR、T2仅改Batch、S3/S4仅改`alpha_max`；单元等价性测试确认诊断更新函数与原始SAC/TD3更新数学一致（参数/log_alpha差异为0），并验证SAC运行时clamp使用实际配置的`alpha_max`而非硬编码0.001。
- T1/T2相对T0、S3/S4相对S1的配置字段级diff、smoke测试、实际batch/LR验证详见 `CONFIG_AUDIT.md` 与 `audit/config_audit.csv`。

## 二、TD3超参数敏感性分析

### 2.1 训练指标对比（严格完整窗口）

| 指标 | T0（基准：3×256, LR1e-4, B128, 5000ep） | T1（LR5e-5, B128） | T2（LR1e-4, B64） |
|---|---:|---:|---:|
| 前500轮（Ep1–500） 平均Reward | 0.5491 | 0.5491 | 0.5491 |
| 前500轮（Ep1–500） SR(%) | 47.60 | 47.60 | 47.60 |
| 前500轮（Ep1–500） 成功单步时延(ms) | 176.418 | 176.418 | 176.433 |
| 前500轮（Ep1–500） SLE_train | 0.2871 | 0.2871 | 0.2870 |
| 前500轮（Ep1–500） 原始Reward标准差 | 0.0875 | 0.0875 | 0.0876 |
| 最后500轮（Ep4501–5000） 平均Reward | 0.6070 | 0.6070 | 0.6070 |
| 最后500轮（Ep4501–5000） SR(%) | 42.80 | 42.80 | 42.80 |
| 最后500轮（Ep4501–5000） 成功单步时延(ms) | 146.022 | 146.022 | 146.022 |
| 最后500轮（Ep4501–5000） SLE_train | 0.2874 | 0.2874 | 0.2874 |
| 最后500轮（Ep4501–5000） 原始Reward标准差 | 0.1132 | 0.1132 | 0.1132 |
| 最后1000轮（Ep4001–5000） 平均Reward | 0.6025 | 0.6025 | 0.6025 |
| 最后1000轮（Ep4001–5000） SR(%) | 40.10 | 40.10 | 40.10 |
| 最后1000轮（Ep4001–5000） 成功单步时延(ms) | 147.399 | 147.399 | 147.399 |
| 最后1000轮（Ep4001–5000） SLE_train | 0.2680 | 0.2680 | 0.2680 |
| 最后1000轮（Ep4001–5000） 原始Reward标准差 | 0.1126 | 0.1126 | 0.1126 |
| 公共窗口（Ep3501–4000） 平均Reward | 0.5958 | 0.5958 | 0.5958 |
| 公共窗口（Ep3501–4000） SR(%) | 40.00 | 40.00 | 40.00 |
| 公共窗口（Ep3501–4000） 成功单步时延(ms) | 152.514 | 152.514 | 152.514 |
| 公共窗口（Ep3501–4000） SLE_train | 0.2627 | 0.2627 | 0.2627 |
| 公共窗口（Ep3501–4000） 原始Reward标准差 | 0.1079 | 0.1079 | 0.1079 |
| 最后500轮 M100标准差 | 0.0113 | 0.0113 | 0.0113 |
| 最后500轮 M200标准差 | 0.0082 | 0.0082 | 0.0082 |
| 最后500轮相对前500轮 Reward变化 | +10.55% | +10.55% | +10.55% |
| 最后500轮相对前500轮 SR变化 | -4.80 pp | -4.80 pp | -4.80 pp |
| 最后500轮相对前500轮 时延降幅 | +17.23% | +17.23% | +17.24% |
| 最后500轮最大节点选择比例均值 | 0.9538 | 0.9538 | 0.9538 |
| 最后500轮归一化动作熵均值 | 0.0920 | 0.0920 | 0.0920 |

#### 分500轮分段统计（平均Reward / SR% / 成功单步时延ms / SLE_train）

| 分段 | T0 | T1 | T2 |
|---|---|---|---|
| Ep1–500 | 0.5491 / 47.60% / 176.418 / 0.2871 | 0.5491 / 47.60% / 176.418 / 0.2871 | 0.5491 / 47.60% / 176.433 / 0.2870 |
| Ep501–1000 | 0.5710 / 52.40% / 166.600 / 0.3276 | 0.5710 / 52.40% / 166.600 / 0.3276 | 0.5710 / 52.40% / 166.600 / 0.3276 |
| Ep1001–1500 | 0.5716 / 49.60% / 164.140 / 0.3128 | 0.5716 / 49.60% / 164.140 / 0.3128 | 0.5716 / 49.60% / 164.140 / 0.3128 |
| Ep1501–2000 | 0.5742 / 49.00% / 163.379 / 0.3099 | 0.5742 / 49.00% / 163.379 / 0.3099 | 0.5742 / 49.00% / 163.379 / 0.3099 |
| Ep2001–2500 | 0.5880 / 47.60% / 155.131 / 0.3099 | 0.5880 / 47.60% / 155.131 / 0.3099 | 0.5880 / 47.60% / 155.131 / 0.3099 |
| Ep2501–3000 | 0.5841 / 42.40% / 159.319 / 0.2720 | 0.5841 / 42.40% / 159.319 / 0.2720 | 0.5841 / 42.40% / 159.319 / 0.2720 |
| Ep3001–3500 | 0.5977 / 45.60% / 148.356 / 0.3038 | 0.5977 / 45.60% / 148.356 / 0.3038 | 0.5977 / 45.60% / 148.356 / 0.3038 |
| Ep3501–4000 | 0.5958 / 40.00% / 152.514 / 0.2627 | 0.5958 / 40.00% / 152.514 / 0.2627 | 0.5958 / 40.00% / 152.514 / 0.2627 |
| Ep4001–4500 | 0.5980 / 37.40% / 148.974 / 0.2486 | 0.5980 / 37.40% / 148.974 / 0.2486 | 0.5980 / 37.40% / 148.974 / 0.2486 |
| Ep4501–5000 | 0.6070 / 42.80% / 146.022 / 0.2874 | 0.6070 / 42.80% / 146.022 / 0.2874 | 0.6070 / 42.80% / 146.022 / 0.2874 |

### 2.2 T1（固定LR 5e-5，B128）与T2（固定LR 1e-4，Batch64）分析

- **T1 vs T0（仅LR 5e-5）**：最后500轮平均Reward 0.6070 vs 0.6070（差值 +0.0000）；SR 42.80 vs 42.80（差值 +0.00 pp）；单步时延 146.022 vs 146.022（差值 +0.000） ms；SLE_train 0.2874 vs 0.2874（差值 +0.0000）；M100/M200最后500轮标准差 0.0113/0.0082。T1的前500轮Reward +10.55%、时延变化 +17.23%，用于判断较低学习率是否带来更稳或更慢的早期收敛。逐轮比对T1与T0：仅1个Episode原始Reward不同（[29]，最大差0.001754），其余4999个已比对轮次逐轮一致；T1与T0训练曲线因此几乎重合。
- **T2 vs T0（仅Batch64）**：最后500轮平均Reward 0.6070 vs 0.6070（差值 +0.0000）；SR 42.80 vs 42.80（差值 +0.00 pp）；单步时延 146.022 vs 146.022（差值 +0.000） ms；SLE_train 0.2874 vs 0.2874（差值 +0.0000）；M100/M200最后500轮标准差 0.0113/0.0082。逐轮比对T2与T0：仅4个Episode原始Reward不同（[29, 30, 33, 34]，最大差0.007672），其余逐轮一致；说明Batch64在当前策略已高度集中的条件下没有改变后续执行动作与奖励轨迹。
- **实际运行参数核验**：T1记录中Actor/Critic LR=5e-05/5e-05，实际采样Batch=128；T2记录中LR=0.0001/0.0001，实际采样Batch=64（满足需验证实际replay采样batch=64）；T0参照LR=1e-4、Batch=128。所有四组`fresh_origin.json`均记录随机从Episode0初始化、未加载历史权重/优化器/replay。

### 2.3 TD3 训练期策略集中与离线确定性Actor坍缩诊断

- 训练期动作分布（每500轮分段）见图3：TD3执行动作存在epsilon探索与目标策略平滑，但执行策略的`max_node_share`与归一化动作熵反映动作集中；离线固定探针直接对保存Actor做确定性argmax，避免探索噪声掩盖坍缩。
- 固定探针：`torch.manual_seed(20261228); torch.randn(500,159)`（与此前TD3一致性审计完全一致），仅评估Ep3000/3500/4000/4500/5000保存的Actor，**无环境交互、无Dev-300/Val-Seen/Test**；结果 `data/td3_offline_probe.json`、`audit/td3_offline_probe.csv`。

| 任务 | Episode | 离线确定性最大节点选择比例 | 离线归一化动作熵 | 唯一动作数 | top1节点 | 风险标记（≥0.8 或熵≤0.3） | checkpoint SHA256(前12位) |
|---|---:|---:|---:|---:|---|---|---|
| T0 | 3000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | fc94707e5c11 |
| T0 | 3500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 767c64db7564 |
| T0 | 4000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 6cf537bae9e2 |
| T0 | 4500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | d0484ffb561f |
| T0 | 5000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | e26911317e6a |
| T1 | 3000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 72a6c6e441da |
| T1 | 3500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | faeb6f3d2d52 |
| T1 | 4000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 0a62d09b4735 |
| T1 | 4500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 01516e2126a8 |
| T1 | 5000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 658a676ae212 |
| T2 | 3000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 0ad54dff12c0 |
| T2 | 3500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 3cf8e27ddcd3 |
| T2 | 4000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 186003239b71 |
| T2 | 4500 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | b34065774b21 |
| T2 | 5000 | 1.0000 | -0.0000 | 1 | node5 (1.000) | 是 | 0477c6633219 |

- 解读：风险标记是固定探针下的描述性阈值，不等同于闭环失败；但若多个保存checkpoint持续`max_node_share`接近1、动作熵接近0，则说明确定性部署策略对状态变化不敏感、坍缩为单一MEC节点/单类专家，且这是训练行为诊断而非临时探索噪声。T0/T1/T2的探针结论如下：
  - T0: 触发风险标记的检查点 [3000, 3500, 4000, 4500, 5000]；Ep5000离线最大节点选择比例 1.0000、归一化动作熵 -0.0000。
  - T1: 触发风险标记的检查点 [3000, 3500, 4000, 4500, 5000]；Ep5000离线最大节点选择比例 1.0000、归一化动作熵 -0.0000。
  - T2: 触发风险标记的检查点 [3000, 3500, 4000, 4500, 5000]；Ep5000离线最大节点选择比例 1.0000、归一化动作熵 -0.0000。

### 2.4 TD3稳定性与是否推荐后续6000轮候选

- 训练稳定性（无OOM/NaN/Traceback核验见`final_status/final_audit.json`与日志）；三条TD3曲线均正常完成5000轮未自动续训。T1/T2相对T0的最后500轮Reward差分别为 +0.0000 与 +0.0000；SLE_train差分别为 0.0000 与 0.0000。
- 后续6000轮建议（**仅建议，不自动启动**）：维持T0（3×256、固定LR1e-4、B128）作为默认6000候选基准，并将T1/T2作为低LR/Batch敏感性证据。 无论选择哪组，TD3的确定性动作集中/坍缩风险必须作为后续独立研究与筛选项，不应把训练期Reward直接当闭环结论。

## 三、SAC自动温度系数上限敏感性分析

### 3.1 训练指标对比（S1=0.001, S3=0.003, S4=0.010；严格完整窗口）

| 指标 | S1（基准: alpha_max=0.001） | S3（0.003） | S4（0.010） |
|---|---:|---:|---:|
| 前500轮（Ep1–500） 平均Reward | 0.5474 | 0.5474 | 0.5474 |
| 前500轮（Ep1–500） SR(%) | 34.40 | 34.40 | 34.40 |
| 前500轮（Ep1–500） 成功单步时延(ms) | 170.938 | 170.938 | 170.938 |
| 前500轮（Ep1–500） SLE_train | 0.2117 | 0.2117 | 0.2117 |
| 前500轮（Ep1–500） 原始Reward标准差 | 0.1265 | 0.1265 | 0.1265 |
| 前500轮（Ep1–500） alpha均值 | 0.0004 | 0.0004 | 0.0004 |
| 前500轮（Ep1–500） alpha最小/最大 | 0.0003/0.0005 | 0.0003/0.0005 | 0.0003/0.0005 |
| 前500轮（Ep1–500） alpha标准差 | 0.0001 | 0.0001 | 0.0001 |
| 前500轮（Ep1–500） 策略熵/目标熵/绝对差 | 0.0818/0.6902/0.6529 | 0.0818/0.6902/0.6529 | 0.0818/0.6902/0.6529 |
| 前500轮（Ep1–500） 最大节点选择比例 | 0.9242 | 0.9242 | 0.9242 |
| 前500轮（Ep1–500） 归一化动作熵 | 0.0880 | 0.0880 | 0.0880 |
| 最后500轮（Ep3501–4000） 平均Reward | 0.6791 | 0.6751 | 0.6751 |
| 最后500轮（Ep3501–4000） SR(%) | 41.00 | 40.20 | 40.20 |
| 最后500轮（Ep3501–4000） 成功单步时延(ms) | 113.940 | 117.570 | 117.570 |
| 最后500轮（Ep3501–4000） SLE_train | 0.3049 | 0.2957 | 0.2957 |
| 最后500轮（Ep3501–4000） 原始Reward标准差 | 0.0784 | 0.0775 | 0.0775 |
| 最后500轮（Ep3501–4000） alpha均值 | 0.0008 | 0.0006 | 0.0006 |
| 最后500轮（Ep3501–4000） alpha最小/最大 | 0.0007/0.0008 | 0.0006/0.0007 | 0.0006/0.0007 |
| 最后500轮（Ep3501–4000） alpha标准差 | 0.0000 | 0.0000 | 0.0000 |
| 最后500轮（Ep3501–4000） 策略熵/目标熵/绝对差 | 0.6948/0.6899/0.0290 | 0.6849/0.6900/0.0277 | 0.6849/0.6900/0.0277 |
| 最后500轮（Ep3501–4000） 最大节点选择比例 | 0.5606 | 0.5858 | 0.5858 |
| 最后500轮（Ep3501–4000） 归一化动作熵 | 0.4558 | 0.4417 | 0.4417 |
| 最后1000轮（Ep3001–4000） 平均Reward | 0.6812 | 0.6772 | 0.6772 |
| 最后1000轮（Ep3001–4000） SR(%) | 40.40 | 40.10 | 40.10 |
| 最后1000轮（Ep3001–4000） 成功单步时延(ms) | 111.913 | 115.565 | 115.565 |
| 最后1000轮（Ep3001–4000） SLE_train | 0.3023 | 0.2967 | 0.2967 |
| 最后1000轮（Ep3001–4000） 原始Reward标准差 | 0.0791 | 0.0780 | 0.0780 |
| 最后1000轮（Ep3001–4000） alpha均值 | 0.0008 | 0.0006 | 0.0006 |
| 最后1000轮（Ep3001–4000） alpha最小/最大 | 0.0007/0.0008 | 0.0006/0.0007 | 0.0006/0.0007 |
| 最后1000轮（Ep3001–4000） alpha标准差 | 0.0000 | 0.0000 | 0.0000 |
| 最后1000轮（Ep3001–4000） 策略熵/目标熵/绝对差 | 0.6929/0.6900/0.0281 | 0.6872/0.6900/0.0286 | 0.6872/0.6900/0.0286 |
| 最后1000轮（Ep3001–4000） 最大节点选择比例 | 0.5721 | 0.5831 | 0.5831 |
| 最后1000轮（Ep3001–4000） 归一化动作熵 | 0.4472 | 0.4451 | 0.4451 |
| 公共窗口（Ep3501–4000） 平均Reward | 0.6791 | 0.6751 | 0.6751 |
| 公共窗口（Ep3501–4000） SR(%) | 41.00 | 40.20 | 40.20 |
| 公共窗口（Ep3501–4000） 成功单步时延(ms) | 113.940 | 117.570 | 117.570 |
| 公共窗口（Ep3501–4000） SLE_train | 0.3049 | 0.2957 | 0.2957 |
| 公共窗口（Ep3501–4000） 原始Reward标准差 | 0.0784 | 0.0775 | 0.0775 |
| 公共窗口（Ep3501–4000） alpha均值 | 0.0008 | 0.0006 | 0.0006 |
| 公共窗口（Ep3501–4000） alpha最小/最大 | 0.0007/0.0008 | 0.0006/0.0007 | 0.0006/0.0007 |
| 公共窗口（Ep3501–4000） alpha标准差 | 0.0000 | 0.0000 | 0.0000 |
| 公共窗口（Ep3501–4000） 策略熵/目标熵/绝对差 | 0.6948/0.6899/0.0290 | 0.6849/0.6900/0.0277 | 0.6849/0.6900/0.0277 |
| 公共窗口（Ep3501–4000） 最大节点选择比例 | 0.5606 | 0.5858 | 0.5858 |
| 公共窗口（Ep3501–4000） 归一化动作熵 | 0.4558 | 0.4417 | 0.4417 |
| 最后500轮 M100标准差 | 0.0060 | 0.0065 | 0.0065 |
| 最后500轮 M200标准差 | 0.0043 | 0.0043 | 0.0043 |
| 最后500轮相对前500轮 Reward变化 | +24.06% | +23.32% | +23.32% |
| 最后500轮相对前500轮 SR变化 | +6.60 pp | +5.80 pp | +5.80 pp |
| 最后500轮相对前500轮 时延降幅 | +33.34% | +31.22% | +31.22% |

### 3.2 更新级 Alpha 上限触碰统计（来自 `updates_diag.jsonl` 全量流式统计）

| 项目 | S1 | S3 | S4 |
|---|---:|---:|---:|
| 总更新数 | 53152 | 54195 | 54195 |
| 高上限触碰更新数 | 13717 | 0 | 0 |
| 高上限触碰比例 | 25.81% | 0.00% | 0.00% |
| 下限触碰更新数/比例 | 0 / 0.00% | 0 / 0.00% | 0 / 0.00% |
| 含高上限触碰的Episode数 | 1007 | 0 | 0 |
| 首次高上限触碰事件 | {'episode': 1060, 'update_id': 13453, 'alpha_pre': 0.0009999378817155957, 'alpha_post': 0.0009999999310821295} | None | None |
| 实际alpha>0.001的更新数/比例 | 0 / 0.00% | 10521 / 19.41% | 10521 / 19.41% |
| 实际alpha>0.001的Episode数 | 0 | 752 | 752 |
| 首次实际alpha>0.001事件 | None | {'episode': 1060, 'update_id': 13453, 'alpha_pre': 0.000999937917170342, 'alpha_post': 0.0010000261304587855} | {'episode': 1060, 'update_id': 13453, 'alpha_pre': 0.000999937917170342, 'alpha_post': 0.0010000261304587855} |
| 全更新alpha_pre最大值 | 0.0010 | 0.0015 | 0.0015 |
| 全更新alpha_post最大值 | 0.0010 | 0.0015 | 0.0015 |
| 全更新alpha_post最小值 | 0.0003 | 0.0003 | 0.0003 |
| 全更新alpha_post均值 | 0.0008 | 0.0008 | 0.0008 |
| Q_action_range均值 | 0.1062 | 0.1057 | 0.1057 |
| 熵正则项均值 | — | 0.0005 | 0.0005 |
| loss_alpha均值 | 1.3796 | 1.0324 | 1.0324 |

**按500轮分段的更新级高上限触碰/alpha>0.001/alpha范围**（详见 `data/sac_update_alpha_summary_S*.json`）：

| 分段(结束ep) | S1更新数/高触碰/触碰率 | S3更新数/高触碰/alpha最大 | S4更新数/高触碰/alpha最大 |
|---|---|---|---|
| Ep1–500 | 6054/0/0.00% | 6054/0/0.00% / 0.0005 | 6054/0/0.00% / 0.0005 |
| Ep501–1000 | 6562/0/0.00% | 6562/0/0.00% / 0.0009 | 6562/0/0.00% / 0.0009 |
| Ep1001–1500 | 6867/6031/87.83% | 6870/0/0.00% / 0.0015 | 6870/0/0.00% / 0.0015 |
| Ep1501–2000 | 6801/6520/95.87% | 7215/0/0.00% / 0.0015 | 7215/0/0.00% / 0.0015 |
| Ep2001–2500 | 6645/1166/17.55% | 6886/0/0.00% / 0.0008 | 6886/0/0.00% / 0.0008 |
| Ep2501–3000 | 6808/0/0.00% | 6956/0/0.00% / 0.0007 | 6956/0/0.00% / 0.0007 |
| Ep3001–3500 | 6795/0/0.00% | 7071/0/0.00% / 0.0007 | 7071/0/0.00% / 0.0007 |
| Ep3501–4000 | 6620/0/0.00% | 6581/0/0.00% / 0.0007 | 6581/0/0.00% / 0.0007 |

### 3.3 15项温度/熵/动作/目标分析问题逐项回答

- **Q1 alpha轨迹是否变化？** S1前500轮alpha均值 0.0004、最后500轮 0.0008；S3 0.0004→0.0006；S4 0.0004→0.0006。三条轨迹均随训练演化，且S3/S4从Ep1060后实际α越过0.001，最高达 0.0015/0.0015，说明放宽上限确实改变了α可进入的区域（详见Figure 6a与3.2表）。
- **Q2 原0.001上限在早/中/后期的影响？** S1高上限触碰共13717次更新（25.81%），首次在Ep1060；分段高触碰分布=[('500', 0), ('1000', 0), ('1500', 6031), ('2000', 6520), ('2500', 1166), ('3000', 0), ('3500', 0), ('4000', 0)]。因此原上限主要在训练中后期持续绑定，而不是只在最初期；早期Ep1–~1059尚未触发上限。
- **Q3 更新级上限触碰次数/比例/分布？** S1=13717/53152（25.81%，1007个episode），首次事件{"episode": 1060, "update_id": 13453, "alpha_pre": 0.0009999378817155957, "alpha_post": 0.0009999999310821295}；S3=0，S4=0（对应新上限0.003/0.010）。分段明细见3.2表。
- **Q4 后期alpha均值/最小/最大/标准差？** 最后500轮（严格窗口）：S1 mean=0.0008, min=0.0007, max=0.0008, std=0.0000；S3 mean=0.0006, min=0.0006, max=0.0007, std=0.0000；S4 mean=0.0006, min=0.0006, max=0.0007, std=0.0000。最后1000轮统计见3.1表。
- **Q5 实际策略熵与目标熵接近程度？** 最后500轮实际策略熵/目标熵/绝对差：S1 0.6948/0.6899/0.0290；S3 0.6849/0.6900/0.0277；S4 0.6849/0.6900/0.0277。目标熵由eta*log(K_t)决定，三者目标值一致；实际熵越接近目标说明自动温度调节越充分，但需结合动作集中度与性能看是否牺牲了任务目标。
- **Q6 MEC选择多样性/动作集中度变化？** 最后500轮 最大节点选择比例均值 0.5606、归一化动作熵均值 0.4558（S1）；最大节点选择比例均值 0.5858、归一化动作熵均值 0.4417（S3）；最大节点选择比例均值 0.5858、归一化动作熵均值 0.4417（S4）。前500轮/最后500轮及分500轮见3.1表与Figure6d/e、Figure4/5。
- **Q7 成功率与成功时延趋势？** 前500→最后500：S1 SR 34.40%→41.00%，时延 170.938→113.940 ms；S3 34.40%→40.20%，170.938→117.570 ms；S4 34.40%→40.20%，170.938→117.570 ms。
- **Q8 Reward收敛速度与后期稳定性？** S1：首次M100≥0.60：Ep714；首次M100达到最后500轮M100均值95%：Ep1260；最后500轮M100/M200标准差 0.0060/0.0043；S3：首次M100≥0.60：Ep714；首次M100达到最后500轮M100均值95%：Ep1259；最后500轮M100/M200标准差 0.0065/0.0043；S4：首次M100≥0.60：Ep714；首次M100达到最后500轮M100均值95%：Ep1259；最后500轮M100/M200标准差 0.0065/0.0043。最后500轮原始Reward标准差：S1 0.0784、S3 0.0775、S4 0.0775。
- **Q9 过度探索还是动作过于集中？** 根据动作集中度与归一化熵：S1/S3/S4 最后500轮归一化动作熵分别为 0.4558/0.4417/0.4417，最大节点选择比例分别为 0.5606/0.5858/0.5858，均未呈现高熵过度探索，反而偏向动作集中；同时策略熵逼近目标熵，说明温度调节在起作用但部署动作仍较集中，需与闭环前筛选配合，不能仅凭训练策略熵判断探索充分。
- **Q10 是否仍主要靠降低时延换取Reward？** 前500→最后500的分量均值变化：S1 success/latency分量 Δ=0.006600000000000002/0.1250830934149062，S3 Δ=0.0058/0.12188197330258299，S4 Δ=0.0058/0.12188197330258299；时延降幅分别为 +33.34%/+31.22%/+31.22%，SR变化分别为 +6.60 pp/+5.80 pp/+5.80 pp。结合奖励公式与分量大小判断：若Reward提升主要伴随成功时延显著下降而SR同步或小幅改善，则仍存在明显的时延驱动；若success分量主导，则以成功率/服务可行性改善为主。三组配置可据上表分量变化直接核对。
- **Q11 SLE_train是否同步提升？** SLE_train（训练代理）前500→最后500：S1 0.2117→0.3049（Δ0.0932）；S3 0.2117→0.2957（Δ0.0840）；S4 0.2117→0.2957（Δ0.0840）。SLE_train是训练代理，不等于闭环SLE。
- **Q12 S3/S4是否真正使用了alpha>0.001？** 是。更新级统计显示S3有10521次更新（19.41%）实际α>0.001、S4有10521次（19.41%），首次均在Ep1060，最大α分别约0.0015与0.0015；S1同期被限制在≤0.001，且其更新级高触碰比例25.81%。
- **Q13 若S3/S4实际α未触及新上限且性能近似，原因是什么？** S3/S4新上限为0.003/0.01，全更新α最大值仅0.0015/0.0015，上限触碰次数0/0，说明新上限未绑定；当log_alpha更新梯度在当前Q/熵平衡下不足以把α推到0.003以上时，0.003与0.010的裁剪对优化轨迹没有实质差异，因此两实验从同一初始化/RNG出发得到相同的训练轨迹（除alpha_max元数据与墙钟计时外，训练结果字段差异数为0）。最后500轮Reward差（S3−S4）=0.0000，SR差=0.0000pp，SLE差=0.0000。
- **Q14 是否有证据表明需要进一步放宽alpha_max？** 没有明显证据。S3/S4均未触碰0.003/0.010新上限，实际最大α约0.0015；在没有新上限约束或显著性能提升前，继续放宽缺乏依据。若未来更新动力学改变使α接近0.003，可在独立实验中再检验0.003以上，但本轮不建议追加/自动启动。
- **Q15 推荐SAC配置？** 训练窗口推荐候选 **S1**（最后500轮Reward S1/S3/S4=0.6791/0.6751/0.6751；SLE_train=0.3049/0.2957/0.2957；SR=41.00%/40.20%/40.20%）。推荐仅作为后续固定预算候选，保留S1的0.001为已验证基准，不将0.010作为默认，也不以单seed训练结果替代闭环筛选。

### 3.4 SAC温度诊断图表与结论

- Figure 4（2×3，S1/S3/S4，M100/M200×Reward/SR/时延，x0–4000，Reward纵轴统一放大优先0.48–0.75）与Figure 5（1×2，M100/M200 Reward）展示训练性能与收敛。
- Figure 6（2×3）包含：a实际alpha轨迹、b实际策略熵与目标熵、c alpha上限触碰比例、d最大节点选择比例、e因果动作熵、f SLE_train M200；仅当跨配置alpha动态范围≥3×时另有可选Figure 6b log-alpha面板。
- 温度结论：S1的原上限0.001在中后期持续绑定（25.81%更新触碰）；放宽到0.003/0.010后S3/S4均未触碰新上限，α实际最高约0.0015，故0.010相对0.003没有额外绑定效应；是否需要继续放宽目前没有证据，推荐配置见Q15与第4节。所有SAC高温/熵/动作集中指标与性能需结合图4–6及第3.1–3.2节表阅读。

## 四、TD3/SAC候选配置建议

- **TD3候选**：本轮训练窗口最后500轮Reward最高为 `T0`；若未来获准开展6000轮TD3候选实验，建议以T0（3×256、固定LR 1e-4、Batch128）作为默认基准，并将T1（LR5e-5）与T2（Batch64）作为敏感性对照。**不自动启动任何6000轮或其他额外训练**。
- **SAC候选**：推荐候选 `S1`（本轮S1/S3/S4中按最后500轮Reward优先、SLE_train次排序）；保留S1（alpha_max=0.001）作为已验证基准配置。基于当前S3/S4未触及0.003/0.010新上限且实际α最大约0.0015，**不建议仅以继续放宽alpha_max作为下一步默认方向**；如未来扩大训练预算，优先保持已验证上限范围并单独检验温度/动作集中/闭环表现。
- 上述建议均为training-only、单seed证据下的候选建议；不得将训练Reward/SLE_train等同闭环测试结果，后续如开展闭环/更多seed需另行设计与授权。

## 五、五类算法训练阶段候选基线汇总（明确训练预算）

说明：以下各算法训练预算与来源严格按实际历史/本轮记录标注；**4000轮/5000轮实验只按其真实已记录轮数报告，绝不补齐或外推成6000轮结果**；任何历史运行只读复用，未重训、未覆盖。

| 算法/候选 | 来源任务（实际轮数；来源） | 关键配置（实际） | 最后500轮Reward | 最后500轮SR(%) | 最后500轮L(ms) | SLE_train | 最后500轮M100/M200 std |
|---|---|---|---:|---:|---:|---:|---|
| DDQN | `K11-A-DDQN-B64-LR1e3-6000`（6000轮；/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/history.jsonl） | dims=[256, 256, 256], lr=0.001, fixed, batch=64 | 0.6234 | 45.00 | 136.215 | 0.3121 | 0.0124/0.0066 |
| DDPG | `K11-A-DDPG-B64-LR5e5-6000`（6000轮；/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl） | dims=[256, 256, 256], lr=5e-05, fixed, batch=64 | 0.6636 | 43.20 | 122.641 | 0.3128 | 0.0119/0.0106 |
| TD3 (T0) | `K11-A-NetDepth-FixedLR-TD3`（5000轮；/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl） | dims=[256, 256, 256], lr=1e-4, fixed, batch=128 | 0.6070 | 42.80 | 146.022 | 0.2874 | 0.0113/0.0082 |
| TD3 (T1) | `K11-A-TD3-T1-LR5e5-B128`（5000轮；/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T1-LR5e5-B128/history.jsonl） | dims=[256, 256, 256], lr=5e-5, fixed, batch=128 | 0.6070 | 42.80 | 146.022 | 0.2874 | 0.0113/0.0082 |
| TD3 (T2) | `K11-A-TD3-T2-LR1e4-B64`（5000轮；/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T2-LR1e4-B64/history.jsonl） | dims=[256, 256, 256], lr=1e-4, fixed, batch=64 | 0.6070 | 42.80 | 146.022 | 0.2874 | 0.0113/0.0082 |
| SAC (S1) | `K11-A-SAC-Entropy03`（4000轮；/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/runs/K11-A-SAC-Entropy03/history.jsonl） | dims=[256, 256, 256], lr=1e-4, fixed, batch=128, alpha_max=0.001 | 0.6791 | 41.00 | 113.940 | 0.3049 | 0.0060/0.0043 |
| SAC (S3) | `K11-A-SAC-S3-Eta03-AlphaMax003`（4000轮；/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/history.jsonl） | dims=[256, 256, 256], lr=1e-4, fixed, batch=128, alpha_max=0.003 | 0.6751 | 40.20 | 117.570 | 0.2957 | 0.0065/0.0043 |
| SAC (S4) | `K11-A-SAC-S4-Eta03-AlphaMax010`（4000轮；/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S4-Eta03-AlphaMax010/history.jsonl） | dims=[256, 256, 256], lr=1e-4, fixed, batch=128, alpha_max=0.01 | 0.6751 | 40.20 | 117.570 | 0.2957 | 0.0065/0.0043 |
| PPO | `K11-A-PPO-LR5-Decay`（6000轮；/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl） | dims=[256, 256], lr=5e-4→1e-4 linear Ep1-4000, 1e-4 after, linear+constant, batch=rollout2048/minibatch128 | 0.6736 | 53.60 | 123.454 | 0.3871 | 0.0087/0.0060 |

- 预算声明：DDQN/DDPG/PPO候选来自此前6000轮实验记录；TD3 T0/T1/T2与SAC S1/S3/S4均为4000或5000轮真实记录，表中最后500轮按其各自真实结束轮计算；**未将任何4000/5000轮实验补齐或外推为6000轮**。历史基线仅按原路径只读读取，未修改其checkpoint或日志。所有训练指标与闭环性能不同，不能直接等价比较。

## 六、交付物、验收与可复现性

### 6.1 图表与数据链接

| 图 | 说明 | PNG(300dpi) | PDF | 源CSV | 生成脚本 |
|---|---|---|---|---|---|
| Figure1 | TD3 T0/T1/T2 训练对比：2×3 M100/M200 × Reward/SR/时延，x0–5000，Reward纵轴放大 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig1_td3_training_comparison.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig1_td3_training_comparison.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig1_td3_training_comparison_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig1_td3_training_comparison_source.py` |
| Figure2 | TD3 Reward M100/M150/M200：1×3，x0–5000 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig2_td3_reward_m100_m150_m200.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig2_td3_reward_m100_m150_m200.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig2_td3_reward_m100_m150_m200_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig2_td3_reward_m100_m150_m200_source.py` |
| Figure3 | TD3动作集中/坍缩诊断：3×3（rolling100集中度/熵、离线探针、500轮分段MEC热图、专家比例、离线动作热图） | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig3_td3_policy_collapse_diagnostics.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig3_td3_policy_collapse_diagnostics.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig3_td3_segment_stats_source.csv`, `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig3_td3_offline_probe_source.csv`, `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig3_td3_rolling_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig3_td3_policy_collapse_diagnostics_source.py` |
| Figure4 | SAC S1/S3/S4训练对比：2×3 M100/M200×Reward/SR/时延，x0–4000 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig4_sac_training_comparison.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig4_sac_training_comparison.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig4_sac_training_comparison_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig4_sac_training_comparison_source.py` |
| Figure5 | SAC Reward M100/M200：1×2，x0–4000 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig5_sac_reward_m100_m200.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig5_sac_reward_m100_m200.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig5_sac_reward_m100_m200_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig5_sac_reward_m100_m200_source.py` |
| Figure6 | SAC温度诊断：2×3（alpha轨迹、策略熵/目标熵、上限触碰比例、最大节点比例、因果动作熵、SLE_train） | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig6_sac_temperature_diagnostics.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig6_sac_temperature_diagnostics.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig6_sac_temperature_diagnostics_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig6_sac_temperature_diagnostics_source.py` |
| Figure6b | 可选log-alpha补充面板 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig6b_sac_log_alpha.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig6b_sac_log_alpha.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig6_sac_temperature_diagnostics_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig6b_sac_log_alpha_source.py` |
| Figure7 | DDPG 7组历史+TD3 5历史+T1/T2超参数汇总：2×2 reward M100/M200，x0–6000 | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig7_ddpg_td3_historical_hyperparam.png` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/fig7_ddpg_td3_historical_hyperparam.pdf` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig7_ddpg_td3_historical_hyperparam_source.csv` | `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/fig7_ddpg_td3_historical_hyperparam_source.py` |

- 逐轮/分段数据：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/T1/`, `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/T2/`, `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/S3/`, `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/S4/`（`training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `checkpoint_manifest.csv`, 阶段/最终任务报告与曲线图）；服务器原始日志：`/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam/`。
- 配置与预检审计：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/CONFIG_AUDIT.md`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/audit/config_audit.json/.csv`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/audit/preflight_tests.json`。
- TD3离线探针：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/data/td3_offline_probe.json`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/audit/td3_offline_probe.csv`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/reports/TD3_OFFLINE_PROBE_DIAGNOSTICS.md`。
- SAC更新级温度摘要：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/data/sac_update_alpha_summary_S1.json`、`..._S3.json`、`..._S4.json`。
- Checkpoint清单与SHA：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/checkpoint_manifest.json` / `.csv`（新实验checkpoint保留服务器路径，不提交大权重；探针使用的T0只读参照checkpoint SHA另列）。
- 验收/完成/审计清单：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/acceptance_checklist.json`、`completion_manifest.json`、`final_audit.json`、`ACCEPTANCE_CHECKLIST.md`、`FINAL_AUDIT.md`。
- 可复现性与状态：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/REPRODUCE.md`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/EXPERIMENT_STATE.md`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/EXPERIMENT_STATE.md`、`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/RECOVERY_LOG.md`。
- GitHub：分支 `exp/citynav-mec-fixed50m-topdown`，实验目录 `https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam`（最终Stage5/Stage5b提交与远端验证记录见 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/GITHUB_VERIFY.json`）。

### 6.2 局限与声明

- 训练only：本报告所有Reward/SR/时延/SLE_train及动作诊断均来自训练过程或保存checkpoint的离线固定探针，**未做Dev-300、C1、Val-Seen、Val-Unseen、Test闭环测试**；不能推断闭环SLE或部署性能。
- 单seed、单预算：四组新实验均为seed42 fresh Ep0单次运行；未重复seed，不作统计显著性/方差外推；历史不同超参数与算法训练预算不一致，已在表中显式区分。
- 历史上部分实验自然终点为4000/5000轮，本文与图中均按其真实历史终点截断，不外推。
- TD3离线探针的风险阈值仅为描述性诊断，不代表闭环必然失败；SAC温度分析中的策略熵与因果动作熵不能替代闭环行为评估。
- 本轮未启动任何额外训练、未修改/覆盖历史实验、未操作其他用户或其它实验任务。

