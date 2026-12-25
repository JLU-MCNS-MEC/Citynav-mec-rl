# K11-A-FixedLR 最终实验报告（固定学习率 1e-4 对照）

- 生成时间：2026-12-25 19:15:21
- 实验目的：检验较高初始学习率及 3e-4→1e-4 线性衰减是否影响 K11-A 中 DDPG/TD3/SAC 的奖励收敛、SR、成功任务单步时延、训练波动、动作集中/策略坍塌与算法区分度。
- **唯一核心变量**：Actor 与 Critic 学习率从原始 `3e-4 -> 1e-4 over 4000 ep` 改为**全程固定 1e-4**（无任何 LR 衰减/调度）；SAC 温度优化器保持原始 3e-4 与自动熵调节（alpha init 3e-4, min 1e-5, max 1e-3, target_entropy_coef 0.5）。其余奖励、状态、网络、环境、动作映射、探索机制（DDPG/TD3 epsilon 1.0→0.05 over 4000 ep）、TD3 双 Critic/policy_delay=2/目标平滑、SAC 双 Critic/自动温度、训练超参、任务采样与 seed=42 均保持 K11-A 不变。
- 训练规模：DDPG、TD3、SAC 各从 Episode 0 随机初始化独立训练 5000 Episode（共 15000 Episode，3 个独立进程）；不加载任何已有 DRL checkpoint、旧 replay 或旧优化器，不从旧 5000/6000/7000 续训。
- **范围声明**：本次仅训练与训练结果分析；**未执行** Dev-300、C1 checkpoint 筛选、Val-Seen、Val-Unseen、Test 数据集、固定策略比较、PPO/DQN/DQN变体重训、其他 LR 组合、奖励/状态修改或超过 5000 Episode 续训。所有结果均为训练日志口径；未做闭环验证，不能据此宣称闭环/部署性能或统计显著性。

## 1. 原始 K11-A 配置核查与 FixedLR 修改位置

- 已核查原始 K11-A DDPG (`train_p9k11.py`)、TD3/SAC (`ext_train.py`) 及其 effective_config/history：三者原配置实际生效参数一致，`lr_actor=3e-4` 被用于 Actor/Critic（TD3/SAC 双 Critic 共用 `opt_q`），SAC `opt_alpha` 在优化器初始化时同为 3e-4；原训练循环每 Episode 将 `opt*`（除 `opt_alpha`）lr 赋为 `3e-4 + (1e-4-3e-4)*min((ep-1)/(4000-1),1)`，4000 Episode 后保持 1e-4；`opt_alpha` 不被 LR 调度修改，保持 3e-4。
- 新实现 `scripts/fixed_lr_train.py` 为独立训练入口（复制适配原 ext_train，未修改共享训练代码）：在构建优化器后及**每个 Episode 开始**对被识别的 Actor/Critic 优化器所有 param_groups 强制赋 1e-4，并对 SAC `opt_alpha` 强制 3e-4；逐 Episode 记录实际 param_group 学习率并验证，异常则写 `LR_FAILURE.json` 停止；checkpoint 保存/恢复后同样重新强制并校验。**原学习率衰减代码已删除/被禁用**，不存在任何 cosine/动态/自适应 LR 调度；epsilon 仍用原 `train_p6.epsilon(ep,4000)` 线性 1.0→0.05。
- 配置一致性审计见 `reports/config_consistency_audit.json`、`data/config_consistency_audit.csv`；原始 effective_config 与 history SHA256 记录在 `configs/config.json`。

## 2. Smoke Test 与学习率一致性

- 单元/配置/模拟 Episode/更新/checkpoint 测试 16/16 PASS（`reports/SMOKE_TEST_REPORT.md`）：三算法初始化、state_dim=159、action_dim=10、初始与模拟 Episode 1/1000/2000/4000/5000 的 actor/critic LR 均为 1e-4、SAC alpha LR=3e-4、奖励公式 K10-A 恒等、replay+网络更新有限、checkpoint 保存/加载后 LR 仍满足约束。
- 真实环境 smoke 与最终训练日志逐 Episode LR 校验结果：

| 算法 | expected actor/critic/alpha LR | actual actor min/max/mean | actual critic min/max/mean | actual alpha min/max/mean | 异常 Episode 数 | all_ok |
|---|---|---|---|---|---|---|
| ddpg | 0.0001/0.0001/None | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | N/A | 0 | True |
| td3 | 0.0001/0.0001/None | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | N/A | 0 | True |
| sac | 0.0001/0.0001/0.0003 | 0.0001/0.0001/0.00010000 | 0.0001/0.0001/0.00010000 | 0.0003/0.0003/0.00030000 | 0 | True |

- 原始 K11-A 学习率对照（从原始 history `learning_rate` 复核）：Episode 1≈0.0003，1000≈0.0002500375，2000≈0.0002000250，4000≈0.0001，5000≈0.0001；FixedLR 全部 Episode 均为 0.0001。

## 3. 训练完成情况与实际耗时

| 算法 | 开始时间 | 完成时间 | 实际训练耗时(h) | 恢复次数 | history行数 | final checkpoint |
|---|---|---|---|---|---|---|
| K11-A-FixedLR-DDPG | 2026-12-25 15:31:14 | 2026-12-25 18:58:25 | 3.467 | 0 | 5000 | stage_5000.pt + last.pt（SHA 见 `ddpg/checkpoints_manifest.csv`） |
| K11-A-FixedLR-TD3 | 2026-12-25 15:41:02 | 2026-12-25 18:38:48 | 2.951 | 0 | 5000 | stage_5000.pt + last.pt（SHA 见 `td3/checkpoints_manifest.csv`） |
| K11-A-FixedLR-SAC | 2026-12-25 15:44:04 | 2026-12-25 19:08:29 | 3.393 | 0 | 5000 | stage_5000.pt + last.pt（SHA 见 `sac/checkpoints_manifest.csv`） |

注：训练耗时由各算法 history 的 cumulative_training_time_sec 首末差估算，不含排队等待与评测（无评测）；实际进程墙钟时间见 ops 日志。

## 4. 量化指标对比（原始 K11-A 5000 vs K11-A-FixedLR 5000）

统计区间：`1-500`、`1501-2000`、`3501-4000`、`4501-5000`、`last1000(4001-5000)`、`all_1-5000`。所有区间均值直接由对应 Episode 原始记录计算，非对 M100 再平均；成功任务时延仅使用成功 Episode 的 `avg_single_step_latency_ms`，失败/零服务不纳入、不填 0。

### K11-A-FixedLR-DDPG 窗口指标

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.54846 | 46.80% | 176.871 | 7791.72 |
| Original K11-A | 1501-2000 | 500 | 0.61159 | 50.20% | 147.375 | 6736.19 |
| Original K11-A | 3501-4000 | 500 | 0.66190 | 52.00% | 131.005 | 5600.94 |
| Original K11-A | 4501-5000 | 500 | 0.69293 | 51.80% | 113.211 | 5385.61 |
| Original K11-A | last1000 | 1000 | 0.68197 | 48.20% | 117.697 | 5230.21 |
| Original K11-A | all_1-5000 | 5000 | 0.62600 | 49.78% | 142.696 | 6345.29 |
| K11A-FixedLR | 1-500 | 500 | 0.54879 | 49.00% | 175.785 | 7693.99 |
| K11A-FixedLR | 1501-2000 | 500 | 0.60275 | 50.40% | 152.814 | 7094.46 |
| K11A-FixedLR | 3501-4000 | 500 | 0.65241 | 53.20% | 136.835 | 5940.56 |
| K11A-FixedLR | 4501-5000 | 500 | 0.67623 | 56.20% | 125.931 | 5574.83 |
| K11A-FixedLR | last1000 | 1000 | 0.66394 | 52.50% | 129.749 | 5509.31 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.61501 | 51.48% | 149.034 | 6643.08 |

### K11-A-FixedLR-TD3 窗口指标

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.54999 | 47.80% | 175.343 | 7497.14 |
| Original K11-A | 1501-2000 | 500 | 0.59712 | 44.60% | 151.811 | 6222.85 |
| Original K11-A | 3501-4000 | 500 | 0.65244 | 36.40% | 125.729 | 4137.71 |
| Original K11-A | 4501-5000 | 500 | 0.67386 | 38.60% | 116.499 | 3793.73 |
| Original K11-A | last1000 | 1000 | 0.66929 | 37.90% | 117.915 | 3761.47 |
| Original K11-A | all_1-5000 | 5000 | 0.61754 | 42.86% | 144.863 | 5571.41 |
| K11A-FixedLR | 1-500 | 500 | 0.54737 | 45.60% | 174.911 | 7509.99 |
| K11A-FixedLR | 1501-2000 | 500 | 0.60956 | 47.80% | 146.763 | 6193.64 |
| K11A-FixedLR | 3501-4000 | 500 | 0.66298 | 38.00% | 118.605 | 4351.13 |
| K11A-FixedLR | 4501-5000 | 500 | 0.68236 | 40.60% | 113.081 | 4067.85 |
| K11A-FixedLR | last1000 | 1000 | 0.67783 | 39.40% | 114.350 | 3924.64 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.62460 | 44.28% | 141.328 | 5675.83 |

### K11-A-FixedLR-SAC 窗口指标

| 条件 | 窗口 | n | 平均奖励 | SR | 成功任务平均单步时延(ms) | 成功任务平均累积时延(ms) |
|---|---|---|---|---|---|---|
| Original K11-A | 1-500 | 500 | 0.59039 | 39.80% | 156.183 | 5959.18 |
| Original K11-A | 1501-2000 | 500 | 0.68303 | 43.20% | 111.336 | 4427.41 |
| Original K11-A | 3501-4000 | 500 | 0.70011 | 40.40% | 106.686 | 4022.30 |
| Original K11-A | 4501-5000 | 500 | 0.70302 | 43.20% | 104.220 | 4006.05 |
| Original K11-A | last1000 | 1000 | 0.69954 | 41.60% | 106.577 | 4008.57 |
| Original K11-A | all_1-5000 | 5000 | 0.67541 | 41.56% | 115.742 | 4375.00 |
| K11A-FixedLR | 1-500 | 500 | 0.58435 | 36.20% | 155.100 | 6572.17 |
| K11A-FixedLR | 1501-2000 | 500 | 0.67275 | 39.40% | 112.233 | 4406.45 |
| K11A-FixedLR | 3501-4000 | 500 | 0.68533 | 42.20% | 109.767 | 4440.16 |
| K11A-FixedLR | 4501-5000 | 500 | 0.69013 | 45.80% | 109.091 | 4555.99 |
| K11A-FixedLR | last1000 | 1000 | 0.68908 | 44.00% | 109.951 | 4445.14 |
| K11A-FixedLR | all_1-5000 | 5000 | 0.66642 | 42.50% | 118.992 | 4828.80 |

### 改进幅度、后期波动与动作集中度汇总

| 算法 | 条件 | 奖励提升(首500→末500) | SR变化(pp) | 成功时延降低(ms) | 后期奖励M100 std | 后期SR M100 std(%) | 后期时延M100 std(ms) | 后期奖励M100斜率(/ep) | 动作归一化熵(末1000) | 最大单节点份额(末1000) |
|---|---|---|---|---|---|---|---|---|---|---|
| DDPG | Original | 0.14447 | 5.00 | 63.660 | 0.01375 | 6.0655 | 6.070 | 0.0000241 | 0.4156 | 0.6140 |
| DDPG | Fixed | 0.12744 | 7.20 | 49.855 | 0.01340 | 6.1967 | 6.260 | 0.0000336 | 0.4019 | 0.6244 |
| TD3 | Original | 0.12387 | -9.20 | 58.844 | 0.00785 | 4.2976 | 4.858 | 0.0000147 | 0.3147 | 0.6922 |
| TD3 | Fixed | 0.13499 | -5.00 | 61.830 | 0.00788 | 4.3145 | 5.574 | 0.0000112 | 0.3083 | 0.7059 |
| SAC | Original | 0.11263 | 3.40 | 51.963 | 0.00591 | 3.4423 | 3.809 | 0.0000045 | 0.4493 | 0.5574 |
| SAC | Fixed | 0.10578 | 9.60 | 46.009 | 0.00739 | 5.5897 | 3.173 | -0.0000060 | 0.4596 | 0.5561 |

说明：后期 M100 标准差/斜率基于 Episode 4001–5000 的 M100 序列（std 使用 ddof=1；斜率为 OLS 每 Episode 斜率）。动作集中度由每 Episode 的 `model_selection` 10 节点选择计数归一化计算（原始与 Fixed 日志均有该字段）。

## 5. 分算法重点分析

- **K11-A-FixedLR-DDPG**：
  1) 收敛水平：最后500 Episode平均奖励 Original=0.69293 → Fixed=0.67623；奖励提升幅度(first500→last500) Original=0.14447 → Fixed=0.12744。
  2) 稳定性：后期(last1000) M100奖励标准差 Original=0.01375 vs Fixed=0.01340；后期M100奖励趋势斜率 Original=0.0000241 vs Fixed=0.0000336；后期M100 SR标准差 Original=6.0655 vs Fixed=6.1967。
  3) SR：最后500 Episode SR Original=51.80% → Fixed=56.20%；SR变化幅度(first500→last500) Original=5.00pp → Fixed=7.20pp。
  4) 成功任务时延：最后500 Episode成功任务平均单步时延 Original=113.211ms → Fixed=125.931ms；时延降低幅度(first500→last500) Original=63.660ms → Fixed=49.855ms；成功任务平均累积时延 Original=5385.61ms → Fixed=5574.83ms。
  5) 是否存在牺牲SR换时延：FixedLR 相对 Original 的 SR 差=4.40pp、时延差=12.720ms，需结合具体权衡解读。
  6) 动作集中/坍塌：归一化动作熵 last1000：Original=0.4156 / Fixed=0.4019；最大单节点份额：Original=0.6140 / Fixed=0.6244；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=29.20% / Fixed=26.80%。

- **K11-A-FixedLR-TD3**：
  1) 收敛水平：最后500 Episode平均奖励 Original=0.67386 → Fixed=0.68236；奖励提升幅度(first500→last500) Original=0.12387 → Fixed=0.13499。
  2) 稳定性：后期(last1000) M100奖励标准差 Original=0.00785 vs Fixed=0.00788；后期M100奖励趋势斜率 Original=0.0000147 vs Fixed=0.0000112；后期M100 SR标准差 Original=4.2976 vs Fixed=4.3145。
  3) SR：最后500 Episode SR Original=38.60% → Fixed=40.60%；SR变化幅度(first500→last500) Original=-9.20pp → Fixed=-5.00pp。
  4) 成功任务时延：最后500 Episode成功任务平均单步时延 Original=116.499ms → Fixed=113.081ms；时延降低幅度(first500→last500) Original=58.844ms → Fixed=61.830ms；成功任务平均累积时延 Original=3793.73ms → Fixed=4067.85ms。
  5) 是否存在牺牲SR换时延：FixedLR 相对 Original 在维持/提高 SR 的同时降低成功任务时延，未出现明显 SR-时延牺牲。
  6) 动作集中/坍塌：归一化动作熵 last1000：Original=0.3147 / Fixed=0.3083；最大单节点份额：Original=0.6922 / Fixed=0.7059；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=40.80% / Fixed=44.60%。

- **K11-A-FixedLR-SAC**：
  1) 收敛水平：最后500 Episode平均奖励 Original=0.70302 → Fixed=0.69013；奖励提升幅度(first500→last500) Original=0.11263 → Fixed=0.10578。
  2) 稳定性：后期(last1000) M100奖励标准差 Original=0.00591 vs Fixed=0.00739；后期M100奖励趋势斜率 Original=0.0000045 vs Fixed=-0.0000060；后期M100 SR标准差 Original=3.4423 vs Fixed=5.5897。
  3) SR：最后500 Episode SR Original=43.20% → Fixed=45.80%；SR变化幅度(first500→last500) Original=3.40pp → Fixed=9.60pp。
  4) 成功任务时延：最后500 Episode成功任务平均单步时延 Original=104.220ms → Fixed=109.091ms；时延降低幅度(first500→last500) Original=51.963ms → Fixed=46.009ms；成功任务平均累积时延 Original=4006.05ms → Fixed=4555.99ms。
  5) 是否存在牺牲SR换时延：FixedLR 相对 Original 的 SR 差=2.60pp、时延差=4.871ms，需结合具体权衡解读。
  6) 动作集中/坍塌：归一化动作熵 last1000：Original=0.4493 / Fixed=0.4596；最大单节点份额：Original=0.5574 / Fixed=0.5561；坍塌Episode比例(max_share>=0.8或norm熵<=0.3)：Original=22.80% / Fixed=22.10%。

## 6. 综合问题回答（对应指令重点分析）

| 算法 | Δ末500奖励(Fixed-Orig) | Δ奖励提升 | ΔSR(pp) | Δ成功时延(ms) | Δ后期奖励std | Δ后期SR std | Δ后期时延std | Δ动作熵 | Δ最大份额 |
|---|---|---|---|---|---|---|---|---|---|
| DDPG | -0.01670 | -0.01703 | 4.40 | 12.720 | -0.00035 | 0.1312 | 0.190 | -0.0137 | 0.0104 |
| TD3 | 0.00850 | 0.01112 | 2.00 | -3.417 | 0.00003 | 0.0169 | 0.716 | -0.0064 | 0.0137 |
| SAC | -0.01289 | -0.00685 | 2.60 | 4.871 | 0.00148 | 2.1474 | -0.636 | 0.0103 | -0.0013 |

1. **固定1e-4是否提高奖励最终收敛水平？** 以最后500 Episode原始平均奖励比较（Fixed−Original）：DDPG: -0.01670；TD3: 0.00850；SAC: -0.01289。数值上末500奖励差最大的为 **TD3**（0.00850）；是否真正改善还需结合单 seed 限制与后文限制，不宣称统计显著。
2. **是否改善奖励收敛稳定性？** 后期 M100 奖励标准差变化（Fixed−Original）：DDPG: -0.00035；TD3: 0.00003；SAC: 0.00148（负值表示 Fixed 更小/更稳）；标准差降低最多为 **DDPG**。同时请见各算法后期趋势斜率与 M100 曲线。
3. **是否改善 SR？** 最后500 Episode SR 差（Fixed−Original，pp）：DDPG: 4.40pp；TD3: 2.00pp；SAC: 2.60pp。数值上 SR 差最大的为 **DDPG**（4.40pp）；不将单次训练差异表述为显著结论。
4. **是否保持成功任务单步时延下降能力？** 首500→末500 成功任务平均单步时延降低幅度（正值为降低）：DDPG: Original=63.660ms, Fixed=49.855ms；TD3: Original=58.844ms, Fixed=61.830ms；SAC: Original=51.963ms, Fixed=46.009ms。
5. **是否存在牺牲 SR 换较低时延？** 按每个算法分别查看末500 Episode 的 ΔSR 与 Δ成功时延及步骤 5 的分算法结论；未做统计显著性检验，只有单 seed 描述性证据。
6. **是否缓解动作集中和策略坍塌？** 后期动作归一化熵与最大单节点份额变化见上表；正 Δ动作熵/负 Δ最大份额对应更分散。各算法重点观察是否长期集中、是否突然坍塌、后期是否恢复及是否发生策略切换（见 Figure 4 热力图与动作集中度 CSV）。
7. **DDPG、TD3、SAC 中哪个算法受益最大？** 需同时看奖励、SR、时延与稳定性；按末500平均奖励差数值排序：TD3(0.00850) > SAC(-0.01289) > DDPG(-0.01670)；按 SR 差排序：DDPG(4.40pp) > SAC(2.60pp) > TD3(2.00pp)。此为单 seed 数值排序，不作显著性宣称。
8. **哪个算法仍存在明显退化？** 按各算法分别判断：**DDPG** FixedLR 末500奖励 −0.01670、成功任务单步时延 +12.72ms、末500 SR +4.40pp，奖励与时延退化、呈现以时延换 SR 的权衡；**SAC** FixedLR 末500奖励 −0.01289、成功时延 +4.87ms、后期 M100 奖励标准差 +0.00148、SR +2.60pp，奖励/时延/后期稳定性均未改善（SR 有所提高）；**TD3** 末500奖励 +0.00850、SR +2.00pp、成功时延 −3.42ms 是三者中唯一奖励与单步时延同时改善者，但动作坍塌 Episode 比例 40.8%→44.6%、后期时延 M100 标准差 +0.716ms 仍有退化，不能称为全面获益。
9. **是否值得后续开展固定学习率下的闭环测试？** 基于单 seed 训练结果，三算法没有呈现一致的全面改善（DDPG/SAC 为 SR-时延/奖励权衡，TD3 在奖励/SR/单步时延上相对最有利但动作集中与后期时延波动变差），因此**不建议在本轮直接把 FixedLR 视为已证实的改进配置**。若后续仍希望验证，建议仅将 **TD3 FixedLR** 作为优先候选并先补多 seed 训练确认，再决定是否申请闭环测试；DDPG/SAC FixedLR 暂不建议优先进入闭环。本次未执行任何闭环测试，不能宣称闭环收益。

## 7. 图表与数据文件

- Figure 1 (`plots/fig1_original_vs_fixedlr_2x3_training_curves.*`)：2×3 Original K11-A vs K11-A-FixedLR（行=原始/固定；列=Reward M100、SR M100%、成功任务单步时延 M100 ms），同算法同色，行间同列共享 y 轴。
- Figure 2 (`plots/fig2_per_algorithm_original_vs_fixedlr_3x3.*`)：3×3 分算法对比（行=DDPG/TD3/SAC；列=Reward/SR/Latency M100；Original 虚线 vs Fixed 实线）。
- Figure 3 (`plots/fig3_reward_convergence_zoom.*`)：1×3 奖励收敛放大图（DDPG/TD3/SAC），三张子图共享放大 y 轴范围（episodes 500–5000 统一定界）。
- Figure 4 (`plots/fig4_mec_action_heatmap.*`)：MEC 动作选择热力图（2×3：行=Original/Fixed，列=DDPG/TD3/SAC；x=100-episode bin，y=10 个 MEC 节点，颜色=bin 内平均动作份额）；数据来自训练日志 `model_selection`（每 Episode 10 节点选择计数），不重新训练、不闭环测试、不补造数据。
- 所有图均输出 PNG(320 dpi)+PDF+源 CSV（`plots/source/`）+可复现脚本 `scripts/fixedlr_plot.py`；数据 CSV：`data/window_metrics.csv`、`data/window_improvements.csv`、`data/m100_curves_long.csv`、`data/action_concentration.csv`、`data/action_distribution_by_bin.csv`、`data/lr_consistency_summary.csv`；各算法快照：`ddpg/`、`td3/`、`sac/`（压缩 history、effective_config、窗口指标、checkpoint manifest，无大权重二进制）。

## 8. 限制与结论边界

- 仅单随机种子 seed=42，每个算法一次训练；所有对比为描述性训练曲线/窗口指标差异，未进行多 seed 方差或统计显著性检验，不能将单次差异直接表述为统计显著结论。
- 未开展任何闭环验证（Dev-300/C1/Val-Seen/Val-Unseen/Test）；训练阶段奖励/SR/时延为训练轨迹口径，可能与闭环测试不同；不得将训练结果直接等同于部署收益。
- 原始 K11-A 对照严格取原始 5000 Episode 历史（DDPG `k11/K11-A/D_ddpg`；TD3/SAC `k11a_ext/K11-A/D_td3,D_sac`），均与 FixedLR 使用相同的 159 维状态、K10-A 奖励、任务采样与超参。
- 所有 FixedLR 正式训练 Actor/Critic 学习率经逐 Episode 日志与最终审计确认恒为 1e-4，SAC alpha 优化器保持 3e-4；无任何 LR 衰减/调度。
- 未修改、未终止、未重启 PPO 改进实验或其他用户任务；GPU 调度仅在空闲显存 >=10000 MiB 时启动本实验任务。

## 9. 结论与交付

- 三种算法均已完成 5000 Episode 独立训练，训练日志、effective_config、checkpoint、对比分析、4 张图、最终报告与完成清单已生成并通过 GitHub 分阶段提交与远程验证。
- 核心训练结论（单 seed，描述性）：固定 1e-4 对三个算法的效果并不一致。TD3 相对最有利（末500奖励 +0.00850、SR +2.00pp、成功单步时延 −3.42ms），但动作坍塌比例/后期时延波动略有变差；DDPG 表现为 SR +4.40pp 但奖励 −0.01670、成功时延 +12.72ms；SAC 表现为 SR +2.60pp 但奖励 −0.01289、成功时延 +4.87ms、后期奖励波动增大。固定学习率未显示一致的稳定性或动作坍塌改善，是否改变训练效率/最终收敛取决于算法。
- 详细最终汇报（12 项）、验收清单与完成清单见 `K11A_FIXED_LR_COMPLETION_MANIFEST.json`、`final_status/FINAL_STATUS.md`、`final_status/acceptance_checklist.json`。
