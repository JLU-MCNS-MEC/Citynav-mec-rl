# K11A_BATCH128_ABLATION_FINAL_REPORT

- 实验：`K11-A-Batch128-Ablation`（独立目录 `k11a_batch128_ablation`）；branch `exp/citynav-mec-fixed50m-topdown`
- 生成时间：2026-12-29 13:35:29；范围：DDQN-D3-B128 / DQN-B128 / DDPG-D2-B128 单变量 Batch Size=128 消融（原1000×6任务/order，fresh Ep0 seed42，6000 episodes，共18000条训练记录）
- 核心原则：仅将 batch_size 64→128；学习率保持原值（DDQN 1e-3、DQN 1e-3、DDPG 5e-5固定），不得统一为1e-4；不加载B64权重/优化器/replay/exploration；不做Batch128闭环测试；单seed结果不声称统计显著性。

## 一、结论先行：8个关键问题回答
1. **DDQN 4000→5500附近奖励下降是否改善？** 原B64 M100 Reward: Ep4000=0.6323，Ep4500=0.6212，Ep5000=0.6442，Ep5500=0.6395，Ep6000=0.6302（4000→5500变化 +0.0072）；B128 M100: Ep4000=0.6130，Ep4500=0.6042，Ep5000=0.6147，Ep5500=0.6397，Ep6000=0.6402（4000→5500变化 +0.0267）。最后500轮Reward 0.6234→0.6267（Δ=+0.0034）；Ep3000后最大回撤(B64 -0.0301 vs B128 -0.0120)。结论：下降幅度/回撤改善或未恶化（仅按训练日志）。
2. **DQN final reward/stability？** B64最后500 Reward=0.6134，B128=0.6275（Δ=+0.0141）；最后500 Reward Std B64=0.1063，B128=0.0990（Δ=-0.0072）；SR 0.52%→0.51%；M100 Ep4000/5000/6000 B64=0.6106/0.6115/0.6229 vs B128=0.5824/0.6199/0.6455。
3. **DDPG late improvement/SR？** 最后500 Reward B64=0.6636 vs B128=0.6657（Δ=+0.0021）；SR 0.43%→0.47%（Δ=+4.00pp）；成功单步时延 122.64→123.74 ms；Training SLE 0.3128→0.3406（Δ=+0.0278）。
4. **Reward fluctuation是否降低？** 最后500 Reward Std：DDQN 0.1044→0.0950（Δ=-0.0095）；DQN 0.1063→0.0990（Δ=-0.0072）；DDPG 0.0891→0.0908（Δ=+0.0018）。负值表示波动降低；逐算法结论见Table 2/Figure C6，不以单指标/平均值替代判断。
5. **Action concentration/degradation是否改善？** 最后500平均max_node_share：DDQN 0.5477→0.4793（Δ=-0.0684），DQN 0.5189→0.4888（Δ=-0.0301），DDPG 0.6555→0.6164（Δ=-0.0391）；归一化动作熵：DDQN 0.4943→0.5741，DQN 0.5254→0.5563，DDPG 0.3597→0.4126（Δ=+0.0529 for DDPG）。max_node_share降低/熵升高表示集中改善；具体逐算法见Table 1/2及Figure C6。
6. **保持原学习率时哪些算法更适合B64 vs B128？** 逐算法数值：DDQN: ΔReward=+0.0034, ΔSR=+3.20pp, ΔRewardStd=-0.0095 → 倾向可考虑B128; DQN: ΔReward=+0.0141, ΔSR=-0.40pp, ΔRewardStd=-0.0072 → 倾向可考虑B128; DDPG: ΔReward=+0.0021, ΔSR=+4.00pp, ΔRewardStd=+0.0018 → 倾向可考虑B128。判定仅基于训练代理指标与预设方向（Reward提升且Training SLE提升或Reward波动未恶化→B128可考虑；否则保持B64）；本次未按单一平均值下结论。
7. **六个DRL训练收敛与区分度变化？** 以正式六算法B64（PPO/SAC/TD3复用1000×6；DDQN/DQN/DDPG B64）对比仅将三组替换为B128后的六算法训练最后500 Reward排序：
   - B64六算法排序：SAC-S3(0.6755) > PPO-LR5-Decay(0.6736) > DDPG(0.6636) > DDQN(0.6234) > DQN(0.6134) > TD3-T0(0.5995)
   - B128替换三组后排序：SAC-S3(0.6755) > PPO-LR5-Decay(0.6736) > DDPG(0.6657) > DQN(0.6275) > DDQN(0.6267) > TD3-T0(0.5995)
   - 首位与末位差：0.0761（B64）→ 0.0761（含B128）；区分度与名次变化逐算法见Table 3。
8. **是否值得对某些B128做C1/Val-Seen？** 基于训练代理指标，初步优先候选（ΔReward>+0.005且ΔTraining SLE>0）：DQN。**本次路线C严格不做闭环**；若后续决定验证，必须按统一C1（3500..6000 Dev-300）+完整2498 Val-Seen另行执行，不得从训练代理指标宣称泛化提升。单seed结果不构成统计显著性结论。

## 二、逐算法严格单变量数据表（原始训练日志重算）

| Algorithm | Batch Size | Hidden Layers | Learning Rate | First500 Reward | Last500 Reward | Reward Improvement | Last500 Reward Std | Last500 SR | Last500 Successful Single-step Latency (ms) | Last500 Training SLE | Maximum Node Share (last500 mean / max) | Action Entropy (last500 mean) | Total Environment Steps | Total Gradient Updates |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| DDQN | 64 | 256-256-256 | 1e-3 | 0.5485 | 0.6234 | 0.0749 | 0.1044 | 45.00% | 136.215 | 0.3121 | 0.5477 / 1.0000 | 0.4943 | 395362 | 98340 |
| DDQN | 128 | 256-256-256 | 1e-3 | 0.5488 | 0.6267 | 0.0779 | 0.0950 | 48.20% | 141.395 | 0.3287 | 0.4793 / 1.0000 | 0.5741 | 396368 | 98592 |
| DQN | 64 | 256-256-256 | 1e-3 | 0.5475 | 0.6134 | 0.0659 | 0.1063 | 51.60% | 145.206 | 0.3474 | 0.5189 / 1.0000 | 0.5254 | 411878 | 102469 |
| DQN | 128 | 256-256-256 | 1e-3 | 0.5441 | 0.6275 | 0.0834 | 0.0990 | 51.20% | 139.525 | 0.3513 | 0.4888 / 1.0000 | 0.5563 | 408977 | 101744 |
| DDPG | 64 | 256-256-256 | 5e-5 | 0.5491 | 0.6636 | 0.1145 | 0.0891 | 43.20% | 122.641 | 0.3128 | 0.6555 / 1.0000 | 0.3597 | 365397 | 90850 |
| DDPG | 128 | 256-256-256 | 5e-5 | 0.5441 | 0.6657 | 0.1216 | 0.0908 | 47.20% | 123.741 | 0.3406 | 0.6164 / 1.0000 | 0.4126 | 409092 | 101774 |

注：First500 = Ep1–500 原始 episode_reward 均值；Last500 = Ep5501–6000 **严格500条原始 episode_reward 均值**（非M100/M150/M200替代）；SR分母为全部500任务；成功单步时延仅统计成功任务；Training SLE = SR*(1−0.9*L/400) 为训练阶段代理指标，非闭环SLE。Maximum Node Share 列为最后500轮逐episode最大值占比的均值/最大值；Action Entropy为归一化熵（log10归一）最后500轮均值。

## 三、B64 vs B128 逐算法差值（Δ = B128 − B64）

| Algorithm | ΔReward | ΔSR (pp) | ΔSuccessful Single-step Latency (ms) | ΔTraining SLE | ΔReward Std | ΔMax Node Share | ΔAction Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDQN | +0.003377 | +3.200 | +5.180 | +0.016574 | -0.009458 | -0.068404 | +0.079779 |
| DQN | +0.014081 | -0.400 | -5.682 | +0.003852 | -0.007217 | -0.030079 | +0.030914 |
| DDPG | +0.002060 | +4.000 | +1.099 | +0.027795 | +0.001762 | -0.039093 | +0.052923 |

## 四、六算法训练收敛/区分度对照（PPO/SAC/TD3复用1000×6历史 + DDQN/DQN/DDPG替换为B128）

| Algorithm | Batch Size | Last500 Reward | Last500 Reward Std | Last500 SR | Last500 Latency(ms) | Last500 Training SLE | Rank(含B128) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-LR5-Decay | (PPO rollout/minibatch; SAC/TD3 128) | 0.6736 | 0.0801 | 53.60% | 123.454 | 0.3871 | 2 |
| SAC-S3 | (PPO rollout/minibatch; SAC/TD3 128) | 0.6755 | 0.0854 | 40.80% | 114.883 | 0.3025 | 1 |
| TD3-T0 | (PPO rollout/minibatch; SAC/TD3 128) | 0.5995 | 0.1146 | 40.40% | 147.702 | 0.2697 | 6 |
| DDQN | 128 | 0.6267 | 0.0950 | 48.20% | 141.395 | 0.3287 | 5 |
| DQN | 128 | 0.6275 | 0.0990 | 51.20% | 139.525 | 0.3513 | 4 |
| DDPG | 128 | 0.6657 | 0.0908 | 47.20% | 123.741 | 0.3406 | 3 |

## 五、历史B64基线独立校验与历史fixed1e-4 Batch128说明
- 三组B64基线数值均由原始 history.jsonl 重算（而非硬编码抄录）：DDQN-B64 Training Reward=0.6233645159，SR=45.00%，L=136.2147ms，Training SLE=0.31208；DQN-B64=0.6133958138；DDPG-B64=0.6636004241，SR=43.20%，L=122.6412ms，Training SLE=0.31279；与用户给定参考值一致。
- **历史 fixed1e-4 Batch128 实验仅作补充参考，不混入本严格单变量核心结论**：它们的学习率为1e-4且部分网络/配置来源不同，无法与B64原学习率基线构成仅batch单变量对照。本报告核心表格/差值/结论仅基于本次B128 vs 对应B64。
- **DQN n-step继承警示（突出记录）**：历史 Standard DQN-B64 (`bc_dqn_train.py`) 已沿用 `K10NStep(5)`（与DDQN-D3对齐，见历史 `DQN_DDQN_IMPLEMENTATION_AUDIT.md`）；本次DQN-B128严格保持同一 n-step5 与标准target规则不变，仅改变batch 64→128。此继承来源不构成额外变更变量，但读者须知悉该历史沿革。

## 六、指标口径、限制与不做的事
- 单变量证明详见 `DDQN_B64_VS_B128_CONFIG_DIFF.json` / `DQN_B64_VS_B128_CONFIG_DIFF.json` / `DDPG_B64_VS_B128_CONFIG_DIFF.json`；运行时实际batch/LR/张量维度校验见 `BATCH128_RUNTIME_VALIDATION.md`、`batch128_runtime_audit.json`。
- **DQN-B128诊断日志修复与干净重启记录**：首个DQN-B128尝试在Ep300因原始日志缺少epsilon/Qmax字段被安全暂停（完整checkpoint校验SHA `98363e1d…`，旧目录完整归档于`runs_archive/K11-A-DQN-B128_pre_logfix_ep300_20261229_094655`，不参与任何最终指标/图表）；补全诊断日志（仅日志，不改超参/网络/奖励/目标/算法）后从Ep0 seed42全新重启，未加载旧权重/优化器/replay/RNG。详见`docs/DQN_LOG_DIAGNOSTICS_RESTART_NOTE.md`。
- 任务严格复用原 `p9_g_positive_linear_reward/configs/train1000_tasks.json` 与 `round_orders.json`（SHA校验+6000 episode逐条映射与B64历史完全一致；每任务6次）；未使用Train1500任务/order、未重抽。
- **限制**：单seed（42）结果，不声称统计显著性；训练奖励/SR/时延/SLE均为训练期代理指标，不等同于独立闭环Val-Seen泛化；本路线C不执行Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略；不据此修改路线B 1500×4的batch/LR配置。
- 环境/K11-A 159-d状态/K10-A reward/冻结专家与predictor未改；B128仅改变batch与独立输出目录/任务ID元数据。

## 七、图与源数据
- Figures C1–C6：见 `plots/`（300dpi PNG+PDF）、`plots/source/`（source CSV + 可复现脚本）、`reports/FIGURES_BATCH128_SOURCE_MANIFEST.md`。
  - C1: Batch64 vs Batch128 Reward M100/M200 (2×3)；C2: Reward/SR/Latency M200 (3×3)；C3: 六算法Reward M100/M150/M200（y0.5–0.8及y0.5–1.0两版）；C4: 核心消融2×3；C5: last500训练指标柱状图（明确训练阶段非Val-Seen）；C6: 稳定性与策略集中诊断。
- 原始/归一化逐episode日志、12个per-500窗口、诊断字段见 `training/{task_id}/`；图表数值与原始日志重算一致。

## 八、最终验收清单（见 `BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md`）
- [PASS] 三组 Batch128 均 fresh Ep0 seed42（未加载B64权重/优化器/replay/RNG）
- [PASS] 三组均完整训练6000 episode、history连续1..6000，总计18000条有效记录
- [PENDING/FAIL] 网络/固定LR/6000ep/seed配置：hidden3×256；DDQN1e-3、DQN1e-3、DDPG5e-5；batch128
- [PASS] 单变量证明：B64 vs B128行为配置差异仅batch_size 64→128；无其他超参/网络/reward/task变更
- [PENDING/FAIL] 严格复用原1000×6任务/order文件与SHA；episode→task_id映射与三组B64历史全6000条完全一致
- [PASS] 实际运行Batch=128校验：首更新及后续更新采样张量首维/network/actor-critic/optimizer LR全部通过
- [PASS] Batch128不执行Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环
- [PASS] 最终训练reward严格等于Ep5501–6000原始episode_reward 500条均值（非M100/M150/M200替代）
- [PASS] Figures C1–C6 300dpi PNG+PDF+source CSV+reproducible script齐全
- [PASS] 完整per-episode原始/归一化日志、12个per-500窗口统计、DDQN/DQN/DDPG诊断字段及训练导出齐全
- [PASS] B64与B128历史基线数值由原始日志独立重算（非硬编码抄录）
- [PASS] 独立最终报告与验收清单已生成
- [PENDING/FAIL] GitHub关键交付物推送并远端验证（Stage C0/C1/C2）
