# K12-B 五算法 DRL 训练报告（5 × 5000 Episode）

- 生成时间：2026-12-21 01:17:52；实验：Stage17D-P9-K12-B；变体：5维专家动作 + 选定专家内确定性最低时延可行 MEC 选择
- 五算法：DQN / DDPG / TD3 / SAC / PPO；各 5000 Episode（共 25,000）；seed=42；Episode 0 随机初始化；未加载 K10/K11/K11-A/K12-A 权重
- 状态：159维 K12-A 统一时延状态（布局不变，单快照）；预测器分支 legacy state129 与 K12-A 精确一致；q_SR 末5维不变
- 奖励：K10-A 未修改（α=0.1, β=0.9, D_ref=400ms, λ_hist=0, γ=1.0；零服务=0；终态补偿=0.9+0.1S）
- 动作：expert id 0..4；mask=专家有可行MEC；执行MEC=选定专家内 argmin(精确 d_coll_ms, 低节点编号)；全不可行继承 K12-A/K10 规则
- 超参数：同算法配置与 K12-A 一致；动作维度 5 及 SAC 动态目标熵（现有 sac_update_p9 的 η·log(K_feasible)）为必要适配；无其他机制变更
- 统计修正（仅 K12-B）：first500=rows[:500]、last500=rows[-500:]、last1000=rows[-1000:]；M100 使用最后≤100 **Episode** 窗口 W_e=[max(1,e-99),e]；Latency_M100=sum(S_i*L_i)/sum(S_i)（L_i=D_i/T_i；无成功则该窗口为空）

## 最终区间总览（修正窗口）

| 算法 | Episodes | first500 Reward/SR | last500 Reward/SR | last1000 Reward/SR | last500 成功单步/累计时延(ms) | last1000 M100 Reward std |
|---|---|---|---|---|---|---|
| DQN | 5000 | 0.6307/47.400% | 0.7037/54.200% | 0.6952/51.200% | 107.47/5087.8 | 0.01095 |
| DDPG | 5000 | 0.6346/48.000% | 0.7029/53.800% | 0.6976/51.400% | 108.55/5245.2 | 0.00870 |
| TD3 | 5000 | 0.6307/44.600% | 0.7111/38.600% | 0.7058/37.300% | 97.71/3471.5 | 0.00841 |
| SAC | 5000 | 0.6250/37.200% | 0.6332/41.400% | 0.6287/38.800% | 133.69/5510.9 | 0.00929 |
| PPO | 5000 | 0.6343/49.600% | 0.6980/50.000% | 0.6892/46.000% | 110.28/5127.3 | 0.00981 |

## 学习与稳定性摘要

- **DQN**：last500 Reward=0.7037（较 first500 0.0730），SR=54.20%，成功单步时延=107.47 ms；last1000 M100 Reward std=0.01095；last100 Top1 expert=25.873%，N_eff=4.93，H_norm=0.991，used_experts=5/5。
- **DDPG**：last500 Reward=0.7029（较 first500 0.0683），SR=53.80%，成功单步时延=108.55 ms；last1000 M100 Reward std=0.00870；last100 Top1 expert=32.660%，N_eff=3.92，H_norm=0.849，used_experts=5/5。
- **TD3**：last500 Reward=0.7111（较 first500 0.0804），SR=38.60%，成功单步时延=97.71 ms；last1000 M100 Reward std=0.00841；last100 Top1 expert=24.419%，N_eff=4.93，H_norm=0.992，used_experts=5/5。
- **SAC**：last500 Reward=0.6332（较 first500 0.0082），SR=41.40%，成功单步时延=133.69 ms；last1000 M100 Reward std=0.00929；last100 Top1 expert=100.000%，N_eff=1.00，H_norm=-0.000，used_experts=1/5。
- **PPO**：last500 Reward=0.6980（较 first500 0.0637），SR=50.00%，成功单步时延=110.28 ms；last1000 M100 Reward std=0.00981；last100 Top1 expert=35.086%，N_eff=4.05，H_norm=0.869，used_experts=5/5。

## 动作集中度与机制正确性（训练最后 100 Episode，逐步断言）

| 算法 | Top1 expert | Top2 expert | H | H_norm | N_eff | HHI | used_experts | 同专家最低选择率 | regret mean(ms) | mismatch | infeasible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 25.8733% | 47.1224% | 1.5952 | 0.9911 | 4.929 | 0.2059 | 5/5 | 100.0000% | 0.000000 | 0 | 0 |
| DDPG | 32.6596% | 61.7952% | 1.3661 | 0.8488 | 3.920 | 0.2725 | 5/5 | 100.0000% | 0.000000 | 0 | 0 |
| TD3 | 24.4190% | 45.8451% | 1.5962 | 0.9918 | 4.934 | 0.2052 | 5/5 | 100.0000% | 0.000000 | 0 | 0 |
| SAC | 100.0000% | 100.0000% | -0.0000 | -0.0000 | 1.000 | 1.0000 | 1/5 | 100.0000% | 0.000000 | 0 | 0 |
| PPO | 35.0860% | 64.8593% | 1.3984 | 0.8688 | 4.049 | 0.2736 | 5/5 | 100.0000% | 0.000000 | 0 | 0 |

## 区分度与稳定性（last1000 平均 Reward）

- 五算法 last1000 平均 Reward：{"dqn": 0.695217, "ddpg": 0.697619, "td3": 0.705778, "sac": 0.628716, "ppo": 0.689247}
- 跨算法极差（max-min）=0.077062；平均两两绝对差=0.032499
- 算法内 last1000 M100 Reward std 均值=0.009432（最大 0.010953）
- 仅由训练曲线可观测到 SAC 在最后 100 Episode 集中于单一专家（Top1=100%，N_eff=1）；最终学习效果与 collapse 的闭环影响以 Val-Seen 诊断为准。

## 日志与可复现文件

- 每算法完整 5000 行逐 Episode CSV：`data/per_episode_{dqn,ddpg,td3,sac,ppo}.csv`（字段含 reward/SR/时延/reason/expert_action_counts/executed_mec_counts/entropy/regret/exploration/losses/GPU/checkpoint）。
- M100 曲线源数据：`data/k12b_training_m100_curves.csv`；训练统计：`K12B_TRAINING_STATS.csv` / `data/k12b_training_stats.json`。
- 图：`plots/fig1_k12b_training_m100_curves.(png|pdf)`、`plots/fig1b_k12b_training_reward_zoom.(png|pdf)`；源数据 `plots/data/fig1_k12b_training_m100_curves_source.csv`、`plots/data/fig1b_k12b_training_reward_zoom_source.csv`。
- 服务器大文件（history.jsonl、checkpoint、训练日志）路径与 SHA256：`manifests/K12B_CHECKPOINT_MANIFEST.json` 与 `manifests/K12B_{ALGO}_TRAINING_MANIFEST.json`。
- 分算法训练报告：`K12B_DQN_TRAINING_REPORT.md`、`K12B_DDPG_TRAINING_REPORT.md`、`K12B_TD3_TRAINING_REPORT.md`、`K12B_SAC_TRAINING_REPORT.md`、`K12B_PPO_TRAINING_REPORT.md`。
