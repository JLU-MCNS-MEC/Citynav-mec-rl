# DQN_COMPARATIVE_FINAL_REPORT — K10-A-DQN / K11-A-DQN 三算法与七算法对比最终报告

生成时间：2026-12-21 19:11:02（Asia/Shanghai）

## 一、结论摘要（先结论）

- **历史 DQN 真实实现**：普通 `QNet17` + Double 目标更新 = **DDQN**；本次直接复用其 Episode 1–6000 真实结果，不重新训练。
- **完成情况**：4 个新增任务（K10-A-DQN/K11-A-DQN 的 Standard DQN 与 Dueling DQN）均从 Episode 0 随机初始化训练至 6000 Episode，共新增 24,000 Episode；总墙钟时间约 **03:49:09**（启动 2026-12-21 15:07:02，最后完成 2026-12-21 18:56:11）。两组三算法数据完整（DDQN 复用 1–6000）。
- **控制变量**：所有算法继承各自 K10-A/K11-A 的159维状态、10动作、奖励 `0.1*S+0.9*(1-L/400)`、任务顺序、seed=42、schedule=4000、batch=128、warmup=2000、replay=50000、lr 1e-4→3e-5、epsilon 1.0→0.05、N-step=5、target_sync=200、update_every=4、gamma=1；仅改变目标更新方式与是否 Dueling 网络；未新增 Dueling DDQN、K13、闭环验证或其它实验组。
- **本实验不进行任何闭环评估**：全部结论为训练期统计；单 seed，不外推为闭环策略优劣。

## 二、历史 DQN 审计结论

- 代码与运行导入路径确认：`stage17c/nets17.py::QNet17` 为普通 `Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`（109,322参数，无 Value/Advantage 分支）；`updates_p9.py::dqn_target` 行25–30 用在线网络 `ag["q"](s2)` 选 `a_star`、目标网络 `ag["qt"](s2)` 评价，为 Double DQN；K10-A/K11-A/EXT7000 DQN 均调用该更新。
- 历史 DDQN 复用数据验证：K10-A/K11-A 前6000条 SHA256 分别为 `cdc65eec…`、`51626d1f…`，连续无重复缺失，前5000行与原日志逐字节一致；原始 7000 Episode 数据/检查点未修改。
- 本次新实现：Standard DQN = QNet17 + Standard 目标；Dueling DQN = `DuelingQNet17`（V+A-mean(A)）+ Standard 目标（禁止 Double）；单元测试 26/26 PASS；配置身份审计全部 PASS。

## 三、四种新增算法训练结果概览（Episode 1–6000）

| 实验组 | 算法 | 来源 | 5001–6000 Reward | SR | 成功单步时延ms | M100 Reward Std | J_SL | J_1 |
|---|---|---|---|---|---|---|---|---|
| K10-A-DQN | DQN | 新增训练 | 0.6814 | 54.40% | 119.03 | 0.0118 | 0.3821 | 0.3983 |
| K10-A-DQN | DDQN | 历史复用 | 0.6823 | 54.20% | 118.54 | 0.0095 | 0.3814 | 0.3974 |
| K10-A-DQN | Dueling DQN | 新增训练 | 0.6785 | 53.40% | 119.51 | 0.0112 | 0.3745 | 0.3904 |
| K11-A-DQN | DQN | 新增训练 | 0.6707 | 49.40% | 121.46 | 0.0122 | 0.3440 | 0.3590 |
| K11-A-DQN | DDQN | 历史复用 | 0.6810 | 54.50% | 118.68 | 0.0054 | 0.3833 | 0.3995 |
| K11-A-DQN | Dueling DQN | 新增训练 | 0.6834 | 53.90% | 117.16 | 0.0100 | 0.3811 | 0.3969 |

## 四、两种状态空间的三算法对比（固定窗口 5001–6000 及续训/提升）

### K10-A-DQN

| 算法 | Reward 5001–6000 | ΔReward vs4001–5000 | SR | ΔSR | 时延ms | Δ时延ms | ΔReward vs1–500 | 相对提升% | 后期Reward斜率/1000ep | 后期时延斜率ms/1000ep | J_SL | J_1 | 组内排名和 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.6814 | +0.0045 | 54.40% | +1.80pp | 119.03 | +0.73 | +0.1333 | +24.33% | -0.0096 | -0.79 | 0.3821 | 0.3983 | 4.0 |
| DDQN | 0.6823 | +0.0027 | 54.20% | +0.50pp | 118.54 | -1.29 | +0.1346 | +24.58% | -0.0100 | +7.53 | 0.3814 | 0.3974 | 1.0 |
| Dueling DQN | 0.6785 | +0.0103 | 53.40% | +2.50pp | 119.51 | -4.37 | +0.1352 | +24.89% | -0.0064 | +1.30 | 0.3745 | 0.3904 | 7.0 |

- 完整 5 个固定窗口的原始奖励均值/相对提升、原始与 M100 标准差、SR、单步/累计时延、后期斜率、动作集中度、Q/TD 统计见 `DQN_TRAINING_STATS.csv` 与 `DQN_ACTION_CONCENTRATION.csv`。

### K11-A-DQN

| 算法 | Reward 5001–6000 | ΔReward vs4001–5000 | SR | ΔSR | 时延ms | Δ时延ms | ΔReward vs1–500 | 相对提升% | 后期Reward斜率/1000ep | 后期时延斜率ms/1000ep | J_SL | J_1 | 组内排名和 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 0.6707 | -0.0009 | 49.40% | -2.50pp | 121.46 | +0.19 | +0.1232 | +22.51% | -0.0197 | +3.24 | 0.3440 | 0.3590 | 8.0 |
| DDQN | 0.6810 | +0.0078 | 54.50% | +3.60pp | 118.68 | -1.96 | +0.1357 | +24.88% | 0.0029 | +0.49 | 0.3833 | 0.3995 | 2.0 |
| Dueling DQN | 0.6834 | +0.0119 | 53.90% | +2.90pp | 117.16 | -2.49 | +0.1359 | +24.83% | -0.0041 | -5.71 | 0.3811 | 0.3969 | 2.0 |

- 完整 5 个固定窗口的原始奖励均值/相对提升、原始与 M100 标准差、SR、单步/累计时延、后期斜率、动作集中度、Q/TD 统计见 `DQN_TRAINING_STATS.csv` 与 `DQN_ACTION_CONCENTRATION.csv`。

## 五、七算法联合对比（Episode 1–6000；仅复用历史日志，无新增对照训练）

### K10-A-DQN（5001–6000 窗口）

| 算法 | Reward | SR | 成功单步时延ms | 成功累计时延ms | J_SL | J_1 | 来源 |
|---|---|---|---|---|---|---|---|
| DQN | 0.6814 | 54.40% | 119.03 | 5823.03 | 0.3821 | 0.3983 | 本次新增 |
| DDQN | 0.6823 | 54.20% | 118.54 | 5400.15 | 0.3814 | 0.3974 | 历史复用 |
| Dueling DQN | 0.6785 | 53.40% | 119.51 | 5447.33 | 0.3745 | 0.3904 | 本次新增 |
| DDPG | 0.6898 | 52.40% | 114.59 | 5371.39 | 0.3739 | 0.3889 | 历史复用 |
| TD3 | 0.6721 | 38.50% | 117.61 | 3830.55 | 0.2718 | 0.2831 | 历史复用 |
| SAC | 0.6963 | 39.80% | 104.26 | 3902.54 | 0.2943 | 0.3046 | 历史复用 |
| PPO | 0.6456 | 50.10% | 131.87 | 5990.84 | 0.3358 | 0.3523 | 历史复用 |

### K11-A-DQN（5001–6000 窗口）

| 算法 | Reward | SR | 成功单步时延ms | 成功累计时延ms | J_SL | J_1 | 来源 |
|---|---|---|---|---|---|---|---|
| DQN | 0.6707 | 49.40% | 121.46 | 5577.98 | 0.3440 | 0.3590 | 本次新增 |
| DDQN | 0.6810 | 54.50% | 118.68 | 5506.75 | 0.3833 | 0.3995 | 历史复用 |
| Dueling DQN | 0.6834 | 53.90% | 117.16 | 5473.06 | 0.3811 | 0.3969 | 本次新增 |
| DDPG | 0.6858 | 50.70% | 116.69 | 5343.14 | 0.3591 | 0.3739 | 历史复用 |
| TD3 | 0.6698 | 37.30% | 117.31 | 3750.15 | 0.2636 | 0.2746 | 历史复用 |
| SAC | 0.6995 | 41.00% | 106.50 | 3854.39 | 0.3008 | 0.3118 | 历史复用 |
| PPO | 0.6736 | 53.00% | 122.67 | 5682.83 | 0.3675 | 0.3837 | 历史复用 |

- 颜色约定：Standard DQN 蓝、DDQN 橙、Dueling DQN 绿；为保持七种算法清晰区分，DDPG 用青色、TD3 紫色、SAC 粉色、PPO 红色（原 SAC/DDPG 与新固定色冲突时优先保留新三算法固定色）。

## 六、动作集中度、Q值/TD误差与综合指标诊断

- J_SL = SR * (1 - L_success/400)，J_1 = SR * (1 - 0.9*L_success/400)，其中 L_success 为成功任务平均单步时延（ms），仅作辅助统计，不参与训练奖励。
- 动作统计来自训练行为策略（含探索），不是确定性闭环策略；可行条件选择率因历史不记录每步可行掩码而不可用。
- Q/TD诊断仅作训练期描述：Q值大小、TD误差与真实价值高估需区分；不能只因某算法Q值更低即断言高估已解决。

| 实验组 | 算法 | Q loss | mean_q | mean_target_q | TD误差 | Q action range | Value均值 | Adv标准差 | Adv极差 | Top1 MEC | Top4 MEC | 使用节点 | MEC归一化熵 | 集中度诊断 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K10-A-DQN | DQN | 0.0001 | 0.9488 | 0.9487 | 0.0090 | 0.0195 | N/A | N/A | N/A | 14.73% | 53.08% | 10/10 | 0.979 | diversified |
| K10-A-DQN | DDQN | 0.0001 | 0.9436 | 0.9436 | 0.0093 | 0.0193 | N/A | N/A | N/A | 15.75% | 54.25% | 10/10 | 0.979 | diversified |
| K10-A-DQN | Dueling DQN | 0.0001 | 0.9467 | 0.9466 | 0.0091 | 0.0178 | 0.9399 | 0.0089 | 0.0178 | 14.68% | 55.81% | 10/10 | 0.973 | diversified |
| K11-A-DQN | DQN | 0.0001 | 0.9528 | 0.9527 | 0.0089 | 0.0198 | N/A | N/A | N/A | 13.81% | 54.45% | 10/10 | 0.977 | diversified |
| K11-A-DQN | DDQN | 0.0001 | 0.9480 | 0.9482 | 0.0098 | 0.0206 | N/A | N/A | N/A | 16.75% | 53.18% | 10/10 | 0.973 | diversified |
| K11-A-DQN | Dueling DQN | 0.0001 | 0.9458 | 0.9459 | 0.0094 | 0.0187 | 0.9388 | 0.0109 | 0.0188 | 14.13% | 51.04% | 10/10 | 0.985 | diversified |

## 七、最终重点问题逐项回答（10问）

1. **原历史 DQN 具体属于哪种实现？**
   历史 DQN = 普通 QNet17 网络 + **Double DQN 目标更新 = DDQN**；无 Dueling 结构。详见 `DQN_IMPLEMENTATION_AUDIT.md`。
2. **Double 机制是否改善奖励收敛或训练稳定性？**
   对比历史 DDQN 与本次 Standard DQN（相同普通网络结构，仅目标更新不同）：
   K10-A-DQN: DQN 5001–6000 Reward=0.6814, Δ(5001–6000 vs4001–5000)=+0.0045, M100RewardStd=0.0118；DDQN 5001–6000 Reward=0.6823, Δ(5001–6000 vs4001–5000)=+0.0027, M100RewardStd=0.0095；Dueling DQN 5001–6000 Reward=0.6785, Δ(5001–6000 vs4001–5000)=+0.0103, M100RewardStd=0.0112
   K11-A-DQN: DQN 5001–6000 Reward=0.6707, Δ(5001–6000 vs4001–5000)=-0.0009, M100RewardStd=0.0122；DDQN 5001–6000 Reward=0.6810, Δ(5001–6000 vs4001–5000)=+0.0078, M100RewardStd=0.0054；Dueling DQN 5001–6000 Reward=0.6834, Δ(5001–6000 vs4001–5000)=+0.0119, M100RewardStd=0.0100
   逐项对比显示差异幅度有限且随状态空间/指标不同（单 seed）；DDQN 在部分组/指标的末期 Reward、波动或提升幅度上相对 Standard 有变化，但不能仅凭单 seed 宣称 Double 机制显著改善收敛/稳定性。详见上表与 `DQN_TRAINING_STATS.csv`。
3. **Dueling 结构是否能够改善节点选择及策略学习？**
   K10-A-DQN: DQN Top1 MEC=14.73%, Top4=53.08%, 归一化熵=0.979, used_nodes=10/10, Reward=0.6814, SR=54.40%；DDQN Top1 MEC=15.75%, Top4=54.25%, 归一化熵=0.979, used_nodes=10/10, Reward=0.6823, SR=54.20%；Dueling DQN Top1 MEC=14.68%, Top4=55.81%, 归一化熵=0.973, used_nodes=10/10, Reward=0.6785, SR=53.40%
   K11-A-DQN: DQN Top1 MEC=13.81%, Top4=54.45%, 归一化熵=0.977, used_nodes=10/10, Reward=0.6707, SR=49.40%；DDQN Top1 MEC=16.75%, Top4=53.18%, 归一化熵=0.973, used_nodes=10/10, Reward=0.6810, SR=54.50%；Dueling DQN Top1 MEC=14.13%, Top4=51.04%, 归一化熵=0.985, used_nodes=10/10, Reward=0.6834, SR=53.90%
   结合动作集中度与5001–6000 Reward/SR/时延对比说明：Dueling 的节点分布/策略表现是否优于其他两种须以表中实际数值为准；本实验未发现仅由 Dueling 结构带来的无差别全面提升，需结合状态空间与单 seed 局限解读。
4. **三种算法中哪一种奖励提升最明显？**
   K10-A-DQN: Dueling DQN（5001–6000 vs4001–5000 ΔReward=+0.0103，vs1–500 Δ=+0.1352）；K11-A-DQN: Dueling DQN（5001–6000 vs4001–5000 ΔReward=+0.0119，vs1–500 Δ=+0.1359）。不同提升基准（相对1–500或相对4001–5000）可能不同，完整数值见 `DQN_TRAINING_STATS.csv`。
5. **哪一种同时具备较高 SR 和较低成功单步时延？**
   K10-A-DQN: 5001–6000 SR最高=DQN (54.40%)，成功单步时延最低=DDQN (118.54 ms)；同时较高SR和较低时延的组合可参考 J_SL/J_1 与逐算法数值
   K11-A-DQN: 5001–6000 SR最高=DDQN (54.50%)，成功单步时延最低=Dueling DQN (117.16 ms)；同时较高SR和较低时延的组合可参考 J_SL/J_1 与逐算法数值。
6. **是否存在牺牲 SR 换取时延收益的情况？**
   K10-A-DQN: 未检测到末期SR下降且时延下降或相对奖励最优算法SR低但时延低的组合
   K11-A-DQN: 未检测到末期SR下降且时延下降或相对奖励最优算法SR低但时延低的组合
   判据为 5001–6000 vs 4001–5000 的 ΔSR<0 且 Δ成功单步时延<0，或相对组内 Reward 最高算法的 SR 更低/时延更低；这只是训练期权衡描述，不能替代双目标最终决策。
7. **是否存在策略坍塌或动作过度集中？**
   严重塌缩风险（使用节点≤2或Top1 MEC≥70%或Top4 MEC≥98%或归一化熵<0.35）：无；过度集中标记（Top1≥35%或Top4≥90%或熵<0.70或使用节点<5或Top1专家≥60%）：无。逐任务数值见第六节表；全部统计为训练行为策略（含探索）。
8. **K10-A 和 K11-A 分别更适合哪一种 DQN 算法？**
   K10-A-DQN: 按 5001–6000 Reward/SR/时延/M100 Reward Std 的组内排名和，排序为 DDQN > DQN > Dueling DQN（首选 DDQN；排名和 DDQN:1, DQN:4, Dueling DQN:7）；K11-A-DQN: 按 5001–6000 Reward/SR/时延/M100 Reward Std 的组内排名和，排序为 DDQN > Dueling DQN > DQN（首选 DDQN；排名和 DDQN:2, Dueling DQN:2, DQN:8）。该排序为训练期多指标描述，若更重视SR或时延需按上表重新权衡。
9. **相比原有 DDPG、PPO、SAC、TD3，三种 DQN 算法的训练表现如何？**
   K10-A-DQN: 5001–6000 Reward 排名 SAC(0.6963) > DDPG(0.6898) > DDQN(0.6823) > DQN(0.6814) > Dueling DQN(0.6785) > TD3(0.6721) > PPO(0.6456)
   K11-A-DQN: 5001–6000 Reward 排名 SAC(0.6995) > DDPG(0.6858) > Dueling DQN(0.6834) > DDQN(0.6810) > PPO(0.6736) > DQN(0.6707) > TD3(0.6698)
   完整 SR、成功单步/累计时延、J_SL/J_1 见第五节七算法表；单 seed 下不同指标排名可能不一致，不能以所有算法平均性能代替逐算法比较。
10. **哪一个具体算法及状态空间组合最值得作为后续算法改进的基础？**
    在两组×三种DQN共6个组合中，按 5001–6000 Reward/SR/时延/M100 Reward Std 排名和（越小越优）首选 **K10-A-DQN / DDQN**（组合排名和 5；Reward=0.6823, SR=54.20%, 成功单步时延=118.54 ms, M100RewardStd=0.0095）。完整6组合排序：K10-A-DQN/DDQN(5) > K11-A-DQN/DDQN(5) > K11-A-DQN/Dueling DQN(5) > K10-A-DQN/DQN(10) > K10-A-DQN/Dueling DQN(15) > K11-A-DQN/DQN(20)。建议同时结合动作集中度与 Q/TD 诊断、并保留原 DDQN 基线进行后续改进；本结论仅基于训练期单 seed 结果。

## 八、交付物、图表与声明

- 必需文件：`DQN_IMPLEMENTATION_AUDIT.md`、`DQN_CONFIG_IDENTITY_AUDIT.md`、`DQN_UNIT_TEST_REPORT.md`、`DQN_TRAINING_STATS.csv`、`DQN_ACTION_CONCENTRATION.csv`、`K10A_DQN_TRAINING_REPORT.md`、`K11A_DQN_TRAINING_REPORT.md`、`DQN_COMPARATIVE_FINAL_REPORT.md`、`DQN_COMPLETION_MANIFEST.json`。
- 图（PNG 300dpi + 矢量PDF + source CSV）：`plots/fig1_dqn_three_algo_m100_grid`、`fig2_dqn_reward_m100_zoom_comparison`、`fig3_dqn_state_space_comparison_grid`、`fig4_dqn_action_selection_heatmaps`、`fig5_dqn_seven_algorithm_m100_comparison`。
- 数据：`plots/data/dqn_m100_series.csv`（7算法1–6000统一M100）、`plots/data/*_source.csv`；压缩历史/日志与 checkpoint 路径/SHA256 见 `manifests/` 与 `DQN_COMPLETION_MANIFEST.json`。
- 本报告不包含任何闭环测试、Dev-300、C1、Val-Seen/Unseen、Test-Unseen、固定策略、RAGA-F1 或 SEML 结果；所有图为训练期曲线/统计，不代表确定性闭环策略。

## 九、GitHub 发布信息

- 结果提交与最终元数据 SHA、固定链接将在发布核验后写入本报告及 `DQN_COMPLETION_MANIFEST.json`、`DQN_FINAL_STATUS.json`。

## 十、GitHub 最终发布与远端核验
- 结果提交（stage5）：`3d04dbf2abed50817f9a85ddf778c7642f69e052`；分支 `exp/citynav-mec-fixed50m-topdown`；GitHub 远端树/文件 SHA 校验通过（verified_files=84，missing=0，mismatch=0，manifest_api_hash_match=True）。
- 固定链接：repo: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl; branch: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/exp/citynav-mec-fixed50m-topdown; final_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_COMPARATIVE_FINAL_REPORT.md; manifest: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_COMPLETION_MANIFEST.json; implementation_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_IMPLEMENTATION_AUDIT.md; config_identity_audit: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_CONFIG_IDENTITY_AUDIT.md; unit_test_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_UNIT_TEST_REPORT.md; training_stats_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_TRAINING_STATS.csv; action_concentration_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/DQN_ACTION_CONCENTRATION.csv; k10a_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/K10A_DQN_TRAINING_REPORT.md; k11a_report: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/K11A_DQN_TRAINING_REPORT.md; figures_dir: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots; m100_source_csv: https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/data/dqn_m100_series.csv; figures={'fig1': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/fig1_dqn_three_algo_m100_grid.png', 'fig2': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/fig2_dqn_reward_m100_zoom_comparison.png', 'fig3': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/fig3_dqn_state_space_comparison_grid.png', 'fig4': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/fig4_dqn_action_selection_heatmaps.png', 'fig5': 'https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/3d04dbf2abed50817f9a85ddf778c7642f69e052/experiments/17_dual_objective_mec_association/stage17d/p9_k/dqn_comparison/plots/fig5_dqn_seven_algorithm_m100_comparison.png'}
- 元数据核验提交见 `DQN_FINAL_STATUS.json` 与服务器 `final_publish_info.json`。
