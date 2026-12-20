# K12-B DDPG 训练报告（5000 Episode）

- 实验：Stage17D-P9-K12-B（5维专家级动作空间 + 专家内确定性最低时延可行 MEC 选择）
- 算法：DDPG；Episode：0 → 5000；seed=42；从 Episode 0 随机初始化，未加载任何历史权重
- 状态空间：159维 K12-A 统一时延状态（布局不变，单候选表快照）；预测器分支 legacy K12-A 精确兼容
- 奖励：未修改 K10-A (`R=0.1*S+0.9*(1-L/400)`, λ_hist=0, γ=1.0)
- 动作空间：5维专家动作（0 Small, 1 Medium, 2 Transformer-S, 3 Transformer-M, 4 Large）；mask=专家存在可行MEC；执行=选定专家内 argmin(精确 d_coll_ms, 低节点编号)
- 超参数：与 K12-A/K10-A 同算法配置一致；必要动作维度适配：网络/actor/critic/target 输出 5，replay/PPO 存 expert action 0..4 与 5维 mask，SAC 动态目标熵 eta*log(K_feasible)；其余保持一致

## 训练收敛与最终区间指标（修正后的窗口定义）

窗口定义：`first500=rows[:500]`、`last500=rows[-500:]`、`last1000=rows[-1000:]`；M100 使用最后不超过100个 **Episode** 窗口 `W_e=[max(1,e-99),e]`；成功单步时延 `L_i=D_i/T_i`；M100 成功单步时延 = `sum_{i in W_e,S_i=1} L_i / sum_{i in W_e} S_i`（无成功时为空）。

| 区间/指标 | Reward | SR | 成功单步时延(ms) | 成功累计时延(ms) | n |
|---|---|---|---|---|---|
| first500 (rows[:500]) | 0.634624 | 48.0000% | 139.68 | 6018.15 | 500 |
| last500 (rows[-500:]) | 0.702940 | 53.8000% | 108.55 | 5245.16 | 500 |
| last1000 (rows[-1000:]) | 0.697619 | 51.4000% | 111.53 | 5140.07 | 1000 |

### 收敛变化与稳定性

- Reward 提升（last500 - first500）：0.068316（相对 10.7648%）；last1000 - first500：0.062995
- SR 提升（last500 - first500）：5.8000%
- 成功单步时延变化（last500 - first500）：-31.13 ms
- M100 Reward 波动：last500 std=0.00847；last1000 std=0.00870；last100 M100 mean=0.69685/std=0.00374
- last500 raw episode reward std=0.08676；last500 M100 SR std=0.06853
- last1000 成功次数=514；零服务任务数=0

## 最后100 Episode 动作集中度与专家内选择诊断

- 专家动作占比：{"small": 0.26303191489361705, "medium": 0.10797872340425532, "ts": 0.2913563829787234, "tm": 0.32659574468085106, "large": 0.011037234042553192}
- Top1 expert share=32.6596%；Top2=61.7952%；used_experts=5/5
- Entropy H=1.3661；H_norm=0.8488；N_eff=3.920；HHI=0.2725
- 全5专家可行步数=7520；该子集专家占比：{"small": 0.26303191489361705, "medium": 0.10797872340425532, "ts": 0.2913563829787234, "tm": 0.32659574468085106, "large": 0.011037234042553192}
- 执行 MEC 节点计数（G1..G10）：[278, 433, 547, 678, 41, 1700, 379, 1644, 1778, 42]
- 同专家可行双节点比较步数=7475；选最低时延次数=7475；选择率=100.0000%；slower=0
- 同专家 regret mean=0.000000 ms，max=0.000000 ms；mapping mismatch=0；infeasible=0
- 状态时延恒等最大误差=0.00002670 ms；anomaly steps=0
- 探索参数均值（last100）：{"exploration_rate": 0.04999999999999999, "exploration_noise": 0.04999999999999999, "epsilon": 0.04999999999999999}

## 损失与训练日志

- last100 训练指标均值：last100_mean_loss_q=0.000026，last100_mean_loss_pi=-0.942150，last100_mean_critic_loss=0.000026，last100_mean_actor_loss=-0.942150，last100_mean_alpha=0.100000
- 训练日志（5,000 行完整记录）：`/data/citynav_mec/runs/p9_k/k12/K12-B/D_ddpg/history.jsonl`；SHA256=`5abcf972bab4f427a0874fc41f753d975d1dcc04b966a5d84e069bc3908efbf2`；大小 37954089 bytes
- 逐 Episode 可读 CSV（5000 行）：`data/per_episode_ddpg.csv`
- 训练曲线图：`plots/stage3/K12B_DDPG_training_m100.png` / `.pdf`；源数据 `plots/data/stage3/K12B_DDPG_training_m100_source.csv`
- 检查点（保留在服务器，9 个候选 + last.pt，路径与 SHA256 见 `manifests/K12B_DDPG_TRAINING_MANIFEST.json`）：`/data/citynav_mec/runs/p9_k/k12/K12-B/D_ddpg/stage_1000.pt` … `stage_5000.pt`
- 训练日志：`/data/citynav_mec/logs/p9_k12b/logs/K12B_train_ddpg.log` SHA256=`4673c741f27ef43e6af3e7401dd91dbef6ed7ce253c01b65304443fed33b27c4`

## 结论
- DDPG 完成 5000 Episode；训练统计采用修正后的窗口切片与 M100 定义；机制断言（infeasible/mismatch/slower=0，同专家最低选择率 100%，state latency 恒等）在训练全程逐步检查通过。学习效果请结合 Dev-300 C1 与 Val-Seen 闭环结果综合判断。
