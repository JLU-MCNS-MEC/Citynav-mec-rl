# K12-B PPO 训练报告（5000 Episode）

- 实验：Stage17D-P9-K12-B（5维专家级动作空间 + 专家内确定性最低时延可行 MEC 选择）
- 算法：PPO；Episode：0 → 5000；seed=42；从 Episode 0 随机初始化，未加载任何历史权重
- 状态空间：159维 K12-A 统一时延状态（布局不变，单候选表快照）；预测器分支 legacy K12-A 精确兼容
- 奖励：未修改 K10-A (`R=0.1*S+0.9*(1-L/400)`, λ_hist=0, γ=1.0)
- 动作空间：5维专家动作（0 Small, 1 Medium, 2 Transformer-S, 3 Transformer-M, 4 Large）；mask=专家存在可行MEC；执行=选定专家内 argmin(精确 d_coll_ms, 低节点编号)
- 超参数：与 K12-A/K10-A 同算法配置一致；必要动作维度适配：网络/actor/critic/target 输出 5，replay/PPO 存 expert action 0..4 与 5维 mask，SAC 动态目标熵 eta*log(K_feasible)；其余保持一致

## 训练收敛与最终区间指标（修正后的窗口定义）

窗口定义：`first500=rows[:500]`、`last500=rows[-500:]`、`last1000=rows[-1000:]`；M100 使用最后不超过100个 **Episode** 窗口 `W_e=[max(1,e-99),e]`；成功单步时延 `L_i=D_i/T_i`；M100 成功单步时延 = `sum_{i in W_e,S_i=1} L_i / sum_{i in W_e} S_i`（无成功时为空）。

| 区间/指标 | Reward | SR | 成功单步时延(ms) | 成功累计时延(ms) | n |
|---|---|---|---|---|---|
| first500 (rows[:500]) | 0.634313 | 49.6000% | 139.51 | 5851.89 | 500 |
| last500 (rows[-500:]) | 0.697972 | 50.0000% | 110.28 | 5127.27 | 500 |
| last1000 (rows[-1000:]) | 0.689247 | 46.0000% | 113.46 | 5009.82 | 1000 |

### 收敛变化与稳定性

- Reward 提升（last500 - first500）：0.063659（相对 10.0359%）；last1000 - first500：0.054934
- SR 提升（last500 - first500）：0.4000%
- 成功单步时延变化（last500 - first500）：-29.23 ms
- M100 Reward 波动：last500 std=0.00670；last1000 std=0.00981；last100 M100 mean=0.69221/std=0.00597
- last500 raw episode reward std=0.07672；last500 M100 SR std=0.07089
- last1000 成功次数=460；零服务任务数=0

## 最后100 Episode 动作集中度与专家内选择诊断

- 专家动作占比：{"small": 0.2977328598743513, "medium": 0.23354274788309204, "ts": 0.04520622780661022, "tm": 0.3508604206500956, "large": 0.07265774378585087}
- Top1 expert share=35.0860%；Top2=64.8593%；used_experts=5/5
- Entropy H=1.3984；H_norm=0.8688；N_eff=4.049；HHI=0.2736
- 全5专家可行步数=7322；该子集专家占比：{"small": 0.2977328598743513, "medium": 0.23354274788309204, "ts": 0.04520622780661022, "tm": 0.3508604206500956, "large": 0.07265774378585087}
- 执行 MEC 节点计数（G1..G10）：[623, 288, 58, 310, 361, 1557, 1422, 273, 2259, 171]
- 同专家可行双节点比较步数=7296；选最低时延次数=7296；选择率=100.0000%；slower=0
- 同专家 regret mean=0.000000 ms，max=0.000000 ms；mapping mismatch=0；infeasible=0
- 状态时延恒等最大误差=0.00002670 ms；anomaly steps=0
- 探索参数均值（last100）：{}

## 损失与训练日志

- last100 训练指标均值：last100_mean_loss_pi=-0.033638，last100_mean_loss_v=0.001510，last100_mean_critic_loss=0.001510，last100_mean_actor_loss=-0.044998，last100_mean_entropy=0.663824，last100_mean_alpha=0.100000，last100_mean_policy_entropy=0.663824
- 训练日志（5,000 行完整记录）：`/data/citynav_mec/runs/p9_k/k12/K12-B/D_ppo/history.jsonl`；SHA256=`2a6042400c1b6694f752e60101f894e134121674f32e9483d232c31ae01bde23`；大小 35922026 bytes
- 逐 Episode 可读 CSV（5000 行）：`data/per_episode_ppo.csv`
- 训练曲线图：`plots/stage3/K12B_PPO_training_m100.png` / `.pdf`；源数据 `plots/data/stage3/K12B_PPO_training_m100_source.csv`
- 检查点（保留在服务器，9 个候选 + last.pt，路径与 SHA256 见 `manifests/K12B_PPO_TRAINING_MANIFEST.json`）：`/data/citynav_mec/runs/p9_k/k12/K12-B/D_ppo/stage_1000.pt` … `stage_5000.pt`
- 训练日志：`/data/citynav_mec/logs/p9_k12b/logs/K12B_train_ppo.log` SHA256=`2b11c21c24e03afba1a185d2af5ac9b587cfd2ec8889a5950760ec66d68bc6c8`

## 结论
- PPO 完成 5000 Episode；训练统计采用修正后的窗口切片与 M100 定义；机制断言（infeasible/mismatch/slower=0，同专家最低选择率 100%，state latency 恒等）在训练全程逐步检查通过。学习效果请结合 Dev-300 C1 与 Val-Seen 闭环结果综合判断。
