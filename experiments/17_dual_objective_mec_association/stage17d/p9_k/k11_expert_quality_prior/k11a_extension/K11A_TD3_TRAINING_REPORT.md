# K11-A TD3 训练报告

**算法**：K11-A TD3（159 维 K11-A 状态：base154 + 冻结专家闭环 SR q_SR，Macro-F1 已替换；K10-A 原始奖励不变；Episode 0→5000，seed=42，随机初始化，未加载历史权重/Replay Buffer）。
**配置一致性**：与 K10-A TD3 effective_config 逐键一致（`data/k11a_ext_pretrain_audit.json`；hidden=256, batch=128, warmup=2000, replay_cap=50000, lr_actor 3e-4→1e-4 over 4000, tau=0.005, update_every=4；TD3 policy_delay=2, target_sync_steps=200, target policy smoothing/epsilon exploration）。
**完成状态**：5000/5000 Episode，DONE 时间 2026-12-20 10:34:04；训练日志 5000 行连续（`td3/training/history.jsonl.gz`）；奖励恒等式最大误差 -1.1102230246251565e-16；最后一行 buffer audit pass=True。

## 1. 训练收敛统计（K10-A 原始奖励）

| 窗口 | N | Avg Reward | SR | 成功单步时延(ms) | Reward Std | SR episode std |
|---|---|---|---|---|---|---|
| first500 | 500 | 0.5500 | 47.8000% | 175.34 | 0.0876 | 0.4995 |
| last500 | 500 | 0.6739 | 38.6000% | 116.50 | 0.0824 | 0.4868 |
| last1000 | 1000 | 0.6693 | 37.9000% | 117.91 | 0.0848 | 0.4851 |
- 奖励提升 Δ(L500−F500) = 0.1239；Δ(L1000−F1000) = 0.1092；SR 变化 -9.20pp；成功单步时延变化 -58.84ms。
- 末段诊断（最后一行）：sac_alpha=None, epsilon=0.05, exploration_rate=0.05, actor_loss=-0.7493253946304321, critic_loss=0.0004052609147038311, q_value=None, entropy=None；alpha=0.1（奖励 α，非 SAC temperature）。
- 训练曲线：`plots/fig1_*`, `plots/fig2_*`, `plots/fig3_*`；源数据 `plots/data/fig1_source.csv`, `fig2_source.csv`, `fig3_source.csv` 及 `data/k11a_training_m100_curves.csv`。

## 2. Dev-300 C1 候选与选择（仅 C1）

| Episode | C1 选中 | Dev Avg Reward | Dev SR | Dev 单步时延(ms) | Dev LCSR@120 | 审计 |
|---|---|---|---|---|---|---|
| 1000 |  | 0.632692 | 32.3333% | 131.77 | 13.3333% | PASS |
| 1500 |  | 0.661249 | 43.6667% | 124.69 | 21.6667% | PASS |
| 2000 |  | 0.674137 | 39.6667% | 116.83 | 23.6667% | PASS |
| 2500 |  | 0.677393 | 39.6667% | 116.34 | 25.0000% | PASS |
| 3000 |  | 0.670317 | 37.6667% | 117.88 | 22.3333% | PASS |
| 3500 |  | 0.671878 | 36.0000% | 114.46 | 22.6667% | PASS |
| 4000 | ★ | 0.687844 | 40.6667% | 109.68 | 28.6667% | PASS |
| 4500 |  | 0.680315 | 37.6667% | 110.78 | 24.3333% | PASS |
| 5000 |  | 0.683959 | 36.6667% | 110.22 | 26.3333% | PASS |

C1 结果：TD3 选择 **Episode 4000**（Dev Avg Reward=0.687844, SR=40.6667%, 单步时延=109.68ms）；checkpoint `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_td3/stage_4000.pt`；SHA256 `65026c43eeb344fdd4991b29888dca028db4565118b558cbf6e2b5b8158f761e`。

## 3. 选中 checkpoint 的 Val-Seen 2498 最终结果

| 算法 | Ep | Avg Reward | SR | 成功单步时延(ms) | 成功累积(s) | LCSR@120 |
|---|---|---|---|---|---|---|
| TD3 | 4000 | 0.674887 | 37.9504% | 116.69 | 4.064 | 22.2178% |

- 成功/失败：948 / 1550；成功累积时延 4064.1 ms；LCSR@100/120/150/200 = 13.7310%/22.2178%/31.5853%/37.6301%；audit_pass=True；result_source=K11-A Extension new continuous Val-Seen C1 selected。
- 相对 K10-A TD3：ΔReward -0.006530，ΔSR -1.92pp，Δ单步时延 +2.70ms，Δ累积 -0.111s，ΔLCSR@120 -2.76pp。
