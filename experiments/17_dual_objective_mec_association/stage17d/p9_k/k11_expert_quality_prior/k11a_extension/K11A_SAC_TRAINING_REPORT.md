# K11-A SAC 训练报告

**算法**：K11-A SAC（159 维 K11-A 状态：base154 + 冻结专家闭环 SR q_SR，Macro-F1 已替换；K10-A 原始奖励不变；Episode 0→5000，seed=42，随机初始化，未加载历史权重/Replay Buffer）。
**配置一致性**：与 K10-A SAC effective_config 逐键一致（`data/k11a_ext_pretrain_audit.json`；hidden=256, batch=128, warmup=2000, replay_cap=50000, lr_actor 3e-4→1e-4 over 4000, tau=0.005, update_every=4；SAC alpha_init=3e-4, α∈[1e-5,1e-3], sac_eta=0.5, auto_alpha）。
**完成状态**：5000/5000 Episode，DONE 时间 2026-12-20 10:34:08；训练日志 5000 行连续（`sac/training/history.jsonl.gz`）；奖励恒等式最大误差 2.220446049250313e-16；最后一行 buffer audit pass=True。

## 1. 训练收敛统计（K10-A 原始奖励）

| 窗口 | N | Avg Reward | SR | 成功单步时延(ms) | Reward Std | SR episode std |
|---|---|---|---|---|---|---|
| first500 | 500 | 0.5904 | 39.8000% | 156.18 | 0.1127 | 0.4895 |
| last500 | 500 | 0.7030 | 43.2000% | 104.22 | 0.0725 | 0.4954 |
| last1000 | 1000 | 0.6995 | 41.6000% | 106.58 | 0.0712 | 0.4929 |
- 奖励提升 Δ(L500−F500) = 0.1126；Δ(L1000−F1000) = 0.0870；SR 变化 +3.40pp；成功单步时延变化 -51.96ms。
- 末段诊断（最后一行）：sac_alpha=0.0009999999310821295, epsilon=None, exploration_rate=0.0009999999310821295, actor_loss=-0.8892107009887695, critic_loss=6.849938654340804e-05, q_value=0.8904509544372559, entropy=0.6866743564605713；alpha=0.1（奖励 α，非 SAC temperature）。
- 训练曲线：`plots/fig1_*`, `plots/fig2_*`, `plots/fig3_*`；源数据 `plots/data/fig1_source.csv`, `fig2_source.csv`, `fig3_source.csv` 及 `data/k11a_training_m100_curves.csv`。

## 2. Dev-300 C1 候选与选择（仅 C1）

| Episode | C1 选中 | Dev Avg Reward | Dev SR | Dev 单步时延(ms) | Dev LCSR@120 | 审计 |
|---|---|---|---|---|---|---|
| 1000 |  | 0.654708 | 46.0000% | 126.15 | 23.6667% | PASS |
| 1500 |  | 0.663710 | 39.3333% | 114.37 | 25.3333% | PASS |
| 2000 |  | 0.693515 | 42.0000% | 106.13 | 32.0000% | PASS |
| 2500 |  | 0.694866 | 42.3333% | 105.84 | 33.0000% | PASS |
| 3000 |  | 0.700688 | 42.6667% | 105.93 | 33.6667% | PASS |
| 3500 |  | 0.710769 | 42.6667% | 101.94 | 36.0000% | PASS |
| 4000 |  | 0.711584 | 40.6667% | 99.36 | 33.0000% | PASS |
| 4500 |  | 0.710809 | 43.0000% | 101.15 | 35.0000% | PASS |
| 5000 | ★ | 0.716208 | 42.6667% | 98.27 | 37.3333% | PASS |

C1 结果：SAC 选择 **Episode 5000**（Dev Avg Reward=0.716208, SR=42.6667%, 单步时延=98.27ms）；checkpoint `/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/D_sac/stage_5000.pt`；SHA256 `2fcb30eeeaae8aabfb2ef2139f5b6dd4d02c98b9a2650a8b8165de2a53027315`。

## 3. 选中 checkpoint 的 Val-Seen 2498 最终结果

| 算法 | Ep | Avg Reward | SR | 成功单步时延(ms) | 成功累积(s) | LCSR@120 |
|---|---|---|---|---|---|---|
| SAC | 5000 | 0.713284 | 42.8343% | 102.10 | 4.161 | 34.9480% |

- 成功/失败：1070 / 1428；成功累积时延 4160.7 ms；LCSR@100/120/150/200 = 23.2986%/34.9480%/40.9528%/42.7942%；audit_pass=True；result_source=K11-A Extension new continuous Val-Seen C1 selected。
- 相对 K10-A SAC：ΔReward +0.010813，ΔSR +0.76pp，Δ单步时延 -2.33ms，Δ累积 -0.144s，ΔLCSR@120 +2.16pp。
