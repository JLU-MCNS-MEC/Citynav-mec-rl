# Stage 17-P4 最终报告：P4 专家池上的五算法 DRL 训练

- 日期：2026-12-01
- 分支：`exp/citynav-mec-fixed50m-topdown`
- 状态：训练完成；四算法闭环测评按用户决定永久推迟（`DO_NOT_RESUME`）
- 运行进程：**无**（无 trainer / 评估 / orchestrator；GPU 657 MiB used，31,445 MiB free）

---

## 1. 执行摘要

- P4 独立专家池已冻结并通过 SHA/部署审计：Small-R3、Large-R4 替换对应专家，Medium、TS、TM-R3 保持不变。
- DQN、DDPG、TD3、SAC、PPO 均从零训练 **4,000 episode**（seed 42，Dev 每 100 episode）。
- 五个算法全部完成训练并保存 `best.pt / last.pt` 与完整 `history.jsonl / dev.jsonl`。
- 奖励、SR、累积时延的 MA100 曲线均未收敛；用户决定**不恢复** DQN/DDPG/TD3/SAC 的闭环测评，闭环结果不作为结论。
- DQN 的 shard A 在停止前完成（1,249 任务，SR 58.53%），已作为断点保存；shard B 中途停止且不可恢复。
- 断点、恢复脚本和永久推迟标记均已保存并推送 GitHub。

> 本报告只报告训练结果与测评状态；**不声称任何算法之间的闭环性能排序**。

---

## 2. 实验设置

### 2.1 环境与奖励

| 参数 | 值 |
|---|---|
| 奖励 | `r_t = lambda_Q * 1[success] - lambda_D * D_coll / D_max` |
| `lambda_Q` / `lambda_D` / `gamma` | 1.0 / 0.5 / 1.0 |
| `D_max` | 400 ms |
| Episode 上限 | 200 steps；stop radius 20 m |
| 前进 / 转向 | 5 m / 30°（每步） |
| 覆盖半径 / UAV 高度 | 500 m / 50 m |
| MEC 算力 | 10 TFLOPS/节点；10 节点（每专家 2 个） |
| 电池容量 | 100 Wh |
| 候选服务时延 | 按 P4 各专家 FLOPs 映射计算 |
| 状态端到端时延 | `state_e2e_from_pool=True`（P4 模式） |

### 2.2 P4 专家池（frozen）

| 专家 | 来源 | Epoch | Dev Macro-F1 | GFLOPs | best.pt SHA256（短） |
|---|---|---:|---:|---:|---|
| Small | Stage 14 Small-R3（SmallMEC4） | 16 | 0.6107 | 0.004473 | `b875e5a89430…` |
| Medium | Stage 14 Medium（不变） | 15 | 0.6025 | 14.978528 | `68f9250f795f…` |
| TS | Stage 14 TS（不变） | 16 | 0.6500 | 39.671126 | `9f9596164cbd…` |
| TM | Stage 14 TM-R3（不变） | 15 | 0.6407 | 100.025418 | `abbfbfe89de6…` |
| Large | Stage 14 Large-R4（Transformer-L） | 16 | 0.6305 | 199.723981 | `6dce35bc03c8…` |

- 清单：`experiments/17_dual_objective_mec_association/configs/expert_pool_p4.json`
- 审计：`EXPERT_POOL_AUDIT.md`；校验：`EXPERT_POOL_VERIFY.json`（全部 PASS，logits 等价，max_abs_diff 0.0）
- 与 P3 的差异仅限专家权重及其 Train-Dev 质量先验；因此 P3/P4 结果不可直接比较。

### 2.3 训练协议

| 项目 | 值 |
|---|---|
| Episode | 4,000（每算法，从零） |
| Seed | 42 |
| Dev | 60 个固定任务，每 100 episode |
| 选优 | Best Dev score（`best.pt`） |
| 算法 | DQN、DDPG、TD3、SAC（off-policy replay 50k）、PPO（on-policy） |
| 训练池 | 冻结的 P4 专家池 |
| 评估 | 2,498 个 Val-Seen 任务（两分片 1,249+1,249）——**未执行/已推迟** |

---

## 3. 训练结果

### 3.1 五算法总表

Wall time 来自各算法 `history.jsonl` 的 `elapsed_sec`；完成时间来自 `TRAINING_FINISHED`（DQN/DDPG 的 marker 于 14:23 被 orchestrator 重启重写，原始完成时间为 09:03:27，见日志）。

| 算法 | Episode | Wall time | Best Dev | Best ep | Final Dev | Final MA100 Reward | Final MA100 SR | Final MA100 累积时延 | best.pt SHA256（短） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | 4000 | 4.67 h | **0.5912** | 3000 | 0.4898 | 0.537 | 61.0% | 11.72 s | `b3732dcd20bb…` |
| DDPG | 4000 | 5.29 h | **0.6067** | 300 | 0.6067 | 0.554 | 63.0% | 12.23 s | `9b3db3d7f8c1…` |
| TD3 | 4000 | 3.81 h | **0.5568** | 2700 | 0.4494 | 0.429 | 50.0% | 11.32 s | `eac00b342c1d…` |
| SAC | 4000 | 4.87 h | **0.5763** | 3400 | 0.4722 | 0.416 | 50.0% | 13.39 s | `242fd7710684…` |
| PPO | 4000 | 3.48 h | **0.6100** | 100 | 0.6100 | 0.480 | 56.0% | 12.77 s | `91109d4e4455…` |

说明：
- Final MA100 为第 4000 episode 时的 100-episode 滚动均值。
- PPO 的 ep4000 Dev score 与 ep100 并列 0.610032；`best_epoch` 仍记录为 100（首次达到最大值）。
- DDPG 的 Final Dev 等于 Best Dev，但其策略几乎固定选择 Large 专家（见 3.3）。

### 3.2 时间线（完成时间）

| 算法 | 完成时间 |
|---|---|
| DQN | 2026-12-01 09:03:27 |
| DDPG | 2026-12-01 09:03:27 |
| TD3 | 2026-12-01 12:23:25 |
| SAC | 2026-12-01 13:26:46 |
| PPO | 2026-12-01 15:54:44 |

PPO 于 12:23:25 在 TD3 结束后接棒启动，与 SAC 并行至 13:26；SAC 结束后 PPO 独占 GPU 训练至完成。

### 3.3 专家选择（末 100 episode）

| 算法 | small | medium | ts | tm | large |
|---|---:|---:|---:|---:|---:|
| DQN | 22.9% | 14.3% | 21.5% | 22.2% | 19.1% |
| DDPG | 1.0% | 0.9% | 0.9% | 0.9% | **96.2%** |
| TD3 | 15.3% | 20.6% | 25.0% | 21.4% | 17.8% |
| SAC | 19.5% | 16.1% | 20.1% | 22.9% | 21.4% |
| PPO | 28.5% | 0.2% | 3.4% | 1.5% | **66.4%** |

DDPG 与 PPO 出现明显的专家集中/塌缩迹象；其余算法分布相对分散。

---

## 4. 收敛性

![P4 MA100 convergence](figures/p4_convergence_ma100.png)

- 图：`figures/p4_convergence_ma100.png`（PDF 同目录）；脚本：`plot_p4_convergence.py`。
- 五条 MA100 曲线（100 episode 滚动均值）在 4,000 episode 内持续大幅波动，未呈现稳定收敛平台。
- Best Dev 与 Final Dev 的差距：DQN 0.5912→0.4898、TD3 0.5568→0.4494、SAC 0.5763→0.4722；DDPG/PPO 的 Final Dev 虽等于 best，但末段 MA100 已回落。
- 末 100 与前 100 的 SR/奖励也普遍回落或走平（如 SAC SR 0.58→0.50，PPO reward 0.493→0.480）。
- 结论：在当前超参与 4,000 episode 预算下，五算法均未达到可信的收敛状态；这是暂停闭环测评的直接依据。

---

## 5. 闭环测评状态

### 5.1 状态表

| 算法 | 状态 | 已完成 / 2,498 | 指标 | 说明 |
|---|---|---|---:|---|
| DQN | **PARTIAL（断点）** | 1,249（shard A） | SR 58.53% / OSR 60.69% / SPL 0.5332 / NE 72.03 m | shard B 中止，未 merge |
| DDPG | DEFERRED | 0 | — | 未启动 |
| TD3 | DEFERRED | 0 | — | 未启动 |
| SAC | DEFERRED | 0 | — | 未启动 |
| PPO | DEFERRED | 0 | — | 训练完成，未评估 |

### 5.2 DQN shard A（仅记录，不代表完整 Val-Seen）

- n = 1,249；SR 0.5853；OSR 0.6069；SPL 0.5332；NE 72.03 m；d_sum 10,104 ms；mean steps 55.47；stop rate 66.45%；stop precision 88.07%。
- 结果路径：`evaluation/dqn_shard_a/{summary.json,journal.jsonl,episodes.csv,failure_analysis.json}`。
- **不能**将其表述为 2,498 任务的完整闭环结果。

### 5.3 最终决定

- `EVAL_DEFERRED.json`：`final_decision = DO_NOT_RESUME`。
- 原因：DQN/DDPG/TD3/SAC 奖励曲线未收敛，闭环结果无意义；PPO 亦未评估。
- 断点与恢复资料：`EVAL_BREAKPOINT_2026-12-01.md/.json`、`resume_deferred_evals.sh`（保留但不执行）。
- 恢复前提：重新训练至收敛并显式删除该标记。

---

## 6. 产物与复现

| 产物 | 路径 |
|---|---|
| 五算法训练记录 | `p4/<algo>/history.jsonl`、`dev.jsonl`、`progress.json`、`TRAINING_FINISHED` |
| 检查点（未推送 GitHub） | `p4/<algo>/best.pt`、`last.pt` |
| 收敛图 | `figures/p4_convergence_ma100.png` / `.pdf` |
| 绘图脚本 | `plot_p4_convergence.py` |
| 测评断点 | `EVAL_BREAKPOINT_2026-12-01.md/.json`、`EVAL_DEFERRED.json`、`resume_deferred_evals.sh` |
| DQN shard A | `evaluation/dqn_shard_a/` |
| 专家池 | `configs/expert_pool_p4.json`、`EXPERT_POOL_AUDIT.md`、`EXPERT_POOL_VERIFY.json` |

复现收敛图：

```bash
cd experiments/17_dual_objective_mec_association/stage17d/p4
/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python -I plot_p4_convergence.py
```

主要 GitHub 提交：`a1f362e56`（收敛图）、`9aceaa875`（永久推迟决定）、`fd63fc634`（PPO 最终结果）、`e7519aab1`（测评断点）、`7d22bdb80`（TD3/SAC 最终 history）。

---

## 7. 结论与限制

1. P4 专家池、五算法训练、结果保存与断点流程均已完成；训练代码/配置只改变专家池，未改变 Stage 17 的奖励与环境协议。
2. 五算法在当前预算内均未收敛；DDPG 与 PPO 存在专家选择塌缩，TD3/SAC 末段回落明显。
3. 因此没有可用的五算法闭环性能对比；DQN shard A 只是半量断点，不能用于结论。
4. 后续若要得到有意义的闭环结果，应先调整训练（超参、episode 预算、探索/正则、早停策略等）至收敛，再删除 `EVAL_DEFERRED.json` 并使用断点脚本恢复评估。
5. 时间戳说明：DQN/DDPG 的 `TRAINING_FINISHED` 文件在 14:23 被 orchestrator 重启重写；其原始完成时间以 orchestrator 日志的 09:03:27 为准。

---

**当前无任何训练、评估或 orchestrator 进程；GPU 空闲（657 MiB used / 31,445 MiB free）。**
