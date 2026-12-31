# K12-Joint-E — SAC-Hybrid / DDQN-Branch / DDPG-A / DDPG-B 训练与离线诊断

本实验仅包含 4 组独立 DRL 训练（共 20,000 真实 episodes）及必要的离线诊断、原始基线对比、图表与报告；
**不进行**新的 Dev-300 / C1 / Val-Seen 闭环测试，不自动启动 DQN 或下一阶段训练。K12-Joint-D 闭环测试
保持独立运行，本实验任何脚本/调度器不会停止、修改或覆盖 D。

## 目录结构

```
k12_joint_e/
├── configs/config.json                    # 实验、算法、任务、baseline、调度、汇报配置
├── configs/train1000_tasks.json           # 与 K12-A/B/C 完全一致
├── configs/episode_task_mapping_6000.csv  # 与 K12-A/B/C 完全一致
├── audit/                                 # 配置/环境/数学/基线差异/预训练验证
├── scripts/
│   ├── j_common.py j_action.py j_env.py j_nets.py j_buffers.py
│   ├── e_train.py                         # 四算法统一训练入口
│   ├── e_validate.py                      # 17 项预训练验证
│   ├── e_ops.py                           # 显存感知 + D 优先 + 可让出调度器
│   ├── e_reporter.py                      # 30 分钟 20 项进度报告
│   ├── e_watchdog.py                      # 5 分钟看门狗 + 45 分钟恢复
│   ├── e_git_push.py                      # 选择性 GitHub 提交/远端验证
│   ├── e_cleanup.py                       # 仅停止 E 自己的服务
│   └── e_analysis.py e_diagnostics.py e_plots.py e_final_report.py (Stage5)
├── data/ reports/ plots/ training/ final_status/
├── README.md REPRODUCE.md RECOVERY_LOG.md REPORT.md
```

Server 路径：
- runs: `/data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-{SAC-Hybrid,DDQN-Branch,DDPG-A,DDPG-B}/`
- logs: `/data/citynav_mec/logs/p9_k/k12_joint_e/`
- ops/state: `/data/citynav_mec/runs/p9_k/k12_joint_e/ops/`
- smoke (独立、非正式): `/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/`

## 四组算法

| 组 | 算法 | Episodes | 相对基线唯一数学改动 |
|---|---|---|---|
| E1 | SAC-Hybrid | 4000 | 统一归一化 `[-1,1]` 资源 log-prob/实际熵，无仿射尺度项；Actor/Critic target/温度共用同一 normalized joint logp |
| E2 | DDQN-Branch | 4000 | Action-Branching Q 网络 21 头 → 240 动作 + 真 Double DQN，保留原240动作/mask |
| E3 | DDPG-A | 6000 | MEC 条件化 30 维资源 Actor，每节点独立 P/B 与条件边界；原单个 Critic 逐候选节点用其自身资源 |
| E4 | DDPG-B | 6000 | 双目标 Critic 监督 Q_nav/Q_lat（K10-A 精确分解 `r=0.1 r_nav+0.9 r_lat`），Actor 保持原12维输出 |

详见 `audit/MATH_CHANGE_DESIGN.md` 与 `audit/BASELINE_DIFF.md`。

## 运行状态与命令

- 训练入口：`scripts/e_train.py --algorithm {sac_hybrid,ddqn_branch,ddpg_a,ddpg_b} --episodes {4000|6000} --seed 42 --device cuda:N --out <formal run_dir>`
- 预训练验证：`scripts/e_validate.py --device cuda:0`（写入 `audit/PRETRAIN_VALIDATION.json/.md`，17项）
- 正式调度：`scripts/e_ops.py --interval 10`（等待验证通过 + D 优先安全才启动；支持 `E_YIELD_FOR_D` episode 边界让出）
- 进度报告：`scripts/e_reporter.py --interval 1800`；看门狗：`scripts/e_watchdog.py --interval 300`
- 查看状态：`cat reports/PROGRESS_LATEST.md`；`cat /data/citynav_mec/runs/p9_k/k12_joint_e/ops/ops_state.json`
- 复现步骤：见 `REPRODUCE.md`；服务器运行说明见 `reports/RUN_INSTRUCTIONS.md`。

## 约束

- 不修改 reward / 超参 / 网络（除规格指定改动）；不删除 checkpoint/数据/Git 历史；
- 不接触其他用户/实验进程；D 具有最高优先级；
- 大权重/replay/原始逐 step 日志保留在 server，不提交 Git；仓库只提交代码、配置、审计、压缩摘要、
  必要诊断、图表/源数据/脚本、最终报告与 SHA manifest。
