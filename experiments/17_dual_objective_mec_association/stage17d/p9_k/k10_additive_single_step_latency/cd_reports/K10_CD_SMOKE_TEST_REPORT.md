# K10-C / K10-D 正式训练前 Smoke 测试报告

生成时间：2026-12-19 07:50:24。真实环境 1-Episode 端到端 smoke（3 GPU 两波：每波每卡 1 进程）覆盖全部 6 个 Run；另进行 DQN/PPO 断点恢复等价性测试。

| 配置 | 算法 | 退出码 | history行数 | DONE | last.pt | 缺失字段数 | final_buffer_audit | alpha/beta/gamma | 统一参考误差 | 结果 |
|---|---|---:|---:|---|---|---:|---|---:|---|---|
| K10-C | DQN | 0 | 1 | True | True | 0 | True | True | True | PASS |
| K10-C | PPO | 0 | 1 | True | True | 0 | True | True | True | PASS |
| K10-C | DDPG | 0 | 1 | True | True | 0 | True | True | True | PASS |
| K10-D | DQN | 0 | 1 | True | True | 0 | True | True | True | PASS |
| K10-D | PPO | 0 | 1 | True | True | 0 | True | True | True | PASS |
| K10-D | DDPG | 0 | 1 | True | True | 0 | True | True | True | PASS |

总体结果：**SMOKE_ALL_PASS**；6/6 Run rc=0、1 条完整日志、DONE/last.pt/final_buffer_audit pass、必需日志字段缺失 0、K10-C(0.2/0.8)/K10-D(0.3/0.7)/gamma=1 与统一参考奖励校验通过。

## 断点恢复等价性测试

| 算法 | 连续2局fresh行数 | 1局+resume后行数 | episode2逐字段一致 | 最大绝对差 | 子进程退出码 |
|---|---:|---:|---|---:|---|
| DQN | 2 | 2 | True | 0.0 | [['fresh2', 0], ['part1', 0], ['resume2', 0]] |
| PPO | 2 | 2 | True | 0.0 | [['fresh2', 0], ['part1', 0], ['resume2', 0]] |

说明：checkpoint 保存/恢复覆盖网络、Optimizer、Replay/PPO buffer、历史SR窗口、numpy/torch/python RNG、任务顺序与学习率计划状态；PPO 恢复测试使用仅在 smoke/resume 测试启用的 `--skip-final-residual-update` 边界检查点（正式训练结束仍执行 final residual update）。
测试专属临时训练目录 `/data/citynav_mec/runs/p9_k/k10_cd_smoke` 已在正式训练前清理；正式训练输出目录从空开始。

Smoke 耗时：213.9s；设备：cuda (3 GPUs, one process per GPU per wave)。结果文件：`cd_data/k10_cd_smoke_result.json`。
