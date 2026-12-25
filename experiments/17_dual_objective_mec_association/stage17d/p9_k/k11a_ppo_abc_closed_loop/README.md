# K11-A-PPO-ABC-ClosedLoop

在已训练完成的 K11-A-PPO-A / PPO-B / PPO-C（各 6000 Episode，Training-Only 阶段未做闭环验证）基础上，补齐：
- Dev-300 C1 候选 checkpoint 筛选：A/B/C 各 11 个候选（1000..6000 step 500）× 300 任务 = 9900 条闭环任务；
- 每算法 C1 选中后立即进入 Val-Seen 2498 完整顺序闭环（每策略独立历史 SR，无分片）= 7494 条任务；
- 最终统一对比 7 种策略：Original PPO、PPO-A、PPO-B、PPO-C、Min-Latency、Max-Quality-SR、RAGA-SR。

**不重新训练任何算法；不使用 Val-Unseen/Test；不新增其他对比算法；不修改奖励/历史诊断 LCSR。**

## 目录
- `scripts/abc_common.py`: 环境/状态/奖励/推理/checkpoint 加载公共函数（独立副本，不改 PPO training-only 目录）。
- `scripts/abc_eval_worker.py`: 单 (split, strategy, checkpoint) 顺序闭环 worker；支持 journal 断点恢复；PPO-B 完整 prior+residual 融合推理并输出 prior 修正统计；PPO-C strict 加载双值头。
- `scripts/abc_dev300_screen.py`: 单算法 11 候选 Dev-300 顺序筛选（每候选独立历史状态）。
- `scripts/abc_c1.py`: 原始 C1 选点（max full-precision Dev-300 K10-A 平均奖励；tie: higher SR→lower L_succ→lower ep）。
- `scripts/abc_ops.py` / `abc_watchdog.py` / `abc_state.py`: 独立三 GPU 流水线调度、看门狗、30 分钟报告与进度持久化。
- `scripts/abc_preflight.py`: 33 checkpoint 完整性审计 + PPO-A/B/C 推理一致性审计 + 历史基准复用审计。
- `scripts/abc_analysis.py`, `abc_plot.py`, `abc_report.py`, `abc_finalize.py`, `abc_git_push.py`: 统一 7 策略指标/审计/bootstrap/Pareto/PPO-B 分析、6 图、最终报告、验收与 GitHub 推送。

## 服务器路径
- 运行时：`/data/citynav_mec/runs/p9_k/k11a_ppo_abc_closed_loop/{dev300/A,B,C,val_seen/A,B,C,ops,smoke}`
- 日志：`/data/citynav_mec/logs/p9_k/k11a_ppo_abc_closed_loop/`
- 独立 tmux：`citynav_k11a_ppo_abc_closedloop`（ops / watchdog）。
- checkpoint 原始文件保留在 `/data/citynav_mec/runs/p9_k/k11a_ppo_improvement/runs/{A,B,C}`，不上传权重二进制。

## 运行
```bash
# 预检（已完成通过）
python -I scripts/abc_preflight.py --device cuda:0
# 调度（tmux 内）
python -I scripts/abc_ops.py
python -I scripts/abc_watchdog.py
```
