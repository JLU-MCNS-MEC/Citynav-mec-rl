# K12-Joint-E 复现说明 (REPRODUCE)

## 环境

- 仓库：`/home/zhangty/workspaces/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`
- Python：`/home/zhangty/envs/citynav-mec/bin/python -I`（torch cu128，RTX 5090）
- 实验目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/`
- 数据：`configs/train1000_tasks.json`、`configs/episode_task_mapping_6000.csv`（与 K12-A/B/C SHA 相同）
- 环境/专家/预测器：`configs/config.json` 的 `training_data`（只读引用历史资产）

## 1. 预训练验证（17 项 + 独立 smoke）

```bash
cd .../stage17d/p9_k/k12_joint_e
# 独立短 smoke（每算法独立临时目录，绝不进入正式目录）：
for A in sac_hybrid ddqn_branch ddpg_a ddpg_b; do
  OUT=/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/${A}_full
  $PY -I scripts/e_train.py --algorithm $A --episodes 10 --seed 42 --device cuda:0 \
    --smoke --smoke-warmup 1 --out $OUT
done
# 严格 resume 测试（Ep10 checkpoint -> Ep12）：见 reports/RUN_INSTRUCTIONS.md 与 smoke_resume_evidence.json
# 运行 17 项验证（输出 audit/PRETRAIN_VALIDATION.json/.md；all_passed 才允许正式训练）：
/home/zhangty/envs/citynav-mec/bin/python -I scripts/e_validate.py --device cuda:0
```

正式训练入口带有硬门禁：`--episodes` 必须等于配置终点（4000/6000），`--seed 42`，`--out` 必须在 server
runs root 下；fresh 模式不加载历史权重/优化器/replay。

## 2. 正式训练（4 组独立 fresh Ep0→目标）

每组独立进程、独立 PID/日志/checkpoint/replay/状态：

```bash
/home/zhangty/envs/citynav-mec/bin/python -I scripts/e_train.py \
  --algorithm sac_hybrid --episodes 4000 --seed 42 --device cuda:N \
  --out /data/citynav_mec/runs/p9_k/k12_joint_e/runs/K12-Joint-E-SAC-Hybrid --save-every 100
# 同理 ddqn_branch(4000), ddpg_a(6000), ddpg_b(6000)，目标目录见 configs/config.json
```

推荐通过调度器启动（自动遵守 K12-Joint-D 优先权、显存安全余量、验证门禁、断点恢复）：

```bash
/home/zhangty/envs/citynav-mec/bin/python -I scripts/e_ops.py --interval 10
/home/zhangty/envs/citynav-mec/bin/python -I scripts/e_reporter.py --interval 1800
/home/zhangty/envs/citynav-mec/bin/python -I scripts/e_watchdog.py --interval 300
```

Checkpoint：每 500 episodes 保存 `stage_<ep>.pt`，并持续更新 `last.pt`（默认每 100 episodes 与让出/结束
时）；包含 policy(actor/critic在线+target)、optimizers、replay、LR、SAC `log_alpha`+optimizer、
DDQN epsilon+n-step buffer、RNG state、任务位置、历史 SR、计数器；`DONE` 在目标完成后写入。

## 3. 离线诊断 / 比较 / 图表 / 最终报告

正式训练完成后：
```bash
$PY -I scripts/e_analysis.py          # 逐500窗口/最终 last500/last1000/最优500/回撤/退化/权衡统计
$PY -I scripts/e_diagnostics.py       # SAC/DDQN/DDPG-A/DDPG-B 必要离线诊断（复用 K12-B public states）
$PY -I scripts/e_plots.py             # Figures 1–10 (PNG>=300dpi + PDF + sourceCSV + script)
$PY -I scripts/e_final_report.py      # K12_JOINT_E_FINAL_REPORT.md + final_status/*
```

## 4. 验收与清理

- 最终验收：`final_status/acceptance_checklist.json`、`checkpoint_manifest.csv`、
  `completion_manifest.json`、`final_audit.json`、`GITHUB_VERIFY.json`
- 所有阶段性 GitHub push 由 `scripts/e_git_push.py --stage ... --message ... --key ... --verify-key ...`
  完成并记录 `ops/push_status.json` 与 `logs/git_push_status.json`，仅提交 E 文件，绝不 force push。
- 仅在所有验收与远端验证通过后运行 `scripts/e_cleanup.py` 停止 E 自己的 scheduler/reporter/watchdog/
  tmux，保留全部日志与 checkpoint；不停止 K12-Joint-D，不启动下一阶段训练。
