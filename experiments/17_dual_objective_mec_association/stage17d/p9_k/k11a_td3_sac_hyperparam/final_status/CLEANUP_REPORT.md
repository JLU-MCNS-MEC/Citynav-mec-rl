# 收尾报告：服务停止与清理记录（K11-A-TD3-SAC-Hyperparam）

- 时间：2026-12-28 19:28:29（北京时间）
- 实验：`K11-A-TD3-SAC-Hyperparam`
- 结论：四组训练全部完成；TD3 离线探针 15/15、SAC 更新级温度诊断、Figures 1–7（含可选 Figure 6b，共8个图条目）、最终报告、验收清单、Checkpoint SHA 清单、完成清单、最终审计均已生成并完成 GitHub 远端验证；随后仅停止本实验自有的 ops/watchdog/autopilot 进程、移除自有 tmux 会话、删除自有 30 分钟定时汇报 cron 行与会话定时任务。其他用户及其他实验未被触碰。

## 最终训练与结果状态
- T1：5000/5000 轮 DONE；T2：5000/5000 轮 DONE；S3：4000/4000 轮 DONE；S4：4000/4000 轮 DONE。
- 全流程未运行 Dev-300、C1、Val-Seen、Val-Unseen、Test 或闭环测试（training-only）。
- 验收：`acceptance_checklist.json` all_pass=True；`final_audit.json` failed=[]；TD3 离线探针 available=15/15；图条目=8（Figure1–7 + Figure6b）。

## GitHub 远端已验证提交
- Stage5 final delivery：`075ad761f68e28594632d72f2f4ff5114906e31b`（remote_verified=true；65 files）
- Stage5b final verification record：`a795feb0d6ea70131834a34e76d1de21527401bc`（remote_verified=true）
- Stage5c final correction（fresh-Ep0 审计检查修正 + 报告明确 TD3/S3-S4 轨迹一致原因）：`6f228f4167d0a9a3d15e5f6d0cf6eb9c8440789f`（remote_verified=true；19 files）
- Stage5d verification record（post-push 验收/审计更新）：`db3c93a083edd1364996029a89528f4d472fea33`（remote_verified=true；9 files）
- 远端最新验证提交：`db3c93a083edd1364996029a89528f4d472fea33`

## 本实验自有服务与定时任务清理
- 已写入 STOP 标记：`/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/ops/STOP_OPS`、`STOP_WATCHDOG`、`STOP_AUTOPILOT`、`STOP_PIPELINE`。
- 已终止自有守护进程（终止前校验 cwd 为本实验根目录）：
  - `hp_ops.py` pid 1641783
  - `hp_autopilot.py` pid 1642477
  - `hp_watchdog.py` pid 1642786
- 已关闭本实验自有 tmux 会话：`citynav_k11a_td3_sac_hyperparam`；保留其他实验/全局会话：`citynav_k11a_baseline_final`、`citynav_k11a_ddqn_ddpg_b64_lr5e5`、`citynav_mec_hetero_rl`。
- 已从用户 crontab 仅删除本实验的 30 分钟汇报行（`# K11-A-TD3-SAC-Hyperparam-report` / 本实验 `hp_state.py`），其余系统/Stage14/看门狗/其他实验 cron 行保持不变；已取消本实验会话定时任务 `c7abb95b`。
- 清理后复查：无本实验剩余 daemon/training 进程；其他实验进程与定时任务未触碰。

## 交付物与证据位置
- 最终报告：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/K11A_TD3_SAC_HYPERPARAM_FINAL_REPORT.md`
- 验收/审计/清单：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/final_status/`（`acceptance_checklist.json`, `ACCEPTANCE_CHECKLIST.md`, `final_audit.json`, `FINAL_AUDIT.md`, `completion_manifest.json`, `checkpoint_manifest.json/.csv`, `GITHUB_VERIFY.json`, `FINAL_PUSHED.json`, `EXPERIMENT_STATE.md`, `SERVICES_CLEANED.json`）
- 图表与源数据：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/`、`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/plots/source/`
- 诊断数据：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/data/`（`td3_offline_probe.json`, `sac_update_alpha_summary_S1/S3/S4.json`, `final_metrics.json`, `final_summary.json`）
- 审计：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/audit/`、`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/CONFIG_AUDIT.md`
- 逐任务导出：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_td3_sac_hyperparam/T1`, `T2`, `S3`, `S4`
- 服务器原始日志与运行目录：`/data/citynav_mec/logs/p9_k/k11a_td3_sac_hyperparam`、`/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs`（大型 checkpoint 保留服务器，SHA 记录见 `final_status/checkpoint_manifest.json`）
