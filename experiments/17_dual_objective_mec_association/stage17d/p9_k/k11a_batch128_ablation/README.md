# K11-A Batch Size=128 Ablation (`k11a_batch128_ablation`)

独立单变量消融实验：DDQN-D3-B128 / DQN-B128 / DDPG-D2-B128。
- 严格复用原 1000×6 任务与 order 文件；fresh Ep0 seed42；6000 episodes each（共18000条训练记录）。
- 仅改变 batch_size 64→128；hidden [256,256,256]；固定LR DDQN 1e-3、DQN 1e-3、DDPG 5e-5；不统一为1e-4。
- 无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环；不做路线C闭环。
- 任务/order SHA、逐episode映射、B64 vs B128单变量diff、运行时实际batch/优化器校验见 `audit/`、根目录 `*_CONFIG_DIFF.json`、`BATCH128_RUNTIME_VALIDATION.md`、`batch128_runtime_audit.json`。
- 调度优先级：与路线A测评同为第一优先级，先于路线B 1500×4；由父实验持久调度器 `../k11a_task_scale_1500_and_c1_6000/scripts/ts_ops.py` 统一调度（无重复调度器/watchdog）。路线B自有1500×4仅允许在完整checkpoint边界安全暂停为 `PAUSED_FOR_PRIORITY`（SIGTERM，禁止kill -9），见 `docs/SCHEDULING_PRIORITY_CHANGE_RECORD.md`。
- 最终独立报告：`K11A_BATCH128_ABLATION_FINAL_REPORT.md`；图C1–C6：`plots/`；源数据脚本：`plots/source/`；复现：`REPRODUCE.md`。
- Server: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/`; Logs: `/data/citynav_mec/logs/p9_k/k11a_batch128_ablation/`（调度日志沿用父实验日志目录）。

- DQN-B128 diagnostic logging fix / clean restart provenance: `docs/DQN_LOG_DIAGNOSTICS_RESTART_NOTE.md`.
