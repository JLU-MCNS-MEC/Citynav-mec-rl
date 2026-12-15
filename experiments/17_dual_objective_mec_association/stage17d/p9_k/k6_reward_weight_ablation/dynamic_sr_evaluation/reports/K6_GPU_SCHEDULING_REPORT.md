# K6-D 训练与动态SR评测 GPU 调度报告

日期：2026-12-15（动态更新）。

## 1. 启动前资源检查

- 3×RTX 5090（~32GB）。启动前 GPU0 被其他用户进程占用约 10.6GB（openfly/airsim，非本项目，禁止触碰），剩余约21GB；GPU1/GPU2 空闲（~32GB）。
- 依据安全边界与空闲显存：K6-D 四个新训练 Run 放在 GPU1/GPU2，每卡2个（D-SAC + D-PPO 在 GPU1；D-TD3 + D-DDPG 在 GPU2），避免在他人已占用 GPU0 上叠加训练；GPU0 剩余显存用于动态SR评测单 worker。

## 2. 训练调度（`k6d_five_algorithm_training/scripts/queue_k6d.py`）

- tmux `k6d_queue`；每90秒检查进程/显存/完成标记，每卡最多2个训练进程，要求可用显存 ≥ 13000+2500 MiB；OOM 冷却600s、其他异常300s，自动从 `last.pt` 断点恢复；检测 `DONE <algo>` 后写运行目录 `DONE` 标记。
- 观测显存：同卡双训练约 23.9–24.5 GB/卡（GPU1/2 剩余约 7.5–8.2GB，因此训练期间不在 GPU1/2 叠加评测进程）。
- 四个 Run 均为独立空目录随机初始化、5000 Episode、159维、Seed=42、权重0.30/0.70、`mu_eta=0`。

## 3. 评测动态调度（`dynamic_sr_evaluation/scripts/k6dyn_orchestrator.py`）

- tmux `k6dyn_orch`；持久化队列 `/data/citynav_mec/logs/p9_k6dyn/queue_state.json`，包含依赖、优先级、GPU、重试、阶段状态与最近事件。
- 候选作业：K6-B Dev-300 30个（优先旧选中5个checkpoint以便历史诊断）→ K6-B 选中5算法 Val-Seen/Val-Unseen 10个；K6-D Dev-300 30个（各算法5000完成后解锁）→ K6-D选中5算法 Val-Seen/Val-Unseen 10个。
- GPU 放置规则：3卡动态扫描 `memory.free`，每卡最多2个评测进程，单进程预留需求 12000 MiB + 2500 MiB 缓冲；GPU0因他人占用自然限制为1 worker；训练完成后GPU1/2各可并行2个worker（单评测进程峰值约12GB）。
- 断点恢复：评测进程退出且无 `complete.json` 时按 OOM/其他异常冷却后自动重启，从 journal 恢复历史SR窗口；失败8次标记 blocked 保留现场并继续其他任务，不静默跳过。
- 阶段自动衔接：Dev-300 全完成后自动运行 checkpoint 选择脚本并加入 Val 作业；全部作业完成后写 `ALL_DYN_EVAL_DONE`。

## 4. 当前资源与预计

实时状态见 `/data/citynav_mec/logs/p9_k6dyn/queue_status.json`、`/data/citynav_mec/logs/p9_k6d/queue_status.json` 及每30分钟汇报；ETA按实际吞吐动态更新。
