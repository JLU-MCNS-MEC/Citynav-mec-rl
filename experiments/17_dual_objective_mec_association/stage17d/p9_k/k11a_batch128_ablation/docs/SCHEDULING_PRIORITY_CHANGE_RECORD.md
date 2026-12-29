# Scheduling Priority Change Record（补充指令 2026-12-29 09:23 执行记录）

## 指令要点
- 第一优先级（并行）：路线A现有1000×6 C1/Dev-300/Val-Seen测评；路线C新增 Batch Size=128 单变量消融（DDQN-D3-B128、DQN-B128、DDPG-D2-B128）。
- 第二优先级：路线B 1500×4六组正式训练。
- 三组Batch128全部启动前，禁止启动任何新的1500×4正式训练。
- 仅在自身1500×4训练占用全部可用资源阻止三组Batch128时，允许安全暂停本项目自身1500×4；必须确认进程归属/任务/GPU/当前episode，在trainer支持的完整checkpoint边界安全保存退出（禁止kill -9），状态记为 `PAUSED_FOR_PRIORITY`，校验checkpoint完整可恢复，watchdog不得误判为异常；稍后从暂停位置自动恢复。
- 不得触碰其他用户/其他实验/路线A有效测评。

## 实际代码/队列修改
- `../k11a_task_scale_1500_and_c1_6000/scripts/ts_ops.py`（旧版备份 `ts_ops_before_priority_20261229.py`）：
  - 新增 `b128:ddqn_b128` / `b128:dqn_b128` / `b128:ddpg_b128` 作业（priority -30/-29/-28，先于路线A待测priority -10..及路线B priority 100+）。
  - 新增硬门控：任一 `b128_train` 尚未 `ever_started` 时，不启动任何 `train:*` 1500×4（含resume）；`pause_requests.json` 请求中的job在进程退出后自动标记 `PAUSED_FOR_PRIORITY`，不按FAILED重试；恢复时仅从自身 `last.pt` 加 `--resume`。
  - 路线A未完成期间，Route B并发上限保留为1（仅PPO继续运行；三组已安全暂停），避免占用路线A/路线C/未来Val-Seen容量；路线A完成后/路线C完成释放槽位时按调度自动填充等待的1500×4。
  - 每GPU最多2个本实验worker、总最多6；显存与槽位动态检查；从未触碰其他用户进程。
- `ts_safe_pauser.py`：轮询history/training_state/last.pt；仅当 `training_state.episode == history_last_episode == checkpoint_episode == N` 且N为100倍数、checkpoint可通过 torch.load 并含 `policy/optimizers/state/rng/replay/hist_sr` 时发SIGTERM；记录checkpoint SHA、历史一致性、进程退出确认。
- `ts_watchdog.py`：进度检查支持 `b128_train`，跳过 `PAUSED_FOR_PRIORITY`（不误判为训练异常）；修复 `updated_epoch`；保留5min watchdog及报告自动修复。
- `ts_state.py`：30min中文汇报与 `monitor/latest.md` 增加路线C重点区、路线B暂停/等待队列、分项ETA与优先级策略；现有会话定时任务更新为新prompt（不新建重复watchdog/scheduler/cron）。
- `ts_pilot/ts_pipeline`：继续调用原有autopilot；B128独立pipeline仅触发里程碑导出/推送，不启动新服务。

## 实际进程处置（2026-12-29 09:37 BJT）
- 保留继续运行（第二优先级、但已启动且不占满三组Batch128所需槽位）：PPO-LR5-Decay(1500×4) pid2816521 GPU1。
- 安全暂停（本实验自身1500×4，`PAUSED_FOR_PRIORITY`）：
  - TD3-T0：pid2823815，paused Ep200，checkpoint `.../K11-A-1500x4-TD3-T0/last.pt` SHA `7dd900eef9db21b2cd0c96e93e7ac6f342c155723279e5e7f96439f04cf34b80`，history 200行一致，SIGTERM wait0.6s，进程确认退出。
  - DDQN-D3：pid2825241，paused Ep200，checkpoint `.../K11-A-1500x4-DDQN-D3/last.pt` SHA `6df5469afa278059545747fc795c1669305068174e92c7d140dbe3f1314e148d`，history 200行一致，SIGTERM wait0.6s，进程确认退出。
  - SAC-S3：pid2823814，paused Ep200，checkpoint `.../K11-A-1500x4-SAC-S3/last.pt` SHA `98824fb1090cbc2476ff1a946fc66cb63577187fae394b82773e93a427b60a3c`，history 200行一致，SIGTERM wait0.4s，进程确认退出。
- 三组Batch128实际启动：DDQN-D3-B128 pid2837245 GPU1（09:34:16），DQN-B128 pid2838324 GPU2（09:35:13），DDPG-D2-B128 pid2841165 GPU2（09:37:32）；三组全部启动后方允许按资源恢复路线B。
- 未暂停/未重启/未触碰任何路线A有效测评及其他用户/其他实验进程；无kill -9。
