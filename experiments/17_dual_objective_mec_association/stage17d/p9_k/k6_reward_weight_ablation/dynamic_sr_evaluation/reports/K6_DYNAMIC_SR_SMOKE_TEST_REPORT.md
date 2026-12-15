# K6 动态SR评测器 Smoke Test 报告

日期：2026-12-15。所有 smoke 使用独立临时输出 `/data/citynav_mec/runs/p9_k/k6dyn_smoke`，不继承任何 Agent/Optimizer/Replay/历史SR至正式训练或评测。

## 1. 单元测试（全部通过）

命令：`python -I dynamic_sr_evaluation/tests/test_dynamic_sr_protocol.py` → `ALL_DYNAMIC_SR_TESTS_PASSED`

1. 空窗口：`sr_base=sr_est=0.5`；非空窗口按 `(sum+10)/(len+20)`，`SR_est=clip(sr_base,0.2,1.0)`，验证下限截断 0.2。
2. 逐步奖励恒等式：对成功/失败、不同累积时延，按训练 `kc.SRWeightedReward.step` 逐步累加，与 `a*S+b*(1-D/(80000*SR_est))` 一致（误差 <1e-9）。
3. journal 恢复：半条 JSON 尾行被截断，保留3条完整记录并重建窗口 `[1,0,1]`；故意篡改 `reward_online` 会触发一致性失败。

## 2. 连续任务序列 Smoke（Val-Seen 原始顺序前3条）

### 2.1 固定策略 min_latency（limit 1 → 追加半条损坏尾行 → resume limit 3）

- 任务0 `val_seen:01942`：`sr_base=0.5`，失败，D=1118.851 ms，reward_online=0.874826，reward_offline=0.874826，diff=0.0；任务后窗口 `[0]`。
- 模拟进程中断：向 journal 尾部追写 60 字节未完成 JSON 行；恢复时自动截断该半条记录，从 `order_idx=1` 继续，未将历史SR重置为0.5。
- 任务1 `val_seen:02273`：恢复窗口 `[0]` 后计算 `sr_base=0.476190`，成功，D=730.647 ms，reward=0.982738，diff=0.0；窗口 `[0,1]`。
- 任务2 `val_seen:00836`：`sr_base=0.5`（窗口 `[0,1]` → (1+10)/(2+20)=0.5），成功，D=972.867 ms，reward=0.978110，diff=0.0；窗口 `[0,1,1]`。
- 三条逐任务结果（success/failure/steps/d_sum_ms/service_count/expert_selection/model_selection）与旧固定0.5协议 journal 的对应任务逐项完全一致 → 固定策略等价性 smoke 通过。

### 2.2 K6-B-DQN ep4500 确定性策略（limit 1 → resume limit 2）

- 任务0 `val_seen:01942`：初始 `sr_base=0.5`，结果失败，D=1118.85 ms，与旧固定0.5协议该任务逐项一致（证明初始空窗口时间点两协议状态相同，评测代码路径一致）。
- 任务1 `val_seen:02273`：经任务0失败更新后 `sr_base=0.476190`；159维状态历史SR通道使用新值，成功，D=879.37 ms，而旧固定0.5协议下同一任务 D=1152.20 ms → 单步轨迹差异证明状态通道（索引128）实际影响冻结策略决策。
- 在线/离线奖励 diff 均为 0.0。
- `run_meta.json`：`params_sha_before == params_sha_after = 8a3852e8…176f`，`params_unchanged=true`；`state_dim=159`；`sr_base_state_index=128`。

## 3. 其他检查

- 状态构建源码审计：`k_common.build_state` 拼接 `[state17(127), cum_latency/10000, reward.sr_base]` 后为129维，再拼接30维预测器特征为159维；索引128对应 `reward.sr_base`。
- 评测器启动时打印/记录 `deployment_file`；Val-Unseen 设置 `MEC_POSITIONS_FILE=…/mec_positions_k10_all_tasks.json`。
- 多任务参数冻结校验和、非分片顺序、manifest 对齐、无重复/遗漏由评测器与 `k6dyn_analysis.py` 完成验证。
- 既有 K6/K6-B/K6-D 训练链路（DQN/SAC/TD3/DDPG/PPO）使用同一 `train_p9k6.py`，已完成 5000 Episode 有效训练与断点保存；本次新增四个 Run 从空目录随机初始化启动，effective_config 写入各自目录并记录配置差异。
- 所有 smoke 达标后启动正式训练与动态SR评测。
