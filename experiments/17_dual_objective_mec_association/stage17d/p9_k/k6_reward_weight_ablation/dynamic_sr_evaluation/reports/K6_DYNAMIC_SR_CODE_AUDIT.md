# K6 动态历史SR代码审计

日期：2026-12-15。分支 `exp/citynav-mec-fixed50m-topdown`；审计基线提交 `91cf5fabe`。

## 1. 奖励函数（严格继承 `p9_k/scripts/k_common.py`）

`SRWeightedReward`（约行50–90）：
- 字段：`a=success_weight`、`b=delay_weight`、`d_upper=80000`、`window=100`、`hist=deque(maxlen=100)`。
- `begin_episode()`：`sr_base=(sum(hist)+0.5*20)/(len(hist)+20)`；`sr_est=np.clip(sr_base,0.2,1.0)`；`scale=d_upper*sr_est`；`d_prev=0`。空窗口 `sum=0,len=0` → `sr_base=sr_est=0.5`。
- `end_episode(success)`：把当前任务成功标志 append 到窗口（任务结束后才调用）。
- `step(d_new,done,success)`：`f=b*(1-d/scale)`，`r=f-f_prev`，`term=(b+a*1[success]) if done else 0`；逐步和 = `a*S+b*(1-D/(80000*sr_est))`。
- 训练与评测均通过 `--mu-eta 0` 使用 `SRWeightedReward`，`MuController.mu=0`，无拉格朗日项；`state_mode=pred`，不涉及164维。

## 2. 159维状态与历史SR索引

- `src/state17.py`：`STATE17_DIM=127`，布局 `[0:74] Stage16, [74] 剩余能量, [75] 已耗能量, [76] remaining/1e5, [77:87] 候选时延/d_max, [87:97] 能耗成本/预算, [97:107] deadline mask, [107:117] coverage mask, [117:127] feasible mask`。
- `p9_k/scripts/k_common.py::build_state`：`s129 = [state17(127), cumulative_coll_latency_ms/10000, reward.sr_base]` → 索引 **127 = cum_latency/10000，128 = reward.sr_base（未截断）**。
- `mode="pred"` 追加30维：动作概率20维（索引129–148）、一致性4维（149–152）、分歧1维（153）、质量先验5维（154–158），总计 127+2+30=159。
- 状态使用未截断 `reward.sr_base`；奖励分母使用截断 `SR_est`。历史窗口及更新时机在状态与奖励之间共享，不修改定义。

## 3. 训练配置与 checkpoint

- 训练入口 `k6_reward_weight_ablation/scripts/train_p9k6.py`，算法 `dqn|ppo|sac|ddpg|td3`，`--state-mode pred --episodes 5000 --schedule 4000 --mu-eta 0 --reward-a … --reward-b … --save-every 100`。
- K6-B 权重 0.10/0.90；K6-D 权重 0.30/0.70。K6-D-SAC/TD3/DDPG/PPO 本次从空目录启动（无 `--resume`，无加载 K6-B/K5/K7 参数）；有效配置写入 `effective_config.json` 并将在 `K6D_FIVE_ALGORITHMS_EFFECTIVE_CONFIG.md` 对照 K6-B。
- checkpoint 每100 Episode 原子保存 `last.pt`，每500保存 `stage_{500..5000}.pt`；包含 policy/optimizer/replay/PPO rows/RNG/hist_sr/task positions；恢复时恢复 `hist_sr` 而非重置0.5。
- 原 K6-D-DQN 位于 `/data/citynav_mec/runs/p9_k/k6_ext/D_dqn`（DONE 已存在，保留不重训）；新四个 Run 位于 `/data/citynav_mec/runs/p9_k/k6d_ext/D_{sac,td3,ddpg,ppo}`。

## 4. 评测器冻结与动态SR实现

`dynamic_sr_evaluation/scripts/k6dyn_eval.py`（协议 `k6_dynamic_sr_v1`）：
- 单进程顺序读取 manifest 任务，无分片参数；空窗口创建 `SRWeightedReward`，逐任务 `begin_episode()` → 状态构建（159维、索引128动态 sr_base）→ 冻结网络确定性动作 → 逐 step `reward.step` → `end_episode(success)`。
- 加载 checkpoint 的 policy 参数；不构建 Replay、不调用更新函数、不执行反向传播；评测前后对所有网络参数张量计算 SHA256 校验和验证不变。
- 逐任务记录 `order_idx/episode_id/index/sr_base_start/sr_est_start/hist_window_after/reward_online/reward_offline` 等；`read_and_validate_journal` 在启动与结束时验证连续顺序、历史SR重建、历史窗口、在线/离线奖励一致（<1e-5）。
- 断点恢复：截断未完成尾行，重建最近100成功窗口，从下一未完成任务继续；不在 run 内重置历史窗口。
- 固定策略分支复用同一动态历史/奖励协议，供等价性 smoke 与可选重跑；正式固定策略优先复用旧结果并离线重算（见固定策略复用审计）。

## 5. 输入 SHA 核验（已核对）

| 项目 | SHA256 |
|---|---|
| Val manifest | `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446` |
| Dev-300 manifest | `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239` |
| official deployment (24 maps) | `19441011d609b4f2f4bca3f245fbc0ed280e36c80a3b3a13fe72c5fb95008ff2` |
| all-tasks deployment (28 maps) | `6f4593beff1c1b56c6f7480e10e6dcbe0a774c9094d588b4e4c99c2860525c42` |
| old selected DQN ep4500 | `8f424a4bca2a…`（与manifest匹配） |
| old selected SAC ep4500 | `3afbbf547466…`（匹配） |
| old selected TD3 ep1000 | `237bfbce2484…`（匹配） |
| old selected DDPG ep4500 | `cff2b241fc9c…`（匹配） |
| old selected PPO ep4500 | `9a8847a1a3ae…`（匹配） |

旧选中 manifest：`/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json`；旧 Val-Seen/Val-Unseen 固定策略 journal 完整（每策略 2498/2826 条，shard0+shard1 合并后0重复0缺失）。历史固定0.5结果与旧报告/图片全部保留不覆盖。
