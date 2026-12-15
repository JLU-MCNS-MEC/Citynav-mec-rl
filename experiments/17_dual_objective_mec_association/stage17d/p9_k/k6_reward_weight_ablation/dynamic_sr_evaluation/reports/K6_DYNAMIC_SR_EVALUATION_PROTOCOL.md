# K6 动态历史SR完整非分片闭环评测协议（k6_dynamic_sr_v1）

日期：2026-12-15。

## 1. 任务集与顺序

- Dev-300：`k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json`，300 条，SHA256 `a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239`，按文件原始顺序连续执行。
- Val-Seen：`06_closed_loop_success_rate/results/seed42/manifest.json` 中 `split=val_seen` 全部 2498 条，SHA256 `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`，按原始 manifest 顺序。
- Val-Unseen：同 manifest `split=val_unseen` 全部 2826 条，保持原始顺序；MEC 部署使用同源 `mec_positions_k10_all_tasks.json`（SHA256 `6f4593beff1c1b56c6f7480e10e6dcbe0a774c9094d588b4e4c99c2860525c42`），并在 journal 记录 `deployment_file`。Val-Seen/Dev-300 使用 official `mec_positions_k10.json`（SHA256 `19441011d609b4f2f4bca3f245fbc0ed280e36c80a3b3a13fe72c5fb95008ff2`）。
- 每个策略/checkpoint/任务集仅一个连续进程；禁止 `tasks[shard::2]`；不同方法/任务集可并行。

## 2. 动态历史SR上下文

- 每个 Run 独立空窗口，初始 `sr_base=0.5`、`SR_est=0.5`；不继承训练 `hist_sr`，Val-Seen 与 Val-Unseen 各自独立初始化。
- 第 i 个任务开始前，用前 i-1 个已完成任务最近100个成功的窗口计算：
  `sr_base_i=(sum(hist)+0.5*20)/(len(hist)+20)`，`SR_est_i=clip(sr_base_i,0.2,1.0)`，`scale=80000*SR_est_i`。
- 当前任务内部固定该上下文；任务结束后才 `hist.append(success)`（禁止当前任务成功泄漏到自身历史SR）。
- 159维状态严格继承训练构建：索引 0–126 为 state17（127维），索引 127 为 `cumulative_coll_latency_ms/10000`，**索引 128 为 `reward.sr_base`（未截断）**，索引 129–158 为预测器附加特征（30维）。状态使用未截断 `sr_base`；奖励分母使用截断 `SR_est`。
- K6-B：a=0.10,b=0.90；K6-D：a=0.30,b=0.70；D_ref=80000ms；逐步奖励与终止奖励保持 `kc.SRWeightedReward.step` 原实现，求和等于 `a*S+b*(1-D/(80000*SR_est))`。

## 3. 冻结与确定性

- 加载 `ckpt`，`make_agents_p9` 构建网络并载入 policy 参数；不加载/不写入 Replay；不调用任何更新；不更新 Optimizer/Target。
- 动作规则与既有评测一致：DQN/TD3/DDPG 使用掩码 `argmax`；SAC/PPO 使用 `masked_softmax` 的 `argmax`（`act_p9(..., explore=False)`）。DQN/确定性策略与 RNG 无关，`task_seed=42`。
- 评测前后对全部网络参数计算 SHA256 校验和并写入 `run_meta.json`，必须相等（`params_unchanged=true`）。

## 4. 逐任务 journal 与断点恢复

- 输出：`/data/citynav_mec/runs/p9_k/k6dyn_eval/{family}/{split}/{method}/journal.jsonl`、`run_meta.json`、`complete.json`、`DONE`。
- 每条记录包含：protocol、split、method、algorithm、checkpoint 路径与 SHA256、manifest SHA256、reward 配置、`order_idx`（原始顺序索引）、`episode_id`、`index`、`map`、`sr_base_start`、`sr_est_start`、`hist_len_start`、`hist_sum_start`、`hist_window_after`（任务完成后的窗口）、`hist_len_after`、`hist_sum_after`、`reward_online`、`reward_offline`、`reward_diff`、success/failure、steps、d_sum_ms、regret、expert_selection、model_selection、task_seed、deployment_file 等。
- 恢复：读取已完成 journal，若末尾存在未写完整行则先截断到最后一个完整换行；验证 `order_idx` 与 `episode_id/index` 连续对齐 manifest；由已完成任务的 success 重建最近100成功窗口，并校验每一行保存的 `sr_base_start/sr_est_start`、`hist_window_after` 和 `reward_online` 与离线重算一致；从下一个未完成任务继续，禁止重置为0.5，禁止跳过未完整保存的任务。
- 在线奖励用训练同款 `reward.step` 逐步累加；离线奖励由 `success,d_sum_ms,SR_est_start` 计算公式重算，要求误差 < 1e-5（实际 smoke 与单元测试为 0.0）。完成时再对全 journal 做一次校验并写 `complete.json`。

## 5. 指标与参考奖励

四主指标（全部任务，包含失败任务）：
1. Average Reward：按当前配置奖励计算的平均 Episode Reward（K6-B 0.10/0.90；K6-D 0.30/0.70）。
2. SR = 成功任务数 / 任务总数，展示为百分比。
3. Average Cumulative E2E = 所有任务累积 E2E 平均（ms）。
4. SR-weighted Average Cumulative E2E = 平均累积 E2E / SR（SR 为0–1小数；SR=0 记 N/A）。

交叉/参考指标：
- Reference_B = 对同一轨迹依次使用动态 SR_est 按 `0.1S+0.9[1-D/(80000*SR_est)]` 计算的均值（K6-B 的 Actual Reward）。
- Reference_D = 同一轨迹动态 SR_est 按 `0.3S+0.7[1-D/(80000*SR_est)]` 计算的均值（K6-D 的 Actual Reward）。
- Fixed Reference = 与任务顺序无关的 `0.1S+0.9(1-D/80000)` 均值（另附 `fixed_ref_d=0.3S+0.7(1-D/80000)` 供分析）。
- K6-B 与 K6-D 的轨迹均离线计算 Reference_B 与 Reference_D 交叉评价，不用于训练或 checkpoint 选择。

## 6. 固定策略复用

三种固定策略（min_latency、max_quality、weighted05）不读取159维状态/历史SR，选择规则与历史实现一致。复用旧 Val-Seen/Val-Unseen 双片 journal 的逐任务结果前，需完成源码与配置等价审计及逐任务复跑比对（见 `K6_FIXED_STRATEGY_REUSE_AUDIT.md`）；复用后按原始 manifest 顺序重算 K6-B 与 K6-D 动态历史SR奖励与四指标。若等价不成立则重新执行完整非分片 Run。
