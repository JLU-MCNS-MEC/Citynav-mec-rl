# K6-B Val-Unseen 闭环评测协议

日期：2026-12-15。

## 1. 任务与 checkpoint

- 任务：`06_closed_loop_success_rate/results/seed42/manifest.json` 中
  `split=val_unseen` 的全部 **2826** 条任务（manifest SHA
  `2da37816…123446`），保持 manifest 原始顺序。
- DRL 算法使用与 Val-Seen **完全相同的 checkpoint**：
  DQN ep4500、SAC ep4500、TD3 ep1000、DDPG ep4500、PPO ep4500；
  固定策略同样为 min_latency、max_quality、weighted05。
- 评测器 `scripts/k6b_eval.py`：冻结策略、159 维、`kc.K2Env` +
  `env500.json` + `stage14r` 五专家池 + stage14 归一化 + extra_uav_ms；
  DQN greedy；SAC/PPO/TD3/DDPG 使用 `act_p9 explore=False` 确定动作；
  策略状态的历史SR通道固定共同先验 0.5（与 Val-Seen 协议一致）。
- 双片区沿用 P9-G 确定性交错分片 `tasks[shard::2]`：2826 条均分，
  shard0/shard1 各 1413 条；合并按 `episode_id` 去重、按原 manifest
  顺序重排并校验 2826/2826 唯一、0 重复、0 缺失。

## 2. MEC 部署

历史 `mec_positions_k10.json`（official）仅包含 24 张 Val-Seen 地图；
Val-Unseen 的 2826 条任务分布在另外 4 张地图：birmingham_block_5、
cambridge_block_2、cambridge_block_3、cambridge_block_10。

使用同源阶段 2 均匀部署文件 `mec_positions_k10_all_tasks.json`
（SHA256 `6f4593beff1c1b56c6f7480e10e6dcbe0a774c9094d588b4e4c99c2860525c42`）：
- 24 张共享地图的 10 节点位置与 official `mec_positions_k10.json`
  逐项完全相同（已校验）；
- 上述 4 张 Val-Unseen 地图由同一规则（可通行区规则网格均匀部署、10 节点、
  5 种专家模型各重复两次、500 m 覆盖、120 m 最小间距尽量满足）生成。
- 专家模型池、计算能力、通信/时延/能耗模型与 Val-Seen 完全一致。
该选择在评测记录中写入 `deployment_file` 字段，并在最终报告中说明。

## 3. 四指标与 K6-B 奖励

与 Val-Seen 相同：
1. Average Reward：按原始 Val-Unseen 任务顺序离线顺序计算的 K6-B 奖励
   （0.10/0.90，D_ref=80000，最近100 Beta先验0.5/权重20，截断[0.2,1.0]）；
   所有方法从空窗口相同先验开始。
2. SR = 成功任务数 / 2826。
3. Average Cumulative E2E = 全部任务（含失败）累积 E2E 平均值。
4. SR-weighted Average Cumulative E2E = 平均累积 E2E / SR（SR 用 0–1 小数）。
辅助 Fixed Reference Reward = 0.1S+0.9(1−D/80000)。

## 4. 执行与产出

三卡动态调度，每卡最多2个评测进程（单评测约 5.8–11.9 GB，受显存限制）；
两份 shard journal 落盘 `/data/citynav_mec/runs/p9_k/k6b_eval/val_unseen/<method>/shard{0,1}/`。
全部完成后自动合并、校验并生成：
`k6b_val_unseen_8methods_metrics.csv`、`K6B_VAL_UNSEEN_FIVE_ALGORITHMS_RESULTS.md`、
`K6B_VAL_UNSEEN_FIXED_STRATEGIES_RESULTS.md`、
`K6B_VAL_UNSEEN_COMPREHENSIVE_COMPARISON.md`、
`K6B_VAL_SEEN_VS_UNSEEN_COMPARISON.md`、`k6b_val_unseen_8methods_4metrics.png/pdf`、
五算法四指标图及 Seen/Unseen 对比图。
