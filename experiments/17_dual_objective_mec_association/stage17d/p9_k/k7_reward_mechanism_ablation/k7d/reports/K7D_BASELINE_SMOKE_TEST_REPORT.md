# K7-D 基线 Smoke Test 报告

日期：2026-12-16。

## 1. 固定策略Max-Quality-Pure Smoke（Val-Seen前3条，临时目录）

命令：`k7d_eval.py --split val_seen --method smoke_fixed_max_quality_pure --policy max_quality_pure --device cuda:2 --limit 3`，输出 `/data/citynav_mec/runs/p9_k/k7d_smoke`。

- 3条任务均正常完成，`protocol=k7d_dynamic_sr_v1`、reward_a=0.3、reward_b=0.7、reward_formula固定分母无历史SR。
- 逐任务 `reward_online` vs `reward_offline` 差分别为 -1.1e-16、+1.1e-16、+2.2e-16；`sr_base_start` 依次0.5、0.52381、0.54545（历史SR状态窗口按成功结果更新，但奖励不使用该SR）。
- 专家/节点选择记录正常；未发生除零/NaN。

## 2. K7-D训练器五算法Smoke

详见 `K7D_UNIT_TEST_REPORT.md` 第2节：DQN/SAC/TD3/DDPG/PPO各1 Episode真实环境smoke全部通过，`reward_identity_diff`≤1.1e-16，`buffer_reward_matches_log=True`，state_dim=159，mechanism=D、reward_a=0.3、reward_b=0.7。

## 3. 资源与初始化检查

- 启动前nvidia-smi确认GPU0/1/2可用显存约32GB/32GB/31.4GB；其他用户仅系统gnome进程约506MiB，未触碰。
- 5个K7-D训练Run从空目录独立启动（无--resume，无加载K6/K7历史权重），effective_config写入实际机制与权重；Max-Quality-Pure正式评测使用独立输出目录，不覆盖旧日志。
