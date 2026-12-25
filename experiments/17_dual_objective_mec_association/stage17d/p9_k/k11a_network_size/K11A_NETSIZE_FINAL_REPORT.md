# K11-A-NetSize — 最终实验报告（Final Report）

- 实验名称：**K11-A-NetSize**（网络容量及隐藏层结构敏感性对照实验）
- 生成时间：2026-12-26 04:24:28（北京时间）
- 实验范围：严格训练型敏感性实验。仅改变隐藏层宽度（双隐藏层 [128,128]、[256,128]；原始 [256,256] 复用前 4000 Episode）与训练长度（统一 4000 Episode，LR/epsilon 调度周期仍为 4000）；**不开展任何闭环验证**（无 Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略测试），**不重新训练原始 256-256**，不训练其他算法/结构，不续训 >4000，不改奖励、状态、环境、冻结专家/预测器、任务顺序、batch/replay/warmup/gamma/n-step/policy delay/SAC 温度设置。
- 基线来源：原 K11-A 衰减学习率版本 [256,256] 前 4000 Episode（历史 key dqn 实际为 Double DQN；DDQN 实现经 `updates_p9.dqn_target` 核实为在线 Q 选动作、目标 Q 估值；FixedLR 数据未使用）。

## 0. 最终回复摘要（17 项）

1. **8 个训练进程实际完成情况**：N1 K11-A-NetSize-128-128-DDQN：完成；N2 K11-A-NetSize-128-128-DDPG：完成；N3 K11-A-NetSize-128-128-TD3：完成；N4 K11-A-NetSize-128-128-SAC：完成；N5 K11-A-NetSize-256-128-DDQN：完成；N6 K11-A-NetSize-256-128-DDPG：完成；N7 K11-A-NetSize-256-128-TD3：完成；N8 K11-A-NetSize-256-128-SAC：完成。全部 8 组均独立从 Episode 0 随机初始化，完成 4000 Episode（共 32000 Episode）。
2. **每个训练任务实际用时**：N1 K11-A-NetSize-128-128-DDQN：2.58 h；N2 K11-A-NetSize-128-128-DDPG：2.97 h；N3 K11-A-NetSize-128-128-TD3：2.53 h；N4 K11-A-NetSize-128-128-SAC：2.31 h；N5 K11-A-NetSize-256-128-DDQN：3.03 h；N6 K11-A-NetSize-256-128-DDPG：3.06 h；N7 K11-A-NetSize-256-128-TD3：2.61 h；N8 K11-A-NetSize-256-128-SAC：1.99 h。原始 [256,256] 复用的历史前 4000 用时（参考）：DDQN 2.76 h；DDPG 2.83 h；TD3 1.74 h；SAC 1.67 h。
3. **总实验运行时间**：训练调度自 2026-12-25 20:32:52 到 ALL_TRAIN_DONE 2026-12-26 03:37:47，墙钟约 7.08 h；含前置审计/smoke/分析/绘图/报告/推送的总实验用时见 finalize 记录（约 0.4–0.7 h 收尾）。
4. **三种网络结构参数量（实际 PyTorch 统计）**：QNet [256,256]=109,322 / [128,128]=38,282 / [256,128]=75,146；ActorCritic17 保留原 pi+v 附加头，完整网络 = 109,579 / 38,411 / 75,275，其中动作路径 body+pi = 109,322 / 38,282 / 75,146；单次决策理论 MACs/FLOPs（MAC=2 FLOPs 约定，DDQN 在线 Q / DDPG/TD3/SAC Actor 动作路径）及相对于 [256,256] 的下降见 `audit/network_parameter_comparison.csv` 与第 2 节。

5. **四种算法在三种结构下的奖励对比（末 500 Episode 平均奖励 / 全 4000 平均）**：
   - **DDQN**：[256-256] late500=0.6526（1-4000=0.5887，Δ=+0.1072）；[128-128] late500=0.6522（1-4000=0.5920，Δ=+0.1059）；[256-128] late500=0.6651（1-4000=0.5928，Δ=+0.1166）
   - **DDPG**：[256-256] late500=0.6619（1-4000=0.6120，Δ=+0.1134）；[128-128] late500=0.6481（1-4000=0.6050，Δ=+0.1039）；[256-128] late500=0.6468（1-4000=0.6020，Δ=+0.1024）
   - **TD3**：[256-256] late500=0.6524（1-4000=0.6046，Δ=+0.1025）；[128-128] late500=0.6837（1-4000=0.6148，Δ=+0.1361）；[256-128] late500=0.6545（1-4000=0.6044，Δ=+0.1050）
   - **SAC**：[256-256] late500=0.7001（1-4000=0.6694，Δ=+0.1097）；[128-128] late500=0.6870（1-4000=0.6672，Δ=+0.0783）；[256-128] late500=0.6835（1-4000=0.6674，Δ=+0.1065）

6. **四种算法在三种结构下的 SR 对比（末 500 Episode SR）**：
   - **DDQN**：[256-256] SR=49.60%（Δ=+4.80 pp）；[128-128] SR=54.20%（Δ=+6.20 pp）；[256-128] SR=51.00%（Δ=+1.80 pp）
   - **DDPG**：[256-256] SR=52.00%（Δ=+5.20 pp）；[128-128] SR=49.80%（Δ=+5.00 pp）；[256-128] SR=47.60%（Δ=+0.80 pp）
   - **TD3**：[256-256] SR=36.40%（Δ=-11.40 pp）；[128-128] SR=37.80%（Δ=-9.80 pp）；[256-128] SR=35.80%（Δ=-11.80 pp）
   - **SAC**：[256-256] SR=40.40%（Δ=+0.60 pp）；[128-128] SR=41.40%（Δ=+3.20 pp）；[256-128] SR=42.60%（Δ=+6.80 pp）

7. **四种算法在三种结构下的成功平均单步时延对比（末 500 Episode L_success，ms）**：
   - **DDQN**：[256-256] L_success=128.43 ms（相对早期降低 47.88 ms）；[128-128] L_success=131.59 ms（相对早期降低 46.09 ms）；[256-128] L_success=126.32 ms（相对早期降低 51.01 ms）
   - **DDPG**：[256-256] L_success=131.01 ms（相对早期降低 45.87 ms）；[128-128] L_success=138.79 ms（相对早期降低 36.05 ms）；[256-128] L_success=133.13 ms（相对早期降低 43.74 ms）
   - **TD3**：[256-256] L_success=125.73 ms（相对早期降低 49.61 ms）；[128-128] L_success=112.59 ms（相对早期降低 63.83 ms）；[256-128] L_success=127.46 ms（相对早期降低 46.58 ms）
   - **SAC**：[256-256] L_success=106.69 ms（相对早期降低 49.50 ms）；[128-128] L_success=110.05 ms（相对早期降低 36.51 ms）；[256-128] L_success=112.80 ms（相对早期降低 45.92 ms）

8. **奖励提升幅度及训练稳定性**：
   - [256-256] DDQN：ΔReward=+0.1072（+19.66%），后期 M100 std=0.0188，趋势斜率=+0.000054/ep，最大回撤=0.0395，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-256] DDPG：ΔReward=+0.1134（+20.68%），后期 M100 std=0.0164，趋势斜率=+0.000046/ep，最大回撤=0.0329，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-256] TD3：ΔReward=+0.1025（+18.63%），后期 M100 std=0.0090，趋势斜率=+0.000023/ep，最大回撤=0.0294，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-256] SAC：ΔReward=+0.1097（+18.58%），后期 M100 std=0.0068，趋势斜率=+0.000000/ep，最大回撤=0.0391，分类：高奖励且相对稳定（high reward, relatively stable）。
   - [128-128] DDQN：ΔReward=+0.1059（+19.39%），后期 M100 std=0.0143，趋势斜率=+0.000040/ep，最大回撤=0.0315，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [128-128] DDPG：ΔReward=+0.1039（+19.09%），后期 M100 std=0.0110，趋势斜率=+0.000018/ep，最大回撤=0.0400，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [128-128] TD3：ΔReward=+0.1361（+24.85%），后期 M100 std=0.0127，趋势斜率=+0.000038/ep，最大回撤=0.0252，分类：高奖励但仍持续上升（high reward, still rising）。
   - [128-128] SAC：ΔReward=+0.0783（+12.87%），后期 M100 std=0.0090，趋势斜率=-0.000005/ep，最大回撤=0.0523，分类：高奖励且相对稳定（high reward, relatively stable）。
   - [256-128] DDQN：ΔReward=+0.1166（+21.26%），后期 M100 std=0.0167，趋势斜率=+0.000052/ep，最大回撤=0.0304，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-128] DDPG：ΔReward=+0.1024（+18.81%），后期 M100 std=0.0107，趋势斜率=+0.000016/ep，最大回撤=0.0390，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-128] TD3：ΔReward=+0.1050（+19.11%），后期 M100 std=0.0096，趋势斜率=+0.000024/ep，最大回撤=0.0263，分类：低奖励但曲线稳定（lower reward, relatively stable）。
   - [256-128] SAC：ΔReward=+0.1065（+18.45%），后期 M100 std=0.0072，趋势斜率=-0.000007/ep，最大回撤=0.0471，分类：高奖励且相对稳定（high reward, relatively stable）。
   - 注：不能仅以标准差较小判定收敛更好；需结合奖励水平、趋势斜率（高奖励仍上升 vs 高奖励稳定 vs 低奖励稳定 vs 后期退化）与最大回撤。

9. **网络结构对算法区分度的影响**：
   - [256-256] 四算法末500奖励：DDQN=0.6526、DDPG=0.6619、TD3=0.6524、SAC=0.7001；最高-最低=0.0477，四算法标准差=0.0196；SR 极差=15.60 pp；L_success 极差=24.32 ms。
   - [128-128] 四算法末500奖励：DDQN=0.6522、DDPG=0.6481、TD3=0.6837、SAC=0.6870；最高-最低=0.0390，四算法标准差=0.0177；SR 极差=16.40 pp；L_success 极差=28.74 ms。
   - [256-128] 四算法末500奖励：DDQN=0.6651、DDPG=0.6468、TD3=0.6545、SAC=0.6835；最高-最低=0.0367，四算法标准差=0.0138；SR 极差=15.20 pp；L_success 极差=20.34 ms。
   - 但各算法自身后期波动（M100 标准差）亦需同时考虑：见 `data/algorithm_distinction_by_structure.csv` 与 `data/algorithm_pairwise_reward_diff_by_structure.csv`；不能仅凭图形视觉差异判断。

10. **网络结构对策略坍塌的影响**：
   - **DDQN**：[128-128] 后期 collapse比例=0.1380（基线 0.0760），归一化熵=0.5314（基线 0.5842），max share=0.5388；[256-128] 后期 collapse比例=0.1220（基线 0.0760），归一化熵=0.5521（基线 0.5842），max share=0.5163。
   - **DDPG**：[128-128] 后期 collapse比例=0.2580（基线 0.1880），归一化熵=0.4349（基线 0.4793），max share=0.6180；[256-128] 后期 collapse比例=0.2620（基线 0.1880），归一化熵=0.4304（基线 0.4793），max share=0.6292。
   - **TD3**：[128-128] 后期 collapse比例=0.3000（基线 0.3000），归一化熵=0.3991（基线 0.3907），max share=0.6611；[256-128] 后期 collapse比例=0.3000（基线 0.3000），归一化熵=0.3984（基线 0.3907），max share=0.6509。
   - **SAC**：[128-128] 后期 collapse比例=0.3440（基线 0.2460），归一化熵=0.3601（基线 0.4285），max share=0.6415；[256-128] 后期 collapse比例=0.1320（基线 0.2460），归一化熵=0.5759（基线 0.4285），max share=0.4770。
   - 说明：动作集中统计沿用 K11-A-FixedLR 方法（model_selection 10 节点计数；collapse 定义 max_share≥0.8 或归一化熵≤0.3）；集中选择可能由可行 MEC 集合受限造成，不等同于策略坍塌；详见第 5 节与 `data/action_concentration_12groups.csv`。

11. **每种算法值得保留的网络结构及理由（按各算法独立结果，非四算法平均）**：DDQN → [256,128]；DDPG → [128,128]；TD3 → [128,128]；SAC → [128,128]。具体理由（奖励、SR、时延、参数量/理论计算量）见第 7 节逐算法分析；该推荐仅基于当前单 seed 训练指标，最终应结合部署算力预算与多 seed 验证决策。
12. **GPU 实际调度情况**：3×RTX 5090（GPU0/1/2）。PPO-A/B/C 闭环评测优先；NetSize 调度器每 3 分钟检查资源、任务完成立即尝试接续，每卡最多 2 个新增任务、总并发最多 6，并在 PPO 评测活跃时保留至少一张 GPU 具有 ≥10000 MiB 空闲显存供 PPO 后续 Val-Seen 动态调度。全程未终止/修改 PPO 或其他用户进程。实际任务 GPU/PID/启动记录见 `ops/state.json`、`ops/RECOVERY_LOG.md`。
13. **异常和自动恢复记录**：RECOVERY_LOG 共 107 行；watchdog 异常记录见 `ops/watchdog_anomalies.jsonl`；详细记录如下（最近 15 条）。
   - `2026-12-26 00:25:31 N8 exited before any checkpoint (['cuda_oom', 'traceback']); archived 1 entries to /data/citynav_mec/runs/p9_k/k11a_network_size/runs/_failed_backup_N8_attempt2_20261226_002531; queued fresh retry`
   - `2026-12-26 00:27:32 N1 DONE verified`
   - `2026-12-26 00:27:33 N8 K11-A-NetSize-256-128-SAC launched fresh pid=1177436 gpu=0 attempts=3`
   - `2026-12-26 00:27:33 LAUNCH batch ['N8'] (running=3, ppo_active=False)`
   - `2026-12-26 00:30:34 N5 K11-A-NetSize-256-128-DDQN launched fresh pid=1184236 gpu=1 attempts=1`
   - `2026-12-26 00:30:34 LAUNCH batch ['N5'] (running=4, ppo_active=False)`
   - `2026-12-26 00:33:36 N6 K11-A-NetSize-256-128-DDPG launched fresh pid=1190836 gpu=2 attempts=1`
   - `2026-12-26 00:33:36 LAUNCH batch ['N6'] (running=5, ppo_active=False)`
   - `2026-12-26 00:43:12 N7 DONE verified`
   - `2026-12-26 00:56:21 N2 DONE verified`
   - `2026-12-26 01:33:04 WATCHDOG autopilot_restart: autopilot process dead pid=691001 | action=new_autopilot_pid=1328802`
   - `2026-12-26 02:27:27 N8 DONE verified`
   - `2026-12-26 03:32:43 N5 DONE verified`
   - `2026-12-26 03:37:47 N6 DONE verified`
   - `2026-12-26 03:37:47 ALL 8 NetSize training tasks DONE (32000 episodes)`
14. **最终 Git commit SHA**：`dfca3ae3207691ce338f9654005e0b642c4b034a`。
15. **最终报告 GitHub 链接**：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_network_size/K11A_NETSIZE_FINAL_REPORT.md`（本文件；`K11A_NETSIZE_FINAL_REPORT.md`）。
16. **全部图片 GitHub 链接**（位于 `plots/`，PNG≥300dpi + PDF + 源数据 CSV）：
   - Fig1: `plots/fig1_three_structures_3x3_m100.png` / `plots/fig1_three_structures_3x3_m100.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig2: `plots/fig2_reward_struct_compare_2x2.png` / `plots/fig2_reward_struct_compare_2x2.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig3: `plots/fig3_sr_struct_compare_2x2.png` / `plots/fig3_sr_struct_compare_2x2.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig4: `plots/fig4_latency_struct_compare_2x2.png` / `plots/fig4_latency_struct_compare_2x2.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig5: `plots/fig5_twelve_groups_reward_m100.png` / `plots/fig5_twelve_groups_reward_m100.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig6a: `plots/fig6a_fig1_reward_zoom.png` / `plots/fig6a_fig1_reward_zoom.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig6b: `plots/fig6b_fig2_reward_zoom.png` / `plots/fig6b_fig2_reward_zoom.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig6c: `plots/fig6c_fig5_reward_zoom.png` / `plots/fig6c_fig5_reward_zoom.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig7: `plots/fig7_action_selection_heatmaps_3x4.png` / `plots/fig7_action_selection_heatmaps_3x4.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
   - Fig8: `plots/fig8_network_capacity_vs_performance.png` / `plots/fig8_network_capacity_vs_performance.pdf`；source: `plots/source/`（见 `plots/plots_manifest.json`）
17. **完整训练记录及统计 CSV 链接**：
   - `audit/network_parameter_comparison.csv`；`audit/config_consistency_audit.csv`；`audit/controlled_variables.csv`；`audit/baseline_source_manifest.csv`；`audit/training_consistency_audit.csv`；`data/window_metrics_12groups.csv`；`data/training_improvements_12groups.csv`；`data/m100_curves_all12.csv`；`data/algorithm_distinction_by_structure.csv`；`data/algorithm_pairwise_reward_diff_by_structure.csv`；`data/action_concentration_12groups.csv`；`data/action_heatmap_bins.csv`；`data/network_capacity_performance.csv`；`data/analysis_summary.json`；`hidden_128_128/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,training_audit.json,checkpoint_manifest.csv,run_meta.json}`；`hidden_256_128/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,training_audit.json,checkpoint_manifest.csv,run_meta.json}`；`baseline_256_256/{ddqn,ddpg,td3,sac}/{history.jsonl.gz,effective_config.json,reuse_source.json}`

## 1. 实验设计、审计与未改变变量

- **训练任务（N1–N8）**：N1–N4 为 [128,128] × DDQN/DDPG/TD3/SAC；N5–N8 为 [256,128] × DDQN/DDPG/TD3/SAC。每任务独立随机初始化（Episode 0），4000 Episode，seed 42，相同任务采样顺序、冻结专家/预测器、159 维状态、原始 K11-A 衰减学习率与 epsilon 调度。
- **配置/控制变量审计**：`audit/CONFIG_CONSISTENCY_AUDIT.md`、`audit/controlled_variables.csv`、`audit/config_consistency_audit.csv` — 与原始 K11-A 四算法 effective_config 逐项比对，除隐藏层宽度与总训练长度 4000（LR/epsilon 调度周期仍 4000）及标识字段外，其余键值完全一致；未使用 FixedLR。
- **网络结构与参数审计**：`audit/NETWORK_ARCHITECTURE_AUDIT.md`、`audit/network_parameter_comparison.csv` — 独立网络类 `netsize_nets.QNetNetSize/ActorCriticNetSize`；[256,256] 与原 `QNet17/ActorCritic17` `state_dict` 键完全一致且同权重前向输出最大误差 0.0；理论参数量 [256,256]=109,322、[128,128]=38,282、[256,128]=75,146。
- **Baseline 复用审计**：`audit/ORIGINAL_BASELINE_REUSE_AUDIT.md`、`audit/baseline_source_manifest.csv` — 原始四算法历史文件 SHA256 核验通过，完整历史 5000 行；**严格仅取前 4000 行**（Episode 1–4000），未使用 5000 尾部，未使用 FixedLR；四算法 task 顺序一致；LR/epsilon/reward 公式核验通过。
- **训练一致性审计**：`audit/TRAINING_CONSISTENCY_AUDIT.md` — 12 组 ×4000=48,000 条 Episode 记录；无重复/缺失；奖励恒等误差、L_i 恒等误差、LR/epsilon 调度误差均通过；任务顺序 12 组对齐与 PPO 隔离见审计。
- **Smoke/单元测试**：`reports/SMOKE_TEST_REPORT.md` — 11 组单元/静态测试 + 8 个配置实际环境 CPU smoke（1 Episode，临时目录，warmup/batch 仅 smoke 覆盖）全部通过；覆盖网络前向/反向、Online/Target 匹配、DDQN Double target、DDPG 离散更新、TD3 policy delay、SAC 自动温度、非法 action 屏蔽、原始奖励一致、1/1000/2000/3000/4000 LR/epsilon 调度、checkpoint/replay/optimizer 保存恢复、目录/进程隔离、PPO 未受影响。

## 2. 网络参数量、理论决策复杂度与部署/训练区分

| Algorithm | Hidden | QNet params | Actor full (pi+v) | Actor action path | Single Critic | Online network params | Target network params | Total training network params | Deployment decision params | Decision MACs | Decision FLOPs | Online reduction | Deployment param reduction | FLOPs reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | [256,256] | 109,322 |  |  |  | 109,322 | 109,322 | 218,644 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| DDPG | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 218,901 | 218,901 | 437,802 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| TD3 | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 328,223 | 328,223 | 656,446 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| SAC | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 328,223 | 218,644 | 546,867 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| DDQN | [128,128] | 38,282 |  |  |  | 38,282 | 38,282 | 76,564 | 38,282 | 38,016 | 76,032 | 64.98% | 64.98% | 65.06% |
| DDPG | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 76,693 | 76,693 | 153,386 | 38,282 | 38,016 | 76,032 | 64.96% | 64.98% | 65.06% |
| TD3 | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 114,975 | 114,975 | 229,950 | 38,282 | 38,016 | 76,032 | 64.97% | 64.98% | 65.06% |
| SAC | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 114,975 | 76,564 | 191,539 | 38,282 | 38,016 | 76,032 | 64.97% | 64.98% | 65.06% |
| DDQN | [256,128] | 75,146 |  |  |  | 75,146 | 75,146 | 150,292 | 75,146 | 74,752 | 149,504 | 31.26% | 31.26% | 31.29% |
| DDPG | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 150,421 | 150,421 | 300,842 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |
| TD3 | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 225,567 | 225,567 | 451,134 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |
| SAC | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 225,567 | 150,292 | 375,859 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |

- 约定：MACs = Σ Linear(in×out) for one sample；FLOPs = 2 × MACs；不计 bias/ReLU/masking/argmax。**理论计算量不是实测推理时延**，不能仅凭参数量推断实际时延。
- 部署决策参数：DDQN 用在线 Q 网络；DDPG/TD3/SAC 用 Actor body+pi 动作路径；Critic(s) 与 Target 网络仅为训练开销，不计入 UAV 部署推理。原 ActorCritic17 的辅助 v head 按原实现保留（未删除/未新增分支），其参数与完整前向 FLOPs 单独列在审计 CSV 中。

## 3. 12 组训练记录统一结果

### 3.1 关键窗口指标（原始逐 Episode 数据计算）

| Algorithm | Hidden | Reward 1-500 | Reward 3501-4000 | ΔReward | ΔReward% | SR 1-500 | SR 3501-4000 | ΔSR(pp) | L_succ 1-500(ms) | L_succ 3501-4000(ms) | Latency reduction(ms) | Latency reduction% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | [256, 256] | 0.5454 | 0.6526 | +0.1072 | +19.66% | 44.80% | 49.60% | +4.80 | 176.31 | 128.43 | 47.88 | +27.16% |
| DDPG | [256, 256] | 0.5485 | 0.6619 | +0.1134 | +20.68% | 46.80% | 52.00% | +5.20 | 176.87 | 131.01 | 45.87 | +25.93% |
| TD3 | [256, 256] | 0.5500 | 0.6524 | +0.1025 | +18.63% | 47.80% | 36.40% | -11.40 | 175.34 | 125.73 | 49.61 | +28.30% |
| SAC | [256, 256] | 0.5904 | 0.7001 | +0.1097 | +18.58% | 39.80% | 40.40% | +0.60 | 156.18 | 106.69 | 49.50 | +31.69% |
| DDQN | [128, 128] | 0.5463 | 0.6522 | +0.1059 | +19.39% | 48.00% | 54.20% | +6.20 | 177.68 | 131.59 | 46.09 | +25.94% |
| DDPG | [128, 128] | 0.5441 | 0.6481 | +0.1039 | +19.09% | 44.80% | 49.80% | +5.00 | 174.84 | 138.79 | 36.05 | +20.62% |
| TD3 | [128, 128] | 0.5476 | 0.6837 | +0.1361 | +24.85% | 47.60% | 37.80% | -9.80 | 176.42 | 112.59 | 63.83 | +36.18% |
| SAC | [128, 128] | 0.6087 | 0.6870 | +0.0783 | +12.87% | 38.20% | 41.40% | +3.20 | 146.57 | 110.05 | 36.51 | +24.91% |
| DDQN | [256, 128] | 0.5484 | 0.6651 | +0.1166 | +21.26% | 49.20% | 51.00% | +1.80 | 177.33 | 126.32 | 51.01 | +28.76% |
| DDPG | [256, 128] | 0.5444 | 0.6468 | +0.1024 | +18.81% | 46.80% | 47.60% | +0.80 | 176.87 | 133.13 | 43.74 | +24.73% |
| TD3 | [256, 128] | 0.5495 | 0.6545 | +0.1050 | +19.11% | 47.60% | 35.80% | -11.80 | 174.04 | 127.46 | 46.58 | +26.76% |
| SAC | [256, 128] | 0.5770 | 0.6835 | +0.1065 | +18.45% | 35.80% | 42.60% | +6.80 | 158.72 | 112.80 | 45.92 | +28.93% |

说明：全部 7 个要求窗口（1-500、1001-1500、2001-2500、3001-3500、3501-4000、3001-4000、1-4000）的逐 Episode 统计（平均奖励、奖励标准差、SR、成功/失败数、成功平均单步/累积时延、平均导航步数、动作统计）见 `data/window_metrics_12groups.csv`；未用 M100 再次平均替代原始统计。

### 3.2 后期收敛稳定性（最后 1000 Episode 的 M100 曲线统计，Episodes 3001–4000）

| Algorithm | Hidden | Reward M100 mean | Reward M100 std | Reward slope/ep | Reward trend(last1000) | Max drawdown | Reward max/min | SR M100 std | L_succ M100 std | 稳定性分类（描述性） |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| DDQN | [256, 256] | 0.6356 | 0.0188 | +0.000054 | +0.0544 | 0.0395 | 0.6752 / 0.6029 | 4.948 | 8.319 | 低奖励但曲线稳定（lower reward, relatively stable） |
| DDPG | [256, 256] | 0.6471 | 0.0164 | +0.000046 | +0.0460 | 0.0329 | 0.6853 / 0.6204 | 6.233 | 8.500 | 低奖励但曲线稳定（lower reward, relatively stable） |
| TD3 | [256, 256] | 0.6464 | 0.0090 | +0.000023 | +0.0226 | 0.0294 | 0.6631 / 0.6195 | 4.144 | 6.927 | 低奖励但曲线稳定（lower reward, relatively stable） |
| SAC | [256, 256] | 0.6992 | 0.0068 | +0.000000 | +0.0002 | 0.0391 | 0.7215 / 0.6824 | 3.765 | 4.260 | 高奖励且相对稳定（high reward, relatively stable） |
| DDQN | [128, 128] | 0.6405 | 0.0143 | +0.000040 | +0.0400 | 0.0315 | 0.6697 / 0.6113 | 4.443 | 7.153 | 低奖励但曲线稳定（lower reward, relatively stable） |
| DDPG | [128, 128] | 0.6440 | 0.0110 | +0.000018 | +0.0180 | 0.0400 | 0.6634 / 0.6137 | 3.863 | 4.543 | 低奖励但曲线稳定（lower reward, relatively stable） |
| TD3 | [128, 128] | 0.6714 | 0.0127 | +0.000038 | +0.0379 | 0.0252 | 0.6983 / 0.6389 | 3.734 | 6.175 | 高奖励但仍持续上升（high reward, still rising） |
| SAC | [128, 128] | 0.6866 | 0.0090 | -0.000005 | -0.0046 | 0.0523 | 0.7158 / 0.6634 | 4.938 | 4.674 | 高奖励且相对稳定（high reward, relatively stable） |
| DDQN | [256, 128] | 0.6493 | 0.0167 | +0.000052 | +0.0520 | 0.0304 | 0.6770 / 0.6148 | 4.502 | 7.716 | 低奖励但曲线稳定（lower reward, relatively stable） |
| DDPG | [256, 128] | 0.6423 | 0.0107 | +0.000016 | +0.0158 | 0.0390 | 0.6745 / 0.6197 | 5.191 | 6.878 | 低奖励但曲线稳定（lower reward, relatively stable） |
| TD3 | [256, 128] | 0.6484 | 0.0096 | +0.000024 | +0.0245 | 0.0263 | 0.6695 / 0.6269 | 2.830 | 6.882 | 低奖励但曲线稳定（lower reward, relatively stable） |
| SAC | [256, 128] | 0.6871 | 0.0072 | -0.000007 | -0.0067 | 0.0471 | 0.7090 / 0.6619 | 5.086 | 3.123 | 高奖励且相对稳定（high reward, relatively stable） |

M100 定义：完整/尾部 100 Episode 滑动窗口，从 Episode 100 绘制到 4000；无任何额外平滑。成功时延 M100 仅对窗口内成功任务按任务等权平均，无成功任务时为 NaN，不混入失败/零服务时延，不用累积时延替代。std 为样本标准差（最后1000个M100点），slope 为 OLS 斜率/Episode，max drawdown 为 running-peak − value 的最大值。stability_class 仅作描述性分类（规则见 `data/analysis_summary.json` notes），非显著性检验。

## 4. 四种算法 × 三种结构：奖励 / SR / 成功单步时延与算法区分度

### DDQN

| Structure | ΔReward (3501-4000 − 1-500) | ΔReward% | ΔSR (pp) | Latency reduction (ms) | Late500 Reward | Late500 SR | Late500 L_success (ms) | Stability class |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [256,256]（Original） | +0.1072 | +19.66% | +4.80 | 47.88 | 0.6526 | 49.60% | 128.43 | 低奖励但曲线稳定（lower reward, relatively stable） |
| [128,128] | +0.1059 | +19.39% | +6.20 | 46.09 | 0.6522 | 54.20% | 131.59 | 低奖励但曲线稳定（lower reward, relatively stable） |
| [256,128] | +0.1166 | +21.26% | +1.80 | 51.01 | 0.6651 | 51.00% | 126.32 | 低奖励但曲线稳定（lower reward, relatively stable） |

### DDPG

| Structure | ΔReward (3501-4000 − 1-500) | ΔReward% | ΔSR (pp) | Latency reduction (ms) | Late500 Reward | Late500 SR | Late500 L_success (ms) | Stability class |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [256,256]（Original） | +0.1134 | +20.68% | +5.20 | 45.87 | 0.6619 | 52.00% | 131.01 | 低奖励但曲线稳定（lower reward, relatively stable） |
| [128,128] | +0.1039 | +19.09% | +5.00 | 36.05 | 0.6481 | 49.80% | 138.79 | 低奖励但曲线稳定（lower reward, relatively stable） |
| [256,128] | +0.1024 | +18.81% | +0.80 | 43.74 | 0.6468 | 47.60% | 133.13 | 低奖励但曲线稳定（lower reward, relatively stable） |

### TD3

| Structure | ΔReward (3501-4000 − 1-500) | ΔReward% | ΔSR (pp) | Latency reduction (ms) | Late500 Reward | Late500 SR | Late500 L_success (ms) | Stability class |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [256,256]（Original） | +0.1025 | +18.63% | -11.40 | 49.61 | 0.6524 | 36.40% | 125.73 | 低奖励但曲线稳定（lower reward, relatively stable） |
| [128,128] | +0.1361 | +24.85% | -9.80 | 63.83 | 0.6837 | 37.80% | 112.59 | 高奖励但仍持续上升（high reward, still rising） |
| [256,128] | +0.1050 | +19.11% | -11.80 | 46.58 | 0.6545 | 35.80% | 127.46 | 低奖励但曲线稳定（lower reward, relatively stable） |

### SAC

| Structure | ΔReward (3501-4000 − 1-500) | ΔReward% | ΔSR (pp) | Latency reduction (ms) | Late500 Reward | Late500 SR | Late500 L_success (ms) | Stability class |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [256,256]（Original） | +0.1097 | +18.58% | +0.60 | 49.50 | 0.7001 | 40.40% | 106.69 | 高奖励且相对稳定（high reward, relatively stable） |
| [128,128] | +0.0783 | +12.87% | +3.20 | 36.51 | 0.6870 | 41.40% | 110.05 | 高奖励且相对稳定（high reward, relatively stable） |
| [256,128] | +0.1065 | +18.45% | +6.80 | 45.92 | 0.6835 | 42.60% | 112.80 | 高奖励且相对稳定（high reward, relatively stable） |

### 4.1 算法间区分度（按网络结构）

| Structure | DDQN late500 | DDPG late500 | TD3 late500 | SAC late500 | Max−Min Reward | Std across 4 algos | SR range (pp) | L_succ range (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [256,256]（Original） | 0.6526 | 0.6619 | 0.6524 | 0.7001 | 0.0477 | 0.0196 | 15.60 | 24.32 |
| [128,128] | 0.6522 | 0.6481 | 0.6837 | 0.6870 | 0.0390 | 0.0177 | 16.40 | 28.74 |
| [256,128] | 0.6651 | 0.6468 | 0.6545 | 0.6835 | 0.0367 | 0.0138 | 15.20 | 20.34 |

| Structure | Algorithm A | Algorithm B | |reward A − reward B| | own late reward std A | own late reward std B |
|---|---|---|---:|---:|---:|
| [256,256]（Original） | DDQN | DDPG | 0.0093 | 0.0866 | 0.0847 |
| [256,256]（Original） | DDQN | TD3 | 0.0001 | 0.0866 | 0.0828 |
| [256,256]（Original） | DDQN | SAC | 0.0475 | 0.0866 | 0.0701 |
| [256,256]（Original） | DDPG | TD3 | 0.0095 | 0.0847 | 0.0828 |
| [256,256]（Original） | DDPG | SAC | 0.0382 | 0.0847 | 0.0701 |
| [256,256]（Original） | TD3 | SAC | 0.0477 | 0.0828 | 0.0701 |
| [128,128] | DDQN | DDPG | 0.0041 | 0.0894 | 0.0905 |
| [128,128] | DDQN | TD3 | 0.0315 | 0.0894 | 0.0733 |
| [128,128] | DDQN | SAC | 0.0349 | 0.0894 | 0.0831 |
| [128,128] | DDPG | TD3 | 0.0357 | 0.0905 | 0.0733 |
| [128,128] | DDPG | SAC | 0.0390 | 0.0905 | 0.0831 |
| [128,128] | TD3 | SAC | 0.0033 | 0.0733 | 0.0831 |
| [256,128] | DDQN | DDPG | 0.0183 | 0.0779 | 0.0882 |
| [256,128] | DDQN | TD3 | 0.0106 | 0.0779 | 0.0794 |
| [256,128] | DDQN | SAC | 0.0184 | 0.0779 | 0.0743 |
| [256,128] | DDPG | TD3 | 0.0077 | 0.0882 | 0.0794 |
| [256,128] | DDPG | SAC | 0.0367 | 0.0882 | 0.0743 |
| [256,128] | TD3 | SAC | 0.0290 | 0.0794 | 0.0743 |

### 4.2 稳定性的结构间比较（仅描述性）

| Structure | Mean across 4 algos of ΔReward | Mean across 4 algos of late M100 std |
|---|---:|---:|
| [256,256]（Original） | 0.1082 | 0.0127 |
| [128,128] | 0.1061 | 0.0117 |
| [256,128] | 0.1076 | 0.0110 |

注意：上述跨算法均值仅为汇总展示，**不用于判定某一结构对全部算法最好**；最终结论按算法逐一给出（见第 7 节）。

## 5. 动作集中与策略坍塌分析

| Algorithm | Structure | Window | Norm entropy mean | Max share mean | Top MEC mode | Collapse episode ratio | Expert large/medium/small/tm/ts share |
|---|---|---|---:|---:|---:|---:|---|
| DDQN | 256-256 | 1-500 | 0.9230 | 0.1941 | 5 | 0.0060 | 0.199/0.202/0.199/0.199/0.201 |
| DDQN | 256-256 | 3501-4000 | 0.5842 | 0.4941 | 8 | 0.0760 | 0.235/0.165/0.193/0.259/0.148 |
| DDPG | 256-256 | 1-500 | 0.9223 | 0.1949 | 5 | 0.0040 | 0.188/0.210/0.223/0.189/0.191 |
| DDPG | 256-256 | 3501-4000 | 0.4793 | 0.5831 | 8 | 0.1880 | 0.086/0.203/0.173/0.351/0.187 |
| TD3 | 256-256 | 1-500 | 0.9226 | 0.1978 | 5 | 0.0040 | 0.188/0.201/0.231/0.188/0.191 |
| TD3 | 256-256 | 3501-4000 | 0.3907 | 0.6527 | 7 | 0.3000 | 0.021/0.382/0.267/0.024/0.306 |
| SAC | 256-256 | 1-500 | 0.2484 | 0.7604 | 5 | 0.6960 | 0.027/0.100/0.551/0.014/0.307 |
| SAC | 256-256 | 3501-4000 | 0.4285 | 0.5746 | 5 | 0.2460 | 0.161/0.238/0.252/0.183/0.166 |
| DDQN | 128-128 | 1-500 | 0.9286 | 0.1885 | 1 | 0.0040 | 0.199/0.202/0.198/0.197/0.204 |
| DDQN | 128-128 | 3501-4000 | 0.5314 | 0.5388 | 8 | 0.1380 | 0.144/0.133/0.227/0.245/0.251 |
| DDPG | 128-128 | 1-500 | 0.9226 | 0.1989 | 5 | 0.0040 | 0.188/0.208/0.226/0.188/0.190 |
| DDPG | 128-128 | 3501-4000 | 0.4349 | 0.6180 | 5 | 0.2580 | 0.130/0.172/0.260/0.185/0.252 |
| TD3 | 128-128 | 1-500 | 0.9223 | 0.1998 | 5 | 0.0040 | 0.188/0.215/0.219/0.187/0.190 |
| TD3 | 128-128 | 3501-4000 | 0.3991 | 0.6611 | 8 | 0.3000 | 0.075/0.255/0.219/0.360/0.091 |
| SAC | 128-128 | 1-500 | 0.2682 | 0.7395 | 5 | 0.6740 | 0.038/0.106/0.469/0.370/0.017 |
| SAC | 128-128 | 3501-4000 | 0.3601 | 0.6415 | 5 | 0.3440 | 0.081/0.109/0.317/0.252/0.241 |
| DDQN | 256-128 | 1-500 | 0.9277 | 0.1909 | 1 | 0.0020 | 0.197/0.202/0.199/0.200/0.201 |
| DDQN | 256-128 | 3501-4000 | 0.5521 | 0.5163 | 8 | 0.1220 | 0.189/0.214/0.176/0.248/0.173 |
| DDPG | 256-128 | 1-500 | 0.9221 | 0.2021 | 1 | 0.0040 | 0.188/0.231/0.203/0.188/0.191 |
| DDPG | 256-128 | 3501-4000 | 0.4304 | 0.6292 | 7 | 0.2620 | 0.022/0.272/0.217/0.182/0.307 |
| TD3 | 256-128 | 1-500 | 0.9231 | 0.1984 | 5 | 0.0040 | 0.189/0.201/0.232/0.188/0.190 |
| TD3 | 256-128 | 3501-4000 | 0.3984 | 0.6509 | 5 | 0.3000 | 0.022/0.348/0.348/0.024/0.258 |
| SAC | 256-128 | 1-500 | 0.3619 | 0.6659 | 5 | 0.4320 | 0.144/0.385/0.318/0.075/0.079 |
| SAC | 256-128 | 3501-4000 | 0.5759 | 0.4770 | 5 | 0.1320 | 0.156/0.237/0.209/0.195/0.204 |

说明：归一化动作熵 = H/ln(10)（基于每 Episode 的 `model_selection` 10 个 MEC 节点选择计数）；collapse 判据沿用此前 K11-A-FixedLR 方法（max_share≥0.8 或 norm entropy≤0.3）；top MEC mode 为窗口内出现次数最多的 top node；专家类型分布来自 `expert_selection_counts`。动作集中可能由可行 MEC 集合/任务结构造成，不能直接等同于策略坍塌；应结合可行集合与环境任务构成解读。动作选择分布热力图见 Fig.7。

## 6. 分阶段 GPU 调度、异常与 PPO 隔离

- 三张 RTX 5090；PPO-A/B/C 闭环测试优先；调度器按空闲显存/PPO 预留策略动态启动，每次最多 2 个新增任务/GPU、最多 6 并发；实际 GPU 分配与 PID 记录在 `ops/state.json`、`ops/RECOVERY_LOG.md`。
- 训练期间 PPO 闭环评测保持独立运行；本次未修改 PPO 脚本、历史状态、调度器或 watchdog；未终止其他用户任务。
- 训练完成后自动停止本次 NetSize 所属调度器、watchdog 与周期汇报程序；PPO 闭环测试及其监控程序不受影响。
- 本实验运行期间异常/恢复日志见 `ops/RECOVERY_LOG.md`（107 行）与 `ops/watchdog_anomalies.jsonl`。

## 7. 逐算法分析与推荐（对应最终问题 1–14）

### DDQN
- 原始 [256,256]：late500 Reward=0.6526，ΔReward=+0.1072，late SR=49.60%，late L_success=128.43 ms，M100 后期 std=0.0188，稳定性分类：低奖励但曲线稳定（lower reward, relatively stable）。
- [128,128]：late500 Reward=0.6522（相对原始 -0.0004），ΔReward=+0.1059，late SR=54.20%，late L_success=131.59 ms，M100 后期 std=0.0143，稳定性：低奖励但曲线稳定（lower reward, relatively stable）。
- [256,128]：late500 Reward=0.6651（相对原始 +0.0125），ΔReward=+0.1166，late SR=51.00%，late L_success=126.32 ms，M100 后期 std=0.0167，稳定性：低奖励但曲线稳定（lower reward, relatively stable）。
- 推荐保留结构（按本算法 late500 reward 相对原始变化为主、兼顾 SR/时延与复杂度）：**[256,128]**；若更重视算力开销，可结合 [128,128]/[256,128] 相对 [256,256] 的参数/FLOPs 降幅（64.98% / 31.26% 部署参数降幅）与延迟/奖励变化权衡。

### DDPG
- 原始 [256,256]：late500 Reward=0.6619，ΔReward=+0.1134，late SR=52.00%，late L_success=131.01 ms，M100 后期 std=0.0164，稳定性分类：低奖励但曲线稳定（lower reward, relatively stable）。
- [128,128]：late500 Reward=0.6481（相对原始 -0.0138），ΔReward=+0.1039，late SR=49.80%，late L_success=138.79 ms，M100 后期 std=0.0110，稳定性：低奖励但曲线稳定（lower reward, relatively stable）。
- [256,128]：late500 Reward=0.6468（相对原始 -0.0151），ΔReward=+0.1024，late SR=47.60%，late L_success=133.13 ms，M100 后期 std=0.0107，稳定性：低奖励但曲线稳定（lower reward, relatively stable）。
- 推荐保留结构（按本算法 late500 reward 相对原始变化为主、兼顾 SR/时延与复杂度）：**[128,128]**；若更重视算力开销，可结合 [128,128]/[256,128] 相对 [256,256] 的参数/FLOPs 降幅（64.98% / 31.26% 部署参数降幅）与延迟/奖励变化权衡。

### TD3
- 原始 [256,256]：late500 Reward=0.6524，ΔReward=+0.1025，late SR=36.40%，late L_success=125.73 ms，M100 后期 std=0.0090，稳定性分类：低奖励但曲线稳定（lower reward, relatively stable）。
- [128,128]：late500 Reward=0.6837（相对原始 +0.0313），ΔReward=+0.1361，late SR=37.80%，late L_success=112.59 ms，M100 后期 std=0.0127，稳定性：高奖励但仍持续上升（high reward, still rising）。
- [256,128]：late500 Reward=0.6545（相对原始 +0.0021），ΔReward=+0.1050，late SR=35.80%，late L_success=127.46 ms，M100 后期 std=0.0096，稳定性：低奖励但曲线稳定（lower reward, relatively stable）。
- 推荐保留结构（按本算法 late500 reward 相对原始变化为主、兼顾 SR/时延与复杂度）：**[128,128]**；若更重视算力开销，可结合 [128,128]/[256,128] 相对 [256,256] 的参数/FLOPs 降幅（64.98% / 31.26% 部署参数降幅）与延迟/奖励变化权衡。

### SAC
- 原始 [256,256]：late500 Reward=0.7001，ΔReward=+0.1097，late SR=40.40%，late L_success=106.69 ms，M100 后期 std=0.0068，稳定性分类：高奖励且相对稳定（high reward, relatively stable）。
- [128,128]：late500 Reward=0.6870（相对原始 -0.0131），ΔReward=+0.0783，late SR=41.40%，late L_success=110.05 ms，M100 后期 std=0.0090，稳定性：高奖励且相对稳定（high reward, relatively stable）。
- [256,128]：late500 Reward=0.6835（相对原始 -0.0166），ΔReward=+0.1065，late SR=42.60%，late L_success=112.80 ms，M100 后期 std=0.0072，稳定性：高奖励且相对稳定（high reward, relatively stable）。
- 推荐保留结构（按本算法 late500 reward 相对原始变化为主、兼顾 SR/时延与复杂度）：**[128,128]**；若更重视算力开销，可结合 [128,128]/[256,128] 相对 [256,256] 的参数/FLOPs 降幅（64.98% / 31.26% 部署参数降幅）与延迟/奖励变化权衡。

### 最终报告重点回答（14 问）

1. **当前 [256,256] 是否存在容量冗余？** 需按算法判断：DDQN 在 [256,128] late Reward=0.6651 vs 原始 0.6526；DDPG 在 [128,128] late Reward=0.6481 vs 原始 0.6619；TD3 在 [128,128] late Reward=0.6837 vs 原始 0.6524；SAC 在 [128,128] late Reward=0.6870 vs 原始 0.7001。若较小结构在对应算法上达到或超过原始奖励/保持双目标性能，则该算法存在可压缩空间；但若较小结构明显退化，则该算法对容量仍敏感；详见逐算法结论与第 3 节数据。
2. **[128,128] 后各算法奖励提升幅度与最终收敛水平变化？** DDQN: ΔReward=+0.1059，late Reward=0.6522（原始 0.6526）；DDPG: ΔReward=+0.1039，late Reward=0.6481（原始 0.6619）；TD3: ΔReward=+0.1361，late Reward=0.6837（原始 0.6524）；SAC: ΔReward=+0.0783，late Reward=0.6870（原始 0.7001）。
3. **[256,128] 是否比统一宽度更合理？** DDQN: [256,128] late Reward=0.6651 vs [128,128] 0.6522 vs [256,256] 0.6526，参数/FLOPs 介于两者之间；DDPG: [256,128] late Reward=0.6468 vs [128,128] 0.6481 vs [256,256] 0.6619，参数/FLOPs 介于两者之间；TD3: [256,128] late Reward=0.6545 vs [128,128] 0.6837 vs [256,256] 0.6524，参数/FLOPs 介于两者之间；SAC: [256,128] late Reward=0.6835 vs [128,128] 0.6870 vs [256,256] 0.7001，参数/FLOPs 介于两者之间。是否更合理需按算法与部署预算判断，不能仅凭参数或单一平均值。
4. **哪种算法对网络宽度最敏感？** 按三种结构 late500 Reward 极差：DDQN=0.0129，DDPG=0.0151，TD3=0.0313，SAC=0.0166；极差最大的为 **TD3**（仅为单 seed 训练指标描述）。
5. **哪种网络结构具有更稳定的奖励提升效果？** 稳定性必须按算法看：各结构跨算法平均后期 M100 std 为 256-256=0.0127；128-128=0.0117；256-128=0.0110，平均 ΔReward 为 256-256=0.1082；128-128=0.1061；256-128=0.1076；但低 std 不代表收敛更好（见第3.2节分类与最大回撤/斜率）。
6. **哪种结构下 SR 提升更明显？** 最大 ΔSR(pp)：SAC [256,128] ΔSR=+6.80 pp；各算法各结构 ΔSR 见第3.1节。
7. **哪种结构下成功单步时延下降更明显？** 最大 latency reduction：TD3 [128,128] 降低 63.83 ms（相对早期）；各算法各结构见第3.1节。
8. **是否存在牺牲 SR 换取低时延的策略？** 存在以下相对早期 SR 下降但成功时延降低的结构/算法组合（描述性）：TD3 [128,128] ΔSR=-9.80 pp, latency reduction=63.83 ms；TD3 [256,128] ΔSR=-11.80 pp, latency reduction=46.58 ms。需结合任务需求判断是否可接受。
9. **网络容量变化是否改善或加重策略坍塌？** 采用统一定义的动作集中/collapse 统计：见第5节与 `data/action_concentration_12groups.csv`；对比原 [256,256] 后期 collapse 比例与归一化熵，[128,128]/[256,128] 对不同算法有的降低集中、有的升高集中（详见第5节数值）；不可仅凭单节点选择比例高直接认定为策略坍塌，需要结合可行集合。
10. **三种结构下四算法奖励区分度分别如何？** 256-256: 最高-最低=0.0477，四算法std=0.0196，SR极差=15.60 pp，L_succ极差=24.32 ms；128-128: 最高-最低=0.0390，四算法std=0.0177，SR极差=16.40 pp，L_succ极差=28.74 ms；256-128: 最高-最低=0.0367，四算法std=0.0138，SR极差=15.20 pp，L_succ极差=20.34 ms；同时需对照各算法自身后期波动（M100 std）解读，区分度差异不能只靠视觉。
11. **参数量减少后是否仍保持接近原始网络的双目标性能？** 各算法/结构的 Reward/SR/L_success 变化见第3/4节；[128,128] 相对 [256,256] 的部署动作路径参数降幅约 64.98%/64.98%/64.98%/64.98%（DDQN/DDPG/TD3/SAC 相同 QNet/Actor 结构），FLOPs 降幅约 65.06%/65.06%/65.06%/65.06%；是否保持性能按各算法实际数值判断（有的算法/结构可能退化或提升，不能概括为全部保持）。
12. **从 UAV 端关联决策计算开销出发，哪种网络结构性能/复杂度权衡更合理？** 按实际参数量/理论 FLOPs：DDQN 部署用在线 Q，DDPG/TD3/SAC 用 Actor 动作路径；[128,128] 显著降低参数/理论 FLOPs；若某算法在 [128,128] 的奖励/SR/时延与 [256,256] 接近或更优，则 [128,128] 是更合理的轻量选择；否则可考虑 [256,128] 折中（见逐算法推荐）。注意：理论 FLOPs 不是实测推理时间，未用参数直接推断实测时延。
13. **DDQN、DDPG、TD3、SAC 分别更适合哪种结构？** DDQN → [256,128]（依据：late500 Reward、ΔReward、SR、L_success 与参数/FLOPs 权衡）；DDPG → [128,128]（依据：late500 Reward、ΔReward、SR、L_success 与参数/FLOPs 权衡）；TD3 → [128,128]（依据：late500 Reward、ΔReward、SR、L_success 与参数/FLOPs 权衡）；SAC → [128,128]（依据：late500 Reward、ΔReward、SR、L_success 与参数/FLOPs 权衡）。
14. **后续是否值得进一步调整学习率、Actor/Critic LR 比例、Policy delay、SAC 熵系数？** 本轮结果显示不同算法对网络宽度敏感性不同；对容量敏感或后期不稳定的算法，后续可优先在固定网络结构下小范围检验 LR/actor-critic 比例（尤其 Actor/Critic 比例）、TD3 policy delay 与 SAC 熵系数（不改变本实验结论，本轮未开展这些额外实验）；建议先做多 seed 稳健性验证，再决定是否扩展。

## 8. 局限性与解释边界

- 单随机种子（42）；M100 相邻窗口相关，不能将 M100 序列作为独立样本做显著性检验；本报告未做显著性推断，仅给出完整描述统计与稳定性分类。
- 参数/FLOPs 为理论值（MAC=2 FLOPs 约定；忽略 bias/ReLU/masking/argmax；非实测推理时延）；不同硬件/实现下实际延迟可能不同。
- 动作集中度依赖日志 `model_selection`；若可行 MEC 集合小或某些任务天然集中，不能直接视为策略坍塌。
- 训练结果受 GPU 共享环境/并发调度影响（但超参数、随机种子、任务顺序、网络结构均未改变）；原始 [256,256] 为历史复用前 4000 Episode，存在历史状态差异。
- 本实验不做任何闭环验证；所有结论仅适用于训练期指标。

## 9. 交付文件与复现

- 脚本：`scripts/netsize_nets.py`, `netsize_train.py`, `ns_audit.py`, `ns_smoke.py`, `ns_ops.py`, `ns_watchdog.py`, `ns_state.py`, `ns_export.py`, `ns_autopilot.py`, `ns_git_push.py`, `ns_analysis.py`, `ns_plot.py`, `ns_report.py`, `ns_finalize.py`。
- 审计：`audit/NETWORK_ARCHITECTURE_AUDIT.md`, `audit/CONFIG_CONSISTENCY_AUDIT.md`, `audit/ORIGINAL_BASELINE_REUSE_AUDIT.md`, `audit/TRAINING_CONSISTENCY_AUDIT.md`, `reports/SMOKE_TEST_REPORT.md`。
- 数据：`data/window_metrics_12groups.csv`, `training_improvements_12groups.csv`, `m100_curves_all12.csv`, `algorithm_distinction_by_structure.csv`, `algorithm_pairwise_reward_diff_by_structure.csv`, `action_concentration_12groups.csv`, `action_heatmap_bins.csv`, `network_capacity_performance.csv`, `analysis_summary.json`。
- 图：`plots/fig1..fig8` + zoom/full-range 变体，均含 PNG≥300dpi、PDF、source CSV；清单 `plots/plots_manifest.json`。
- 逐任务记录：`hidden_128_128/{ddqn,ddpg,td3,sac}/`、`hidden_256_128/{...}/`、`baseline_256_256/{...}/`（history gz/config/命令/checkpoint manifest/network stats/audit）；大 checkpoint/replay 留在服务器 `/data/citynav_mec/runs/p9_k/k11a_network_size/runs/`。
- 完成清单：`K11A_NETSIZE_COMPLETION_MANIFEST.json`。

