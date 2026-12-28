# K11-A-DDQN-DDPG-B64-LR-Compare-6000 最终实验报告

- 生成时间（北京时间）：2026-12-28 14:10:46
- 实验名称：`K11-A-DDQN-DDPG-B64-LR-Compare-6000`；独立目录：`experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/`
- 范围：仅四组固定学习率训练/续训与训练侧分析；**不包含** Dev-300、C1、Val-Seen、Val-Unseen、Test、闭环测试、PPO/SAC/TD3 新训练。
- 数据来源：所有数值直接由真实 `history.jsonl`、`updates.jsonl`、checkpoint 与原始历史日志计算；未重训历史参考模型、未外推/补造曲线。

## 一、结论摘要（先结论）

- **D1 DDQN-5e-5**（K11-A-DDQN-B64-LR5e5-6000，fixed LR=5e-05，mode=resume_5000）：6000/6000 完成；first500→last500 Reward 0.5477→0.6784（Δ 0.1307）；last500 SR 53.80%，L_success 119.70 ms，C_success 5698.20 ms，SLE_train 0.3931；last1000 Reward 0.6765，SR 52.90%。
- **D2 DDPG-5e-5**（K11-A-DDPG-B64-LR5e5-6000，fixed LR=5e-05，mode=resume_5000）：6000/6000 完成；first500→last500 Reward 0.5491→0.6636（Δ 0.1145）；last500 SR 43.20%，L_success 122.64 ms，C_success 4794.68 ms，SLE_train 0.3128；last1000 Reward 0.6524，SR 43.90%。
- **D3 DDQN-1e-3**（K11-A-DDQN-B64-LR1e3-6000，fixed LR=0.001，mode=fresh_ep0）：6000/6000 完成；first500→last500 Reward 0.5485→0.6234（Δ 0.0749）；last500 SR 45.00%，L_success 136.21 ms，C_success 5918.08 ms，SLE_train 0.3121；last1000 Reward 0.6295，SR 48.90%。
- **D4 DDPG-1e-3**（K11-A-DDPG-B64-LR1e3-6000，fixed LR=0.001，mode=fresh_ep0）：6000/6000 完成；first500→last500 Reward 0.5491→0.5995（Δ 0.0503）；last500 SR 40.40%，L_success 147.70 ms，C_success 6276.10 ms，SLE_train 0.2697；last1000 Reward 0.6018，SR 40.80%。

## 二、关键问题回答

1. **此前实验停留在4000轮报告的原因**：核查服务器与历史配置确认，上一实验 `K11-A-DDQN-DDPG-B64-LR5e5` 的设计范围固定为 5000 episodes（不是 6000），其逐千轮 Stage2 自动推送只覆盖 1000/2000/3000/4000 四个里程碑；5000 到 6000 续训、以及任何 fixed LR 1e-3 实验在本次之前均未建立/未启动（本机不存在 `k11a_ddqn_ddpg_b64_lr_compare_6000` 目录与对应训练输出）。因此 GitHub 上只能看到 Batch64/LR5e-5 的 4000 阶段报告；本次新建独立实验补齐 5000→6000 严格续训与 1e-3 从0训练，并完成最终推送。
2. **固定5e-5的DDQN和DDPG是否完成6000轮**：DDQN 已完成（history 6000/6000，连贯1..6000=True，审计pass=True）；DDPG 已完成（history 6000/6000，连贯1..6000=True，审计pass=True）。
3. **固定1e-3的DDQN和DDPG是否完成6000轮**：DDQN 已完成（rows=6000，pass=True，nonfinite=0）；DDPG 已完成（rows=6000，pass=True，nonfinite=0）。
4. **5000至6000轮是否仍有明显奖励提升**：DDQN-5e-5: 4501–5000 Reward 0.6754 vs 5501–6000 0.6784 vs 5001–6000 0.6765 (Δlast500 0.0030)；DDPG-5e-5: 4501–5000 Reward 0.6475 vs 5501–6000 0.6636 vs 5001–6000 0.6524 (Δlast500 0.0161)。是否“明显”以真实末段差值为准：绝对值较小则不能宣称有明显提升，同时末500指标与原始/B128/1e-3对照表并排呈现。
5. **1e-3是否加快奖励提升速度**：b64_lr5e5_ddqn: 1-500=0.5477, 501-1000=0.5632, 1501-2000=0.5762, 2501-3000=0.6019, first M100>=0.60 ep=2477；b64_lr1e3_ddqn: 1-500=0.5485, 501-1000=0.5667, 1501-2000=0.5680, 2501-3000=0.5791, first M100>=0.60 ep=3041；b64_lr5e5_ddpg: 1-500=0.5491, 501-1000=0.5710, 1501-2000=0.5730, 2501-3000=0.5984, first M100>=0.60 ep=2698；b64_lr1e3_ddpg: 1-500=0.5491, 501-1000=0.5710, 1501-2000=0.5742, 2501-3000=0.5841, first M100>=0.60 ep=2288。以相同窗口真实均值和首次达到M100≥0.60的episode比较；若1e-3早期更高但后期回落或发散须同时报告。
6. **1e-3是否引起Q值发散或训练不稳定**：D3 DDQN-1e-3: last500 Q mean=0.9359 std=0.0131 Qmax=1.0023, |TD| mean=0.0133, critic_loss mean=0.0002, actor_loss mean=—, grad_norm mean=0.0065, nonfinite=0, q_divergence_warning=False；D4 DDPG-1e-3: last500 Q mean=0.9180 std=0.0100 Qmax=0.9600, |TD| mean=0.0061, critic_loss mean=0.0001, actor_loss mean=-0.9180, grad_norm mean=0.0050, nonfinite=0, q_divergence_warning=False。同时检查 loss/grad 是否出现发散或NaN/Inf，完整逐窗口数值见 `data/training_diagnostics_windows.csv`。
7. **两种学习率下奖励收敛水平及波动**：D1: last500 Reward=0.6784, raw_std=0.0860, M100_std=0.0103, M200_std=0.0065；D2: last500 Reward=0.6636, raw_std=0.0891, M100_std=0.0119, M200_std=0.0106；D3: last500 Reward=0.6234, raw_std=0.1044, M100_std=0.0124, M200_std=0.0066；D4: last500 Reward=0.5995, raw_std=0.1146, M100_std=0.0154, M200_std=0.0089。
8. **两种学习率下SR和成功单步时延变化**：D1: last500 SR=53.80% (first500 48.20%), L_success=119.70 ms (first500 177.14), C_success=5698.20 ms, SLE_train=0.3931；D2: last500 SR=43.20% (first500 47.60%), L_success=122.64 ms (first500 176.43), C_success=4794.68 ms, SLE_train=0.3128；D3: last500 SR=45.00% (first500 47.80%), L_success=136.21 ms (first500 174.79), C_success=5918.08 ms, SLE_train=0.3121；D4: last500 SR=40.40% (first500 47.60%), L_success=147.70 ms (first500 176.41), C_success=6276.10 ms, SLE_train=0.2697。
9. **是否出现策略坍塌或者动作集中**：D1: last500 entropy=0.5026, max_node_share_mean=0.5401, max_node_share_max=1.0000, high_concentration_episodes=453 (rule: max_node_share>=0.8 or entropy<=0.3)；D2: last500 entropy=0.3597, max_node_share_mean=0.6555, max_node_share_max=1.0000, high_concentration_episodes=1051 (rule: max_node_share>=0.8 or entropy<=0.3)；D3: last500 entropy=0.4943, max_node_share_mean=0.5477, max_node_share_max=1.0000, high_concentration_episodes=463 (rule: max_node_share>=0.8 or entropy<=0.3)；D4: last500 entropy=0.0899, max_node_share_mean=0.9546, max_node_share_max=1.0000, high_concentration_episodes=2802 (rule: max_node_share>=0.8 or entropy<=0.3)。最大节点占比/熵作为风险提示并结合reward/SR退化判断，不单独以集中度定性坍塌。
10. **与此前固定1e-4配置相比有哪些变化**：历史对照为三层256 B128固定1e-4（5000 episodes）。b64_lr5e5_ddqn vs b128_lr1e4_ddqn: last500 Reward 0.6784 vs 0.6611; SR 53.80% vs 50.20%; L 119.70 vs 125.46 ms; SLE_train 0.3931 vs 0.3603；b64_lr1e3_ddqn vs b128_lr1e4_ddqn: last500 Reward 0.6234 vs 0.6611; SR 45.00% vs 50.20%; L 136.21 vs 125.46 ms; SLE_train 0.3121 vs 0.3603；b64_lr5e5_ddpg vs b128_lr1e4_ddpg: last500 Reward 0.6636 vs 0.6947; SR 43.20% vs 54.60%; L 122.64 vs 114.04 ms; SLE_train 0.3128 vs 0.4059；b64_lr1e3_ddpg vs b128_lr1e4_ddpg: last500 Reward 0.5995 vs 0.6947; SR 40.40% vs 54.60%; L 147.70 vs 114.04 ms; SLE_train 0.2697 vs 0.4059。注意历史B128只训练到5000，严格用其真实前5000数据对比，未外推。
11. **哪组DDQN和DDPG具有更好的综合训练表现**：按真实last500 Reward排序：b64_lr5e5_ddqn(0.6784) > b64_lr5e5_ddpg(0.6636) > b64_lr1e3_ddqn(0.6234) > b64_lr1e3_ddpg(0.5995)；综合还需同时看SR/时延/SLE_train/稳定性（见第3节与训练窗口表），不能仅按奖励单项评价。
12. **哪些配置值得后续进行闭环测试**：本实验不执行闭环；是否值得后续独立立项做确定性闭环，应基于last500 Reward/SR/时延/SLE_train、动作是否集中/坍塌和稳定性综合判断。候选优先级请以第1节与第3节表为准；未做闭环前不作闭环优越性结论。
13. **与Original PPO、SAC、TD3相比的奖励收敛及双目标学习区别**：Original PPO: last500 Reward 0.6730, SR 52.60%, L 122.50 ms, SLE_train 0.3810；SAC 3-layer: last500 Reward 0.6761, SR 49.00%, L 115.69 ms, SLE_train 0.3625；TD3 3-layer: last500 Reward 0.6070, SR 42.80%, L 146.02 ms, SLE_train 0.2874。本表均为训练日志指标（非闭环），Original PPO为真实前6000行，SAC/TD3历史仅5000行，均未重训/外推。

## 三、实验配置与不变项

| 任务 | 算法 | Hidden/Batch | 固定LR | Episodes | Seed | 模式 | 初始化/续训 |
|---|---|---|---:|---:|---:|---|---|
| D1 DDQN-5e-5 | K11-A-DDQN-B64-LR5e5-6000 | [256,256,256] / 64 | 5e-05 | 6000 | 42 | resume_5000 | 严格续训（从上一实验 Ep5000 完整恢复 policy/optimizer/replay/RNG/state；history 1..5000 原样继承） |
| D2 DDPG-5e-5 | K11-A-DDPG-B64-LR5e5-6000 | [256,256,256] / 64 | 5e-05 | 6000 | 42 | resume_5000 | 严格续训（从上一实验 Ep5000 完整恢复 policy/optimizer/replay/RNG/state；history 1..5000 原样继承） |
| D3 DDQN-1e-3 | K11-A-DDQN-B64-LR1e3-6000 | [256,256,256] / 64 | 0.001 | 6000 | 42 | fresh_ep0 | 从 Episode 0 随机初始化（无历史权重/优化器/replay） |
| D4 DDPG-1e-3 | K11-A-DDPG-B64-LR1e3-6000 | [256,256,256] / 64 | 0.001 | 6000 | 42 | fresh_ep0 | 从 Episode 0 随机初始化（无历史权重/优化器/replay） |

- 共同继承：K11-A 159 状态/10 动作、stage14r 冻结五专家/两预测器、K10-A 奖励 `G=0.1S+0.9(1-L/400)` 原函数、gamma=1.0、warmup=2000、replay_cap=50000、update_every=4、epsilon 1.0→0.05 over4000 后0.05、tau=0.005、target_sync_steps=200、n-step=5、Adam、ReLU、无 scheduler/decay/warmup、DDQN 保持真 Double DQN、DDPG 保持原始单Critic/Actor/Target网络；未引入 Dueling/PPO-E/SEML/启发式。

## 四、训练完整性与参数审计

| Task | Episodes | Contiguous 1..6000 | LR dev rows | Batch dev rows | Updates rows | Updates LR dev | Updates Batch dev | Formula max err | Nonfinite | Audit pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| D1 | 6000 | True | 0 | 0 | 102758 | 0 | 0 | 8.326672684688674e-16 | 0 | True |
| D2 | 6000 | True | 0 | 0 | 90850 | 0 | 0 | 7.771561172376096e-16 | 0 | True |
| D3 | 6000 | True | 0 | 0 | 98340 | 0 | 0 | 9.992007221626409e-16 | 0 | True |
| D4 | 6000 | True | 0 | 0 | 93162 | 0 | 0 | 8.881784197001252e-16 | 0 | True |

### 4.1 严格续训（D1/D2）与 fresh（D3/D4）

- D1 K11-A-DDQN-B64-LR5e5-6000：source history SHA `3415cccf05c1f275aa2a8823b8c2ff044249731c49baf07990abdbe08801b6ac`，inherited 1..5000 prefix SHA `3415cccf05c1f275aa2a8823b8c2ff044249731c49baf07990abdbe08801b6ac`，match=True；source checkpoint=`/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDQN-B64-LR5e5/stage_5000.pt`；checkpoint audit 验证 policy/optimizer/replay/RNG/state 完整恢复，仅新增Episode5001–6000，无重复统计。
- D2 K11-A-DDPG-B64-LR5e5-6000：source history SHA `ca5d0292e4eff3e095e68b09e3973611476503dd3f7d1f617573ea4c47f40fa7`，inherited 1..5000 prefix SHA `ca5d0292e4eff3e095e68b09e3973611476503dd3f7d1f617573ea4c47f40fa7`，match=True；source checkpoint=`/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs/K11-A-DDPG-B64-LR5e5/stage_5000.pt`；checkpoint audit 验证 policy/optimizer/replay/RNG/state 完整恢复，仅新增Episode5001–6000，无重复统计。
- D3 K11-A-DDQN-B64-LR1e3-6000：fresh_origin={"experiment_name": "K11-A-DDQN-DDPG-B64-LR-Compare-6000", "task_name": "K11-A-DDQN-B64-LR1e3-6000", "algorithm": "ddqn", "base_algorithm": "dqn", "variant": "K11-A", "hidden_dims": [256, 256, 256], "episodes": 6000, "seed": 42, "batch_size": 64, "fixed_lr": 0.001, "task_id": "D3", "lr_group": "1e-3", "mode": "fresh_ep0", "smoke": false, "initialization": "independent random initialization from Episode 0 seed=42; no historical/Baseline-Final/other-task weights, optimizer or replay loaded", "argv": ["/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/scripts/bb_train.py", "--task-id", "D3", "--variant", "K11-A", "--algorithm", "ddqn", "--hidden-dims", "256,256,256", "--episodes", "6000", "--seed", "42", "--device", "cuda", "--out", "/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000", "--save-every", "100", "--schedule", "4000", "--batch", "64"], "time": "2026-12-28 09:23:02"}（Episode0、seed42、6000 episodes、固定1e-3；无历史权重）。
- D4 K11-A-DDPG-B64-LR1e3-6000：fresh_origin={"experiment_name": "K11-A-DDQN-DDPG-B64-LR-Compare-6000", "task_name": "K11-A-DDPG-B64-LR1e3-6000", "algorithm": "ddpg", "base_algorithm": "ddpg", "variant": "K11-A", "hidden_dims": [256, 256, 256], "episodes": 6000, "seed": 42, "batch_size": 64, "fixed_lr": 0.001, "task_id": "D4", "lr_group": "1e-3", "mode": "fresh_ep0", "smoke": false, "initialization": "independent random initialization from Episode 0 seed=42; no historical/Baseline-Final/other-task weights, optimizer or replay loaded", "argv": ["/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/scripts/bb_train.py", "--task-id", "D4", "--variant", "K11-A", "--algorithm", "ddpg", "--hidden-dims", "256,256,256", "--episodes", "6000", "--seed", "42", "--device", "cuda", "--out", "/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR1e3-6000", "--save-every", "100", "--schedule", "4000", "--batch", "64"], "time": "2026-12-28 09:23:07"}（Episode0、seed42、6000 episodes、固定1e-3；无历史权重）。

### 4.2 Checkpoint 优化器实际学习率（关键节点）

- D1: stage_1000.pt ep1000 lrs={'opt': [5e-05]} pass=True；stage_2000.pt ep2000 lrs={'opt': [5e-05]} pass=True；stage_3000.pt ep3000 lrs={'opt': [5e-05]} pass=True；stage_4000.pt ep4000 lrs={'opt': [5e-05]} pass=True；stage_5000.pt ep5000 lrs={'opt': [5e-05]} pass=True；stage_5500.pt ep5500 lrs={'opt': [5e-05]} pass=True；stage_6000.pt ep6000 lrs={'opt': [5e-05]} pass=True；last.pt ep6000 lrs={'opt': [5e-05]} pass=True
- D2: stage_1000.pt ep1000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_2000.pt ep2000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_3000.pt ep3000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_4000.pt ep4000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_5000.pt ep5000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_5500.pt ep5500 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；stage_6000.pt ep6000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True；last.pt ep6000 lrs={'opt_q': [5e-05], 'opt_pi': [5e-05]} pass=True
- D3: stage_1000.pt ep1000 lrs={'opt': [0.001]} pass=True；stage_2000.pt ep2000 lrs={'opt': [0.001]} pass=True；stage_3000.pt ep3000 lrs={'opt': [0.001]} pass=True；stage_4000.pt ep4000 lrs={'opt': [0.001]} pass=True；stage_5000.pt ep5000 lrs={'opt': [0.001]} pass=True；stage_5500.pt ep5500 lrs={'opt': [0.001]} pass=True；stage_6000.pt ep6000 lrs={'opt': [0.001]} pass=True；last.pt ep6000 lrs={'opt': [0.001]} pass=True
- D4: stage_1000.pt ep1000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_2000.pt ep2000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_3000.pt ep3000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_4000.pt ep4000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_5000.pt ep5000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_5500.pt ep5500 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；stage_6000.pt ep6000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True；last.pt ep6000 lrs={'opt_q': [0.001], 'opt_pi': [0.001]} pass=True

## 五、训练窗口统计（真实完整窗口，非闭环）

| Series | Window | AvgReward | SR% | L_succ(ms) | C_succ(ms) | M100std | M200std | Entropy | MaxNodeShare | SLE_train |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b64_lr5e5_ddqn | 1-500 | 0.5477 | 48.20 | 177.14 | 7523.09 | 0.0097 | 0.0054 | 0.9271 | 0.1907 | 0.2899 |
| b64_lr5e5_ddqn | 501-1000 | 0.5632 | 55.60 | 171.18 | 7740.31 | 0.0090 | 0.0059 | 0.9096 | 0.2149 | 0.3419 |
| b64_lr5e5_ddqn | 1501-2000 | 0.5762 | 54.60 | 163.06 | 7640.13 | 0.0066 | 0.0037 | 0.8384 | 0.3005 | 0.3457 |
| b64_lr5e5_ddqn | 2501-3000 | 0.6019 | 51.40 | 151.00 | 7012.36 | 0.0122 | 0.0071 | 0.7383 | 0.3973 | 0.3394 |
| b64_lr5e5_ddqn | 3501-4000 | 0.6520 | 52.00 | 131.89 | 5760.25 | 0.0123 | 0.0122 | 0.5571 | 0.5092 | 0.3657 |
| b64_lr5e5_ddqn | 4501-5000 | 0.6754 | 54.60 | 119.95 | 5397.31 | 0.0115 | 0.0081 | 0.4689 | 0.5668 | 0.3986 |
| b64_lr5e5_ddqn | 5001-5500 | 0.6746 | 52.00 | 121.29 | 5302.99 | 0.0086 | 0.0044 | 0.4977 | 0.5428 | 0.3781 |
| b64_lr5e5_ddqn | 5501-6000 | 0.6784 | 53.80 | 119.70 | 5698.20 | 0.0103 | 0.0065 | 0.5026 | 0.5401 | 0.3931 |
| b64_lr5e5_ddqn | 5001-6000 | 0.6765 | 52.90 | 120.48 | 5503.96 | 0.0098 | 0.0064 | 0.5001 | 0.5415 | 0.3856 |
| b64_lr5e5_ddpg | 1-500 | 0.5491 | 47.60 | 176.43 | 7746.66 | 0.0080 | 0.0040 | 0.9225 | 0.2003 | 0.2870 |
| b64_lr5e5_ddpg | 501-1000 | 0.5710 | 52.40 | 166.60 | 7499.74 | 0.0071 | 0.0082 | 0.8796 | 0.2794 | 0.3276 |
| b64_lr5e5_ddpg | 1501-2000 | 0.5730 | 49.00 | 163.65 | 7627.67 | 0.0107 | 0.0041 | 0.7324 | 0.4778 | 0.3096 |
| b64_lr5e5_ddpg | 2501-3000 | 0.5984 | 44.40 | 153.18 | 6709.41 | 0.0179 | 0.0140 | 0.5835 | 0.5761 | 0.2910 |
| b64_lr5e5_ddpg | 3501-4000 | 0.6294 | 42.80 | 140.49 | 5580.86 | 0.0097 | 0.0053 | 0.3820 | 0.6786 | 0.2927 |
| b64_lr5e5_ddpg | 4501-5000 | 0.6475 | 42.80 | 129.23 | 5083.97 | 0.0089 | 0.0048 | 0.3168 | 0.6999 | 0.3036 |
| b64_lr5e5_ddpg | 5001-5500 | 0.6413 | 44.60 | 136.38 | 5208.06 | 0.0058 | 0.0038 | 0.3829 | 0.6402 | 0.3091 |
| b64_lr5e5_ddpg | 5501-6000 | 0.6636 | 43.20 | 122.64 | 4794.68 | 0.0119 | 0.0106 | 0.3597 | 0.6555 | 0.3128 |
| b64_lr5e5_ddpg | 5001-6000 | 0.6524 | 43.90 | 129.62 | 5004.66 | 0.0126 | 0.0108 | 0.3713 | 0.6478 | 0.3110 |
| b64_lr1e3_ddqn | 1-500 | 0.5485 | 47.80 | 174.79 | 7565.59 | 0.0089 | 0.0044 | 0.9280 | 0.1892 | 0.2900 |
| b64_lr1e3_ddqn | 501-1000 | 0.5667 | 55.60 | 167.07 | 7526.76 | 0.0086 | 0.0076 | 0.9104 | 0.2134 | 0.3470 |
| b64_lr1e3_ddqn | 1501-2000 | 0.5680 | 50.60 | 165.74 | 7575.20 | 0.0085 | 0.0035 | 0.8542 | 0.2815 | 0.3173 |
| b64_lr1e3_ddqn | 2501-3000 | 0.5791 | 47.40 | 159.57 | 7062.00 | 0.0061 | 0.0038 | 0.7506 | 0.3729 | 0.3038 |
| b64_lr1e3_ddqn | 3501-4000 | 0.6120 | 48.40 | 146.35 | 6723.97 | 0.0096 | 0.0075 | 0.5772 | 0.4853 | 0.3246 |
| b64_lr1e3_ddqn | 4501-5000 | 0.6493 | 52.40 | 132.02 | 5910.81 | 0.0076 | 0.0058 | 0.4812 | 0.5529 | 0.3683 |
| b64_lr1e3_ddqn | 5001-5500 | 0.6356 | 52.80 | 139.53 | 6007.53 | 0.0091 | 0.0055 | 0.5053 | 0.5343 | 0.3622 |
| b64_lr1e3_ddqn | 5501-6000 | 0.6234 | 45.00 | 136.21 | 5918.08 | 0.0124 | 0.0066 | 0.4943 | 0.5477 | 0.3121 |
| b64_lr1e3_ddqn | 5001-6000 | 0.6295 | 48.90 | 138.00 | 5966.37 | 0.0125 | 0.0087 | 0.4998 | 0.5410 | 0.3372 |
| b64_lr1e3_ddpg | 1-500 | 0.5491 | 47.60 | 176.41 | 7746.33 | 0.0080 | 0.0039 | 0.9226 | 0.2003 | 0.2871 |
| b64_lr1e3_ddpg | 501-1000 | 0.5710 | 52.40 | 166.60 | 7499.74 | 0.0071 | 0.0082 | 0.8796 | 0.2794 | 0.3276 |
| b64_lr1e3_ddpg | 1501-2000 | 0.5742 | 49.00 | 163.38 | 7458.39 | 0.0087 | 0.0040 | 0.7302 | 0.4811 | 0.3099 |
| b64_lr1e3_ddpg | 2501-3000 | 0.5841 | 42.40 | 159.32 | 6610.17 | 0.0111 | 0.0033 | 0.5094 | 0.6860 | 0.2720 |
| b64_lr1e3_ddpg | 3501-4000 | 0.5958 | 40.00 | 152.51 | 6510.23 | 0.0091 | 0.0048 | 0.1847 | 0.9031 | 0.2627 |
| b64_lr1e3_ddpg | 4501-5000 | 0.6070 | 42.80 | 146.02 | 5871.28 | 0.0113 | 0.0082 | 0.0920 | 0.9538 | 0.2874 |
| b64_lr1e3_ddpg | 5001-5500 | 0.6041 | 41.20 | 145.81 | 6065.97 | 0.0063 | 0.0034 | 0.0879 | 0.9563 | 0.2768 |
| b64_lr1e3_ddpg | 5501-6000 | 0.5995 | 40.40 | 147.70 | 6276.10 | 0.0154 | 0.0089 | 0.0899 | 0.9546 | 0.2697 |
| b64_lr1e3_ddpg | 5001-6000 | 0.6018 | 40.80 | 146.75 | 6170.00 | 0.0119 | 0.0069 | 0.0889 | 0.9555 | 0.2733 |

## 六、首500/末500、末1000与趋势

| Series | n | First500 Reward | Last500 Reward | ΔReward | First500 SR% | Last500 SR% | ΔSR(pp) | First500 L | Last500 L | Last1000 Reward | Last1000 SR% | Last1000 L | Last500 SLE_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b64_lr5e5_ddqn | 6000 | 0.5477 | 0.6784 | 0.1307 | 48.20 | 53.80 | 5.60 | 177.14 | 119.70 | 0.6765 | 52.90 | 120.48 | 0.3931 |
| b64_lr5e5_ddpg | 6000 | 0.5491 | 0.6636 | 0.1145 | 47.60 | 43.20 | -4.40 | 176.43 | 122.64 | 0.6524 | 43.90 | 129.62 | 0.3128 |
| b64_lr1e3_ddqn | 6000 | 0.5485 | 0.6234 | 0.0749 | 47.80 | 45.00 | -2.80 | 174.79 | 136.21 | 0.6295 | 48.90 | 138.00 | 0.3121 |
| b64_lr1e3_ddpg | 6000 | 0.5491 | 0.5995 | 0.0503 | 47.60 | 40.40 | -7.20 | 176.41 | 147.70 | 0.6018 | 40.80 | 146.75 | 0.2697 |
| orig_ddqn | 5000 | 0.5454 | 0.6822 | 0.1368 | 44.80 | 53.60 | 8.80 | 176.31 | 116.95 | 0.6732 | 50.90 | 120.64 | 0.3950 |
| orig_ddpg | 5000 | 0.5485 | 0.6929 | 0.1445 | 46.80 | 51.80 | 5.00 | 176.87 | 113.21 | 0.6820 | 48.20 | 117.70 | 0.3861 |
| b128_lr1e4_ddqn | 5000 | 0.5455 | 0.6611 | 0.1155 | 48.00 | 50.20 | 2.20 | 175.86 | 125.46 | 0.6578 | 49.30 | 128.63 | 0.3603 |
| b128_lr1e4_ddpg | 5000 | 0.5483 | 0.6947 | 0.1464 | 47.40 | 54.60 | 7.20 | 176.14 | 114.04 | 0.6763 | 51.00 | 120.89 | 0.4059 |
| b128_lr1e4_td3 | 5000 | 0.5491 | 0.6070 | 0.0579 | 47.60 | 42.80 | -4.80 | 176.42 | 146.02 | 0.6025 | 40.10 | 147.40 | 0.2874 |
| b128_lr1e4_sac | 5000 | 0.5557 | 0.6761 | 0.1204 | 34.20 | 49.00 | 14.80 | 166.00 | 115.69 | 0.6733 | 47.60 | 117.68 | 0.3625 |
| original_ppo | 6000 | 0.5494 | 0.6730 | 0.1235 | 47.20 | 52.60 | 5.40 | 175.09 | 122.50 | 0.6736 | 53.00 | 122.67 | 0.3810 |
- 趋势斜率（Reward/SR/Latency）见 `data/training_window_metrics.csv`；M100/M200标准差见同表；首/末500统计均为精确窗口，不删不利结果。

## 七、训练稳定性诊断（Q/TargetQ/TD/Loss/Grad/动作集中）

| Series | Window | Q mean | Q std | Q max | TargetQ mean | |TD| mean | CriticLoss mean | ActorLoss mean | GradNorm mean | Nonfinite | Diagnostics available |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b64_lr5e5_ddqn | 1-500 | 0.7438 | 0.2535 | 0.9800 | 0.7440 | 0.0364 | 0.0036 | — | 0.0502 | — | True |
| b64_lr5e5_ddqn | 4501-5000 | 0.9228 | 0.0127 | 0.9550 | 0.9227 | 0.0116 | 0.0002 | — | 0.0198 | — | True |
| b64_lr5e5_ddqn | 5001-6000 | 0.9333 | 0.0169 | 0.9828 | 0.9334 | 0.0110 | 0.0001 | — | 0.0182 | — | True |
| b64_lr5e5_ddqn | 5501-6000 | 0.9442 | 0.0129 | 0.9828 | 0.9445 | 0.0105 | 0.0001 | — | 0.0175 | — | True |
| b64_lr5e5_ddpg | 1-500 | 0.3164 | 0.1588 | 0.5831 | 0.3166 | 0.0339 | 0.0030 | -0.3214 | 0.0581 | — | True |
| b64_lr5e5_ddpg | 4501-5000 | 0.9352 | 0.0096 | 0.9688 | 0.9352 | 0.0048 | 0.0000 | -0.9355 | 0.0150 | — | True |
| b64_lr5e5_ddpg | 5001-6000 | 0.9420 | 0.0101 | 0.9757 | 0.9421 | 0.0049 | 0.0000 | -0.9425 | 0.0156 | — | True |
| b64_lr5e5_ddpg | 5501-6000 | 0.9446 | 0.0095 | 0.9757 | 0.9446 | 0.0049 | 0.0000 | -0.9451 | 0.0150 | — | True |
| b64_lr1e3_ddqn | 1-500 | 0.7110 | 0.2908 | 1.0023 | 0.7127 | 0.0495 | 0.0043 | — | 0.0646 | — | True |
| b64_lr1e3_ddqn | 4501-5000 | 0.9228 | 0.0113 | 0.9572 | 0.9227 | 0.0143 | 0.0002 | — | 0.0067 | — | True |
| b64_lr1e3_ddqn | 5001-6000 | 0.9381 | 0.0122 | 0.9767 | 0.9381 | 0.0133 | 0.0002 | — | 0.0065 | — | True |
| b64_lr1e3_ddqn | 5501-6000 | 0.9359 | 0.0131 | 0.9767 | 0.9358 | 0.0133 | 0.0002 | — | 0.0066 | — | True |
| b64_lr1e3_ddpg | 1-500 | 0.3004 | 0.1498 | 0.5553 | 0.3006 | 0.0347 | 0.0030 | -0.3058 | 0.0287 | — | True |
| b64_lr1e3_ddpg | 4501-5000 | 0.9159 | 0.0101 | 0.9440 | 0.9160 | 0.0062 | 0.0001 | -0.9159 | 0.0052 | — | True |
| b64_lr1e3_ddpg | 5001-6000 | 0.9174 | 0.0104 | 0.9506 | 0.9174 | 0.0062 | 0.0001 | -0.9174 | 0.0051 | — | True |
| b64_lr1e3_ddpg | 5501-6000 | 0.9180 | 0.0100 | 0.9456 | 0.9179 | 0.0061 | 0.0001 | -0.9180 | 0.0050 | — | True |

- 历史 Original A / B128 的部分诊断字段缺失或仅部分记录；缺失即留空，未补造（见 `data/training_diagnostics_windows.csv` 与图6）。
- 稳定性检查覆盖：Q持续异常增长、Critic Loss发散、NaN/Inf、梯度爆炸、动作集中/坍塌、奖励升SR降、快速失败伪时延、后期奖励退化；具体逐窗口真实数值与分析见上表与 CSV。

## 八、动作分布与策略坍塌检查

| Series | Window | Entropy mean | HHI mean | MaxNodeShare mean | MaxNodeShare max | High-concentration rule met |
|---|---|---:|---:|---:|---:|---|
| b64_lr5e5_ddqn | 1-500 | 0.9271 | 0.1313 | 0.1907 | 1.0000 | False |
| b64_lr5e5_ddqn | 5001-6000 | 0.5001 | 0.4221 | 0.5415 | 1.0000 | False |
| b64_lr5e5_ddqn | 5501-6000 | 0.5026 | 0.4195 | 0.5401 | 1.0000 | False |
| b64_lr5e5_ddpg | 1-500 | 0.9225 | 0.1348 | 0.2003 | 1.0000 | False |
| b64_lr5e5_ddpg | 5001-6000 | 0.3713 | 0.5388 | 0.6478 | 1.0000 | False |
| b64_lr5e5_ddpg | 5501-6000 | 0.3597 | 0.5497 | 0.6555 | 1.0000 | False |
| b64_lr1e3_ddqn | 1-500 | 0.9280 | 0.1327 | 0.1892 | 1.0000 | False |
| b64_lr1e3_ddqn | 5001-6000 | 0.4998 | 0.4229 | 0.5410 | 1.0000 | False |
| b64_lr1e3_ddqn | 5501-6000 | 0.4943 | 0.4289 | 0.5477 | 1.0000 | False |
| b64_lr1e3_ddpg | 1-500 | 0.9226 | 0.1347 | 0.2003 | 1.0000 | False |
| b64_lr1e3_ddpg | 5001-6000 | 0.0889 | 0.9160 | 0.9555 | 1.0000 | True |
| b64_lr1e3_ddpg | 5501-6000 | 0.0899 | 0.9146 | 0.9546 | 1.0000 | True |
- 规则：单任务/窗口 max_node_share>=0.8 或归一化熵<=0.3 仅作风险提示，必须结合Reward/SR/时延是否退化判断策略坍塌。

## 九、与历史对照系列汇总（训练指标，非闭环）

| Series | Config | Last500 Reward | Last500 SR% | Last500 L(ms) | Last500 C(ms) | Last500 SLE_train |
|---|---|---:|---:|---:|---:|---:|
| b64_lr5e5_ddqn | DDQN-B64-LR5e-5 (6000) | 0.6784 | 53.80 | 119.70 | 5698.20 | 0.3931 |
| b64_lr5e5_ddpg | DDPG-B64-LR5e-5 (6000) | 0.6636 | 43.20 | 122.64 | 4794.68 | 0.3128 |
| b64_lr1e3_ddqn | DDQN-B64-LR1e-3 (6000) | 0.6234 | 45.00 | 136.21 | 5918.08 | 0.3121 |
| b64_lr1e3_ddpg | DDPG-B64-LR1e-3 (6000) | 0.5995 | 40.40 | 147.70 | 6276.10 | 0.2697 |
| orig_ddqn | Original K11-A DDQN [256,256]+decay LR | 0.6822 | 53.60 | 116.95 | 5617.48 | 0.3950 |
| orig_ddpg | Original K11-A DDPG [256,256]+decay LR | 0.6929 | 51.80 | 113.21 | 5385.61 | 0.3861 |
| b128_lr1e4_ddqn | DDQN-B128-LR1e-4 (3-layer fixed) | 0.6611 | 50.20 | 125.46 | 5796.09 | 0.3603 |
| b128_lr1e4_ddpg | DDPG-B128-LR1e-4 (3-layer fixed) | 0.6947 | 54.60 | 114.04 | 5259.10 | 0.4059 |
| b128_lr1e4_td3 | TD3-NetDepth-FixedLR (B128, 3-layer, LR1e-4) | 0.6070 | 42.80 | 146.02 | 5871.28 | 0.2874 |
| b128_lr1e4_sac | SAC-NetDepth-FixedLR (B128, 3-layer, LR1e-4) | 0.6761 | 49.00 | 115.69 | 5089.18 | 0.3625 |
| original_ppo | Original K11-A PPO | 0.6730 | 52.60 | 122.50 | 5757.03 | 0.3810 |
- 历史 Original DDQN/DDPG（[256,256]+衰减LR，5000）与三层 B128 fixed1e-4（5000）仅作训练对照，均只读复用真实日志，无外推；SAC/TD3/TD3/Original PPO 同样只读复用；对比窗口严格按真实存在episode截断。

## 十、绘图与交付物

- 图1：`plots/fig1_ddqn_ddpg_lr_comparison_reward.png/.pdf`（2×3 DDQN/DDPG × M100/M150/M200，四配置：Original、B128/LR1e-4、B64/LR5e-5、B64/LR1e-3；含 `_reward_ylim_0.5_1.0` 版本与源CSV）
- 图2：`plots/fig2_ddqn_three_metrics.png/.pdf`（2×3 M100/M200 × Reward/SR/Latency，DDQN四配置）
- 图3：`plots/fig3_ddpg_three_metrics.png/.pdf`（DDPG四配置）
- 图4：`plots/fig4_five_algorithms_fixed5e5.png/.pdf`（fixed5e-5：DDQN/DDPG + SAC/TD3/Original PPO）
- 图5：`plots/fig5_five_algorithms_fixed1e3.png/.pdf`（fixed1e-3；与图4对应纵轴统一）
- 图6：`plots/fig6_training_stability_diagnostics.png/.pdf`（Q/TargetQ/|TD|/Actor&Critic Loss/Grad Norm/MaxNodeShare/Entropy）
- 数据：`data/training_reward_curves_m100_m150_m200.csv`、`training_sr_latency_m100_m200.csv`、`training_window_metrics.csv`、`training_diagnostics_windows.csv`、`training_action_concentration.csv`、`training_improvement_summary.csv`、`plots/source/fig*_source.csv`、`plots/plot_manifest.json`。
- 审计：`LR_BATCHSIZE_AUDIT.md`、`lr_batchsize_audit.csv`、`RESUME_CONTINUITY_AUDIT.md`、`checkpoint_manifest.csv`、`audit/training_export_summary.json`、每任务导出目录 `ddqn_5e5/ ddpg_5e5/ ddqn_1e3/ ddpg_1e3/`。

## 十一、局限性

- D1/D2 的 Episode 1–5000 来自上一独立实验 `K11-A-DDQN-DDPG-B64-LR5e5`（本次严格恢复其 Ep5000 状态并原样保留前5000日志），本实验新增贡献为 Episode 5001–6000；因此 5e-5 系列的早期窗口与历史实验一致，未重新训练前5000轮。
- 全部为单随机种子 seed=42；无多次重复，统计波动不可忽略，不能据此宣称统计显著性。
- 本实验仅训练与训练侧分析，**未进行任何闭环/Val-Seen/Dev-300/C1/Test 评估**；训练 Reward/SR/SLE_train 不可当作闭环性能或泛化结论。
- 历史对照部分诊断字段缺失（如早期系列无q_value_std/actor_logits等），空缺保留，不编造。

## 十二、后续建议

- 若需评价闭环优劣，应对本报告推荐的候选（以真实last500双目标和稳定性综合决定）另行独立立项做确定性 C1/Val-Seen 评估；本实验不自动启动。
- 对1e-3出现明显Q值/奖励不稳定的情况，可后续做多 seed 复核与梯度裁剪/学习率中间值消融（需新立项，不得改动本次结果）。
- 保持 D1/D2 的5000→6000严格续训证据与原始日志不变，任何后续分析应引用相同 SHA/checkpoint 路径。

