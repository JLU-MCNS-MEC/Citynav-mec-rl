# K12-Joint-E-DDPG-A-Eval 最终实验报告

- 生成时间：2027-01-01 13:01:33（北京时间）
- 运行状态：DDPG-A Dev-300 C1筛选、Val-Seen完整闭环、DDPG专项对比、七算法统一对比、资源能耗/关联行为诊断、11组图与最终报告全部完成；进度：Dev-300 1800/1800、Val-Seen 2498/2498；当前阶段：最终报告已生成；ETA：Stage3推送/最终验收后结束。
- 实验目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval`；分支：`exp/citynav-mec-fixed50m-topdown`；服务器运行根目录：`/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval`。

## 结论摘要（先结论后展开）

- **问题1**：C1 最终选中 **Ep5000**（Dev-300 Avg Reward=0.8067027664，SR=52.3333%，单步时延=64.9103 ms，SLE=0.44690149）。是否位于4500–5000附近：**是**。规则严格为最大Dev-300平均奖励（平局SR高→时延低→Ep小），未使用Val-Seen/SLE。
- **问题2**：训练侧 DDPG-A 最后500轮 SR=46.40%，原始DDPG最后500轮 SR=51.80%（差 -5.40pp）；闭环 Val-Seen SR：DDPG-A=51.5612%，原始DDPG=53.6429%（差 -2.0817pp）。闭环确实体现了训练SR下降。
- **问题3**：DDPG-A Val-Seen Avg Reward=0.7985423353，原始DDPG=0.8105321431（参考0.8105附近），差值 -0.01198981（-1.4793%）。是否超过原始DDPG 0.8105：**否**。
- **问题4**：DDPG-A Val-Seen SLE=0.4368906904，原始DDPG=0.4596070904，差值 -0.02271640（-4.9426%）。是否超过原始DDPG 0.4596：**否**。
- **问题5**：DDPG-A Val-Seen SR=51.5612%（目标保持约53.64%），成功单步时延=67.8561 ms（原始DDPG=63.6489 ms，目标降低）。两项同时满足：**否**；实际差值 SR -2.0817pp，时延 +4.2072 ms。
- **问题6**：DDPG-A vs 原始DDPG 饱和率：JointSat95 77.8455% vs 99.3548%（-0.215092）；PowerSat95 92.2224% vs 99.3548%；BandwidthSat95 85.4076% vs 100.0000%；Mean P 0.194058 vs 0.199512 W；Mean B 9.598040 vs 10.000000 MHz。是否明显降低：**是**（以任务等权主统计口径为准）。
- **问题7**：自然闭环只读诊断：188845 个服务决策步中，可行候选MEC间资源输出变化步比例=1.000000（100.00%）；候选功率跨节点 std/range 均值=0.031086 W / 0.082988 W（相对std均值 0.175979）；候选带宽 std/range 均值=448194.0 Hz / 1331390.9 Hz；被选MEC为最大功率节点比例=0.3724、最大带宽节点比例=0.4024；执行资源与所选节点原始输出不一致计数=0。结论：**DDPG-A 确实针对不同候选MEC输出了差异化的功率/带宽**，且并非简单独立取最大节点；但是否把差异学到了“更优资源配置”需结合性能与饱和率判断（见Q3/Q4/Q6）。
- **问题8**：平均通信发射能耗：DDPG-A=0.83054565 J vs 原始DDPG=0.81445017 J（差 +0.01609548 J）；平均任务总能耗：DDPG-A=20223.9630 J vs 原始DDPG=20524.2112 J（差 -300.2482 J）。是否实现更低通信能耗或总能耗：通信能耗降低=False；总能耗降低=True。
- **问题9**：DDPG-A 七算法独立排名：训练last500奖励 #3、训练SR #6、训练时延 #3、训练SLE_train #6、Dev-300 C1 #2、Val Reward #3、Val SR #4、Val单步时延 #3、Val累积时延 #4、Val SLE #2、平均功率 #6、平均带宽 #5、平均总能耗 #5、平均TX能耗 #4。Val Reward排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > DDPG-A (0.798542) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；Val SLE排名：DDPG-2×256 (0.459607) > DDPG-A (0.436891) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040)。
- **问题10**：以Val Reward/SLE为主：DDPG-A 未超过原始DDPG，SLE 未超过原始DDPG；资源侧饱和/能耗 有改善。是否具有足够实验依据作为后续改进基础：**是（性能或资源至少一项显示明确改进空间与机制证据）**；无论结论如何，本次候选条件资源机制已被证实实际生效（Q7），后续可在此基础上做针对性改进与多seed验证。
- **问题11**：数据驱动的判断：训练最后500轮 DDPG-A Reward=0.781090/SR=46.40% vs 原始DDPG 0.790536/SR=51.80%；TD error last500=0.003117 vs —，loss_q=0.00001670 vs 0.00001732；Val SR=51.56% vs 53.64%；JointSat95=77.8455% vs 99.3548%。候选资源输出实测随MEC显著变化（变化步比例 1.0000），说明并非“资源头完全未学习/输出雷同”；但训练/Val中节点选择高度集中，低频节点（Val选中占比<1%节点 [0, 1, 2, 4, 9]；训练最后500轮平均每episode被选<1次的节点 ['0', '1', '2', '4', '9']）的专用资源头缺少有效训练样本，同时单一Critic需在同一标量Q下评估10组条件资源组合，信用分配与耦合优化更困难。因此主要问题更可能来自**MEC关联选择与条件资源头/单Critic价值估计的耦合过程（并叠加低频节点资源头训练不足）**，而不是单纯的MEC关联决策或资源头完全失效；连续资源分配本身的差异化已实现，但其与关联选择的联合最优尚未学稳。该判断基于现有观测与训练诊断，仍属需通过多seed/消融实验验证的推断。

### 核心结果一句话

DDPG-A 的 6 个 Dev-300 候选按严格 C1 选中 **Ep5000**（Dev Reward=0.80670277）；Val-Seen 2498 任务：Reward=0.7985423353、SR=51.5612%、成功单步时延=67.8561 ms、SLE=0.43689069；相对原始DDPG：Reward -0.01198981、SR -2.0817pp、单步时延 +4.2072 ms、SLE -0.02271640；七算法 Val Reward 排名=['DDPG-2×256', 'TD3-2×256', 'DDPG-A', 'SAC-Hybrid', 'PPO-2×256', 'DDQN-Branch', 'DQN-Branch']；Val SLE 排名=['DDPG-2×256', 'DDPG-A', 'PPO-2×256', 'DQN-Branch', 'DDQN-Branch', 'SAC-Hybrid', 'TD3-2×256']。

---

## 1. 实验目标

- 仅对已完成训练的 K12-Joint-E-DDPG-A 六个 checkpoint（3500/4000/4500/5000/5500/6000）执行 Dev-300 C1 筛选（6×300=1800任务），选出唯一 C1 checkpoint 后执行完整单进程不分片 Val-Seen 2498 任务闭环测试。
- 不重新训练、不续训 DDPG-A、不测试 DDPG-B、不重训/重测其他六算法；不修改奖励、环境、超参数、P/B优化区间与三变量联合优化问题；不做固定功率/带宽消融、不新增固定策略、不做 Val-Unseen/Test。
- 完成 DDPG-A 与原始 DDPG-2x256 的双目标、同任务配对、MEC关联行为、候选MEC条件资源机制专项对比；完成 PPO/DDPG/TD3/SAC-Hybrid/DDQN-Branch/DQN-Branch/DDPG-A 七算法统一对比与 Pareto 分析；生成全部图表/CSV/报告并分阶段推送 GitHub 与远端校验。

## 2. DDPG-A 与原始 DDPG 结构差异

- 相同：state159；hidden_dims [256,256] ReLU；固定学习率 5e-5；batch64；warmup2000；update_every4；replay50000；gamma1.0；tau0.005；epsilon1.0→0.05 over4000；grad_clip1.0；seed42；fresh Ep0→6000；P∈[0.05,0.20]W、B∈[2,10]MHz；K10-A奖励(alpha0.1,beta0.9,d_ref400ms)。
- 结构差异：原始 DDPG Actor=`JointActorCritic` 输出 10 MEC logits + **2 个全局资源**（同一组 P/B 用于任意被选 MEC，12维输出）；DDPG-A Actor=`JointActorConditional` 输出 10 MEC logits + 10 per-node power raw_u + 10 per-node bandwidth raw_u（30维输出），每个候选 MEC 的资源按该节点自身可行下界映射：`P_m=P_lo,m+0.5*(u_P,m+1)*(0.2-P_lo,m)`，`B_m=B_lo,m+0.5*(u_B,m+1)*(1e7-B_lo,m)`。
- Critic：两者均为原始单 `JointCritic(state159 + 12d action)`；DDPG-A 仅改变 Actor 的条件资源输出与数据流，不引入第二 Critic、不改奖励、不改环境。
- 配置对比审计：存储的共享超参数完全一致=True，环境/动作/奖励常量完全一致=True；`optimizer/activation` 在两份 effective_config 中均未显式存储（同一训练代码族默认 Adam/ReLU）。源配置副本：`audit/ddpg_a_effective_config.json`；对比：`audit/config_comparison_with_original_ddpg.json`。

## 3. 评测代码及动作映射正确性检查

- 严格加载 6 个候选 checkpoint（pi/pit/q/qt，policy keys 严格匹配）全部通过：True；与原始 DDPG/DDPG-B/三层256旧模型区别检查通过（task_name=K12-Joint-E-DDPG-A、algorithm=ddpg_a、variant=ddpg_a、hidden[256,256]、run_dir唯一、30输出policy_io）。
- 确定性部署规则：`p=masked_softmax(logits,node_mask)` → 仅在可行 MEC 中 `m*=argmax` → 只取 `u_P=raw_u_p_nodes[m*], u_B=raw_u_b_nodes[m*]` → 用 `P_lo[m*],B_lo[m*]` 经 `env.phys.continuous_to_physical` 得执行 P、B；禁用噪声/梯度/Replay/Target actor；不对候选平均，不独立取最大功率/最大带宽节点。
- `audit/ddpg_a_deterministic_action_test.json`：31/31 PASS，含 6 checkpoint strict load、网络维度、masked_softmax 不可行节点概率为0、无可行MEC返回None、重复推理逐位一致、无NaN/Inf、训练参考 last500/4501–5000 重算匹配、真实环境隔离 2-task smoke（GPU0，服务步123，候选资源变化步123/123，非法0，资源索引不一致0）。
- 与训练源码 `k12_joint_e/scripts/e_train.py::execute_action_continuous(ddpg_a, explore=False)` 逐案一致性：64 组随机状态/掩码/节点下界，all_matched=True，最大误差={'P': 0.0, 'B': 0.0, 'u_p': 0.0, 'u_b': 0.0, 'logits': 0.0, 'nodeP': 0.0, 'nodeB': 0.0}。
- `audit/ddpg_a_resource_index_test.json`：18/18 PASS；构造不可行节点拥有最大logit、不同候选MEC不同P/B、同raw_u不同节点下界等样本，证实选中节点合法、执行资源来自被选中节点自身输出/下界。
- 正式 Val-Seen 每步同样强制校验资源索引一致与候选资源合法性（见 `val_seen/evaluation_audit.json` 与 `data/val_seen_ddpg_a_candidate_diagnostics.json`）。

## 4. 已有训练收敛结果（不重新训练）

- 读取 K12-Joint-E-DDPG-A 原始 6000 轮 history；最后500轮参考校验全部通过（Reward=0.781090、SR=46.40%、单步时延=72.510 ms、SLE_train=0.3883、Mean P=0.1814W、Mean B=9.46MHz、JointSat95=66.19%；4501–5000 Reward=0.790662、SR=53.60%、时延=70.980ms）。
- 与原始DDPG last500：DDPG-A Reward=0.781090 vs 0.790536；SR=46.40% vs 51.80%；单步时延=72.51 vs 70.79 ms；SLE_train=0.3883 vs 0.4355。
- 训练收敛曲线（M100/M150/M200，直接读取原始history滚动计算，无平滑/拟合）见 Figure 1/2/3；完整滚动数据 `data/training_curves_7algos_M100_M150_M200.csv.gz`，最后500轮表 `data/training_last500_7algos.csv`。

## 5. 六个 checkpoint 的完整 Dev-300 结果

| Rank | Ep | Avg Reward | SR% | 成功数 | 成功单步时延(ms) | 成功累积时延(ms) | SLE | Mean P(W) | Mean B(MHz) | PowerSat95 | BwSat95 | JointSat95 | Mean总能耗(J) | Max总能耗(J) | TX能耗(J) | 能量违反 | 时延违反 | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5000 | 0.80670277 | 52.33 | 157/300 | 64.9103 | 2816.20 | 0.446901 | 0.1932 | 9.6714 | 89.70% | 88.01% | 78.35% | 17223.39 | 54731.27 | 0.67697 | 0 | 0 | True |
| 2 | 6000 | 0.80564423 | 50.67 | 152/300 | 63.2562 | 2739.07 | 0.434555 | 0.1848 | 9.9479 | 79.83% | 97.28% | 77.35% | 17390.25 | 54473.16 | 0.64589 | 0 | 0 | False |
| 3 | 4000 | 0.80403746 | 50.00 | 150/300 | 63.8352 | 2839.75 | 0.428185 | 0.1893 | 9.8672 | 88.81% | 95.62% | 84.43% | 16693.77 | 54527.04 | 0.66560 | 0 | 0 | False |
| 4 | 5500 | 0.80054921 | 52.00 | 156/300 | 66.8836 | 2968.04 | 0.441746 | 0.1788 | 9.5324 | 78.88% | 80.65% | 62.14% | 17712.17 | 54617.36 | 0.67399 | 0 | 0 | False |
| 5 | 3500 | 0.79949932 | 54.67 | 164/300 | 66.3731 | 2927.66 | 0.465028 | 0.1629 | 9.6659 | 70.57% | 91.55% | 62.14% | 17197.68 | 54972.35 | 0.63110 | 0 | 0 | False |
| 6 | 4500 | 0.79372845 | 54.00 | 162/300 | 71.1439 | 3334.20 | 0.453560 | 0.1924 | 9.7234 | 92.45% | 92.38% | 84.94% | 17468.22 | 55036.84 | 0.74276 | 0 | 0 | False |

- 每个候选 checkpoint 独立进程、300 唯一 Dev 任务、与 K12-Joint-D 同一 manifest（SHA `a1477d253c24…`）；每个任务奖励/时延/能量恒等式、360000J 能量预算、约束0违反、候选资源索引检查均通过；MEC节点选择分布见 `dev300/all_6_checkpoint_metrics.csv`。

## 6. C1 选择过程

- 规则：C1=(1/300)Σ actual_episode_reward；第一优先级 Dev-300 平均奖励最高；完全相同时依次 SR 更高 → 成功任务平均单步时延更低 → Episode 更小；不使用 Val-Seen、不设 SR 门槛、不以 SLE 替代。
- 结果：**DDPG-A Ep5000** 入选（SHA256 `61e27ea9c817713fff0f8289113f9b71aa1239ddf910e78d0d52c41bb0126535`；Dev-300 Avg Reward=0.8067027664，SR=52.3333%，单步时延=64.9103 ms，累积时延=2816.2006 ms，SLE=0.44690149）。
- C1 排名详见 `dev300/c1_ranking_ddpg_a.csv`、`dev300/c1_selected_checkpoint.json`、`dev300/checkpoint_audit.json`、`dev300/C1_SELECTION_REPORT.md`；Figure 4 与原始 DDPG 六候选对比。

## 7. Val-Seen 完整闭环测试

- 仅使用 C1 选中 Ep5000；单进程、不分片完成 2498/2498 唯一任务，顺序严格与 Val-Seen manifest 一致（SHA `2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446`）。
| 指标 | 数值 |
|---|---:|
| Average Reward | 0.7985423353 |
| SR | 51.561249% (1288/2498) |
| 成功任务平均单步时延（等权） | 67.856127 ms |
| 成功任务平均累积时延 | 3260.756243 ms |
| SLE = SR*(1-0.9*L/400) | 0.4368906904 |
| 独立逐任务 SLE | 0.4368906904（误差 0.000） |
| 服务步加权成功时延（补充，非官方） | 69.447933 ms |
- 导航步数均值=75.5985；有效MEC服务次数总=188845，均值=75.5985；零服务任务=0；终止原因={"success": 1288, "premature_stop": 123, "out_of_bounds": 847, "step_cap": 240}。
- 逐任务记录：`val_seen/journal.jsonl`、`val_seen/task_results.csv`；汇总/审计：`val_seen/val_seen_summary.json`、`val_seen/metrics.json`、`val_seen/evaluation_audit.json`、`reports/VAL_SEEN_DDPG_A_REPORT.md`。

## 8. DDPG 与 DDPG-A 专项对比

| 指标 | DDPG-A | 原始 DDPG | 差值(A−D) | 相对变化 |
|---|---:|---:|---:|---:|
| Avg Reward | 0.7985423353 | 0.8105321431 | -0.01198981 | -1.4793% |
| SR% | 51.561249 | 53.642914 | -2.081665pp | -3.8806% |
| 成功单步时延(ms) | 67.856127 | 63.648918 | +4.207209 | +6.6100% |
| 成功累积时延(ms) | 3260.756243 | 3233.138918 | +27.617325 | +0.8542% |
| SLE | 0.4368906904 | 0.4596070904 | -0.02271640 | -4.9426% |

- 同任务配对分析（见第13章）：共同成功 1116，共同失败 986，仅DDPG-A成功 172，仅原始DDPG成功 224；McNemar精确双侧 p=0.010292。
- Figure 5/10 及 `reports/DDPG_A_VS_DDPG_REPORT.md`、`data/ddpg_a_vs_ddpg_special_comparison.json` 给出完整对比。

## 9. 七算法统一性能对比

| 算法 | Ckpt Ep | Val Reward | Val SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 总能耗(J) | TX能耗(J) | Mean上行L(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-2×256 | 6000 | 0.7683827998 | 53.522818 | 81.710507 | 3988.402674 | 0.4368272082 | 0.182926 | 9.112499 | 7.3178% | 19646.2067 | 0.98691496 | 71.639510 |
| DDPG-2×256 | 5000 | 0.8105321431 | 53.642914 | 63.648918 | 3233.138918 | 0.4596070904 | 0.199512 | 10.000000 | 99.3548% | 20524.2112 | 0.81445017 | 51.997315 |
| TD3-2×256 | 5500 | 0.7986653461 | 42.033627 | 62.697571 | 2400.976712 | 0.3610396270 | 0.180061 | 9.999853 | 79.0172% | 15365.8057 | 0.53626277 | 51.918515 |
| SAC-Hybrid | 3500 | 0.7852050146 | 45.596477 | 69.060073 | 3113.284606 | 0.3851146110 | 0.152986 | 8.545063 | 0.5329% | 17313.3384 | 0.59340590 | 58.146314 |
| DDQN-Branch | 4000 | 0.7325142559 | 51.441153 | 93.445395 | 4633.032894 | 0.4062554056 | 0.167727 | 7.747508 | 19.2334% | 20056.9436 | 1.04655743 | 83.852122 |
| DQN-Branch | 5500 | 0.7144708980 | 53.122498 | 99.351799 | 5198.222702 | 0.4124741260 | 0.138328 | 7.527648 | 11.0948% | 20936.6192 | 1.01997011 | 90.821564 |
| DDPG-A | 5000 | 0.7985423353 | 51.561249 | 67.856127 | 3260.756243 | 0.4368906904 | 0.194058 | 9.598040 | 77.8455% | 20223.9630 | 0.83054565 | 55.745735 |

### 14项独立排名

| 指标 | 排名 |
|---|---|
| 最后500轮训练平均奖励 | DDPG-2×256 (0.790536) > TD3-2×256 (0.783970) > DDPG-A (0.781090) > SAC-Hybrid (0.755168) > PPO-2×256 (0.753205) > DDQN-Branch (0.718274) > DQN-Branch (0.705082) |
| 最后500轮训练SR | DQN-Branch (53.800000) > DDPG-2×256 (51.800000) > SAC-Hybrid (51.800000) > DDQN-Branch (50.600000) > PPO-2×256 (50.200000) > DDPG-A (46.400000) > TD3-2×256 (40.000000) |
| 最后500轮训练成功单步时延 | TD3-2×256 (67.272039) > DDPG-2×256 (70.794845) > DDPG-A (72.510065) > SAC-Hybrid (83.471167) > PPO-2×256 (86.137803) > DDQN-Branch (101.429625) > DQN-Branch (107.010891) |
| 最后500轮训练SLE_train | DDPG-2×256 (0.435489) > SAC-Hybrid (0.420714) > DQN-Branch (0.408463) > PPO-2×256 (0.404707) > DDQN-Branch (0.390522) > DDPG-A (0.388299) > TD3-2×256 (0.339455) |
| Dev-300 C1 | DDPG-2×256 (0.813591) > DDPG-A (0.806703) > TD3-2×256 (0.799746) > SAC-Hybrid (0.784182) > PPO-2×256 (0.769348) > DDQN-Branch (0.743642) > DQN-Branch (0.735541) |
| Val-Seen平均奖励 | DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > DDPG-A (0.798542) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471) |
| Val-Seen SR | DDPG-2×256 (0.536429) > PPO-2×256 (0.535228) > DQN-Branch (0.531225) > DDPG-A (0.515612) > DDQN-Branch (0.514412) > SAC-Hybrid (0.455965) > TD3-2×256 (0.420336) |
| Val-Seen成功单步时延 | TD3-2×256 (62.697571) > DDPG-2×256 (63.648918) > DDPG-A (67.856127) > SAC-Hybrid (69.060073) > PPO-2×256 (81.710507) > DDQN-Branch (93.445395) > DQN-Branch (99.351799) |
| Val-Seen成功累积时延 | TD3-2×256 (2400.976712) > SAC-Hybrid (3113.284606) > DDPG-2×256 (3233.138918) > DDPG-A (3260.756243) > PPO-2×256 (3988.402674) > DDQN-Branch (4633.032894) > DQN-Branch (5198.222702) |
| Val-Seen SLE | DDPG-2×256 (0.459607) > DDPG-A (0.436891) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040) |
| 平均发射功率 | DQN-Branch (0.138328) > SAC-Hybrid (0.152986) > DDQN-Branch (0.167727) > TD3-2×256 (0.180061) > PPO-2×256 (0.182926) > DDPG-A (0.194058) > DDPG-2×256 (0.199512) |
| 平均带宽 | DQN-Branch (7.527648) > DDQN-Branch (7.747508) > SAC-Hybrid (8.545063) > PPO-2×256 (9.112499) > DDPG-A (9.598040) > TD3-2×256 (9.999853) > DDPG-2×256 (10.000000) |
| 平均任务总能耗 | TD3-2×256 (15365.805697) > SAC-Hybrid (17313.338427) > PPO-2×256 (19646.206652) > DDQN-Branch (20056.943582) > DDPG-A (20223.962965) > DDPG-2×256 (20524.211204) > DQN-Branch (20936.619203) |
| 平均通信发射能耗 | TD3-2×256 (0.536263) > SAC-Hybrid (0.593406) > DDPG-2×256 (0.814450) > DDPG-A (0.830546) > PPO-2×256 (0.986915) > DQN-Branch (1.019970) > DDQN-Branch (1.046557) |

- 七算法原始数据一致性核验：2498任务ID/顺序一致、环境/专家/P-B范围/K10-A奖励/SLE公式/360000J预算一致；见 `data/seven_algo_verification.json`、`reports/SEVEN_ALGO_COMPARISON_REPORT.md`。

## 10. MEC 关联行为对比

| 指标 | DDPG-A | 原始 DDPG | 差值(A−D) |
|---|---:|---:|---:|
| MEC Top1占比 | 0.268336 | 0.314106 | -0.045770 |
| MEC Top3占比 | 0.715327 | 0.810273 | -0.094946 |
| MEC最大节点占比 | 0.268336 | 0.314106 | -0.045770 |
| MEC熵(归一化) | 0.683544 | 0.665367 | +0.018177 |
| MEC HHI | 0.213596 | 0.238201 | -0.024605 |
| 专家熵(归一化) | 0.836490 | 0.808520 | +0.027970 |
| 专家Top1占比 | 0.355127 | 0.340817 | +0.014310 |

- DDPG-A 10个MEC节点步级选择计数：{"0": 0, "1": 0, "2": 0, "3": 22799, "4": 0, "5": 40147, "6": 50674, "7": 30960, "8": 44265, "9": 0}
- 原始DDPG 10个MEC节点步级选择计数：{"0": 0, "1": 1733, "2": 18151, "3": 0, "4": 0, "5": 60478, "6": 16646, "7": 47470, "8": 48062, "9": 0}
- 同专家不同节点选择分布、逐节点平均功率/带宽/上行通信时延/服务时延见 `data/behavior_ddpg_vs_ddpg_a.json` 与 Figure 10。

## 11. 通信资源分配分析

| 算法 | Mean P(W) | P10/P50/P90/P95 (W) | Mean B(MHz) | B10/B50/B90/B95 (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat90/95/99 | JointExactMax |
|---|---:|---|---:|---|---|---|---|---|
| PPO-2×256 | 0.182926 | 0.1745/0.1828/0.1916/0.1935 | 9.112499 | 8.7989/9.1018/9.4460/9.5033 | 63.13%/20.88%/0.03% | 64.87%/8.35%/0.00% | 55.13%/7.32%/0.00% | 0.00% |
| DDPG-2×256 | 0.199512 | 0.2000/0.2000/0.2000/0.2000 | 10.000000 | 10.0000/10.0000/10.0000/10.0000 | 99.48%/99.35%/98.94% | 100.00%/100.00%/100.00% | 99.48%/99.35%/98.94% | 94.50% |
| TD3-2×256 | 0.180061 | 0.1357/0.1986/0.2000/0.2000 | 9.999853 | 9.9999/10.0000/10.0000/10.0000 | 81.35%/79.02%/73.59% | 100.00%/100.00%/99.99% | 81.35%/79.02%/73.59% | 43.47% |
| SAC-Hybrid | 0.152986 | 0.1314/0.1539/0.1738/0.1788 | 8.545063 | 7.5352/8.6656/9.3687/9.4932 | 8.73%/1.19%/0.05% | 38.52%/9.42%/0.01% | 4.94%/0.53%/0.01% | 0.00% |
| DDQN-Branch | 0.167727 | 0.1220/0.1769/0.2000/0.2000 | 7.747508 | 6.5422/7.7692/9.0647/9.5556 | 67.67%/67.67%/67.67% | 30.11%/30.11%/30.11% | 19.23%/19.23%/19.23% | 19.23% |
| DQN-Branch | 0.138328 | 0.1045/0.1373/0.1744/0.1913 | 7.527648 | 5.8017/7.4778/9.5294/9.9073 | 26.69%/26.69%/26.69% | 37.87%/37.87%/37.87% | 11.09%/11.09%/11.09% | 11.09% |
| DDPG-A | 0.194058 | 0.1827/0.2000/0.2000/0.2000 | 9.598040 | 8.6434/9.9849/10.0000/10.0000 | 93.63%/92.22%/88.29% | 88.66%/85.41%/77.79% | 82.35%/77.85%/67.84% | 38.73% |

- 资源统计同时保存任务等权（主口径）、服务步加权补充与步级精确分布：`data/seven_algo_resource_stats.csv`、`data/val_seen_ddpg_a_resource_stats.csv`、`val_seen/metrics.json`。DDPG-A 随MEC的资源差异与饱和/JointSat详见第15章与 `data/val_seen_ddpg_a_candidate_diagnostics.json`。

## 12. UAV 能耗及约束分析

| 算法 | 平均总能耗(J) | 最大总能耗(J) | 成功均值(J) | 失败均值(J) | 平均TX(J) | 编码(J) | 悬停(J) | 服务(J) | 运动(J) | TX占比 | 运动占比 | 最低剩余(J) | 平均/最大电池使用 | 能量违反 | 时延违反 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| PPO-2×256 | 19646.21 | 56307.17 | 12717.25 | 27625.55 | 0.986915 | 8.365 | 1039.77 | 1049.13 | 18597.08 | 0.0050% | 94.6599% | 303692.83 | 5.4573% / 15.6409% | 0 | 0 |
| DDPG-2×256 | 20524.21 | 54776.87 | 13186.28 | 29015.43 | 0.814450 | 8.862 | 838.64 | 848.32 | 19675.89 | 0.0040% | 95.8667% | 305223.13 | 5.7012% / 15.2158% | 0 | 0 |
| TD3-2×256 | 15365.81 | 53937.14 | 10011.55 | 19248.38 | 0.536263 | 6.595 | 621.56 | 628.70 | 14737.11 | 0.0035% | 95.9085% | 306062.86 | 4.2683% / 14.9825% | 0 | 0 |
| SAC-Hybrid | 17313.34 | 55284.59 | 11434.98 | 22240.08 | 0.593406 | 7.403 | 810.34 | 818.34 | 16495.00 | 0.0034% | 95.2734% | 304715.41 | 4.8093% / 15.3568% | 0 | 0 |
| DDQN-Branch | 20056.94 | 57428.75 | 12630.50 | 27924.20 | 1.046557 | 8.448 | 1274.13 | 1283.63 | 18773.31 | 0.0052% | 93.6001% | 302571.25 | 5.5714% / 15.9524% | 0 | 0 |
| DQN-Branch | 20936.62 | 59238.43 | 13047.70 | 29876.49 | 1.019970 | 8.752 | 1486.67 | 1496.44 | 19440.18 | 0.0049% | 92.8525% | 300761.57 | 5.8157% / 16.4551% | 0 | 0 |
| DDPG-A | 20223.96 | 55335.46 | 12516.21 | 28428.58 | 0.830546 | 8.692 | 884.60 | 894.13 | 19329.84 | 0.0041% | 95.5789% | 304664.54 | 5.6178% / 15.3710% | 0 | 0 |

- 能耗恒等式：E_initial(360000J)=E_consumed+E_remaining；total_task_energy = service_energy + motion_energy；service_energy = hover + encoding + TX + extra；未重复累加包含分量。DDPG-A 全部约束计数：`{"power_oob_steps_step_level": 0, "bandwidth_oob_steps_step_level": 0, "power_bandwidth_oob_steps_task_sum": 0, "invalid_mec_action_count": 0, "projection_flag_steps": 11654, "resource_constraint_active_steps": 18867, "candidate_energy_infeasible_events": 0, "candidate_deadline_infeasible_events": 0, "energy_budget_violation_count": 0, "energy_budget_violation_tasks": 0, "energy_related_failure_tasks": 0, "deadline_violation_count": 0, "no_feasible_mec_count_task_sum": 0, "step_deadline_invalid": 0, "step_energy_invalid": 0, "step_coverage_invalid": 0, "step_level_projection": 11654, "step_level_resource_constraint_active": 18867, "candidate_resource_illegal_steps": 0, "resource_index_mismatch_steps": 0}`。

## 13. 同任务配对统计

- 配对规则：按同一 task_id（2498任务顺序与manifest一致）配对；Bootstrap seed=20270101，重复=10000；单训练种子任务级区间不能替代多seed训练实验。
- 共同成功 1116、共同失败 986、仅DDPG-A成功 172、仅DDPG成功 224；McNemar精确双侧 p=0.010292。

| 配对指标 | N | DDPG-A均值 | DDPG均值 | 差值均值(A−D) | 95% CI | P(diff>0) |
|---|---:|---:|---:|---:|---|---:|
| common_success_single_step_latency_ms_ddpg_a_minus_ddpg | 1116 | 68.117013 | 63.457865 | +4.659147 | [+3.824145, +5.520573] | 1.0000 |
| common_success_cumulative_latency_ms_ddpg_a_minus_ddpg | 1116 | 3221.062493 | 3029.154730 | +191.907763 | [+131.288257, +249.859058] | 1.0000 |
| common_success_mean_power_w_ddpg_a_minus_ddpg | 1116 | 0.193707 | 0.199664 | -0.005957 | [-0.007141, -0.004828] | 0.0000 |
| common_success_mean_bandwidth_mhz_ddpg_a_minus_ddpg | 1116 | 9.557722 | 10.000000 | -0.442278 | [-0.495981, -0.389886] | 0.0000 |
| common_success_total_task_energy_j_ddpg_a_minus_ddpg | 1116 | 12333.812279 | 12417.006995 | -83.194716 | [-262.126768, +73.799718] | 0.1615 |
| common_success_transmission_energy_j_ddpg_a_minus_ddpg | 1116 | 0.505899 | 0.491754 | +0.014145 | [+0.002722, +0.025092] | 0.9927 |
| per_task_reward_ddpg_a_minus_ddpg | 2498 | 0.798542 | 0.810532 | -0.011990 | [-0.013945, -0.009982] | 0.0000 |
| per_task_success_indicator_ddpg_a_minus_ddpg | 2498 | 0.515612 | 0.536429 | -0.020817 | [-0.036429, -0.004804] | 0.0043 |
| per_task_sle_ddpg_a_minus_ddpg | 2498 | 0.436891 | 0.459607 | -0.022716 | [-0.036034, -0.009348] | 0.0004 |
| per_task_total_energy_j_ddpg_a_minus_ddpg | 2498 | 20223.962965 | 20524.211204 | -300.248239 | [-727.301408, +123.835939] | 0.0805 |
| per_task_transmission_energy_j_ddpg_a_minus_ddpg | 2498 | 0.830546 | 0.814450 | +0.016095 | [-0.003158, +0.035666] | 0.9506 |

## 14. Pareto 双目标分析

- 目标：最大化 Val-Seen SR、最小化成功任务平均单步时延；非支配点：DDPG-2×256, TD3-2×256。
- DDPG-A 是否被原始DDPG支配：True；DDPG-A 被支配集合：['ddpg']。

| 算法 | SR% | 单步时延(ms) | SLE | Pareto非支配 | 被谁支配 | 支配谁 |
|---|---:|---:|---:|---|---|---|
| PPO-2×256 | 53.5228 | 81.7105 | 0.436827 | False | ddpg | ddqn_branch,dqn_branch |
| DDPG-2×256 | 53.6429 | 63.6489 | 0.459607 | True | — | ppo,sac_hybrid,ddqn_branch,dqn_branch,ddpg_a |
| TD3-2×256 | 42.0336 | 62.6976 | 0.361040 | True | — | — |
| SAC-Hybrid | 45.5965 | 69.0601 | 0.385115 | False | ddpg,ddpg_a | — |
| DDQN-Branch | 51.4412 | 93.4454 | 0.406255 | False | ppo,ddpg,ddpg_a | — |
| DQN-Branch | 53.1225 | 99.3518 | 0.412474 | False | ppo,ddpg | — |
| DDPG-A | 51.5612 | 67.8561 | 0.436891 | False | ddpg | sac_hybrid,ddqn_branch |

## 15. 改进有效性判断（含DDPG-A候选MEC条件资源机制证据）

- **候选MEC差异化资源输出**：候选资源随MEC变化步比例=1.000000；候选功率 std/range 均值=0.031086 / 0.082988 W；带宽 std/range 均值=448194.0 / 1331390.9 Hz；选中最大功率节点比例=0.3724、最大带宽节点比例=0.4024；候选非法步=0；执行资源与选中节点输出不一致步=0。
- **饱和率**：DDPG-A vs DDPG：JointSat95 77.8455% vs 99.3548%；PowerSat95 92.2224% vs 99.3548%；BandwidthSat95 85.4076% vs 100.0000%；Mean P 0.194058 vs 0.199512 W；Mean B 9.598040 vs 10.000000 MHz。
- **时延/成功率保持**：SR 51.5612% vs 53.6429%；成功单步时延 67.8561 vs 63.6489 ms；累积时延 3260.7562 vs 3233.1389 ms；Reward 0.79854234 vs 0.81053214；SLE 0.43689069 vs 0.45960709。
- **能耗**：TX均值 0.83054565 vs 0.81445017 J；任务总能耗均值 20223.96 vs 20524.21 J；最大电池使用 15.3710% vs 15.2158%。
- 综合判断：见结论摘要问题3/4/5/6/8/10；如未超过原始DDPG，报告如实呈现，不做选择性展示。

## 16. 研究局限及后续改进建议

- 单训练种子(seed42)：任务级配对Bootstrap CI仅反映固定策略在2498任务上的抽样不确定性，不能替代多随机种子训练实验；本次未新增多seed、固定资源、连续化或改档位反事实实验。
- 本次不重训/不重测其他六算法；六算法结果严格来自既有原始记录；不修改奖励/环境/超参数/资源区间。
- DDPG-A 的 MEC关联与每节点条件资源输出由同一 Actor 与单 Critic 联合优化；观测到候选输出随MEC显著变化，但部分低频节点资源头有效样本少（训练last500节点选择计数均值与Val节点选择占比见 `candidate_resource_mechanism_analysis.json`），且单一标量Q难以分离关联与资源贡献，可能限制学习稳定性。
- 后续建议：①多seed重复验证DDPG-A稳定性；②针对低频MEC节点做均衡采样/分层资源头正则或更充分的探索；③研究解耦的MEC关联与条件资源价值估计（如双Critic/分解优势）而不改变正式奖励；④对比原始DDPG全局资源与条件资源架构时做控制变量实验；⑤在资源效率/饱和约束方面探索非破坏性的辅助正则（需另立实验，不改本实验结论）。

## 图表清单（Figure 1–11；PNG 300dpi + PDF + 源CSV + 绘图代码）

| 图 | 文件 | 源CSV |
|---|---|---|
| Figure 1 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig1_ddpg_vs_ddpg_a_training_convergence.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig1_ddpg_vs_ddpg_a_training_convergence.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig1_ddpg_vs_ddpg_a_training_convergence_source.csv` |
| Figure 2 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig2_seven_algo_reward_05_09.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig2_seven_algo_reward_05_09.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig2_seven_algo_reward_convergence_source.csv` |
| Figure 2 (zoom) | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig2_seven_algo_reward_zoom.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig2_seven_algo_reward_zoom.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig2_seven_algo_reward_convergence_source.csv` |
| Figure 3 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig3_seven_algo_three_metrics.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig3_seven_algo_three_metrics.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig3_seven_algo_three_metrics_source.csv` |
| Figure 4 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig4_ddpg_vs_ddpg_a_c1_screening.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig4_ddpg_vs_ddpg_a_c1_screening.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig4_ddpg_vs_ddpg_a_c1_screening_source.csv` |
| Figure 5 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig5_ddpg_vs_ddpg_a_closed_loop_core.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig5_ddpg_vs_ddpg_a_closed_loop_core.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig5_ddpg_vs_ddpg_a_closed_loop_core_source.csv` |
| Figure 6 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig6_seven_algo_val_seen_closed_loop.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig6_seven_algo_val_seen_closed_loop.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig6_seven_algo_val_seen_closed_loop_source.csv` |
| Figure 7 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig7_seven_algo_comprehensive_eval.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig7_seven_algo_comprehensive_eval.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig7_seven_algo_comprehensive_eval_source.csv` |
| Figure 8 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig8_seven_algo_communication_resource.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig8_seven_algo_communication_resource.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig8_seven_algo_communication_resource_source.csv` |
| Figure 9 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig9_seven_algo_uav_energy.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig9_seven_algo_uav_energy.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig9_seven_algo_uav_energy_source.csv` |
| Figure 10 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig10_ddpg_vs_ddpg_a_behavior.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig10_ddpg_vs_ddpg_a_behavior.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig10_ddpg_vs_ddpg_a_behavior_source.csv` |
| Figure 11 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig11_seven_algo_double_objective_scatter.png` / `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/fig11_seven_algo_double_objective_scatter.pdf` | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e_ddpg_a_eval/plots/source/fig11_seven_algo_double_objective_scatter_source.csv` |

- 绘图代码：`scripts/a_plots.py`（副本 `plots/source/a_plots.py`）；颜色：PPO深蓝、DDPG红、TD3橙、SAC-Hybrid绿、DDQN-Branch紫、DQN-Branch金黄、DDPG-A青蓝；实线、无拟合/平滑/插值。

## 重点问题逐项回答

### 问题1

C1 最终选中 **Ep5000**（Dev-300 Avg Reward=0.8067027664，SR=52.3333%，单步时延=64.9103 ms，SLE=0.44690149）。是否位于4500–5000附近：**是**。规则严格为最大Dev-300平均奖励（平局SR高→时延低→Ep小），未使用Val-Seen/SLE。

### 问题2

训练侧 DDPG-A 最后500轮 SR=46.40%，原始DDPG最后500轮 SR=51.80%（差 -5.40pp）；闭环 Val-Seen SR：DDPG-A=51.5612%，原始DDPG=53.6429%（差 -2.0817pp）。闭环确实体现了训练SR下降。

### 问题3

DDPG-A Val-Seen Avg Reward=0.7985423353，原始DDPG=0.8105321431（参考0.8105附近），差值 -0.01198981（-1.4793%）。是否超过原始DDPG 0.8105：**否**。

### 问题4

DDPG-A Val-Seen SLE=0.4368906904，原始DDPG=0.4596070904，差值 -0.02271640（-4.9426%）。是否超过原始DDPG 0.4596：**否**。

### 问题5

DDPG-A Val-Seen SR=51.5612%（目标保持约53.64%），成功单步时延=67.8561 ms（原始DDPG=63.6489 ms，目标降低）。两项同时满足：**否**；实际差值 SR -2.0817pp，时延 +4.2072 ms。

### 问题6

DDPG-A vs 原始DDPG 饱和率：JointSat95 77.8455% vs 99.3548%（-0.215092）；PowerSat95 92.2224% vs 99.3548%；BandwidthSat95 85.4076% vs 100.0000%；Mean P 0.194058 vs 0.199512 W；Mean B 9.598040 vs 10.000000 MHz。是否明显降低：**是**（以任务等权主统计口径为准）。

### 问题7

自然闭环只读诊断：188845 个服务决策步中，可行候选MEC间资源输出变化步比例=1.000000（100.00%）；候选功率跨节点 std/range 均值=0.031086 W / 0.082988 W（相对std均值 0.175979）；候选带宽 std/range 均值=448194.0 Hz / 1331390.9 Hz；被选MEC为最大功率节点比例=0.3724、最大带宽节点比例=0.4024；执行资源与所选节点原始输出不一致计数=0。结论：**DDPG-A 确实针对不同候选MEC输出了差异化的功率/带宽**，且并非简单独立取最大节点；但是否把差异学到了“更优资源配置”需结合性能与饱和率判断（见Q3/Q4/Q6）。

### 问题8

平均通信发射能耗：DDPG-A=0.83054565 J vs 原始DDPG=0.81445017 J（差 +0.01609548 J）；平均任务总能耗：DDPG-A=20223.9630 J vs 原始DDPG=20524.2112 J（差 -300.2482 J）。是否实现更低通信能耗或总能耗：通信能耗降低=False；总能耗降低=True。

### 问题9

DDPG-A 七算法独立排名：训练last500奖励 #3、训练SR #6、训练时延 #3、训练SLE_train #6、Dev-300 C1 #2、Val Reward #3、Val SR #4、Val单步时延 #3、Val累积时延 #4、Val SLE #2、平均功率 #6、平均带宽 #5、平均总能耗 #5、平均TX能耗 #4。Val Reward排名：DDPG-2×256 (0.810532) > TD3-2×256 (0.798665) > DDPG-A (0.798542) > SAC-Hybrid (0.785205) > PPO-2×256 (0.768383) > DDQN-Branch (0.732514) > DQN-Branch (0.714471)；Val SLE排名：DDPG-2×256 (0.459607) > DDPG-A (0.436891) > PPO-2×256 (0.436827) > DQN-Branch (0.412474) > DDQN-Branch (0.406255) > SAC-Hybrid (0.385115) > TD3-2×256 (0.361040)。

### 问题10

以Val Reward/SLE为主：DDPG-A 未超过原始DDPG，SLE 未超过原始DDPG；资源侧饱和/能耗 有改善。是否具有足够实验依据作为后续改进基础：**是（性能或资源至少一项显示明确改进空间与机制证据）**；无论结论如何，本次候选条件资源机制已被证实实际生效（Q7），后续可在此基础上做针对性改进与多seed验证。

### 问题11

数据驱动的判断：训练最后500轮 DDPG-A Reward=0.781090/SR=46.40% vs 原始DDPG 0.790536/SR=51.80%；TD error last500=0.003117 vs —，loss_q=0.00001670 vs 0.00001732；Val SR=51.56% vs 53.64%；JointSat95=77.8455% vs 99.3548%。候选资源输出实测随MEC显著变化（变化步比例 1.0000），说明并非“资源头完全未学习/输出雷同”；但训练/Val中节点选择高度集中，低频节点（Val选中占比<1%节点 [0, 1, 2, 4, 9]；训练最后500轮平均每episode被选<1次的节点 ['0', '1', '2', '4', '9']）的专用资源头缺少有效训练样本，同时单一Critic需在同一标量Q下评估10组条件资源组合，信用分配与耦合优化更困难。因此主要问题更可能来自**MEC关联选择与条件资源头/单Critic价值估计的耦合过程（并叠加低频节点资源头训练不足）**，而不是单纯的MEC关联决策或资源头完全失效；连续资源分配本身的差异化已实现，但其与关联选择的联合最优尚未学稳。该判断基于现有观测与训练诊断，仍属需通过多seed/消融实验验证的推断。

## 最终验收与服务器清理

- 最终验收21项清单、13项最终汇报、GitHub远端验证与服务器清理记录见 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`、`final_status/SERVICE_CLEANUP_RECORD.json`。
