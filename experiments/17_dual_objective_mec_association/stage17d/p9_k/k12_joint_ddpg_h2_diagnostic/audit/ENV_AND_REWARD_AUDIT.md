# ENV_AND_REWARD_AUDIT — K12-Joint-DDPG-H2-Diagnostic

- 生成时间：2027-01-02 10:02:57
- 本文件以实际生效源码和 effective_config / env500.json 为准，不依据历史对话推断。

## 1. H2 配置核验

- effective_config：`/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam/runs/K12-Joint-DDPG-H2-LR1e4/effective_config.json`，SHA256 `1054414369cb62df4700cd2d94c50d7f55e9c78a21fad9a3654bee54197f4b08`。
- 全部超参数与H2参考一致：True；详情：`{"hidden_dims": {"expected": [256, 256], "actual": [256, 256], "match": true}, "fixed_lr": {"expected": 0.0001, "actual": 0.0001, "match": true}, "batch_size": {"expected": 64, "actual": 64, "match": true}, "warmup": {"expected": 2000, "actual": 2000, "match": true}, "update_every": {"expected": 4, "actual": 4, "match": true}, "replay_cap": {"expected": 50000, "actual": 50000, "match": true}, "gamma": {"expected": 1.0, "actual": 1.0, "match": true}, "tau": {"expected": 0.005, "actual": 0.005, "match": true}, "epsilon_start": {"expected": 1.0, "actual": 1.0, "match": true}, "epsilon_end": {"expected": 0.05, "actual": 0.05, "match": true}, "epsilon_schedule_episodes": {"expected": 4000, "actual": 4000, "match": true}, "grad_clip_norm": {"expected": 1.0, "actual": 1.0, "match": true}, "seed": {"expected": 42, "actual": 42, "match": true}, "episodes": {"expected": 6000, "actual": 6000, "match": true}}`。
- 网络：Actor hidden [256,256] deterministic 12 outputs (10 logits + raw_u_p + raw_u_b tanh)，参数量 109836；Critic hidden [256,256] 输入 state159+action12，参数量 110081；输出shape={'logits': [2, 10], 'raw_u_p': [2], 'raw_u_b': [2]}。

## 2. 环境与状态/动作/奖励实际实现

- 真实环境代码：`experiments/17_dual_objective_mec_association/src/env17.py`（EpisodeEnv17）+ `stage17d/p9_k/k12_joint_ddpg_hyperparam/scripts/j_env.py`（JointEnv + K2Env）+ `j_action.py`（JointPhysics/条件边界/编码）；状态 `k11_common.build_state_k11` variant K11-A 159-d；奖励 `k10_common.K10Reward`（K10-A）。
- 状态 159 维布局：[0:4] UAV pos x/1500,y/1500,step_idx/200,mean episode_e2e/100；[4:74] 10节点 × [dx/500,dy/500,distance/500,comm_ms/100,inf_ms/25,e2e_ms/100,available]；[74] remaining/initial；[75] consumed/task_budget；[76] remaining_energy_j/1e5；[77:87] reference candidate service_latency/400；[87:97] reference candidate energy/task_budget；[97:107] deadline_valid；[107:117] coverage_valid；[117:127] joint feasible node mask；[127] cumulative_coll_latency_ms/10000；[128] reward.sr_base；[129:149] predictor action probs 5×4；[149:153] predictor agreement 4；[153] predictor disagreement；[154:159] frozen expert closed-loop SR prior q_SR。
- 节点专家映射（env16 `DEPLOY=MODEL_ORDER*2`）：节点0..9 = `["small","medium","ts","tm","large","small","medium","ts","tm","large"]`；同专家对 (0,5),(1,6),(2,7),(3,8),(4,9)。
- 动作空间：联合动作 (m_t,P_t,B_t)，m∈10 MEC；P∈[0.05,0.20] W；B∈[2,10] MHz；Actor输出10 logits + raw_u_p/raw_u_b∈(-1,1)，对选中节点按条件可行矩形 `P=P_lo(m)+0.5(u_p+1)(P_max-P_lo(m))`，`B=B_lo(m)+0.5(u_b+1)(B_max-B_lo(m))` 映射；masked softmax 仅在可行节点 m∈node_mask 上归一化并取argmax（确定性）。
- 物理时延（JointPhysics / latency17 / comm17 / compute17）：`L(m,p,b)=d_uav_total_ms + d_up(m,p,b) + d_inf(m) + extra_uav_ms(0.00365ms)`；其中 `d_up=payload_bits/R_up`，`payload_bits=4281664`（env500.json），`R_up=B*log2(1+P*G(d_h)/noise(B))`，`d_inf=GFLOPs(model)/10 TFLOPS`（stage14r五专家GFLOPs：small 0.004473344、medium 14.978528、ts 39.671126、tm 100.025418、large 199.723981）。
- 参考资源：状态 159 中的 candidate latency/energy 是在参考配置 P=0.1W,B=5MHz 下计算；实际执行物理时延必须用当前实际执行 P_t,B_t 重新调用真实公式，**严禁用参考时延替代**。本诊断所有实际/候选比较均使用阶段五规定固定实际物理 P_t,B_t 的真实公式重算（或确定性Actor时的确定性映射P_a,B_a，协议B独立标注）。
- 可行性：覆盖距离 d_h<=500m；单步 D_coll<=400ms；单步服务+运动能量<=remaining_energy_j（360000J初始/安全预算）；节点条件边界 (P_lo,B_lo) 由 `JointPhysics.node_bounds` 对固定距离/专家/剩余能量二分求得（已核验单调上闭）；固定 P/B 下可行候选需同时满足 coverage&deadline&energy 与原 node_mask/P_lo/B_lo。
- 物理服务能耗公式（JointPhysics/k2 extra）：`e_coll = P_hover*d_coll/1000 + P_enc*d_uav/1000 + P_tx*d_up/1000`，`total_service_energy_j=e_coll+extra_energy_j`，`hover_power=P0+Pi`，`extra_energy_j=15.0*extra_uav_ms/1000`；env step实际还含运动能耗（Forward/Turn/Stop按env17动作固定费用）与运动能耗；诊断五用原环境深拷贝验证原动作-能量-奖励-下一状态一致性。
- 终止条件：按 env17/EpisodeEnv17：STOP成功/提前停止；碰撞/出界/step_cap=200；无可行MEC/非法MEC/能量预算耗尽；成功标志由环境维护，离线反事实保持任务成功标签与轨迹不变仅作参考。
- K10-A 奖励（`k10_common.K10Reward`）：step `r_t = -0.9*(c_t-c_{t-1}) + term`，`c_t=D_t/(T_t*400)`；terminal T>0: `term=0.9+0.1*S`；零服务终止 T=0: reward=0；任务总奖励 = `0.1*S + 0.9*(1 - L/400)`（T>0，L=D/T，成功/失败均按同一公式）；最后500轮统计使用原始 `actual_episode_reward` 简单均值，不平均M100/150/200。

## 3. 参考统计复算

| 组 | 窗口 | Reward | SR% | 成功单步时延 ms | SLE_train | 与参考一致 |
|---|---|---:|---:|---:|---:|---|
| DDPG-H2 | Ep5501-6000 | 0.792012 | 54.80 | 71.7310 | 0.459556 | True |
| DDPG-C | Ep5501-6000 | 0.780301 | 46.80 | 72.6502 | 0.391499 | True |
| DDPG-D | Ep5501-6000 | 0.185046 | 49.80 | 335.8636 | 0.121665 | True |

- 统计口径：SR=成功任务数/窗口任务数；成功任务单步时延仅对成功任务的有效服务步骤求均值（失败不零填充、不用累积时延替代）；SLE_train=SR*(1-0.9*L_succ/400)；所有参考值复算一致（容差内），详见 `audit/config_and_provenance_audit.json`。
