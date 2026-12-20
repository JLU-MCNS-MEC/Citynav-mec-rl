# K11-E DRL 实现机制审计报告

**口径**：基于实际加载源码与状态字典检查（`K11E_ALGORITHM_AUDIT.csv` 共 36 项；状态含义：PASS / CONFIRMED BUG / DESIGN LIMITATION / NEEDS FURTHER VERIFICATION）。本阶段只审计与诊断，未修改训练好的算法实现。

## DQN

| check_id | category | status | evidence |
|---|---|---|---|
| checkpoint_integrity_sha_ep_dim | model_loading | PASS | SHA=420a8e5df0360bb2…, ep=5000, state_dim=159, in/out=159/10 |
| eval_no_grad_eval_mode | eval_protocol | PASS | ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic |
| dqn_online_target_masked_argmax | mechanism | PASS | QNet17(state159,hidden256,out10) online q + target qt; masked_argmax sets infeasible entries to -1e18; eval action argmax of masked q |
| dqn_double_target_nstep_replay | mechanism | PASS | updates_p9.dqn_update_p9/dqn_target: online q selects a*=argmax q(s2,masked), target qt gathers; K10NStep(5,replay) n-step undiscounted gamma=1 transitions with terminal mask |
| dqn_epsilon_schedule | exploration | PASS | train_p6.epsilon linear 1.0 -> 0.05 over schedule=4000 episodes; eval explore=False no epsilon |
| action_index_mapping_0to9 | action_mapping | PASS | Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps |
| feasible_mask_handling | action_mapping | PASS | masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches |

## DDPG

| check_id | category | status | evidence |
|---|---|---|---|
| checkpoint_integrity_sha_ep_dim | model_loading | PASS | SHA=9db4920142ba140e…, ep=5000, state_dim=159, in/out=159/10 |
| eval_no_grad_eval_mode | eval_protocol | PASS | ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic |
| ddpg_discrete_adaptation | mechanism | DESIGN LIMITATION | ActorCritic17 outputs 10 discrete logits; training target uses target actor masked_softmax argmax (hard deterministic), actor loss -E_{p~softmax}[Q], single critic; epsilon-greedy uniform feasible exploration, eval masked argmax logits |
| ddpg_target_and_critic_update | mechanism | PASS | single critic q/qt; soft updates qt, pit with tau=0.005 each update; actor+cricic updates every update_every=4 after warmup 2000; gamma=1 |
| action_index_mapping_0to9 | action_mapping | PASS | Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps |
| feasible_mask_handling | action_mapping | PASS | masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches |

## TD3

| check_id | category | status | evidence |
|---|---|---|---|
| checkpoint_integrity_sha_ep_dim | model_loading | PASS | SHA=65026c43eeb344fd…, ep=4000, state_dim=159, in/out=159/10 |
| eval_no_grad_eval_mode | eval_protocol | PASS | ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic |
| td3_discrete_adaptation | mechanism | DESIGN LIMITATION | Discrete TD3: ActorCritic17 10 logits; twin critics q1/q2 + targets; target policy smoothing implemented as multinomial sampling from masked softmax(pit) on live feasible states; target min(q1t,q2t); eval masked argmax logits differs from stochastic target policy |
| td3_policy_delay_and_soft_update | mechanism | PASS | Actor delayed by critic_updates % policy_delay(2)==0; actor loss -E_p[min(q1,q2)] with p=masked_softmax(pi); target networks soft updated tau=0.005 only on actor-update steps; critic update every update_every=4 after warmup 2000 |
| td3_actor_saturation_risk | behavioral_risk | NEEDS FURTHER VERIFICATION | Long-run saturation/dead actions assessed empirically by K11E action-concentration and node-selection diagnostics; code-level no confirmed bug |
| action_index_mapping_0to9 | action_mapping | PASS | Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps |
| feasible_mask_handling | action_mapping | PASS | masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches |

## SAC

| check_id | category | status | evidence |
|---|---|---|---|
| checkpoint_integrity_sha_ep_dim | model_loading | PASS | SHA=2fcb30eeeaae8aab…, ep=5000, state_dim=159, in/out=159/10 |
| eval_no_grad_eval_mode | eval_protocol | PASS | ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic |
| sac_discrete_mechanism | mechanism | PASS | Discrete SAC: twin q1/q2 + targets; target V=E_p2[min(q1t,q2t)-alpha*log p2] masked softmax; actor loss E_p[alpha logp - min(q1,q2)]; auto alpha gradient on log_alpha*(entropy - eta*log(K_feasible)), clipped [1e-5,1e-3], eta=0.5; eval masked argmax probs |
| sac_entropy_sign_and_clip | mechanism | PASS | loss_alpha=(log_alpha*(ent-htarget))[valid].mean(); entropy above target decreases alpha, below increases; alpha clamped log bounds; verified code lines updates_p9.sac_update_p9 |
| action_index_mapping_0to9 | action_mapping | PASS | Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps |
| feasible_mask_handling | action_mapping | PASS | masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches |

## PPO

| check_id | category | status | evidence |
|---|---|---|---|
| checkpoint_integrity_sha_ep_dim | model_loading | PASS | SHA=e06f4e95fcf23004…, ep=5000, state_dim=159, in/out=159/10 |
| eval_no_grad_eval_mode | eval_protocol | PASS | ext_eval_worker.build_agent sets model.eval() and requires_grad_(False); workers wrapped in torch.no_grad(); explore=False deterministic |
| ppo_onpolicy_mechanism | mechanism | PASS | K10PpoBuffer collects actual rows; act_p9 explore=True multinomial samples with old logprob & value; GAE lambda=0.99 per episode; clip 0.2; epochs 4; minibatch128; entropy coef 0.001; target_kl 0.02; eval explore=False argmax masked prob |
| ppo_value_not_action_q | mechanism | PASS | PPO ac returns (logits, scalar state value); value logged as value_prediction, not per-action Q; action only from logits probabilities |
| action_index_mapping_0to9 | action_mapping | PASS | Env nodes order G1..G10; expert type from env.nodes[node]['model_type']; model_selection[node] incremented; worker asserts act_p9 action feasible and policy_argmax==raw_action for all logged baseline steps |
| feasible_mask_handling | action_mapping | PASS | masked_softmax/masked_argmax restrict feasible set; env re-validates and terminates on invalid action; eval asserts feasibility; baseline diagnostic had no infeasible action mismatches |

## 跨算法状态/部署审计

| check_id | category | status | evidence |
|---|---|---|---|
| dual_latency_feature_sources | state_features | DESIGN LIMITATION | State base features indices 4-73 use train16.state_features(env) -> env17.metrics() NodeModel comm_ms from Stage-12 protocol (P12.comm_latency_ms, 1,605,632-bit payload, 80/10m geometry) and e2e=enc+comm+inf; state[77:87] and env.step latency use Stage-17 latency17.service_latency_ms (50/10m geometry, current payload); exact mismatch quantified in K11E_DUAL_LATENCY_CONSISTENCY_REPORT |
| static_expert_quality_feature_binding | state_features | DESIGN LIMITATION | Five frozen expert closed-loop SR constants occupy state[154:159] without per-node binding; candidate attributes are separate at fixed node positions; MEC-to-quality binding is implicit through fixed positional layout, not explicit per-candidate feature block |
| predictor_outputs_in_state | state_features | PASS | J1A_M probs 5x4 flattened at 129:149, J1BC_M agreement 4 at 149:153, disagreement at 153; logged actual outputs; frozen models SHA verified |
| same_expert_node_shared_expert_model | expert_mapping | PASS | Deployment order DEPLOY=['small', 'medium', 'ts', 'tm', 'large', 'small', 'medium', 'ts', 'tm', 'large']; pairs G1-G6 small, G2-G7 medium, G3-G8 ts, G4-G9 tm, G5-G10 large; env.decide selects self.models[model_type] (same deterministic frozen model object per type), no node hidden state in expert forward; node selection changes candidate latency/energy and env.model_selection counts |

## 关键解释

- **DQN**：Double DQN（在线 q 选动作、目标 qt 估值）+ K10NStep(5) n-step 无折扣 replay + 终止 live 掩码；epsilon 1→0.05；eval masked argmax。无确认 bug。
- **DDPG**：离散动作改造版本，Actor 输出 10 logits，Critic 单 Q；训练目标用目标 Actor 的 masked_softmax argmax（硬目标），Actor 用 masked softmax 期望 Q；epsilon-greedy 探索；eval masked argmax。属于离散适配，无确认 bug，但存在策略饱和/低 actor-critic 一致性风险（实测一致率 14.5%）。
- **TD3**：离散 TD3，双 Critic、target policy smoothing 通过 multinomial 采样目标 Actor softmax 可行动作实现、target min(Q1t,Q2t)、延迟 Actor 更新 policy_delay=2、软更新目标。训练目标随机 vs 评估 argmax 的差异与低 actor-critic 一致率（16.8%）属于设计限制；行为上出现严重动作集中（见动作集中报告）。
- **SAC**：离散双 Q + 目标软价值期望含熵项；自动温度 alpha 更新（eta=0.5，目标 H=eta*log K_feasible，边界裁剪）；eval masked argmax。代码梯度符号与裁剪经核查正确；无确认 bug。
- **PPO**：on-policy rollout 2048、old logprob/value 记录、GAE λ=0.99、clip=0.2、4 epochs（KL 早停）、minibatch128、熵系数 0.001；eval 确定性 masked argmax；PPO 的 Value 为状态价值，未当作逐动作 Q。无确认 bug。
- **动作映射/掩码**：env nodes 顺序 G1–G10 与动作索引 0–9 一致；baseline 逐步 worker 对每步断言 policy_argmax==act_p9 action 且 feasibility 一致；3500+ 条基线决策日志零违例，历史 Dev-300 复现逐任务精确一致（误差 0）。

