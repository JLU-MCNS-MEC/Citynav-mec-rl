# PPO_BASELINE_CONFIGURATION_AUDIT

- 生成时间：2026-12-25 11:49:59
- 原始 K11-A PPO 主 checkpoint：`/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/stage_6000.pt`；SHA256 `2a195f1a4f3db90651be1378b08a6344f2262b48bc8bba9b25359021c719ad35`
- 原始 C1 选中 ep=6000；Dev-300 平均原始奖励=0.6906692179480423；SR=0.5533333333333333；L_succ=114.5069677164069 ms。
- 原始 Val-Seen 闭环（历史复用）：R_avg=0.6890989199595631；SR=54.2434%；L_succ=116.7625 ms；SLE=0.399928；LCSR@120=0.337870。

## 1. 核查到的原始配置

- 网络：ActorCritic17，109579 参数；state_dim=159，action_dim=10。
- PPO：gamma=1.0，po_gae_lambda=.99（通用 gae_lambda=.95 未使用），clip=.2，rollout=2048，minibatch=128，epochs=4，lr=3e-4→1e-4(0..4000 线性)，entropy=.001，target_kl=.02，value_loss_coef=.5，grad clip=1.0，Adam。
- 更新机制：Episode 边界/task 结束、终止与截断处理、global buffer advantage 标准化+clamp[-10,10]、returns=raw GAE+V，均按原始 train_p9k11.py / updates_p9.ppo_update_p9 实现。
- 训练任务：train1000_tasks.json SHA `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`；round_orders.json SHA `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d`；seed=42。
- 环境/状态/专家：env500.json（max_steps=200）；K11-A 159-d 状态；stage14r 五专家冻结；J1A_M/J1BC_M 冻结预测器；K10-A 原始 reward 未修改。

## 2. 单因素差异（A/B/C）

- **A (K11-A-PPO-A / PD-PPO)**：仅 Actor 训练损失增加 `eta_phy=0.1 * L_phy`；`L_phy` 使用同专家、两节点可行、`d_i<d_j-1e-9ms` 且 `E_i<=E_j+1e-12J` 的优势对，权重 `(d_j-d_i)/400`，作用于原始未 masked Actor logits；不改变环境奖励/Critic/GAE/部署执行，不在部署时执行 SEML。
- **B (K11-A-PPO-B / PGRPPO)**：仅 Actor 策略参数化改为 `z=beta_prior*U_prior + Delta_theta(s)`，`beta_prior=10`，`U_prior=0.1*Q_SR+0.9*(1-d/400)`；共享 backbone/critic 随机初始化，残差 Actor 末层零初始化；采样、old_log_prob、new_log_prob、entropy/KL/clip 及确定性评估全部基于同一融合掩码策略。不引入 SWGA/动态 Min-Max/额外 KL/双 Critic。
- **C (K11-A-PPO-C / DC-PPO)**：仅 Critic 及优势估计改变：原单 Critic 头替换为共享 body 的两个独立 Linear(256,1) 头 `V_S,V_L`；严格分解 `r_S=1{terminal success}`, `r_L=r_latency/0.9+1{terminal and T>0}`，满足 `r=0.1*r_S+0.9*r_L`；两子目标各自 GAE(gamma=1,lambda=.99)，`A=0.1*A_S+0.9*A_L` 后全局标准化+clamp；Actor 不变，无先验残差/辅助排序。

## 3. 控制变量逐项核查

| 变量 | Baseline | A | B | C | 相同? | 说明 |
|---|---|---|---|---|---|---|
| state_dim | 159 | 159 | 159 | 159 | True | K11-A 159-d state s_t=[x_t,P_hat_t,B_hat_t,q_SR]; unchanged |
| action_dim | 10 | 10 | 10 | 10 | True | 10 feasible-masked MEC nodes; unchanged |
| train_tasks_sha256 | 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af | 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af | 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af | 651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af | True | train1000_tasks.json identical |
| round_orders_sha256 | 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d | 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d | 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d | 83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d | True | sampling order identical |
| seed | 42 | 42 | 42 | 42 | True | random seed; all start from Episode 0 random init |
| episodes | 6000 | 6000 | 6000 | 6000 | True | trained 0->6000; C1 candidates 1000..6000 step500 |
| state_mode | pred | pred | pred | pred | True | frozen predictors J1A_M/J1BC_M used for 25 predictor dims |
| predictor_sha | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"} | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"} | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"} | {"J1A_M": "a924ca3710c7f8fa8ddfd2b09e17ac73c3927ffa6f96b157b14155371dd8cffe", "J1BC_M": "2da1286a09a91d38ff1813bcbc4dfa7f8fa9a604321575553f1aa387d8670bf6"} | True | frozen weights unchanged |
| frozen_expert_pool | stage14r (5 experts, same checkpoints/SHA) | stage14r (5 experts, same checkpoints/SHA) | stage14r (5 experts, same checkpoints/SHA) | stage14r (5 experts, same checkpoints/SHA) | True | no expert retraining/change |
| expert_closed_loop_sr_prior | K7D_EXPERT_SR_PRIOR.json / q_SR | K7D_EXPERT_SR_PRIOR.json / q_SR | K7D_EXPERT_SR_PRIOR.json / q_SR | K7D_EXPERT_SR_PRIOR.json / q_SR | True | state last5 unchanged |
| reward | K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0 | K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0 | K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0 | K10-A: G=0.1*S+0.9*(1-L/400), T>0 else 0 | True | raw environment reward unchanged for all groups |
| reward_alpha_beta_dref_gamma | 0.1/0.9/400/1.0 | 0.1/0.9/400/1.0 | 0.1/0.9/400/1.0 | 0.1/0.9/400/1.0 | True | unchanged |
| history_sr_window_prior | window100 prior0.5 weight20 | window100 prior0.5 weight20 | window100 prior0.5 weight20 | window100 prior0.5 weight20 | True | unchanged; reward.sr_base state feature unchanged |
| max_steps | 200 | 200 | 200 | 200 | True | env500.json max_steps=200 unchanged |
| hidden | 256 | 256 | 256 | 256 | True | shared backbone Linear(159,256)-ReLU-Linear(256,256)-ReLU; unchanged |
| parameter_count | 109579 | 109579 | 109579 | 109836 | False | A/B identical ActorCritic17 109579; C adds one independent critic head 257 params |
| gamma | 1.0 | 1.0 | 1.0 | 1.0 | True | unchanged |
| ppo_gae_lambda | 0.99 | 0.99 | 0.99 | 0.99 | True | actual ppo_gae_lambda=0.99; unused generic gae_lambda=0.95 not read |
| ppo_clip | 0.2 | 0.2 | 0.2 | 0.2 | True | unchanged |
| ppo_rollout | 2048 | 2048 | 2048 | 2048 | True | unchanged; update triggered when buffer>=2048 at transitions (same code path) |
| ppo_minibatch | 128 | 128 | 128 | 128 | True | unchanged |
| ppo_epochs | 4 | 4 | 4 | 4 | True | unchanged |
| lr_actor | 0.0003 | 0.0003 | 0.0003 | 0.0003 | True | linear 3e-4->1e-4 over episodes 1..4000 (same schedule) |
| lr_schedule_episodes | 4000 | 4000 | 4000 | 4000 | True | unchanged |
| ppo_entropy | 0.001 | 0.001 | 0.001 | 0.001 | True | unchanged |
| ppo_target_kl | 0.02 | 0.02 | 0.02 | 0.02 | True | early-stop threshold 1.5*target_kl=0.03 unchanged |
| value_loss_coef | 0.5 | 0.5 | 0.5 | 0.5 | True | unchanged; C applies 0.5*average(MSE_VS,MSE_VL) |
| gradient_clip | 1.0 | 1.0 | 1.0 | 1.0 | True | global grad clip unchanged |
| advantage_processing | global buffer standardize + clamp[-10,10] | global buffer standardize + clamp[-10,10] | global buffer standardize + clamp[-10,10] | 0.1*A_S+0.9*A_L then global standardize + clamp[-10,10] | False | only C changes advantage composition |
| optimizer | Adam(ac.parameters(), lr=lr_actor) | same | same | same (body+pi+v_s+v_l) | False | unchanged optimizer class/weight decay |
| init | random from Episode 0 | random from Episode 0 (ActorCritic17) | random backbone/critic; residual pi last layer zero | random body/pi/v_s/v_l from Episode 0 | False | no historical DRL weights loaded for initialization |
| dev300_manifest_sha256 | a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239 | a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239 | a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239 | a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239 | True | same 300 tasks |
| c1_candidates | [1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000] | same | same | same | False | original C1 candidate episodes |
| c1_rule | max Dev-300 mean original K10-A reward; tie higher SR->lower L_succ->lower episode | same | same | same | False | unchanged |
| val_seen_manifest_sha256 | 2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446 | 2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446 | 2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446 | 2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446 | True | same 2498 tasks |
| eval_protocol | deterministic argmax masked policy; task order manifest; empty history SR per run | same | same | same | False | original formal closed-loop protocol |
| metric_formulas | original co_common.compute_extended_metrics: R,SR,L_succ,C_succ,SLE=SWSE,LCSR@120 uses task mean step latency | same | same | same | False | diagnostic LCSR code not used; not modified |
| DIFF_actor_loss | standard PPO clip+entropy | + eta_phy * L_phy (eta_phy=0.1; dominance pairs same-expert, d_i<d_j-1e-9ms, E_i<=E_j+1e-12J; weight (d_j-d_i)/400; softplus raw logits) | unchanged | unchanged | False | A only modifies Actor training loss |
| DIFF_policy_parameterization | logits=pi(head); masked softmax | unchanged | logits=beta_prior*U_prior + Delta_theta(s); beta_prior=10.0; U=0.1*Q_SR+0.9*(1-d/400); zero-init residual pi; full fused policy for rollout/PPO/eval | unchanged | False | B only modifies Actor parameterization |
| DIFF_critic_and_advantage | single V=Linear(256,1); GAE(r,V); returns=AE+V | unchanged | unchanged | V_S and V_L two independent Linear(256,1) heads sharing body; r_S/r_L decomposition; separate GAE(lambda=.99) per head; A=0.1*A_S+0.9*A_L; value loss 0.5*(MSE_VS+MSE_VL) | False | C only modifies Critic and advantage estimation |
| DIFF_auxiliary_loss_eta | None | eta_phy=0.1 fixed (preset, not tuned) | None | None | False | no tuning/search |
| DIFF_beta_prior | None | None | 10.0 fixed (preset, not tuned) | None | False | not adjusted from Val-Seen |
| DIFF_seml_at_deploy | None | None (no forced node replacement) | None | None | False | SEML not deployed in A/B/C or Val-Seen |
| extra_impl_metadata | base K11-A | candidate buffer stores pair mask/weight/candidate lat/energy/expert/feasible per transition | buffer stores prior_logits/prior_u/candidate arrays per transition | buffer stores r_S,r_L,val_s,val_l per transition | False | no current-state recomputation during minibatch updates |

## 4. 与参考描述不一致项的记录

- Historical checkpoint config generic gae_lambda=0.95 is present but unused; actual ppo_update_p9 call passes cfg['ppo_gae_lambda']=0.99.
- Checkpoint config episodes reflects 7000 total for extended run; this experiment trains fresh 0->6000 as instructed and audits <=6000 records.
- Original training code triggers PPO update when len(ppo_buf)>=2048 inside on_transition; implementation mirrors this exact code path.
- Original parameter_count=109579 matches nets17.ActorCritic17(state_dim=159,hidden=256,n_act=10).
