# K12-Joint-A — Joint Optimization of MEC Association, UAV Transmit Power and Communication Bandwidth

Independent Stage17D-P9K experiment directory: `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a`.

## 1. Scope & non-negotiables
- **1000×6 formal training configuration**: same historical Train1000 task pool and exact 1000-task×6-round ordering as the fixed-resource 1000×6 formal baselines (`configs/train1000_tasks.json`, `configs/episode_task_mapping_6000.csv`); six algorithms each start from fresh Episode 0 with seed 42, random initialization, no historical DRL weights/optimizer/replay, 6000 episodes each (36000 total).
- **Joint action** `a_t=(m_t,P_t,B_t)`: MEC association `m∈{0..9}`, transmit power `P∈[0.05,0.2] W`, bandwidth `B∈[2,10] MHz`; no average resource budget, resource penalty, Lagrangian, artificial cap, or extra reward.
- **State** stays K11-A 159-d (no new predictor/expert/state dimensions); candidate latency/energy features use the fixed reference resources 0.1W/5MHz, while actual execution physics uses the selected real P/B. `feasible_mec_mask` is the joint-feasible node-existence mask (documented in `STATE_SEMANTICS_AUDIT.md`).
- **Reward** remains K10-A `G_i=0.1*S_i+0.9*(1-L_i/400)` with gamma=1; independent full re-computation audit compares every episode cumulative reward.
- **Training-only scope**: no Dev-300/C1/Val-Seen/Val-Unseen/Test closed-loop evaluation, no extra closed-loop tests, no next-stage launch; single seed (42), no statistical significance claim.
- Historical K11-A experiments/results/checkpoints/logs are read-only and never modified.

## 2. Six algorithms (fixed reference hyperparameters)
| Algorithm | Hidden | LR / schedule | Batch / rollout | Key retained settings |
|---|---|---|---|---|
| PPO-Joint-A | [256,256] | 5e-4→1e-4 linear over4000, then1e-4 | rollout2048 / minibatch128 | epochs4, clip0.2, entropy0.001, GAE0.99, targetKL0.02, value0.5, gamma1, gradclip1 |
| SAC-Joint-A | [256,256,256] | fixed1e-4 actor/critic/alpha | batch128 | sac_eta0.3, alpha_init3e-4, alpha_min1e-5, **alpha_max0.003 upper clamp**, auto_alpha=true, warmup2000, update_every4, tau0.005, replay50000 |
| DDQN-Joint-A | [256,256,256] | fixed1e-3 | batch128 | true Double DQN, warmup2000, update_every4, target_sync200, n-step5, eps1→0.05 over4000, replay50000 |
| DDPG-Joint-A | [256,256,256] | fixed5e-5 | batch64 | warmup2000, update_every4, tau0.005, eps1→0.05 over4000, replay50000 |
| DQN-Joint-A | [256,256,256] | fixed1e-3 | batch128 | Standard target max over feasible, same DQN settings |
| TD3-Joint-A | [256,256,256] | fixed1e-4 actor/critic | batch128 | twin critics, policy_delay2, tau0.005, eps1→0.05 over4000 |

Additional algorithm-specific details (hybrid PPO/SAC log-prob/entropy, SAC alpha auto-tuning, differentiable masked MEC expectation for DDPG/TD3, exact 240-action standard vs double targets) are documented in `ACTION_SPACE_CHANGELOG.md`, `BASELINE_CONFIG_AUDIT.md`, and `PRETRAIN_VALIDATION_REPORT.md`.

## 3. Directory map
- `configs/`: resolved config, tasks/mapping SHA, baseline registry; `audit/`: pretraining validation, reference-resource regression, gradient-flow and feasibility audits, completeness/reward/step-feasibility audits; `reports/`: final metrics, 12-window metrics, resource scope/saturation/distribution/correlation/counterfactual CSVs and summaries; `plots/`: Figures 1–10 PNG(300dpi)+PDF + `source/` CSV/scripts; `training/`: per-algorithm history/rolling CSVs and effective configs; `final_status/`: acceptance checklist, final audit, checkpoint/completion manifests, GITHUB_VERIFY, cleanup record; `K12_JOINT_A_FINAL_REPORT.md`: conclusions-first report answering the 20 questions; `REPRODUCE.md`: reproduction commands/lineage; `monitor/`: latest 30-min report/progress; `RECOVERY_LOG.md`: engineering recovery record.
- Raw training logs/checkpoints remain on server `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/` (`history.jsonl`, `steps.jsonl.gz`, `offline_states.jsonl`, `last.pt`, `stage_500..6000.pt`, `DONE`), with paths/sizes/SHA256 listed in `reports/raw_step_log_manifest.csv` and `final_status/checkpoint_manifest.csv`. Logs at `/data/citynav_mec/logs/p9_k/k12_joint_a/`.

## 3.5 Target revision & current scope (2026-12-30)
- 按用户指令，本轮训练目标由6000调整为**每算法4000 episodes（总计24000）**，对应原官方1000×6映射的前4000条=**1000任务×4完整轮**；原6000计划配置保留在`configs/config_original_6000_plan.json`，变更说明见`TARGET_CHANGE_4000.md`。奖励/状态/动作空间/超参数/seed/任务顺序均未改变。
- 按用户后续指令（2026-12-30 ~16:51），先只推送了本阶段代码、配置、文档与训练结果（commit bef20c2e）；随后用户于2026-12-30 ~17:02指示**恢复原90分钟诊断分析包**：已对4000结果执行资源饱和深度诊断、确定性离线策略诊断、同状态固定资源反事实、Figures1–10、最终报告/验收清单与GitHub远端验证。训练结果导出见`training/`；诊断输出见`reports/`、`audit/`、`plots/`、`K12_JOINT_A_FINAL_REPORT.md`、`final_status/`。
- 所有训练日志与Ep4000 checkpoints保留在服务器`/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/`，不纳入Git大文件。

## 4. Deliverables & links
- Branch: `exp/citynav-mec-fixed50m-topdown` in `JLU-MCNS-MEC/Citynav-mec-rl`.
- Stages are committed selectively (Stage0 audit/design, Stage1 validation, Stage2/2b launch configs, Stage3 milestones 1500/3000/4500, Stage4 final training diagnostics/counterfactual, Stage5 final figures/report/acceptance, Stage5b remote verification, Stage6 cleanup record) without staging unrelated historical files/checkpoints.
- Final Chinese summary and remote verification status are recorded in `final_status/GITHUB_VERIFY.json`, `final_status/SERVICE_CLEANUP_RECORD.json`, and the final report.

## 5. Status notes
- This experiment started formal training 2026-12-30 12:19:14 BJT. Training target revised to 4000 episodes/algorithm at 13:23 BJT per user directive. All six algorithms completed to durable Ep4000; code/configs/training results pushed at commit bef20c2e (17:00:55). Diagnostic analysis package initially deferred (~16:51) was resumed at user request (~17:02) and completed on the 4000-episode results (Stage4 diagnostics, Figures 1–10, final report/acceptance, GitHub remote verification).
- Engineering recovery: initial GPU2 launch race caused startup-only OOM for DQN/TD3 before any episode/checkpoint was written; scheduler fixed, DQN/TD3 fresh Ep0 restarted, healthy PPO/SAC/DDQN/DDPG uninterrupted; see `RECOVERY_LOG.md`. No hyperparameter/reward/seed/task changes were made.
